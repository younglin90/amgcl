// Compare residual fusion and cached Galerkin updates with the scalar paths.
#include <amgcl/backend/builtin.hpp>
#include <amgcl/backend/fused.hpp>
#include <amgcl/coarsening/detail/galerkin.hpp>
#include <amgcl/amg.hpp>
#include <amgcl/coarsening/smoothed_aggregation.hpp>
#include <amgcl/relaxation/ilu0.hpp>
#include <amgcl/solver/bicgstab.hpp>
#include <amgcl/solver/detail/scaled_norm.hpp>
#include <amgcl/io/mm.hpp>
#include <chrono>
#include <cmath>
#include <iostream>
#include <string>
#include <vector>
#include <stdexcept>

namespace be=amgcl::backend;
namespace co=amgcl::coarsening::detail;
using M=be::builtin<double>::matrix;
using V=std::vector<double>;
using Clock=std::chrono::steady_clock;

static void run(int n, bool cached) {
    std::vector<ptrdiff_t> p{0},c,t{0},k;
    V a,w,b(n,1),x(n),r(n);
    for(int i=0;i<n;i++) {
        if(i) { c.push_back(i-1); a.push_back(-1); }
        c.push_back(i); a.push_back(3);
        if(i+1<n) { c.push_back(i+1); a.push_back(-1); }
        p.push_back(c.size());
        k.push_back(i/2); t.push_back(i+1); w.push_back(1);
        x[i]=std::sin(i*.01);
    }
    M A(n,n,p,c,a),P(n,n/2,t,k,w);
    auto R=be::transpose(P);
    co::galerkin_workspace<M> work;
    double setup=0,apply=0;
    for(int it=0;it<6;it++) {
        A.val[0]=3+it*.01;
        auto start=Clock::now();
        auto C=cached?co::galerkin(A,P,*R,work):co::galerkin(A,P,*R);
        setup+=std::chrono::duration<double>(Clock::now()-start).count();
        if(C->nnz!=size_t(3*n/2-2)) throw std::logic_error("bad coarse pattern");
        for(int i=0;i<n/2;i++) for(auto j=C->ptr[i];j<C->ptr[i+1];j++) {
            double expected=C->col[j]==i?4+(i?0:it*.01):-1;
            if(!(std::abs(C->val[j]-expected)<1e-12)) throw std::logic_error("bad Galerkin update");
        }
        double rr=0;
        x[0]=it*.125;
        start=Clock::now();
        if(cached) be::fuse(be::fused::residual(b,A,x,r),be::fused::dot(rr,r,r));
        else { be::residual(b,A,x,r); rr=be::inner_product(r,r); }
        apply+=std::chrono::duration<double>(Clock::now()-start).count();
        double check=0;
        for(int i=0;i<n;i++) {
            double v=1-(i?3:A.val[0])*x[i]+(i?x[i-1]:0)+(i+1<n?x[i+1]:0);
            if(!(std::abs(v-r[i])<1e-12)) throw std::logic_error("bad residual");
            check+=v*v;
        }
        if(!(std::abs(rr-check)<1e-10*check)) throw std::logic_error("bad norm");
    }
    std::cout<<n<<" "<<cached<<" "<<setup<<" "<<apply<<"\n";
}

// A three-argument coarse_operator hides the workspace overload. This forces
// full symbolic products while preserving exactly the same transfer matrices.
template<class Backend>
struct full_product : amgcl::coarsening::smoothed_aggregation<Backend> {
    using base=amgcl::coarsening::smoothed_aggregation<Backend>;
    explicit full_product(const typename base::params &p):base(p) {}
    template<class Matrix>
    std::shared_ptr<Matrix> coarse_operator(const Matrix &A,const Matrix &P,const Matrix &R) const {
        return base::coarse_operator(A,P,R);
    }
};

template<template<class> class Coarsening>
static std::vector<size_t> sequence(const M &input, bool cached) {
    using B=be::builtin<double>;
    using AMG=amgcl::amg<B,Coarsening,amgcl::relaxation::ilu0>;
    typename AMG::params p;
    p.allow_rebuild=true;
    p.coarse_enough=500;
    p.coarsening.estimate_spectral_radius=true;
    p.relax.damping_iters=12;
    p.relax.retry_spd_shift=true;
    using Solver=amgcl::solver::bicgstab<B>;
    Solver::params q;
    q.tol=1e-9;
    q.maxiter=500;
    M A(input);
    const size_t n=A.nrows;
    V b(n),x(n),r(n),exact(n);
    for(size_t i=0;i<n;++i) exact[i]=1+std::sin(.013*i);
    be::spmv(1.,A,exact,0.,b);
    const double norm=amgcl::solver::detail::scaled_norm(b);
    std::vector<size_t> iterations;
    double worst=0,updates=0;
    auto start=Clock::now();
    Solver solve(n,q);
    AMG hierarchy(A,p);
    for(int step=0;step<6;++step) {
        if(step) {
            for(size_t i=0;i<n;++i)
                for(auto j=A.ptr[i];j<A.ptr[i+1];++j)
                    if(size_t(A.col[j])==i) A.val[j]*=1.0001;
            auto before=Clock::now();
            hierarchy.rebuild(A);
            updates+=std::chrono::duration<double>(Clock::now()-before).count();
        }
        std::fill(x.begin(),x.end(),0.);
        auto result=solve(A,hierarchy,b,x);
        be::residual(b,A,x,r);
        double rel=amgcl::solver::detail::scaled_norm(r)/norm;
        if(!(rel<=1e-8)) throw std::logic_error("rebuild residual regression");
        worst=std::max(worst,rel);
        iterations.push_back(std::get<0>(result));
    }
    double seconds=std::chrono::duration<double>(Clock::now()-start).count();
    std::cout<<n<<" "<<cached<<" "<<updates<<" "<<seconds<<" "<<worst;
    for(auto count:iterations) std::cout<<" "<<count;
    std::cout<<std::endl;
    return iterations;
}

static void compare_rebuilds(const char *path) {
    amgcl::io::mm_reader reader(path);
    if(reader.rows()!=reader.cols() || !reader.rows()) throw std::logic_error("expected square matrix");
    std::vector<ptrdiff_t> ptr,col;
    V val;
    reader(ptr,col,val);
    M A(ptr.size()-1,ptr.size()-1,ptr,col,val);
    be::sort_rows(A);
    auto reference=sequence<full_product>(A,false);
    for(int i=0;i<2;++i)
        if(sequence<amgcl::coarsening::smoothed_aggregation>(A,true)!=reference)
            throw std::logic_error("rebuild iteration mismatch");
    if(sequence<full_product>(A,false)!=reference)
        throw std::logic_error("control iteration mismatch");
}

int main(int argc,char**argv) {
    if(argc==3 && std::string(argv[1])=="--rebuild") {
        compare_rebuilds(argv[2]);
        return 0;
    }
    int n=argc==2 && std::string(argv[1])=="--timing"?500000:1024;
    for(bool fast:{false,true,true,false}) run(n,fast);
}
