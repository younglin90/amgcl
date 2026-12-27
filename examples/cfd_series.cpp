#include <amgcl/solver/pressure.hpp>
#ifndef ORIGINAL
#include <amgcl/solver/cfd_session.hpp>
#endif
#include <amgcl/io/mm.hpp>
#include <chrono>
#include <iostream>
int main(int argc,char **argv) {
    if(argc!=2) return 2;
    using P=amgcl::solver::pressure;
    using V=std::vector<double>;
    std::vector<ptrdiff_t> ptr,col;
    V val;
    amgcl::io::mm_reader mm(argv[1]);
    if (!mm.rows() || mm.rows()!=mm.cols()) return 2;
    mm(ptr,col,val);
    ptrdiff_t n=ptr.size()-1;
    P::matrix A(n,n,ptr,col,val);
    V x(n),u(n),r(n);
    std::vector<V> rhs(4,V(n));
    for(int j=0;j<n;++j) u[j]=1+std::sin(.013*j);
    for(int k=0;k<4;++k) {
        if(k>=2) for(int j=0;j<n;++j) u[j]+=.02*std::cos(k*.001*j);
        amgcl::backend::spmv(1.,A,u,0.,rhs[k]);
    }
    using clock=std::chrono::steady_clock;
    auto t=clock::now();
#ifndef ORIGINAL
    amgcl::solver::cfd_session<>::params q;
    q.history=3;
    amgcl::solver::cfd_session<> S(A,q);
#endif
    double setup=std::chrono::duration<double>(clock::now()-t).count();
    for(int i=0;i<4;++i) {
        t=clock::now();
#ifdef ORIGINAL
        auto info=P::solve(A,rhs[i],x,P::params());
#else
        auto info=S.solve(rhs[i],x);
#endif
        auto sec=std::chrono::duration<double>(clock::now()-t).count();
        amgcl::backend::residual(rhs[i],A,x,r);
        double rel=std::sqrt(amgcl::backend::inner_product(r,r)/amgcl::backend::inner_product(rhs[i],rhs[i]));
        std::cout<<i<<" "<<info.iterations<<" "<<rel<<" "<<sec+(i==0?setup:0)<<std::endl;
        if(!(rel<=1e-8)) return 1;
    }
}
