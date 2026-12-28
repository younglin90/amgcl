#ifndef AMGCL_ENABLE_SPD_ZERO_RETRY
#define AMGCL_ENABLE_SPD_ZERO_RETRY
#endif
#ifndef AMGCL_ENABLE_SPD_PIVOT_FLOOR
#define AMGCL_ENABLE_SPD_PIVOT_FLOOR
#endif
#include <amgcl/backend/builtin.hpp>
#include <amgcl/relaxation/ilu0.hpp>
#include <amgcl/solver/cg.hpp>
#include <iostream>
#include <vector>
#include <cmath>
#include <limits>
#include <string>

template<class T>
bool check(T scale) {
    using B=amgcl::backend::builtin<T>;
    using ILU=amgcl::relaxation::ilu0<B>;
    // The matrix eigenvalues are 1 +/- sqrt(2)*0.6 before scaling.
    // Dropping the (1,2) fill gives a negative last pivot of -0.125.
    std::vector<ptrdiff_t> p{0,3,6,9,12}, c{0,1,2,0,1,3,0,2,3,1,2,3};
    std::vector<T> a{1,.6,.6,.6,1,.6,.6,1,-.6,.6,-.6,1};
    for(auto &v:a) v*=scale;
    typename B::matrix A(4,4,p,c,a);
    typename ILU::params prm;
    // Fixed power counts reject indefinite factors unless retry is enabled.
    prm.damping_iters=12;
    try { ILU invalid(A,prm,{}); return false; } catch(const std::runtime_error&) {}
    prm.retry_spd_shift=true;
#ifndef AMGCL_NO_BOOST
    boost::property_tree::ptree pt;
    prm.get(pt,"ilu.");
    typename ILU::params copy(pt.get_child("ilu"));
    if (!copy.retry_spd_shift || copy.adaptive_damping || copy.damping_iters!=12) return false;
#endif
    ILU retry(A,prm,{}), shifted(A,prm,{},true);
    std::vector<T> probe{0,0,0,1}, actual(4), reference(4);
    retry.apply(A,probe,actual);
    shifted.apply(A,probe,reference);
    if (actual!=reference || !(actual[3]>0) || !std::isfinite(actual[3])) return false;
    for(size_t k=0;k<a.size();++k) if(A.val[k]!=a[k]) return false;
    prm.retry_spd_shift=false;
    prm.damping_iters=0;
    prm.spd_pivot_floor=T(.1);
    ILU P(A,prm,{});
    std::vector<T> e{0,0,0,1},x(4),r(4),b{1,2,3,4};
    P.apply(A,e,x);
    if (!(std::abs(scale*x[3]-10)<1e-4)) return false;
    std::fill(x.begin(),x.end(),0);
    typename amgcl::solver::cg<B>::params cg;
    cg.tol=sizeof(T)==4 ? 1e-5 : 1e-10;
    amgcl::solver::cg<B> solve(4,cg);
    struct wrapper {
        const ILU &factor; const typename B::matrix &M;
        void apply(const typename B::vector &rhs, typename B::vector &y) const {factor.apply(M,rhs,y);}
    };
    auto result=solve(A,wrapper{P,A},b,x);
    amgcl::backend::residual(b,A,x,r);
    double rel=std::sqrt(amgcl::backend::inner_product(r,r)/30.);
    std::cout<<scale<<" "<<std::get<0>(result)<<" "<<rel<<"\n";
    if(!(rel<5*cg.tol)) return false;
    for(T bad:{T(-1),T(2),std::numeric_limits<T>::quiet_NaN()}) {
        prm.spd_pivot_floor=bad;
        try { ILU invalid(A,prm,{}); return false; } catch(const std::runtime_error&) {}
    }
    prm.spd_pivot_floor=T(.1);
    A.val[0]=0;
    try { ILU invalid(A,prm,{}); return false; } catch(const std::runtime_error&) {}
    return true;
}
// Eliminating row zero of this SPD block produces the positive definite
// Schur complement [2,-1,1; -1,2,-1; 1,-1,1]. Dropping the (1,2) fill
// instead gives a final pivot of exactly 1 - 1/2 - 1/2.
template<class T>
bool zero_pivot(T scale, int blocks) {
    using B=amgcl::backend::builtin<T>;
    using ILU=amgcl::relaxation::ilu0<B>;
    const int n=4*blocks;
    std::vector<ptrdiff_t> ptr{0},col;
    std::vector<T> val;
    for(int i=0;i<n;i+=4) {
        for(int j:{0,1,2,0,1,3,0,2,3,1,2,3}) col.push_back(i+j);
        for(int a:{1,1,1,1,3,1,1,3,-1,1,-1,1}) val.push_back(T(a)*scale);
        for(int j=0;j<4;++j) ptr.push_back(ptr.back()+3);
    }
    typename B::matrix A(n,n,ptr,col,val);
    typename ILU::params p;
    p.damping_iters=12;
    try { ILU bad(A,p,{}); return false; }
    catch(const std::runtime_error &e) {
        if (std::string(e.what())!="Zero pivot in ILU") return false;
    }
    std::vector<T> b(n,1),x(n),y(n);
    for(bool adaptive : {false,true}) {
        p.adaptive_damping=adaptive;
        p.retry_spd_shift=!adaptive;
        ILU repaired(A,p,{}), shifted(A,p,{},true);
        repaired.apply(A,b,x);
        shifted.apply(A,b,y);
        if(x!=y || repaired.prm.damping!=shifted.prm.damping) return false;
        for(T v:x) if(!std::isfinite(v)) return false;
    }
    for(size_t k=0;k<val.size();++k) if(A.val[k]!=val[k]) return false;
    // The retry may not bypass a second zero pivot.
    A.val[0]=0;
    try { ILU invalid(A,p,{}); return false; }
    catch(const std::runtime_error &e) { return std::string(e.what())=="Zero pivot in ILU"; }
}

int main() {
    for(double s:{1./256,1.,256.}) if(!zero_pivot<double>(s,1)||!zero_pivot<float>(s,1)) return 2;
    if(!zero_pivot<double>(1,4096)||!zero_pivot<float>(1,4096)) return 3;
    for(double s:{1e-4,1.,1e4}) if(!check<double>(s)||!check<float>(s)) return 1;
}
