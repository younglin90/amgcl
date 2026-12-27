// Periodic staggered-grid Oseen problem with a mean-free pressure.
// F=I+nu*L+u*Dx. For constant coefficients F commutes with D and G.
// The positive Schur complement D F^-1 G equals Fp^-1 L on this grid.
#include <amgcl/preconditioner/pressure_commutator.hpp>
#include <amgcl/solver/skyline_lu.hpp>
#include <iostream>
using V=std::vector<double>;
using B=amgcl::backend::builtin<double>;
using M=B::matrix;
struct identity_mass {
    template<class X,class Y> void apply(const X &x,Y &y) const { amgcl::backend::copy(x,y); }
};
struct inverse {
    amgcl::solver::skyline_lu<double> lu;
    inverse(const M &a):lu(a){}
    template<class X,class Y> void apply(const X &x,Y &y) const { lu(x,y); }
};
template<class F> M assemble(int m,int n,F entry){
    std::vector<int> p{0},c;
    V v;
    for(int i=0;i<m;++i) {
        for(int j=0;j<n;++j) {
            double a=entry(i,j);
            if(a) { c.push_back(j); v.push_back(a); }
        }
        p.push_back(c.size());
    }
    return M(m,n,p,c,v);
}
int main(){
    for(int side:{6,12}) {
        const int n=side*side;
        auto shift=[&](int i,int d,int a) {
            return d ? (i+a*side+n)%n : i/side*side+(i%side+a+side)%side;
        };
        auto grad=[&](int i,int j) {
            return side*((j==shift(i%n,i/n,1))-(j==i%n));
        };
        auto lap=[&](int i,int j) {
            int a=4*(i==j);
            for(int d=0;d<2;++d) for(int k:{-1,1}) a-=j==shift(i,d,k);
            return double(a*side*side);
        };
        auto fp=[&](int i,int j) {
            return double(i==j)+.01*lap(i,j)+.5*side*((j==shift(i,0,1))-(j==shift(i,0,-1)));
        };
        auto D=assemble(n,2*n,[&](int i,int j){return grad(j,i);});
        auto G=assemble(2*n,n,grad);
        auto F=assemble(2*n,2*n,[&](int i,int j){return i/n==j/n ? fp(i%n,j%n):0.;});
        auto L=assemble(n,n,[&](int i,int j){return lap(i,j)+1./n;});
        auto P=assemble(n,n,fp);
        inverse linv(L),finv(F);
        identity_mass mass;
        amgcl::preconditioner::pcd<B,inverse,identity_mass> pcd(linv,P,mass);
        amgcl::preconditioner::lsc<B,inverse,identity_mass> lsc(linv,D,G,F,mass);
        V p(n),g(2*n),u(2*n),b(n),x(n);
        for(int i=0;i<n;++i) p[i]=sin(6.283185307179586*(i%side)/side)+.3*cos(12.566370614359172*(i/side)/side);
        amgcl::backend::spmv(1.,G,p,0.,g);
        finv.apply(g,u);
        amgcl::backend::spmv(1.,D,u,0.,b);
        for(int mode:{0,1}) {
            if(mode) lsc.apply(b,x); else pcd.apply(b,x);
            double e=0;
            for(int i=0;i<n;++i) e+=std::pow(x[i]-p[i],2);
            std::cout<<side<<" "<<mode<<" "<<sqrt(e/n)<<std::endl;
            if(!(sqrt(e/n)<1e-9)) return 1;
        }
    }
}
