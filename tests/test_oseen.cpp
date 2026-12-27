// Periodic staggered-grid Oseen problem with a mean-free pressure.
// F=I+nu*L+u*Dx. For constant coefficients F commutes with D and G.
// The positive Schur complement D F^-1 G equals Fp^-1 L on this grid.
#include <amgcl/preconditioner/pressure_commutator.hpp>
#include <amgcl/solver/skyline_lu.hpp>
#include <iostream>
#include <amgcl/solver/fgmres.hpp>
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
// Closed MAC cavity. Eliminate boundary-normal velocities, impose zero
// tangential wall velocity by odd reflection, and fix the pressure mean.
// Variable viscosity uses a conservative face flux on each velocity grid.
static bool cavity(int m,double contrast) {
    const int n=m*m,k=m*(m-1);
    auto G=assemble(2*k,n,[&](int i,int j){
        int d=i/k,t=i%k,cell=d?t:(t/(m-1))*m+t%(m-1);
        return m*((j==cell+(d?m:1))-(j==cell));
    });
    auto D=amgcl::backend::transpose(G);
    auto L=amgcl::backend::product(*D,G);
    auto viscosity=[&](int i,int width){return .01*(i%width<width/2?1.:contrast);};
    auto flux=[&](int i,int j,int component) {
        int w=m-(component==0),h=m-(component==1);
        double z=(i==j),a=viscosity(i,w);
        for(int axis=0;axis<2;++axis) for(int sign:{-1,1}) {
            int c=axis?i/w:i%w,t=i+sign*(axis?w:1);
            if(c+sign<0 || c+sign>=(axis?h:w)) {
                if(component>=0 && i==j) z+=a*m*m*(axis==component?1:2);
            } else {
                double b=viscosity(t,w);
                z+=m*m*(2*a*b/(a+b))*((i==j)-(t==j));
            }
        }
        return z;
    };
    auto F=assemble(2*k,2*k,[&](int i,int j){
        return i/k!=j/k?0.:flux(i%k,j%k,i/k);
    });
    auto P=assemble(n,n,[&](int i,int j){return flux(i,j,-1);});
    auto H=assemble(n,n,[&](int i,int j){
        double z=1./n;
        for(auto t=L->ptr[i];t<L->ptr[i+1];++t) if(L->col[t]==j) z+=L->val[t];
        return z;
    });
    inverse linv(H),finv(F);
    identity_mass mass;
    amgcl::preconditioner::pcd<B,inverse,identity_mass> pcd(linv,P,mass);
    amgcl::preconditioner::lsc<B,inverse,identity_mass> lsc(linv,*D,G,F,mass);
    // Assemble a reference Schur operator only on these small test grids.
    V e(n),g(2*k),u(2*k),b(n),p(n),r(n),x(n);
    std::vector<V> columns(n,V(n));
    for(int j=0;j<n;++j) {
        e[j]=1;
        amgcl::backend::spmv(1.,G,e,0.,g);
        finv.apply(g,u);
        amgcl::backend::spmv(1.,*D,u,0.,columns[j]);
        e[j]=0;
        p[j]=std::cos(3.141592653589793*(j%m+.5)/m)*std::cos(3.141592653589793*(j/m+.5)/m);
    }
    auto S=assemble(n,n,[&](int i,int j){return columns[j][i]+1./n;});
    amgcl::backend::spmv(1.,S,p,0.,b);
    amgcl::solver::fgmres<B> solve(n);
    for(int mode:{0,1}) {
        std::fill(x.begin(),x.end(),0.);
        auto ans=mode?solve(S,lsc,b,x):solve(S,pcd,b,x);
        amgcl::backend::residual(b,S,x,r);
        double rel=sqrt(amgcl::backend::inner_product(r,r)/amgcl::backend::inner_product(b,b));
        double err=0;
        for(int i=0;i<n;++i)err=std::hypot(err,x[i]-p[i]);
        std::cout<<"wall "<<m<<" "<<contrast<<" "<<mode<<" "<<std::get<0>(ans)
                 <<" "<<rel<<" "<<err/std::sqrt(n)<<std::endl;
        if(!(rel<=1e-8 && err/std::sqrt(n)<1e-6)) return false;
    }
    return true;
}
int main(){
    for(int n:{6,10}) for(double ratio:{1.,10.,100.}) if(!cavity(n,ratio)) return 2;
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
