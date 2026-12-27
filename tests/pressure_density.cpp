// Variable-density periodic shear with a manufactured pressure forcing.
// Arguments: cells per side, steps, maximum relative lag, history length.
#include <amgcl/solver/cfd_session.hpp>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <iomanip>
#include <memory>
#include <vector>

int main(int argc,char **argv) {
    if(argc!=5) return 2;
    const int n=std::atoi(argv[1]),steps=std::atoi(argv[2]),hist=std::atoi(argv[4]);
    const double lag=std::atof(argv[3]);
    if(n<16 || n>4096 || steps<1 || hist<0 || hist>8 || !(lag>=0 && lag<=.1)) return 2;
    using S=amgcl::solver::cfd_session<>;
    using V=std::vector<double>;
    using Clock=std::chrono::steady_clock;
    const int N=n*n;
    const double h=2*std::acos(-1.)/n,dt=.25*h;
    auto id=[n](int i,int j){return (j+n)%n*n+(i+n)%n;};
    std::vector<ptrdiff_t> ptr(1,0),col;
    V rho(N),a(N),b(N),p(N),u(N),v(N),rhs(N),q;
    for(int j=0;j<n;++j) for(int i=0;i<n;++i){
        for(int z:{id(i,j),id(i-1,j),id(i+1,j),id(i,j-1),id(i,j+1)}) col.push_back(z);
        ptr.push_back(col.size());
    }
    amgcl::solver::pressure::matrix A(N,N,ptr,col,V(col.size(),1));
    amgcl::backend::sort_rows(A);
    S::params cfg;
    cfg.constant_nullspace=true;
    cfg.history=hist;
#ifndef AMGCL_DENSITY_BASELINE
    cfg.reuse_threshold=lag;
    cfg.retain_history=hist!=0;
#else
    if(lag || hist) return 2;
#endif
    std::unique_ptr<S> solver;
    unsigned long long it=0;
    int delayed=0;
    double worst=0,velocity=0,pressure=0,update=0;
    auto start=Clock::now();
    for(int step=0;step<steps;++step){
        const double time=step*dt;
        for(int j=0;j<n;++j) for(int i=0;i<n;++i){
            const int k=id(i,j);
            const double x=(i+.5)*h,y=(j+.5)*h;
            rho[k]=1+.45*std::sin(x-time*std::sin(y))*std::cos(y);
            p[k]=std::sin(x-time)*std::cos(y)+.2*std::cos(2*y+time);
        }
        for(int j=0;j<n;++j) for(int i=0;i<n;++i){
            const int k=id(i,j),l=id(i-1,j),d=id(i,j-1);
            a[k]=2/(rho[k]+rho[l]);
            b[k]=2/(rho[k]+rho[d]);
            u[k]=std::sin((j+.5)*h)+dt/h*a[k]*(p[k]-p[l]);
            v[k]=dt/h*b[k]*(p[k]-p[d]);
        }
        for(int j=0;j<n;++j) for(int i=0;i<n;++i){
            const int k=id(i,j),l=id(i-1,j),d=id(i,j-1),r=id(i+1,j),t=id(i,j+1);
            rhs[k]=-h/dt*((u[r]-u[k])+(v[t]-v[k]));
            for(auto z=A.ptr[k];z<A.ptr[k+1];++z){
                const auto c=A.col[z];
                A.val[z]=c==k ? a[k]+a[r]+b[k]+b[t] :
                    c==l ? -a[k] : c==r ? -a[r] : c==d ? -b[k] : -b[t];
            }
        }
        const auto before=Clock::now();
        if(!solver) solver.reset(new S(A,cfg));
        else {
            const auto change=solver->set_matrix(A);
#ifndef AMGCL_DENSITY_BASELINE
            delayed+=change==S::lagged;
#else
            (void)change;
#endif
        }
        update+=std::chrono::duration<double>(Clock::now()-before).count();
        const auto info=solver->solve(rhs,q);
        if(!info.converged) return 1;
        it+=info.iterations;
        double div=0,norm=0,err=0,pe=0;
        for(int j=0;j<n;++j) for(int i=0;i<n;++i){
            const int k=id(i,j);
            u[k]-=dt/h*a[k]*(q[k]-q[id(i-1,j)]);
            v[k]-=dt/h*b[k]*(q[k]-q[id(i,j-1)]);
            const double e=u[k]-std::sin((j+.5)*h);
            err+=e*e+v[k]*v[k];
            pe+=(p[k]-q[k])*(p[k]-q[k]);
        }
        for(int j=0;j<n;++j) for(int i=0;i<n;++i){
            const int k=id(i,j);
            const double z=h/dt*((u[id(i+1,j)]-u[k])+(v[id(i,j+1)]-v[k]));
            div+=z*z;
            norm+=rhs[k]*rhs[k];
        }
        const double rel=std::sqrt(div/norm);
        if(!(rel<=1e-8 && err/N<1e-16 && pe/N<1e-12)) return 1;
        worst=std::max(worst,rel);
        velocity=std::max(velocity,std::sqrt(err/N));
        pressure=std::max(pressure,std::sqrt(pe/N));
    }
    const double total=std::chrono::duration<double>(Clock::now()-start).count();
    std::cout<<std::setprecision(9)<<n<<" "<<steps<<" "<<lag<<" "<<hist<<" "<<delayed
             <<" "<<it<<" "<<worst<<" "<<velocity<<" "<<pressure<<" "<<update<<" "<<total<<std::endl;
}
