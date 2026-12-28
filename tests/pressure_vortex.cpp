// Periodic staggered-grid Taylor-Green projection with a uniform drift.
// Arguments are cells per side, time steps and pressure history length.
// An optional fourth argument sets the session rows per OpenMP thread.
#include <amgcl/solver/cfd_session.hpp>
#include <chrono>
#include <cmath>
#include <iostream>
#include <iomanip>
#include <cstdlib>

// A fifth argument sets the exclusive serial cutoff in rows.
int main(int argc,char **argv) {
    if(argc<4 || argc>6) return 2;
    const int n=std::atoi(argv[1]), steps=std::atoi(argv[2]), hist=std::atoi(argv[3]);
    if(n<16 || n>8192 || steps<1 || hist<0 || hist>8) return 2;
    using V=std::vector<double>;
    using S=amgcl::solver::cfd_session<>;
    const int N=n*n;
    const double h=2*std::acos(-1.)/n, nu=.01;
    const double dt=std::min(.15*h,.2*h*h/nu);
    std::vector<ptrdiff_t> p(1,0),c;
    V a,u(N),v(N),U(N),W(N),b(N),q;
    auto id=[n](int i,int j){return ((j+n)%n)*n+(i+n)%n;};
    auto exact=[&](double t,V &x,V &y){
        double f=std::exp(-2*nu*t);
        for(int j=0;j<n;++j) for(int i=0;i<n;++i){
            const double X=i*h-.25*t,Y=j*h-.125*t;
            x[id(i,j)]=.25+f*std::sin(X)*std::cos(Y+h/2);
            y[id(i,j)]=.125-f*std::cos(X+h/2)*std::sin(Y);
        }
    };
    exact(0,u,v);
    for(int j=0;j<n;++j) for(int i=0;i<n;++i){
        int k=id(i,j);
        for(int z:{k,id(i-1,j),id(i+1,j),id(i,j-1),id(i,j+1)}){
            c.push_back(z);
            a.push_back(k==z?4.:-1.);
        }
        p.push_back(c.size());
    }
    amgcl::solver::pressure::matrix A(N,N,p,c,a);
    amgcl::backend::sort_rows(A);
    S::params cfg;
    cfg.constant_nullspace=true;
    cfg.history=hist;
    if(argc>=5) {
        const int grain=std::atoi(argv[4]);
        if(grain<0) return 2;
        cfg.session_rows_per_thread=grain;
    }
    if(argc==6) {
        const int cutoff=std::atoi(argv[5]);
        if(cutoff<0) return 2;
        cfg.session_serial_below=cutoff;
    }
    unsigned long long iterations=0;
    double worst=0,div=0;
    using Clock=std::chrono::steady_clock;
    auto start=Clock::now();
    S solver(A,cfg);
    for(int step=0;step<steps;++step){
        for(int j=0;j<n;++j) for(int i=0;i<n;++i){
            int k=id(i,j),l=id(i-1,j),r=id(i+1,j),d=id(i,j-1),t=id(i,j+1);
            auto predict=[&](const V &w,double vx,double vy){
                return w[k]+dt*(nu*(w[l]+w[r]+w[d]+w[t]-4*w[k])/(h*h)
                        -(vx*(w[r]-w[l])+vy*(w[t]-w[d]))/(2*h));
            };
            U[k]=predict(u,u[k],.25*(v[k]+v[l]+v[t]+v[id(i-1,j+1)]));
            W[k]=predict(v,.25*(u[k]+u[d]+u[r]+u[id(i+1,j-1)]),v[k]);
        }
        for(int j=0;j<n;++j) for(int i=0;i<n;++i){
            int k=id(i,j);
            b[k]=-h/dt*((U[id(i+1,j)]-U[k])+(W[id(i,j+1)]-W[k]));
        }
        auto result=solver.solve(b,q);
        if(!result.converged) return 1;
        iterations+=result.iterations;
        double residual=0,norm=0;
        for(int j=0;j<n;++j) for(int i=0;i<n;++i){
            int k=id(i,j),l=id(i-1,j),d=id(i,j-1);
            u[k]=U[k]-dt/h*(q[k]-q[l]);
            v[k]=W[k]-dt/h*(q[k]-q[d]);
            double e=b[k]-(4*q[k]-q[l]-q[d]-q[id(i+1,j)]-q[id(i,j+1)]);
            residual+=e*e;
            norm+=b[k]*b[k];
        }
        double rel=std::sqrt(residual/norm);
        if(!(rel<=cfg.tol)) return 1;
        worst=std::max(worst,rel);
        double sum=0;
        for(int j=0;j<n;++j) for(int i=0;i<n;++i){
            int k=id(i,j);
            double z=((u[id(i+1,j)]-u[k])+(v[id(i,j+1)]-v[k]))/h;
            sum+=z*z;
        }
        if(!(sum/N<1e-16)) return 1;
        div=std::max(div,std::sqrt(sum/N));
    }
    double elapsed=std::chrono::duration<double>(Clock::now()-start).count();
    exact(steps*dt,U,W);
    double e=0,ref=0;
    for(int k=0;k<N;++k){
        e+=(u[k]-U[k])*(u[k]-U[k])+(v[k]-W[k])*(v[k]-W[k]);
        ref+=U[k]*U[k]+W[k]*W[k];
    }
    std::cout<<std::setprecision(10)<<n<<" "<<steps<<" "<<hist<<" "<<iterations
             <<" "<<worst<<" "<<div<<" "<<std::sqrt(e/ref)<<" "<<elapsed<<std::endl;
    return !(e/ref<1e-4);
}
