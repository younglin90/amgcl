#include <amgcl/backend/builtin.hpp>
#include <amgcl/make_solver.hpp>
#include <amgcl/preconditioner/cpr.hpp>
#include <amgcl/preconditioner/schur_pressure_correction.hpp>
#include <amgcl/relaxation/as_preconditioner.hpp>
#include <amgcl/relaxation/ilu0.hpp>
#include <amgcl/solver/fgmres.hpp>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <map>
#include <string>
#include <vector>

using B = amgcl::backend::builtin<double>;
using ILU = amgcl::relaxation::as_preconditioner<B,amgcl::relaxation::ilu0>;
using Inner = amgcl::make_solver<ILU,amgcl::solver::fgmres<B>>;
using Schur = amgcl::preconditioner::schur_pressure_correction<Inner,Inner>;
using CPR = amgcl::preconditioner::cpr<ILU,ILU>;
using Vec = std::vector<double>;

static void configure(ILU::params&, size_t, bool, bool) {}
static void configure(CPR::params &p, size_t, bool, bool) { p.block_size=3; }
static void configure(Schur::params &p, size_t n, bool approximate, bool compact) {
    p.pmask.resize(n);
    for(size_t i=0;i<n;i+=3) p.pmask[i]=1;
    p.approx_schur=approximate;
    p.adjust_p=2;
    p.simplec_dia=false;
    p.usolver.solver.maxiter=p.psolver.solver.maxiter=3;
    // The inner iteration limit is fixed, so only three columns are reachable.
    if (compact) p.usolver.solver.M=p.psolver.solver.M=p.usolver.solver.maxiter;
    p.usolver.solver.tol=p.psolver.solver.tol=.01;
}

template<class P>
static void run(const B::matrix &A,const Vec &exact,const Vec &rhs,
                const char *name,double wind,bool approximate=false,bool compact=false) {
    using Solver=amgcl::make_solver<P,amgcl::solver::fgmres<B>>;
    using Clock=std::chrono::steady_clock;
    using Seconds=std::chrono::duration<double>;
    typename Solver::params prm;
    prm.solver.tol=1e-9;
    prm.solver.maxiter=1200;
    prm.solver.M=60;
    configure(prm.precond,rhs.size(),approximate,compact);
    Vec x(rhs.size(),0.);
    auto start=Clock::now();
    Solver solve(A,prm);
    auto ready=Clock::now();
    auto result=solve(rhs,x);
    auto end=Clock::now();
    double rr=0,bb=0,ee=0,xx=0;
    for(size_t i=0;i<x.size();++i) {
        double r=rhs[i];
        for(auto j=A.ptr[i];j<A.ptr[i+1];++j) r-=A.val[j]*x[A.col[j]];
        rr+=r*r;
        bb+=rhs[i]*rhs[i];
        ee+=(x[i]-exact[i])*(x[i]-exact[i]);
        xx+=exact[i]*exact[i];
    }
    double residual=std::sqrt(rr/bb),error=std::sqrt(ee/xx);
    std::cout<<std::setprecision(9)<<name<<' '<<x.size()<<' '<<wind<<' '
             <<std::get<0>(result)<<' '<<residual<<' '<<error<<' '
             <<Seconds(ready-start).count()<<' '<<Seconds(end-ready).count()
             <<' '<<Seconds(end-start).count()<<std::endl;
    if(!(residual<=1.01e-9 && error<=1e-7 && std::get<0>(result)<1200))
        throw std::runtime_error("coupled flow accuracy regression");
}

// Periodic staggered velocities. D is a backward difference on faces.
// Pressure stabilization removes the constant pressure nullspace.
static void problem(int m,double wind,int repetitions,bool schur_only=false,bool compact=false) {
    const int n=3*m*m;
    std::vector<ptrdiff_t> ptr{0},col;
    Vec val,exact(n),rhs(n);
    for(int j=0;j<m;++j) for(int i=0;i<m;++i) {
        auto at=[&](int dx,int dy){return 3*(((j+dy+m)%m)*m+(i+dx+m)%m);};
        int q=at(0,0);
        const double h=2*std::acos(-1.)/m;
        exact[q]=std::cos(2*h*i)*std::sin(h*j);
        exact[q+1]=std::sin(h*(i+.5))*std::cos(h*j);
        exact[q+2]=-std::cos(h*i)*std::sin(h*(j+.5));
        for(int k=0;k<3;++k) {
            std::map<int,double> row;
            if(!k) {
                row[q]=.02;
                row[q+1]=row[q+2]=1;
                row[at(-1,0)+1]=row[at(0,-1)+2]=-1;
            } else {
                row[q+k]=2+wind;
                row[at(-1,0)+k]=-.25-wind;
                row[at(1,0)+k]=row[at(0,-1)+k]=row[at(0,1)+k]=-.25;
                row[q]=-1;
                row[at(k==1,k==2)]=1;
            }
            for(auto a:row) {col.push_back(a.first);val.push_back(a.second);}
            ptr.push_back(col.size());
        }
    }
    B::matrix A(n,n,ptr,col,val);
    amgcl::backend::spmv(1.,A,exact,0.,rhs);
    for(int rep=0;rep<repetitions;++rep) {
        auto test=[&](int id) {
            switch(id) {
                case 0: run<ILU>(A,exact,rhs,"ilu",wind); break;
                case 1: run<CPR>(A,exact,rhs,"cpr",wind); break;
                case 2: run<Schur>(A,exact,rhs,"schur",wind,false,compact); break;
                case 3: run<Schur>(A,exact,rhs,"diagonal",wind,true,compact); break;
            }
        };
        if (schur_only) { test(2); test(3); }
        else for(int k=0;k<4;++k) test((k+rep)%4);
    }
}

int main(int argc,char **argv) {
    const bool timing=argc==2 && std::string(argv[1])=="--timing";
    const bool schur_only=argc==4 && std::string(argv[1])=="--schur";
    int side=timing ? 48 : 12;
    bool compact=false;
    if (schur_only) {
        const std::string grid(argv[2]), mode(argv[3]);
        if (grid!="48" && grid!="96" && grid!="160") return 2;
        if (mode!="default" && mode!="compact") return 2;
        side=std::stoi(grid);
        compact=mode=="compact";
    } else if (argc!=1 && !timing) return 2;
    std::cout<<"method rows wind iterations residual error setup_s solve_s total_s\n";
    for(double wind : {0.,.75}) problem(side,wind,timing ? 4 : 1,schur_only,compact);
}
