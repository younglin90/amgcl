// Independent one-shot solves, excluding input and RHS construction.
// Define AMGCL_REFERENCE_ILU when building against the previous revision.
#include <amgcl/solver/pressure.hpp>
#include <amgcl/io/mm.hpp>
#include <chrono>
#include <ctime>
#include <iostream>
#include <string>

int main(int argc,char **argv) {
    if(argc!=3 || std::string(argv[2]).size()!=1 || std::string("bmc").find(argv[2][0])==std::string::npos) return 2;
    using P=amgcl::solver::pressure;
    using clock=std::chrono::steady_clock;
    std::vector<ptrdiff_t> p,c;
    std::vector<double> v;
    amgcl::io::mm_reader input(argv[1]);
    if(!input.rows() || input.rows()!=input.cols()) return 2;
    input(p,c,v);
    const size_t n=p.size()-1;
    P::matrix A(n,n,p,c,v);
    std::vector<double> b(n),x(n),r(n);
    for(size_t i=0;i<n;++i) x[i]=1+std::sin(.013*i);
    amgcl::backend::spmv(1.,A,x,0.,b);
    for(int run=0;run<1;++run) {
        P::params q;
#ifdef AMGCL_BENCH_SERIAL_DAMPING
        q.serial_damping_iters=AMGCL_BENCH_SERIAL_DAMPING;
#endif
#ifndef AMGCL_REFERENCE_ILU
        q.adaptive_damping=true;
#endif
        q.mixed=argv[2][0]=='m';
        auto start=clock::now();
        auto cpu=std::clock();
        auto result=argv[2][0]=='c'?P::solve_cg(A,b,x,q):P::solve(A,b,x,q);
        double seconds=std::chrono::duration<double>(clock::now()-start).count();
        double active=double(std::clock()-cpu)/CLOCKS_PER_SEC;
        amgcl::backend::residual(b,A,x,r);
        double rel=amgcl::solver::detail::scaled_norm(r)/amgcl::solver::detail::scaled_norm(b);
        std::cout<<run<<" "<<result.iterations<<" "<<rel<<" "<<seconds<<" "<<active<<std::endl;
        if(!(rel<=q.tol && result.residual<=q.tol && result.iterations<=q.maxiter)) return 1;
    }
}
