// Run with a symmetric positive definite Matrix Market input.
// Reports matrix, format, CG iterations, original relative residual,
// packing time, solve time and total including AMG setup in seconds.
#include <amgcl/solver/pressure.hpp>
#include <amgcl/backend/host_operator.hpp>
#include <amgcl/io/mm.hpp>
#include <chrono>
#include <iostream>

int main(int argc, char **argv) {
    using namespace amgcl;
    using H=backend::host_operator<>;
    using B=backend::builtin<double,int32_t,ptrdiff_t>;
    using S=make_solver<amg<B,coarsening::smoothed_aggregation,relaxation::ilu0>,solver::cg<B>>;
    using Clock=std::chrono::steady_clock;
    if(argc!=2) return 2;
    io::mm_reader reader(argv[1]);
    if(!reader.rows() || reader.rows()!=reader.cols() || reader.rows()>INT32_MAX) return 2;
    std::vector<ptrdiff_t> ptr,col;
    std::vector<double> val;
    reader(ptr,col,val);
    ptrdiff_t n=ptr.size()-1;
    auto M=std::make_shared<H::matrix>(n,n,ptr,col,val);
    backend::sort_rows(*M);
    std::vector<double> exact(n),b(n),r(n);
    for(ptrdiff_t i=0;i<n;++i) exact[i]=1+std::sin(.013*i);
    backend::spmv(1.,*M,exact,0.,b);
    const double norm=solver::detail::scaled_norm(b);
    S::params p;
    p.precond.coarse_enough=500;
    p.precond.coarsening.estimate_spectral_radius=true;
    p.precond.relax.damping_iters=12;
    p.precond.relax.adaptive_damping=true;
    p.precond.relax.retry_spd_shift=true;
    p.solver.maxiter=300;
    p.solver.tol=1e-8;
    for(auto mode : {H::native,H::sliced,H::sliced,H::native}) {
        std::vector<double> x(n);
        auto t=Clock::now();
        H op(M,mode);
        auto packed=Clock::now();
        S solve(M,p);
        auto setup=Clock::now();
        auto result=solve(op,b,x);
        auto stop=Clock::now();
        backend::residual(b,*M,x,r);
        double rel=solver::detail::scaled_norm(r)/norm;
        using Seconds=std::chrono::duration<double>;
        std::cout<<argv[1]<<" "<<mode<<" "<<std::get<0>(result)<<" "<<rel<<" "
                 <<Seconds(packed-t).count()<<" "<<Seconds(stop-setup).count()<<" "
                 <<Seconds(stop-t).count()<<std::endl;
        if(!(rel<=p.solver.tol)) return 1;
    }
}
