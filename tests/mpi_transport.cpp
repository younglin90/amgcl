// Distributed, transient upwind convection-diffusion on a unit-spacing grid.
// Generate only owned rows. Global indices remain wide in both runs.
#include <amgcl/backend/builtin.hpp>
#include <amgcl/adapter/crs_tuple.hpp>
#include <amgcl/mpi/dummy.hpp>
#ifdef AMGCL_BENCH_SCHWARZ
#include <amgcl/mpi/schwarz.hpp>
#endif
#include <amgcl/mpi/inner_product.hpp>
#include <amgcl/solver/bicgstab.hpp>
#include <amgcl/mpi/solver/pipelined_bicgstab.hpp>
#include <string>
#include <cmath>
#include <iostream>
#include <cstdlib>
#include <cstdint>

namespace mpi = amgcl::mpi;
enum class method { standard, local, full, selective };

template<class Index>
int solve(mpi::communicator comm, ptrdiff_t nx, ptrdiff_t ny, ptrdiff_t nz, method mode, bool pipeline) {
    using B = amgcl::backend::builtin<double,Index>;
    using Solver = amgcl::solver::bicgstab<B,mpi::inner_product>;
    ptrdiff_t N=nx*ny*nz, first=N*comm.rank/comm.size, n=N*(comm.rank+1)/comm.size-first;
    std::vector<double> rhs(n), x(n), r(n);
    std::vector<ptrdiff_t> ptr(n+1), col;
    std::vector<double> val;
    col.reserve(7*n); val.reserve(7*n);
    auto exact=[](ptrdiff_t i){return 1.0 + std::sin(i*0.013);};
    for(ptrdiff_t i=0;i<n;++i) {
        const auto g=first+i;
        const auto X=g%nx,Y=g/nx%ny,Z=g/(nx*ny);
        auto add=[&](ptrdiff_t j,double a){
            col.push_back(j); val.push_back(a); rhs[i]+=a*exact(j);
        };
        if(Z) add(g-nx*ny,-1);
        if(Y) add(g-nx,-1);
        if(X) add(g-1,-3);
        add(g,10); // diffusion 6, upwind flux 2, implicit time term 2
        if(X+1<nx) add(g+1,-1);
        if(Y+1<ny) add(g+nx,-1);
        if(Z+1<nz) add(g+nx*ny,-1);
        ptr[i+1]=col.size();
    }
    mpi::inner_product dot(comm);
    MPI_Barrier(comm);
    double start=MPI_Wtime();
#ifdef AMGCL_BENCH_SCHWARZ
    typename mpi::schwarz<B>::params options;
    options.overlap = mode != method::local;
#ifdef AMGCL_BENCH_SUMMED_SCHWARZ
    options.restricted = false;
#endif
    options.strength = mode == method::selective ? .5 : 0.;
    mpi::schwarz<B> P(comm,std::tie(n,ptr,col,val),options);
#else
    mpi::dummy<B> P(comm,std::tie(n,ptr,col,val));
#endif
#ifdef AMGCL_BENCH_SHARED_HALO
    const auto &pattern=P.system_matrix().cpat();
    pattern.enable_shared_halo();
#endif
    ptr.clear(); ptr.shrink_to_fit(); col.clear(); col.shrink_to_fit();
    val.clear(); val.shrink_to_fit();
    typename Solver::params prm;
    prm.tol=1e-9;
    double setup;
    size_t iterations;
    if (pipeline) {
        mpi::solver::pipelined_bicgstab solver;
        mpi::solver::pipelined_bicgstab::workspace work;
        solver.tol=prm.tol;
        setup=MPI_Wtime()-start;
        iterations=std::get<0>(solver(P.system_matrix(),P,rhs,x,work));
    } else {
        Solver solver(n,prm,typename B::params(),dot);
        setup=MPI_Wtime()-start;
        iterations=std::get<0>(solver(P.system_matrix(),P,rhs,x));
    }
    double total=comm.reduce(MPI_MAX,MPI_Wtime()-start);
    setup=comm.reduce(MPI_MAX,setup);
    amgcl::backend::residual(rhs,P.system_matrix(),x,r);
    double rel=std::sqrt(dot(r,r)/dot(rhs,rhs));
    double err=0;
    for(ptrdiff_t i=0;i<n;++i) err=std::max(err,std::abs(x[i]-exact(first+i)));
    err=comm.reduce(MPI_MAX,err);
#ifdef AMGCL_BENCH_SHARED_HALO
    const auto shared=comm.reduce(MPI_SUM,pattern.shared_send_count());
    const auto sent=comm.reduce(MPI_SUM,pattern.send.count());
    if(!comm.rank) std::cout<<"shared "<<shared<<" fallback "<<sent-shared<<std::endl;
#endif
    if(!comm.rank) std::cout<<N<<" "<<comm.size<<" "<<8*sizeof(Index)<<" "
        <<iterations<<" "<<rel<<" "<<err<<" "<<setup<<" "<<total<<std::endl;
    return !(rel<=1e-8 && err<1e-6);
}
int main(int argc,char **argv) {
    mpi::init init(&argc,&argv);
    mpi::communicator comm(MPI_COMM_WORLD);
    method mode = method::standard;
    bool pipeline = false;
#ifdef AMGCL_BENCH_SCHWARZ
    if(argc==7 && std::string(argv[6])=="pipeline") pipeline=true;
    else if(argc!=6) return 2;
    const std::string arg=argv[5];
    if(arg=="full") mode=method::full;
    else if(arg=="selective") mode=method::selective;
    else if(arg=="local") mode=method::local;
    else return 2;
#else
    if(argc==6 && std::string(argv[5])=="pipeline") pipeline=true;
    else if(argc!=5) return 2;
#endif
    ptrdiff_t d[3];
    for(int k=0;k<3;++k) {
        d[k]=std::atoi(argv[k+1]);
        if(d[k]<2 || d[k]>1024) return 2;
    }
    if(d[0]*d[1]*d[2]>30000000 || d[0]*d[1]*d[2]<comm.size) return 2;
    switch(std::atoi(argv[4])) {
        case 32: return solve<int32_t>(comm,d[0],d[1],d[2],mode,pipeline);
        case 64: return solve<int64_t>(comm,d[0],d[1],d[2],mode,pipeline);
        default: return 2;
    }
}
