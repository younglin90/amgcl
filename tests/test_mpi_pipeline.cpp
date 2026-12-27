#include <amgcl/backend/builtin.hpp>
#include <amgcl/adapter/crs_tuple.hpp>
#include <amgcl/mpi/amg.hpp>
#include <amgcl/mpi/coarsening/smoothed_aggregation.hpp>
#include <amgcl/mpi/relaxation/spai0.hpp>
#include <amgcl/mpi/inner_product.hpp>
#include <amgcl/mpi/solver/pipelined_cg.hpp>
#include <amgcl/solver/cg.hpp>
#include <iostream>
#include <cstdlib>

int main(int argc, char **argv) {
    namespace mpi = amgcl::mpi;
    namespace be = amgcl::backend;
    typedef be::builtin<double> B;
    typedef mpi::amg<B,mpi::coarsening::smoothed_aggregation<B>,mpi::relaxation::spai0<B>> AMG;
    typedef amgcl::solver::cg<B,mpi::inner_product> CG;
    mpi::init init(&argc,&argv);
    mpi::communicator comm(MPI_COMM_WORLD);
    const ptrdiff_t n = argc > 1 ? std::atoi(argv[1]) : 48;
    const ptrdiff_t N = n*n, beg = N*comm.rank/comm.size, end = N*(comm.rank+1)/comm.size;
    const ptrdiff_t rows = end-beg;
    std::vector<ptrdiff_t> ptr(1,0), col;
    std::vector<double> val, b(rows,1), x(rows), r(rows);
    for(ptrdiff_t i=beg;i<end;++i) {
        auto add = [&](ptrdiff_t j,double v){ col.push_back(j); val.push_back(v); };
        if (i>=n) add(i-n,-1);
        if (i%n) add(i-1,-1);
        add(i,4);
        if (i%n!=n-1) add(i+1,-1);
        if (i+n<N) add(i+n,-1);
        ptr.push_back(col.size());
    }
    mpi::inner_product dot(comm);
    for(int target : {0,2000}) {
        AMG::params p;
        p.coarse_enough=32;
        p.repart.min_per_proc=1500;
        p.repart.target_rows=target;
        AMG P(comm,std::tie(rows,ptr,col,val),p);
        const auto &A=P.system_matrix();
        CG::params c;
        c.single_reduction=true;
        CG cg(rows,c,B::params(),dot);
        mpi::solver::pipelined_cg pipe;
        for(int round=0;round<4;round++) {
            for(int i=0;i<2;i++) {
                const bool overlap=(i+round)%2;
                std::fill(x.begin(),x.end(),0);
                MPI_Barrier(comm);
                const double start=MPI_Wtime();
                size_t it;
                double err;
                if (overlap) std::tie(it,err)=pipe(A,P,b,x);
                else std::tie(it,err)=cg(A,P,b,x);
                double ms=comm.reduce(MPI_MAX,(MPI_Wtime()-start)*1000);
                be::residual(b,A,x,r);
                double rel=std::sqrt(dot(r,r)/dot(b,b));
                if (round && !comm.rank)
                    std::cout<<comm.size<<" "<<target<<" "<<overlap<<" "<<it<<" "<<rel<<" "<<ms<<std::endl;
                if (!(rel<=1e-8)) return 1;
            }
        }
        if (std::get<0>(pipe(A,P,b,x)) != 0) return 2;
        std::vector<double> zero(rows);
        if (std::get<0>(pipe(A,P,zero,x)) || dot(x,x)!=0) return 3;
    }
}
