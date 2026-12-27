#include <amgcl/backend/builtin.hpp>
#include <amgcl/adapter/crs_tuple.hpp>
#include <amgcl/mpi/amg.hpp>
#include <amgcl/mpi/coarsening/smoothed_aggregation.hpp>
#include <amgcl/mpi/relaxation/ilu0.hpp>
#include <amgcl/mpi/inner_product.hpp>
#include <amgcl/mpi/hierarchical_inner_product.hpp>
#include <amgcl/mpi/solver/pipelined_cg.hpp>
#include <amgcl/solver/cg.hpp>
#include <iostream>
#include <cstdlib>
#include <amgcl/io/mm.hpp>

int main(int argc, char **argv) {
    namespace mpi = amgcl::mpi;
    namespace be = amgcl::backend;
    typedef be::builtin<double> B;
#ifdef AMGCL_REFERENCE_ILU
    typedef mpi::amg<B,mpi::coarsening::smoothed_aggregation<B>,mpi::relaxation::ilu0<B>> AMG;
#else
    typedef mpi::amg<B,mpi::coarsening::smoothed_aggregation<B>,mpi::relaxation::spd_ilu0<B>> AMG;
#endif
    typedef amgcl::solver::cg<B,mpi::inner_product> CG;
    mpi::init init(&argc,&argv);
    mpi::communicator comm(MPI_COMM_WORLD);
    if(argc!=3) return 2;
    std::vector<ptrdiff_t> ptr,col;
    std::vector<double> val;
    amgcl::io::mm_reader mm(argv[1]);
    mm(ptr,col,val);
    ptrdiff_t n=ptr.size()-1, beg=n*comm.rank/comm.size, end=n*(comm.rank+1)/comm.size;
    ptrdiff_t rows=end-beg;
    std::vector<double> b(rows),x(rows),r(rows);
    for(ptrdiff_t i=beg;i<end;++i)
        for(auto j=ptr[i];j<ptr[i+1];++j) b[i-beg]+=val[j]*(1+std::sin(.013*col[j]));
    std::vector<ptrdiff_t> c(col.begin()+ptr[beg],col.begin()+ptr[end]);
    std::vector<double> v(val.begin()+ptr[beg],val.begin()+ptr[end]);
    std::vector<ptrdiff_t> offsets(ptr.begin()+beg,ptr.begin()+end+1);
    for(auto &o:offsets) o-=ptr[beg];
    mpi::inner_product dot(comm);
    AMG::params p;
    p.coarse_enough=500;
    p.relax.damping_iters=12;
    p.relax.adaptive_damping=std::atoi(argv[2])!=0;
    p.coarsening.estimate_spectral_radius=true;
    MPI_Barrier(comm);
    const double start=MPI_Wtime();
    AMG P(comm,std::tie(rows,offsets,c,v),p);
    double setup=MPI_Wtime()-start;
    CG::params options;
    options.maxiter=300;
    CG cg(rows,options,B::params(),dot);
    auto ans=cg(P.system_matrix(),P,b,x);
    double time=comm.reduce(MPI_MAX,MPI_Wtime()-start);
    setup=comm.reduce(MPI_MAX,setup);
    be::residual(b,P.system_matrix(),x,r);
    double rel=std::sqrt(dot(r,r)/dot(b,b));
    if(!comm.rank) std::cout<<argv[1]<<" "<<argv[2]<<" "<<std::get<0>(ans)<<" "<<rel<<" "<<time<<" "<<setup<<std::endl;
    return !(rel<=1e-8);
}
