#include <amgcl/backend/builtin.hpp>
#include <amgcl/adapter/crs_tuple.hpp>
#include <amgcl/mpi/amg.hpp>
#include <amgcl/mpi/coarsening/smoothed_aggregation.hpp>
#include <amgcl/mpi/relaxation/ilu0.hpp>
#include <amgcl/mpi/inner_product.hpp>
#ifndef AMGCL_LEGACY_PARTITION
#include <amgcl/mpi/partition/pressure.hpp>
#endif
#include <amgcl/solver/cg.hpp>
#include <iostream>
#include <cstdlib>
#include <cmath>
#include <limits>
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
    if(argc<3 || argc>4) return 2;
    int repeat=argc==4 ? std::atoi(argv[3]) : 1;
    if(repeat<1) return 2;
    std::vector<ptrdiff_t> ptr,col;
    std::vector<double> val;
    amgcl::io::mm_reader mm(argv[1]);
    if(mm.rows()!=mm.cols()) return 2;
    mm(ptr,col,val);
    const ptrdiff_t n=ptr.size()-1, beg=n*comm.rank/comm.size, end=n*(comm.rank+1)/comm.size;
    const ptrdiff_t rows=end-beg;
    std::vector<double> exact(n),rhs(n);
    for(ptrdiff_t i=0;i<n;++i) exact[i]=1+std::sin(.013*i);
    for(ptrdiff_t i=0;i<n;++i)
        for(auto j=ptr[i];j<ptr[i+1];++j) rhs[i]+=val[j]*exact[col[j]];
    for(int run=0;run<repeat;++run) {

        MPI_Barrier(comm);
        const double start=MPI_Wtime();
        std::vector<ptrdiff_t> order,inv;
#ifndef AMGCL_LEGACY_PARTITION
        if (std::atoi(argv[2]) && comm.size>1 && n<=(std::numeric_limits<int>::max)()) {
            if(!comm.rank) order=mpi::partition::pressure_order(n,ptr,col,comm.size);
            int reorder=!order.empty();
            MPI_Bcast(&reorder,1,MPI_INT,0,MPI_COMM_WORLD);
            if(reorder) {
                order.resize(n);
                MPI_Bcast(order.data(),n,mpi::datatype<ptrdiff_t>(),0,MPI_COMM_WORLD);
                inv.resize(n);
                for(ptrdiff_t i=0;i<n;++i) inv[order[i]]=i;
            }
        }
#endif
        std::vector<double> b(rows),x(rows),r(rows),v;
        std::vector<ptrdiff_t> offsets(1,0),c;
        c.reserve(ptr[end]-ptr[beg]); v.reserve(ptr[end]-ptr[beg]);
        ptrdiff_t cut=0;
        std::vector<std::pair<ptrdiff_t,double>> row;
        for(ptrdiff_t i=beg;i<end;++i) {
            auto k=order.empty()?i:order[i];
            b[i-beg]=rhs[k];
            row.clear();
            for(auto j=ptr[k];j<ptr[k+1];++j) {
                auto z=order.empty()?col[j]:inv[col[j]];
                cut+=z<beg || z>=end;
                row.emplace_back(z,val[j]);
            }
            if(!order.empty()) std::sort(row.begin(),row.end());
            for(auto &entry:row) { c.push_back(entry.first); v.push_back(entry.second); }
            offsets.push_back(c.size());
        }
        const double partition=MPI_Wtime()-start;
        mpi::inner_product dot(comm);
        AMG::params p;
        p.coarse_enough=500;
        p.relax.damping_iters=12;
        p.relax.adaptive_damping=std::atoi(argv[2])!=0;
        p.coarsening.estimate_spectral_radius=true;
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
        auto edges=comm.reduce(MPI_SUM,cut);
        double prep=comm.reduce(MPI_MAX,partition);
        if(!comm.rank) std::cout<<argv[1]<<" "<<argv[2]<<" "<<std::get<0>(ans)<<" "<<rel<<" "<<time<<" "<<setup<<" "<<prep<<" "<<edges<<std::endl;
        if(!(rel<=1e-8)) return 1;
    }
}
