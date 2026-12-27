#include <amgcl/backend/builtin.hpp>
#include <amgcl/adapter/crs_tuple.hpp>
#include <amgcl/mpi/amg.hpp>
#include <amgcl/mpi/coarsening/smoothed_aggregation.hpp>
#include <amgcl/mpi/relaxation/spai0.hpp>
#include <amgcl/mpi/hierarchical_inner_product.hpp>
#include <amgcl/solver/cg.hpp>
#include <cmath>
#include <iostream>

namespace mpi = amgcl::mpi;
namespace be = amgcl::backend;
using B = be::builtin<double>;
using merger = mpi::partition::merge<B>;
using AMG = mpi::amg<B,mpi::coarsening::smoothed_aggregation<B>,mpi::relaxation::spai0<B>>;

int main(int argc, char **argv) {
    mpi::init init(&argc,&argv);
    mpi::communicator comm(MPI_COMM_WORLD);
    int errors = 0;
    merger::params p;
    p.min_per_proc = 2000;
    p.shrink_ratio = comm.size;
    p.message_cost = 100000;
    p.value_cost = 2;
#ifndef AMGCL_NO_BOOST
    boost::property_tree::ptree pt;
    p.get(pt, "");
    merger::params copy(pt);
    if (copy.message_cost!=p.message_cost || copy.value_cost!=p.value_cost) ++errors;
#endif
    merger merge(p);
    // Exact same rows. Diagonal needs no communication, dense couples
    // every domain. The cost model must make opposite decisions.
    for (bool dense : {false,true}) {
        const ptrdiff_t n = 3, N=n*comm.size;
        std::vector<ptrdiff_t> ptr{0}, col;
        std::vector<double> val;
        for (int i=0;i<n;++i) {
            for (ptrdiff_t j=0;j<N;++j) {
                const bool diag=j==comm.rank*n+i;
                if (dense || diag) {
                    col.push_back(j);
                    val.push_back(diag ? N+1 : -1);
                }
            }
            ptr.push_back(col.size());
        }
        mpi::distributed_matrix<B> A(comm,std::tie(n,ptr,col,val));
        const auto cost=merge.cost(A);
        const bool needed=merge.is_needed(A);
        if (needed!=(dense && comm.size>1) || needed!=(cost.before>cost.after)) ++errors;
        if (needed) {
            const auto map=merge(A);
            if (map->loc_cols()!=(comm.rank ? 0 : N)) ++errors;
        }
    }
    // A rank with a dense local stencil should get its own leader even
    // when row-count pairing alone would place it with the next rank.
    if (comm.size==4) {
        ptrdiff_t n=12;
        std::vector<ptrdiff_t> ptr{0},col;
        std::vector<double> val;
        for (ptrdiff_t i=0;i<n;++i) {
            for (ptrdiff_t j=0;j<n;++j) if (!comm.rank || j==i) {
                col.push_back(n*comm.rank+j);
                val.push_back(i==j ? n+1 : -1);
            }
            ptr.push_back(col.size());
        }
        mpi::distributed_matrix<B> A(comm,std::tie(n,ptr,col,val));
        auto weighted=p;
        weighted.shrink_ratio=2;
        auto map=merger(weighted)(A);
        if (map->loc_cols()!=(comm.rank==0 ? n : comm.rank==1 ? 3*n : 0)) ++errors;
    }

    // A complete solve checks empty-domain handling, both communicator
    // paths and a two-stage reduction over logical groups of ranks.
    const ptrdiff_t width=32,N=width*width;
    const ptrdiff_t beg=N*comm.rank/comm.size, end=N*(comm.rank+1)/comm.size;
    const ptrdiff_t n=end-beg;
    std::vector<ptrdiff_t> ptr{0},col;
    std::vector<double> val,b(n,1),x(n),r(n);
    for (ptrdiff_t i=beg;i<end;++i) {
        auto add=[&](ptrdiff_t j,double a){ col.push_back(j); val.push_back(a); };
        if (i>=width) add(i-width,-1);
        if (i%width) add(i-1,-1);
        add(i,4);
        if ((i+1)%width) add(i+1,-1);
        if (i+width<N) add(i+width,-1);
        ptr.push_back(col.size());
    }
    mpi::hierarchical_inner_product dot(comm,comm.rank/2);
    using CG = amgcl::solver::cg<B,mpi::hierarchical_inner_product>;
    for (bool weighted : {false,true}) for (bool active : {false,true}) {
        AMG::params prm;
        prm.coarse_enough = 12;
        prm.repart = p;
        prm.repart.shrink_ratio = 2;
        if (!weighted) prm.repart.message_cost = 0;
        prm.active_communicators = active;
        CG::params c;
        c.single_reduction=true;
        std::fill(x.begin(),x.end(),0);
        MPI_Barrier(comm);
        const double start=MPI_Wtime();
        AMG P(comm,std::tie(n,ptr,col,val),prm);
        CG solve(n,c,B::params(),dot);
        auto result=solve(P.system_matrix(),P,b,x);
        const double elapsed=comm.reduce(MPI_MAX,MPI_Wtime()-start);
        be::residual(b,P.system_matrix(),x,r);
        const double rel=std::sqrt(dot(r,r)/dot(b,b));
        if (!(rel<=1e-8)) ++errors;
        if (!comm.rank) std::cout<<comm.size<<" "<<weighted<<" "<<active<<" "
            <<std::get<0>(result)<<" "<<rel<<" "<<elapsed<<std::endl;
    }
    return comm.reduce(MPI_SUM,errors) ? 1 : 0;
}
