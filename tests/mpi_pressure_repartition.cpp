// Compare the initial partition with a bounded distributed BFS.
// Report residuals in original row order, including after migration.
#include <amgcl/backend/builtin.hpp>
#include <amgcl/adapter/crs_tuple.hpp>
#include <amgcl/mpi/amg.hpp>
#include <amgcl/mpi/coarsening/smoothed_aggregation.hpp>
#include <amgcl/mpi/relaxation/ilu0.hpp>
#include <amgcl/mpi/inner_product.hpp>
#include <amgcl/mpi/partition/communication.hpp>
#include <amgcl/solver/cg.hpp>
#include <amgcl/io/mm.hpp>
#include <cmath>
#include <iostream>
#include <string>

int main(int argc, char **argv) {
    namespace mpi = amgcl::mpi;
    namespace be = amgcl::backend;
    using B = be::builtin<double>;
    using Policy = mpi::partition::communication<B>;
    using AMG = mpi::amg<B,mpi::coarsening::smoothed_aggregation<B>,mpi::relaxation::spd_ilu0<B>>;
    using CG = amgcl::solver::cg<B,mpi::inner_product>;
    using V = std::vector<double>;
    mpi::init init(&argc,&argv);
    mpi::communicator comm(MPI_COMM_WORLD);
    const bool priced=argc==3 && std::string(argv[2])=="--price-migration";
    const bool sparse=priced || (argc==3 && std::string(argv[2])=="--sparse");
    if(argc!=2 && !sparse) return 2;
    mpi::inner_product dot(comm);
    std::vector<ptrdiff_t> ptr,col;
    V val;
    amgcl::io::mm_reader mm(argv[1]);
    if(mm.rows()!=mm.cols() || mm.rows()<size_t(comm.size)) return 2;
    mm(ptr,col,val);
    const ptrdiff_t N=ptr.size()-1, first=N*comm.rank/comm.size;
    const ptrdiff_t n=N*(comm.rank+1)/comm.size-first;
    V b(n);
    std::vector<ptrdiff_t> offsets(n+1);
    for(ptrdiff_t i=0;i<n;++i) {
        for(auto j=ptr[first+i];j<ptr[first+i+1];++j)
            b[i]+=val[j]*(1+std::sin(.013*col[j]));
        offsets[i+1]=ptr[first+i+1]-ptr[first];
    }
    std::vector<ptrdiff_t> c(col.begin()+ptr[first],col.begin()+ptr[first+n]);
    V v(val.begin()+ptr[first],val.begin()+ptr[first+n]);
    const std::vector<int> trials=sparse ? std::vector<int>{-2048,-2048}
        : std::vector<int>{0,128,2048,-2048,-2048,2048,128,0};
    for(int trial : trials) {
        const unsigned rounds=std::abs(trial);
        V x(n),r(n),f(n);
        MPI_Barrier(comm);
        const double t=MPI_Wtime();
        auto A=std::make_shared<Policy::matrix>(comm,std::tie(n,offsets,c,v),n);
        Policy::params options;
        options.max_rounds=rounds;
        options.sparse_frontier=trial<0;
        if (priced) {
            // Exercise the search even on weak cuts. Charge one remote
            // entry per migrated row when deciding whether to accept it.
            options.min_cut_fraction=0;
            options.migration_cost=1;
        }
        auto plan=Policy(options).select(*A);
        if(plan) {
            A->move_to_backend();
            plan.J->move_to_backend();
            plan.I->move_to_backend();
            be::spmv(1.,*plan.J,b,0.,f);
        }
        const double partition=MPI_Wtime()-t;
        AMG::params p;
        p.coarse_enough=500;
        p.relax.damping_iters=12;
        p.relax.adaptive_damping=true;
        p.coarsening.estimate_spectral_radius=true;
        AMG P(comm,plan ? plan.reordered : A,p);
        CG::params q;
        q.maxiter=300;
        CG solve(n,q,B::params(),dot);
        const auto result=solve(P.system_matrix(),P,plan ? f : b,x);
        if(plan) {
            be::spmv(1.,*plan.I,x,0.,f);
            x.swap(f);
        }
        double total=comm.reduce(MPI_MAX,MPI_Wtime()-t);
        double prep=comm.reduce(MPI_MAX,partition);
        be::residual(b,*A,x,r);
        double rel=std::sqrt(dot(r,r)/dot(b,b));
        if (!comm.rank) std::cout<<trial<<" "<<bool(plan)<<" "<<plan.before.halo<<" "
            <<plan.after.halo<<" "<<plan.moved<<" "<<std::get<0>(result)<<" "
            <<rel<<" "<<prep<<" "<<total<<std::endl;
        if(!(rel<=1e-8)) return 1;
    }
}
