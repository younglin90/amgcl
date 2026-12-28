#include <amgcl/backend/builtin.hpp>
#include <amgcl/adapter/crs_tuple.hpp>
#include <amgcl/mpi/amg.hpp>
#include <amgcl/mpi/coarsening/smoothed_aggregation.hpp>
#include <amgcl/mpi/relaxation/ilu0.hpp>
#ifdef AMGCL_BENCH_DISTRIBUTED_DAMPING
#include <amgcl/mpi/relaxation/distributed_spd_ilu0.hpp>
#endif
#include <amgcl/mpi/inner_product.hpp>
#ifndef AMGCL_LEGACY_PARTITION
#include <amgcl/mpi/partition/pressure.hpp>
#endif
#include <amgcl/solver/cg.hpp>
#include <iostream>
#ifdef AMGCL_MPI_LEVEL_PROFILE
#include <fstream>
#endif
#include <cstdlib>
#include <ctime>
#include <string>
#include <cmath>
#include <limits>
#include <amgcl/io/mm.hpp>

#ifdef AMGCL_BENCH_ADAPTIVE_INTERFACE
// Hold partitioning and AMG type fixed across paired measurements.
template<class B>
struct interface_trial : amgcl::mpi::relaxation::spd_ilu0<B> {
    using base = amgcl::mpi::relaxation::spd_ilu0<B>;
    struct params : base::params {
        bool adaptive_interface = false;
    };
    interface_trial(const amgcl::mpi::distributed_matrix<B> &A, const params &p,
            const typename B::params &bp)
        : base(p.adaptive_interface ?
                base(amgcl::mpi::relaxation::adaptive_spd_ilu0<B>(A,p,bp)) :
                base(A,p,bp)) {}
};
#endif

int main(int argc, char **argv) {
    namespace mpi = amgcl::mpi;
    namespace be = amgcl::backend;
    typedef be::builtin<double> B;
#ifdef AMGCL_REFERENCE_ILU
    typedef mpi::amg<B,mpi::coarsening::smoothed_aggregation<B>,mpi::relaxation::ilu0<B>> AMG;
#elif defined(AMGCL_MPI_SPLIT_LEADERS)
    typedef mpi::amg<B,mpi::coarsening::smoothed_aggregation<B>,mpi::relaxation::scaled_spd_ilu0<B,82>> AMG;
#elif defined(AMGCL_BENCH_DISTRIBUTED_DAMPING)
    typedef mpi::amg<B,mpi::coarsening::smoothed_aggregation<B>,mpi::relaxation::distributed_spd_ilu0<B>> AMG;
#elif defined(AMGCL_BENCH_ADAPTIVE_INTERFACE)
    typedef mpi::amg<B,mpi::coarsening::smoothed_aggregation<B>,interface_trial<B>> AMG;
#else
    typedef mpi::amg<B,mpi::coarsening::smoothed_aggregation<B>,mpi::relaxation::spd_ilu0<B>> AMG;
#endif
    typedef amgcl::solver::cg<B,mpi::inner_product> CG;
    mpi::init init(&argc,&argv);
    mpi::communicator comm(MPI_COMM_WORLD);
    if(argc<3 || argc>5) return 2;
#ifdef AMGCL_BENCH_TRANSFER
    const bool transfer = argc==5 && std::string(argv[4])=="transfer";
#else
    const bool transfer = false;
#endif
#ifdef AMGCL_BENCH_DISTRIBUTED_DAMPING
    const bool damping = argc==5 && std::string(argv[4])=="damping";
#else
    const bool damping = false;
#endif
#ifdef AMGCL_BENCH_ADAPTIVE_INTERFACE
    const bool margin = argc==5 && std::string(argv[4])=="margin";
#else
    const bool margin = false;
#endif
    const bool paired = margin || damping || transfer || (argc==5 && std::string(argv[4])=="paired");
#ifdef AMGCL_REFERENCE_ILU
    if (paired) return 2;
#endif
#ifdef AMGCL_MPI_SPLIT_LEADERS
    if (comm.size!=4 || paired || !std::atoi(argv[2])) return 2;
#endif
    if(argc==5 && !paired) return 2;
    int repeat=argc>=4 ? std::atoi(argv[3]) : 1;
    if(repeat<1 || (paired && (repeat%4 || !std::atoi(argv[2])))) return 2;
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

        // In paired mode use ABBA to reduce sensitivity to host drift.
        // Reverse every other block for the distributed probe comparison.
        const bool reverse = (damping || margin) && (run/4)%2;
        const bool use_policy = !paired || ((run%4==1 || run%4==2) != reverse);
        MPI_Barrier(comm);
        const auto cpu_start = paired ? std::clock() : std::clock_t();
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
#ifndef AMGCL_REFERENCE_ILU
        if ((margin || damping || transfer || use_policy) && std::atoi(argv[2]))
            p.repart = AMG::params::repart_params::pressure(comm.size, !order.empty());
#ifdef AMGCL_MPI_SPLIT_LEADERS
        p.repart.target_rows=2048;
#endif
#endif
        p.relax.damping_iters=12;
        p.relax.adaptive_damping=std::atoi(argv[2])!=0;
        p.coarsening.estimate_spectral_radius=true;
#ifdef AMGCL_BENCH_TRANSFER
        p.coarsening.pressure_interpolation=transfer && use_policy;
#endif
#ifdef AMGCL_BENCH_DISTRIBUTED_DAMPING
        p.relax.short_power=damping && use_policy;
#endif
#ifdef AMGCL_BENCH_ADAPTIVE_INTERFACE
        p.relax.adaptive_interface=margin && use_policy;
#endif
        AMG P(comm,std::tie(rows,offsets,c,v),p);
        double setup=MPI_Wtime()-start;
        CG::params options;
        options.maxiter=300;
        CG cg(rows,options,B::params(),dot);
        auto ans=cg(P.system_matrix(),P,b,x);
        const double elapsed = MPI_Wtime()-start;
        const double cpu = paired ? comm.reduce(MPI_SUM,
                double(std::clock()-cpu_start)/CLOCKS_PER_SEC) : 0;
        double time=comm.reduce(MPI_MAX,elapsed);
        setup=comm.reduce(MPI_MAX,setup);
        be::residual(b,P.system_matrix(),x,r);
        double rel=std::sqrt(dot(r,r)/dot(b,b));
        auto edges=comm.reduce(MPI_SUM,cut);
        double prep=comm.reduce(MPI_MAX,partition);
        if (!comm.rank) {
            std::cout<<argv[1]<<" "<<argv[2]<<" "<<std::get<0>(ans)<<" "<<rel<<" "<<time<<" "<<setup<<" "<<prep<<" "<<edges;
            if (paired) std::cout<<" "<<use_policy<<" "<<cpu/time;
            std::cout<<std::endl;
        }
#ifdef AMGCL_MPI_LEVEL_PROFILE
        // Keep serialization outside both timers. Check I/O collectively so
        // an error on a single rank cannot strand peers in the next run.
        bool ok=true;
        if (const char *prefix=std::getenv("AMGCL_PROFILE_PREFIX")) {
            std::ofstream out(std::string(prefix) + "-" + std::to_string(run)
                + "-" + std::to_string(comm.rank) + ".csv");
            mpi::write_level_profile(out,comm.rank,P.level_profiles());
            out.close();
            ok=bool(out);
        }
        if (!comm.reduce(MPI_MIN,int(ok))) return 3;
#endif
        if(!(rel<=1e-8)) return 1;
    }
}
