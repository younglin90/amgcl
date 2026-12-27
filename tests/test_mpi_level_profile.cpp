#include <amgcl/backend/builtin.hpp>
#include <amgcl/adapter/crs_tuple.hpp>
#include <amgcl/mpi/amg.hpp>
#include <amgcl/mpi/coarsening/smoothed_aggregation.hpp>
#include <amgcl/mpi/relaxation/spai0.hpp>
#include <amgcl/mpi/inner_product.hpp>

#include <amgcl/solver/cg.hpp>
#include <fstream>
#include <sstream>
#include <string>
#include <algorithm>
#include <cmath>
#include <vector>

int main(int argc, char **argv) {
    namespace mpi = amgcl::mpi;
    namespace be = amgcl::backend;
    typedef be::builtin<double> B;
    typedef mpi::amg<B,mpi::coarsening::smoothed_aggregation<B>,mpi::relaxation::spai0<B>> AMG;
    typedef amgcl::solver::cg<B,mpi::inner_product> CG;
    mpi::init init(&argc,&argv);
    mpi::communicator comm(MPI_COMM_WORLD);
    const ptrdiff_t n = 96;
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
    int errors = 0;
    for (bool active : {false, true}) {
        AMG::params p;
        p.coarse_enough = 32;
        p.repart.min_per_proc = N;
        p.active_communicators = active;
        p.allow_rebuild = !active;
        MPI_Barrier(comm);
        const auto start = MPI_Wtime();
        AMG P(comm,std::tie(rows,ptr,col,val),p);
        double setup_seconds = MPI_Wtime() - start;
#ifdef AMGCL_MPI_LEVEL_PROFILE
        auto setup = P.level_profiles();
        if (setup.size() < 2 || setup[0].local_rows != rows || setup[0].global_rows != N ||
                setup[0].active_ranks != comm.size || setup[0].setup.calls != 1 ||
                setup[0].coarsen.calls != 1 || setup[0].pre.calls) ++errors;
#endif
        if (!active) {
            P.rebuild(std::tie(rows,ptr,col,val));
#ifdef AMGCL_MPI_LEVEL_PROFILE
            if (P.level_profiles().front().rebuild.calls != 1) ++errors;
#endif
        }
#ifdef AMGCL_MPI_LEVEL_PROFILE
        P.clear_level_profiles();
#endif
        P.apply(b,x);
        P.apply(b,x);
#ifdef AMGCL_MPI_LEVEL_PROFILE
        auto fine = P.level_profiles().front();
        if (fine.local_rows != rows || fine.setup.calls || fine.pre.calls != 2 ||
                fine.residual.calls != 2 || fine.restriction.calls != 2 ||
                fine.prolongation.calls != 2 || fine.post.calls != 2 ||
                fine.direct.calls || fine.residual.wall < fine.residual.wait ||
                mpi::level_profile::current()) ++errors;
#ifdef AMGCL_TEST_PMPI
        if (comm.size > 1 && (!fine.residual.waits || !fine.residual.starts)) ++errors;
#endif
        P.clear_level_profiles();
#endif
        std::fill(x.begin(),x.end(),0);
        MPI_Barrier(comm);
        double solve_start = MPI_Wtime();
        CG cg(rows, CG::params(), B::params(), dot);
        const auto its = std::get<0>(cg(P.system_matrix(),P,b,x));
        double total = comm.reduce(MPI_MAX,setup_seconds + (MPI_Wtime() - solve_start));
        be::residual(b,P.system_matrix(),x,r);
        const auto rel = std::sqrt(dot(r,r)/dot(b,b));
        if (!(rel <= 1e-8) || !its) ++errors;
        if (!comm.rank) std::cout << "active=" << active << " iterations=" << its
            << " residual=" << rel << " setup_solve_s=" << total;
#ifdef AMGCL_MPI_LEVEL_PROFILE
        auto profile = P.level_profiles();
        if (profile.front().pre.calls < its || profile.front().pre.calls > its + 1) ++errors;
        if (!comm.rank) std::cout << " waits=" << profile[0].residual.waits
            << " wait_s=" << profile[0].residual.wait;
        std::ostringstream csv;
        mpi::write_level_profile(csv, comm.rank, profile);
        if (csv.str().find(",restriction,") == std::string::npos) ++errors;
        if (argc == 2) {
            std::ofstream out(std::string(argv[1]) + "." + std::to_string(active) +
                    "." + std::to_string(comm.rank) + ".csv");
            out << csv.str();
            if (!out) ++errors;
        }
#endif
        if (!comm.rank) std::cout << std::endl;
    }
    return comm.reduce(MPI_SUM,errors) ? 1 : 0;
}
