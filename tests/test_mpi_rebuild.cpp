// Checks that a distributed AMG hierarchy may be rebuilt with any smoother.
#include <iostream>
#include <vector>
#include <tuple>

#include <boost/property_tree/ptree.hpp>

#include <amgcl/backend/builtin.hpp>
#include <amgcl/adapter/crs_tuple.hpp>
#include <amgcl/mpi/distributed_matrix.hpp>
#include <amgcl/mpi/make_solver.hpp>
#include <amgcl/mpi/amg.hpp>
#include <amgcl/mpi/coarsening/runtime.hpp>
#include <amgcl/mpi/relaxation/runtime.hpp>
#include <amgcl/mpi/direct_solver/runtime.hpp>
#include <amgcl/mpi/partition/runtime.hpp>
#include <amgcl/mpi/solver/runtime.hpp>
#include <amgcl/profiler.hpp>

#include "sample_problem.hpp"

namespace amgcl { profiler<> prof; }

int main(int argc, char *argv[]) {
    amgcl::mpi::init mpi(&argc, &argv);
    amgcl::mpi::communicator comm(MPI_COMM_WORLD);

    typedef amgcl::backend::builtin<double> Backend;
    typedef amgcl::mpi::make_solver<
        amgcl::mpi::amg<
            Backend,
            amgcl::runtime::mpi::coarsening::wrapper<Backend>,
            amgcl::runtime::mpi::relaxation::wrapper<Backend>,
            amgcl::runtime::mpi::direct::solver<double>,
            amgcl::runtime::mpi::partition::wrapper<Backend>
            >,
        amgcl::runtime::mpi::solver::wrapper<Backend>
        > Solver;

    // Local strip of the global problem.
    std::vector<ptrdiff_t> gptr, gcol, ptr(1, 0), col;
    std::vector<double>    gval, grhs, val;
    ptrdiff_t n = sample_problem(24, gval, gcol, gptr, grhs);

    ptrdiff_t beg = n * comm.rank / comm.size;
    ptrdiff_t end = n * (comm.rank + 1) / comm.size;

    for(ptrdiff_t i = beg; i < end; ++i) {
        for(ptrdiff_t j = gptr[i]; j < gptr[i+1]; ++j) {
            col.push_back(gcol[j]);
            val.push_back(gval[j]);
        }
        ptr.push_back(col.size());
    }

    ptrdiff_t chunk = end - beg;
    auto A = std::tie(chunk, ptr, col, val);
    std::vector<double> rhs(chunk, 1.0);

    int failed = 0;

    for(auto coarsening : {"aggregation", "smoothed_aggregation"}) {
        for(auto relaxation : {"spai0", "ilu0", "iluk", "ilut", "gauss_seidel", "damped_jacobi"}) {
            boost::property_tree::ptree prm;
            prm.put("precond.coarse_enough", 200);
            prm.put("precond.allow_rebuild", true);
            prm.put("precond.coarsening.type", coarsening);
            prm.put("precond.relax.type", relaxation);
            prm.put("solver.type", "bicgstab");

            Solver S(comm, A, prm);

            size_t iters0, iters1;
            double error0, error1;

            std::vector<double> x(chunk, 0.0);
            std::tie(iters0, error0) = S(rhs, x);

            // Rebuild with the same matrix twice, this should not change anything.
            for(int k = 0; k < 2; ++k)
                S.precond().rebuild(std::make_shared< amgcl::mpi::distributed_matrix<Backend> >(comm, A));

            std::fill(x.begin(), x.end(), 0.0);
            std::tie(iters1, error1) = S(rhs, x);

            if (error0 > 1e-8 || error1 > 1e-8 || iters0 != iters1) {
                ++failed;
                if (comm.rank == 0)
                    std::cout << coarsening << "/" << relaxation << ": "
                        << iters0 << " (" << error0 << ") -> "
                        << iters1 << " (" << error1 << ")" << std::endl;
            }
        }
    }

    return failed;
}
