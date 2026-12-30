// Checks that all processes choose the same solver configurations.
#include <chrono>
#include <iostream>
#include <memory>
#include <tuple>
#include <type_traits>
#include <vector>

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
#include <amgcl/mpi/online_solver.hpp>
#include <amgcl/profiler.hpp>

#include "convection_diffusion.hpp"
#include "fake_clock.hpp"

namespace amgcl { profiler<> prof; }

typedef amgcl::backend::builtin<double> Backend;
typedef boost::property_tree::ptree     ptree;

typedef amgcl::mpi::amg<
    Backend,
    amgcl::runtime::mpi::coarsening::wrapper<Backend>,
    amgcl::runtime::mpi::relaxation::wrapper<Backend>,
    amgcl::runtime::mpi::direct::solver<double>,
    amgcl::runtime::mpi::partition::wrapper<Backend>
    > AMG;

// Each of the processes has its own clock.
struct test_context : amgcl::mpi::detail::online_context {
    typedef fake_clock clock;

    test_context(amgcl::mpi::communicator comm) : amgcl::mpi::detail::online_context(comm) {}
};

static_assert(std::is_same<
        amgcl::mpi::detail::online_context::clock, std::chrono::steady_clock
        >::value, "The real time is used by default");

// AMG that wastes some time on one of the processes.
struct slow_amg : AMG {
    struct params {
        AMG::params amg;
        int rank, setup, apply; // milliseconds

        params() : rank(0), setup(0), apply(0) {}
        params(const ptree&) : params() {}
        void get(ptree&, const std::string&) const {}
    };

    int delay;

    template <class Matrix>
    slow_amg(amgcl::mpi::communicator comm, const Matrix &A,
            const params &prm = params(), const backend_params &bprm = backend_params())
        : AMG(comm, A, prm.amg, bprm), delay(comm.rank == prm.rank % comm.size ? prm.apply : 0)
    {
        fake_clock::work(comm.rank == prm.rank % comm.size ? prm.setup : 0);
    }

    template <class Vec1, class Vec2>
    void apply(const Vec1 &rhs, Vec2 &&x) const {
        fake_clock::work(delay);
        AMG::apply(rhs, x);
    }
};

typedef amgcl::mpi::make_solver<
    slow_amg, amgcl::runtime::mpi::solver::wrapper<Backend>
    > Solver;

typedef amgcl::mpi::online_solver<Solver, test_context> Online;

Solver::params config(int rank, int setup, int apply, const char *relaxation, int maxiter = 100) {
    Solver::params p;
    p.precond.rank  = rank;
    p.precond.setup = setup;
    p.precond.apply = apply;
    p.precond.amg.coarsening.put("type", "smoothed_aggregation");
    p.precond.amg.relax.put("type", relaxation);
    p.precond.amg.coarse_enough = 200;
    p.solver.put("type", "bicgstab");
    p.solver.put("maxiter", maxiter);
    return p;
}

int main(int argc, char *argv[]) {
    amgcl::mpi::init mpi(&argc, &argv);
    amgcl::mpi::communicator comm(MPI_COMM_WORLD);

    // Each process alone would prefer a configuration that is slow for
    // another one. The fourth configuration never converges, the last one takes
    // too long.
    std::vector<Solver::params> configs = {
        config(0, 60, 0,   "ilu0"),
        config(1, 90, 0,   "ilu0"),
        config(2, 0,  0,   "ilu0"),
        config(0, 0,  0,   "ilu0", 1),
        config(1, 0,  500, "ilu0")
    };

    Online solve(comm, configs);

    int failed = 0;
    auto check = [&](bool ok, const char *what, int step) {
        if (comm.reduce(MPI_MIN, static_cast<int>(ok))) return;
        ++failed;
        if (comm.rank == 0) std::cout << "step " << step << ": " << what << std::endl;
    };

    auto run = [&](Online &solve, int step) {
        std::vector<ptrdiff_t> gptr, gcol, ptr(1, 0), col;
        std::vector<double>    gval, val;
        ptrdiff_t n = convection_diffusion(16, 1 + 0.1 * step, true, gptr, gcol, gval);

        ptrdiff_t beg = n * comm.rank / comm.size;
        ptrdiff_t end = n * (comm.rank + 1) / comm.size;
        ptrdiff_t chunk = end - beg;

        for(ptrdiff_t i = beg; i < end; ++i) {
            for(ptrdiff_t j = gptr[i]; j < gptr[i+1]; ++j) {
                col.push_back(gcol[j]);
                val.push_back(gval[j]);
            }
            ptr.push_back(col.size());
        }

        std::vector<double> rhs(chunk, 1.0), x(chunk, 0.0);
        solve.setup(std::tie(chunk, ptr, col, val));

        size_t iters = 0; double error = 1;
        for(int k = 0; k < 2; ++k) {
            std::fill(x.begin(), x.end(), 0.0);
            std::tie(iters, error) = solve(rhs, x);
            check(iters > 0 && error < 1e-8, "no convergence", step);

            const int c = static_cast<int>(solve.last().config);
            const int f = static_cast<int>(solve.last().first);
            check(comm.reduce(MPI_MAX, c) == c && comm.reduce(MPI_MAX, f) == f, "different choice", step);
        }
    };

    for(int step = 0; step < 10; ++step) run(solve, step);

    check(solve.last().config == 2, "the fastest configuration is not found", 10);
    check(solve.timings().failures(3) > 0, "failure is not noticed", 10);
    check(solve.timings().failures(4) > 0, "slow trial is not stopped", 10);

    Online again(comm, configs);
    again.replay(solve.choices());
    for(int step = 0; step < 10; ++step) run(again, step);
    check(again.choices() == solve.choices(), "replay differs", 10);

    // The configurations that converge on none of the processes.
    Online bad(comm, {configs[3], configs[3]});
    {
        ptrdiff_t n = comm.rank == 0 ? 2 : 1;
        std::vector<ptrdiff_t> ptr(1, 0), col;
        std::vector<double> val, rhs(n, 1.0), x(n, 0.0);
        ptrdiff_t beg = comm.rank == 0 ? 0 : comm.rank + 1;
        for(ptrdiff_t i = 0; i < n; ++i) {
            col.push_back(beg + i);
            val.push_back(2.0);
            ptr.push_back(col.size());
        }
        bad.setup(std::tie(n, ptr, col, val));
        bad(rhs, x);
        check(std::abs(x[0] - 0.5) < 1e-10, "wrong solution", 0);
    }

    return failed;
}
