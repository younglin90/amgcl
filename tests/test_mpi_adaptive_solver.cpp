// The distributed adaptive solver: the processes should make the same
// decisions, and solve the system with the current matrix.
#include <algorithm>
#include <cmath>
#include <iostream>
#include <string>
#include <tuple>
#include <vector>

#include <amgcl/adapter/crs_tuple.hpp>
#include <amgcl/backend/builtin.hpp>
#include <amgcl/mpi/adaptive_solver.hpp>
#include <amgcl/mpi/amg.hpp>
#include <amgcl/mpi/coarsening/smoothed_aggregation.hpp>
#include <amgcl/mpi/cpr.hpp>
#include <amgcl/mpi/inner_product.hpp>
#include <amgcl/mpi/make_solver.hpp>
#include <amgcl/mpi/relaxation/as_preconditioner.hpp>
#include <amgcl/mpi/relaxation/ilu0.hpp>
#include <amgcl/mpi/relaxation/spai0.hpp>
#include <amgcl/mpi/solver/bicgstab.hpp>
#include <amgcl/mpi/util.hpp>
#include <amgcl/profiler.hpp>

#include "reservoir_problem.hpp"

namespace amgcl { profiler<> prof; }

namespace mpi = amgcl::mpi;
namespace action = amgcl::setup_action;

typedef amgcl::backend::builtin<double> Backend;
typedef amgcl::backend::builtin<float>  Single;

template <class B>
using CPR = mpi::cpr<
    mpi::amg<B, mpi::coarsening::smoothed_aggregation<B>, mpi::relaxation::spai0<B>>,
    mpi::relaxation::as_preconditioner<mpi::relaxation::ilu0<B>>
    >;

static int failed = 0;

static void check(const mpi::communicator &comm, bool ok, const std::string &what) {
    if (!comm.reduce(MPI_MIN, static_cast<int>(ok))) {
        ++failed;
        if (comm.rank == 0) std::cout << "FAILED: " << what << std::endl;
    }
}

struct problems {
    mpi::communicator comm;
    ptrdiff_t m;
    std::vector<ptrdiff_t> part, dom;

    problems(mpi::communicator comm, ptrdiff_t m) : comm(comm), m(m), part(1, 0) {
        for(int i = 1; i <= comm.size; ++i)
            part.push_back(m * m * i * (i + 1) / (comm.size * (comm.size + 1)));
    }

    strip operator()(double change) {
        crs_problem p = reservoir(m, part, false, dom, change);
        return p.part(dom[comm.rank], dom[comm.rank + 1]);
    }
};

static double residual(mpi::communicator comm, const strip &A, const std::vector<double> &f, const std::vector<double> &x) {
    mpi::distributed_matrix<Backend> K(comm, A, amgcl::backend::rows(A));
    K.move_to_backend();
    std::vector<double> r(f.size());
    mpi::inner_product dot(comm);
    amgcl::backend::residual(f, K, x, r);
    return std::sqrt(dot(r, r) / dot(f, f));
}

template <class B>
void sequence(mpi::communicator comm, const std::string &name, bool time, bool shared, unsigned guess = 0) {
    typedef mpi::make_solver<CPR<B>, mpi::solver::bicgstab<Backend>> Solver;
    typedef mpi::adaptive_solver<Solver> Adaptive;

    typename Adaptive::params prm;
    prm.solver.precond.block_size = 3;
    prm.solver.precond.pprecond.allow_rebuild = true;
    prm.solver.precond.pprecond.coarse_enough = 50;
    if (!time) {
        prm.setup_cost = 3;
        prm.rebuild_cost = 1;
        prm.schedule.max_reuse = 4;
    }
    prm.guess.M = guess;
    Adaptive S(comm, prm);

    problems P(comm, 24);
    int count[3] = {0, 0, 0};
    for(int step = 0; step < 16; ++step) {
        const strip A = P(step < 12 ? 0.05 * step : 2.0);
        const ptrdiff_t n = std::get<0>(A);
        std::vector<double> f(n, 1.0), x(n, 0.0);

        size_t iters; double error;
        if (shared) {
            // The matrix that is given to the solver should not change.
            auto K = std::make_shared<mpi::distributed_matrix<Backend>>(comm, A, n);
            const std::vector<ptrdiff_t> col(K->remote()->col, K->remote()->col + K->remote()->nnz);
            std::tie(iters, error) = S(K, f, x);
            check(comm, K->local() && K->remote() && std::equal(col.begin(), col.end(), K->remote()->col), name + ": the matrix is intact");
        } else {
            std::tie(iters, error) = S(A, f, x);
        }

        // The solutions that almost depend on the others are not used.
        const int used = S.last().guess, most = std::min<int>(guess, step);
        check(comm, used <= most && (used > 0) == (most > 0), name + ": initial guess");
        check(comm, comm.reduce(MPI_MIN, used) == comm.reduce(MPI_MAX, used), name + ": same initial guess");

        const int a = S.last().action;
        ++count[a];
        check(comm, comm.reduce(MPI_MIN, a) == comm.reduce(MPI_MAX, a), name + ": same decision");
        check(comm, residual(comm, A, f, x) < 1e-7, name + ": residual");
    }
    if (comm.rank == 0)
        std::cout << name << ": " << count[action::setup] << " setups, " << count[action::rebuild] << " rebuilds" << std::endl;
    if (!time) check(comm, count[action::rebuild] > 0 && count[action::reuse] > 4, name + ": actions");
}

int main(int argc, char *argv[]) {
    mpi::init init(&argc, &argv);
    mpi::communicator comm(MPI_COMM_WORLD);

    sequence<Backend>(comm, "iterations", false, false);
    sequence<Backend>(comm, "time", true, false);
    sequence<Backend>(comm, "distributed matrix", false, true);
    sequence<Single>(comm, "mixed precision", false, false);
    sequence<Backend>(comm, "initial guess", false, false, 3);
    sequence<Single>(comm, "mixed precision, initial guess", false, true, 3);
    sequence<Single>(comm, "mixed precision, distributed matrix", false, true);

    // The pattern changes in the last of the processes only.
    {
        typedef mpi::adaptive_solver< mpi::make_solver<CPR<Backend>, mpi::solver::bicgstab<Backend>> > Adaptive;
        Adaptive::params prm;
        prm.solver.precond.block_size = 3;
        prm.solver.precond.pprecond.allow_rebuild = true;
        prm.setup_cost = 3;
        prm.rebuild_cost = 1;
        prm.schedule.max_reuse = 1;
        Adaptive S(comm, prm);
        problems P(comm, 24);
        for(int step = 0; step < 4; ++step) {
            strip A = P(0.1 * step);
            if (step == 3 && comm.rank + 1 == comm.size) {
                // Drop the last nonzero of the first row
                auto &ptr = std::get<1>(A); auto &col = std::get<2>(A); auto &val = std::get<3>(A);
                col.erase(col.begin() + ptr[1] - 1);
                val.erase(val.begin() + ptr[1] - 1);
                for(size_t i = 1; i < ptr.size(); ++i) --ptr[i];
            }
            std::vector<double> f(std::get<0>(A), 1.0), x(f.size(), 0.0);
            S(A, f, x);
            check(comm, residual(comm, A, f, x) < 1e-7, "pattern: residual");
            check(comm, S.last().action == (step == 0 || step == 3 ? action::setup : action::rebuild), "pattern: action");
        }
    }

    return failed;
}
