// Checks the components of the distributed solvers. Returns the number of failures.
#include <algorithm>
#include <cmath>
#include <iostream>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

#include <boost/property_tree/ptree.hpp>

#include <amgcl/backend/builtin.hpp>
#include <amgcl/adapter/crs_tuple.hpp>
#include <amgcl/mpi/make_solver.hpp>
#include <amgcl/mpi/amg.hpp>
#include <amgcl/mpi/coarsening/aggregation.hpp>
#include <amgcl/mpi/coarsening/runtime.hpp>
#include <amgcl/mpi/relaxation/gauss_seidel.hpp>
#include <amgcl/mpi/relaxation/runtime.hpp>
#include <amgcl/mpi/relaxation/spai0.hpp>
#include <amgcl/mpi/relaxation/as_preconditioner.hpp>
#include <amgcl/mpi/direct_solver/runtime.hpp>
#include <amgcl/mpi/partition/runtime.hpp>
#include <amgcl/mpi/partition/merge.hpp>
#include <amgcl/mpi/solver/cg.hpp>
#include <amgcl/mpi/solver/runtime.hpp>
#ifdef AMGCL_HAVE_EIGEN
#  include <amgcl/mpi/direct_solver/eigen_splu.hpp>
#endif
#include <amgcl/profiler.hpp>

#include "sample_problem.hpp"

namespace amgcl { profiler<> prof; }

namespace mpi = amgcl::mpi;

typedef amgcl::backend::builtin<double> Backend;
typedef mpi::distributed_matrix<Backend> matrix;

static int failed = 0;

static void check(const mpi::communicator &comm, bool ok, const std::string &what) {
    if (!comm.reduce(MPI_MIN, static_cast<int>(ok))) {
        ++failed;
        if (comm.rank == 0) std::cout << "FAILED: " << what << std::endl;
    }
}

// Local strip of block_size decoupled copies of the sample problem.
struct problem {
    ptrdiff_t n;
    std::vector<ptrdiff_t> ptr, col;
    std::vector<double> val;

    problem(const mpi::communicator &comm, int m, int block_size = 1) : ptr(1, 0) {
        std::vector<ptrdiff_t> gptr, gcol;
        std::vector<double> gval, grhs;
        ptrdiff_t np = sample_problem(m, gval, gcol, gptr, grhs);

        ptrdiff_t beg = np * comm.rank / comm.size;
        ptrdiff_t end = np * (comm.rank + 1) / comm.size;

        for(ptrdiff_t i = beg; i < end; ++i) {
            for(int k = 0; k < block_size; ++k) {
                for(ptrdiff_t j = gptr[i]; j < gptr[i+1]; ++j) {
                    col.push_back(gcol[j] * block_size + k);
                    val.push_back(gval[j]);
                }
                ptr.push_back(col.size());
            }
        }

        n = (end - beg) * block_size;
    }

    std::tuple<
        const ptrdiff_t&,
        const std::vector<ptrdiff_t>&,
        const std::vector<ptrdiff_t>&,
        const std::vector<double>&
        >
    get() const { return std::tie(n, ptr, col, val); }
};

static double norm(const mpi::communicator &comm, const std::vector<double> &x) {
    return std::sqrt(mpi::inner_product(comm)(x, x));
}

// Rebuilding the hierarchy for the same matrix should not change anything.
static void test_rebuild(const mpi::communicator &comm) {
    typedef mpi::make_solver<
        mpi::amg<
            Backend,
            amgcl::runtime::mpi::coarsening::wrapper<Backend>,
            amgcl::runtime::mpi::relaxation::wrapper<Backend>,
            amgcl::runtime::mpi::direct::solver<double>,
            amgcl::runtime::mpi::partition::wrapper<Backend>
            >,
        amgcl::runtime::mpi::solver::wrapper<Backend>
        > Solver;

    problem A(comm, 16);
    std::vector<double> f(A.n, 1.0), x(A.n);

    for(std::string relax : {"spai0", "ilu0", "iluk", "ilut", "gauss_seidel"}) {
        boost::property_tree::ptree prm;
        prm.put("precond.coarse_enough", 100);
        prm.put("precond.allow_rebuild", true);
        prm.put("precond.relax.type", relax);
        prm.put("solver.type", "bicgstab");

        Solver solve(comm, A.get(), prm);

        std::fill(x.begin(), x.end(), 0.0);
        size_t iters = std::get<0>(solve(f, x));

        bool ok = true;
        try {
            solve.precond().rebuild(A.get());
        } catch(const std::exception&) {
            ok = false;
        }

        // The exception could be thrown by some of the processes only.
        ok = comm.reduce(MPI_MIN, static_cast<int>(ok));
        if (ok) {
            std::fill(x.begin(), x.end(), 0.0);
            ok = std::get<0>(solve(f, x)) == iters;
        }
        check(comm, ok, "rebuild with " + relax);
    }
}

// Stationary iterations should converge to the solution of the global problem.
template <class Relaxation>
void test_gauss_seidel(const mpi::communicator &comm, const Relaxation &S,
        const matrix &A, const std::string &name)
{
    std::vector<double> f(A.loc_rows(), 1.0), x(A.loc_rows(), 0.0), t(A.loc_rows());

    for(int i = 0; i < 200; ++i) {
        S.apply_pre(A, f, x, t);
        S.apply_post(A, f, x, t);
    }

    amgcl::backend::residual(f, A, x, t);
    check(comm, norm(comm, t) < 1e-6 * norm(comm, f), name);
}

static void test_gauss_seidel(const mpi::communicator &comm) {
    problem p(comm, 8);
    matrix A(comm, p.get(), p.n);

    mpi::relaxation::gauss_seidel<Backend> S(A);

    boost::property_tree::ptree prm;
    prm.put("type", "gauss_seidel");
    amgcl::runtime::mpi::relaxation::wrapper<Backend> R(A, prm);

    A.move_to_backend();

    test_gauss_seidel(comm, S, A, "gauss_seidel");
    test_gauss_seidel(comm, R, A, "gauss_seidel (runtime)");
}

// The tentative prolongation should reproduce the near null-space vectors.
static void test_nullspace(const mpi::communicator &comm) {
    const int block_size = 3, cols = 4;
    problem p(comm, 9, block_size);
    matrix A(comm, p.get(), p.n);
    const ptrdiff_t beg = A.loc_col_shift();

    std::vector<double> B(p.n * cols);
    for(ptrdiff_t i = 0; i < p.n; ++i) {
        for(int j = 0; j < cols; ++j)
            B[i * cols + j] = j < block_size ? (i % block_size == j) : std::sin(0.1 * (beg + i));
    }

    mpi::coarsening::aggregation<Backend>::params prm;
    prm.aggr.block_size = block_size;
    prm.aggr.nullspace.cols = cols;
    prm.aggr.nullspace.B = B;

    mpi::coarsening::aggregation<Backend> C(prm);
    std::shared_ptr<matrix> P, R;
    std::tie(P, R) = C.transfer_operators(A);

    const std::vector<double> &Bc = C.prm.aggr.nullspace.B;
    const ptrdiff_t nc = P->loc_cols();
    P->move_to_backend();

    bool ok = static_cast<ptrdiff_t>(Bc.size()) == nc * cols;
    check(comm, ok, "size of the coarse near null-space");
    if (!comm.reduce(MPI_MIN, static_cast<int>(ok))) return;

    double diff = 0;
    std::vector<double> x(nc), y(p.n);
    for(int j = 0; j < cols; ++j) {
        for(ptrdiff_t i = 0; i < nc; ++i) x[i] = Bc[i * cols + j];
        amgcl::backend::spmv(1.0, *P, x, 0.0, y);
        for(ptrdiff_t i = 0; i < p.n; ++i)
            diff = std::max(diff, std::abs(y[i] - B[i * cols + j]));
    }
    check(comm, diff < 1e-10, "near null-space with block_size > 1");
}

// The preconditioner may be created from a non-distributed matrix.
static void test_as_preconditioner(const mpi::communicator &comm) {
    typedef mpi::make_solver<
        mpi::relaxation::as_preconditioner< mpi::relaxation::spai0<Backend> >,
        mpi::solver::cg<Backend>
        > Solver;

    problem p(comm, 8);
    Solver solve(comm, p.get());

    std::vector<double> f(p.n, 1.0), x(p.n, 0.0);
    check(comm, std::get<1>(solve(f, x)) < 1e-8, "as_preconditioner");
}

// The smoother should not depend on the partitioning, with and without the limit
// for the l1 norm of the rows.
static void test_spai0(const mpi::communicator &comm) {
    check(comm, std::abs(mpi::relaxation::spai0<Backend>::params().l1_limit - 1.9) < 1e-12,
            "default l1_limit of spai0");

    std::vector<ptrdiff_t> ptr, col;
    std::vector<double> val, rhs;
    ptrdiff_t n = sample_problem(8, val, col, ptr, rhs);
    amgcl::backend::crs<double> G(std::tie(n, ptr, col, val));

    problem p(comm, 8);
    matrix A(comm, p.get());
    std::vector<double> f(p.n, 1.0), x(p.n);
    const ptrdiff_t beg = n * comm.rank / comm.size;

    for(double limit : {0.0, 1.2}) {
        auto m = amgcl::relaxation::spai0_diagonal(G, limit);

        mpi::relaxation::spai0<Backend>::params prm;
        prm.l1_limit = limit;
        mpi::relaxation::spai0<Backend> S(A, prm);
        S.apply(A, f, x);

        bool ok = true;
        for(ptrdiff_t i = 0; i < p.n; ++i)
            ok = ok && std::abs(x[i] - (*m)[beg + i]) <= 1e-12 * std::abs(x[i]);
        check(comm, ok, "spai0 with l1_limit = " + std::to_string(limit));
    }
}

// Each of the offending processes should be reported.
static void test_check(mpi::communicator comm) {
    std::ostringstream log;
    std::streambuf *buf = std::cerr.rdbuf(log.rdbuf());

    bool thrown = false;
    try {
        comm.check(comm.rank != comm.size - 1, "test");
    } catch(const std::runtime_error&) {
        thrown = true;
    }
    std::cerr.rdbuf(buf);

    std::string expected = "Offending processes: " + std::to_string(comm.size - 1) + "\n";
    check(comm, thrown && (comm.rank || log.str().find(expected) != std::string::npos),
            "communicator::check()");
}

#ifdef AMGCL_HAVE_EIGEN
static void test_eigen_splu(const mpi::communicator &comm) {
    typedef mpi::make_solver<
        mpi::amg<
            Backend,
            mpi::coarsening::aggregation<Backend>,
            mpi::relaxation::spai0<Backend>,
            mpi::direct::eigen_splu<double>,
            mpi::partition::merge<Backend>
            >,
        mpi::solver::cg<Backend>
        > Solver;

    problem p(comm, 16);
    Solver solve(comm, p.get());

    std::vector<double> f(p.n, 1.0), x(p.n, 0.0);
    check(comm, std::get<1>(solve(f, x)) < 1e-8, "eigen_splu");
}
#endif

int main(int argc, char *argv[]) {
    mpi::init init(&argc, &argv);
    mpi::communicator comm(MPI_COMM_WORLD);

    test_rebuild(comm);
    test_gauss_seidel(comm);
    test_nullspace(comm);
    test_as_preconditioner(comm);
    test_spai0(comm);
#ifdef AMGCL_HAVE_EIGEN
    test_eigen_splu(comm);
#endif
    test_check(comm);

    return failed;
}
