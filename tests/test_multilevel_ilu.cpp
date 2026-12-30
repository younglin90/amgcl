#define BOOST_TEST_MODULE TestMultilevelILU
#include <boost/test/unit_test.hpp>

// Multilevel ILU for the matrices with zeros on the diagonal.
#include <algorithm>
#include <cmath>
#include <complex>
#include <numeric>
#include <random>
#include <stdexcept>
#include <tuple>
#include <vector>

#ifdef _OPENMP
#  include <omp.h>
#endif

#include <boost/property_tree/ptree.hpp>

#include <amgcl/adapter/crs_tuple.hpp>
#include <amgcl/backend/builtin.hpp>
#include <amgcl/make_solver.hpp>
#include <amgcl/preconditioner/multilevel_ilu.hpp>
#include <amgcl/solver/fgmres.hpp>
#include <amgcl/solver/runtime.hpp>
#include <amgcl/value_type/complex.hpp>

#include "stokes_problem.hpp"

namespace {

typedef amgcl::backend::builtin<double> Backend;
typedef amgcl::preconditioner::multilevel_ilu<Backend> MLILU;
typedef amgcl::make_solver<MLILU, amgcl::solver::fgmres<Backend>> Solver;

// Random order and scales of the rows.
problem<double> shuffle(const problem<double> &p, double decades) {
    std::vector<int> perm(p.n);
    std::iota(perm.begin(), perm.end(), 0);
    std::mt19937 rng(1);
    std::shuffle(perm.begin(), perm.end(), rng);
    std::uniform_real_distribution<double> rnd(-decades, decades);

    problem<double> q;
    q.n = p.n;
    q.nu = 0;
    q.ptr.push_back(0);
    for(int r : perm) {
        const double s = std::pow(10.0, rnd(rng));
        for(ptrdiff_t j = p.ptr[r]; j < p.ptr[r+1]; ++j) {
            q.col.push_back(p.col[j]);
            q.val.push_back(s * p.val[j]);
        }
        q.ptr.push_back(q.col.size());
        q.rhs.push_back(s * p.rhs[r]);
    }
    return q;
}

size_t check(const Solver &solve, const problem<double> &p) {
    std::vector<double> x(p.n, 0.0);
    const size_t iters = std::get<0>(solve(p.rhs, x));
    BOOST_CHECK_LT(p.residual(x), 1e-7);
    return iters;
}

Solver::params params() {
    Solver::params prm;
    prm.solver.tol = 1e-8;
    prm.solver.maxiter = 200;
    prm.solver.M = 60;
    prm.precond.dense_enough = 50;
    return prm;
}

} // namespace

BOOST_AUTO_TEST_SUITE( test_multilevel_ilu )

BOOST_AUTO_TEST_CASE(matching)
{
    // A random sparse matrix that has large values in a random permutation.
    const ptrdiff_t n = 300;
    std::mt19937 rng(2);
    std::uniform_real_distribution<double> rnd(-1, 1);
    std::vector<ptrdiff_t> perm(n);
    std::iota(perm.begin(), perm.end(), 0);
    std::shuffle(perm.begin(), perm.end(), rng);

    amgcl::preconditioner::detail::mlilu_matrix<double> A(n, n);
    for(ptrdiff_t i = 0; i < n; ++i) {
        std::vector<ptrdiff_t> c(1, perm[i]);
        for(int k = 0; k < 5; ++k) c.push_back(rng() % n);
        std::sort(c.begin(), c.end());
        c.erase(std::unique(c.begin(), c.end()), c.end());
        const double s = std::pow(10.0, 3 * rnd(rng));
        for(ptrdiff_t j : c) {
            A.col.push_back(j);
            A.val.push_back(s * (j == perm[i] ? 100 : rnd(rng)));
        }
        A.ptr.push_back(A.col.size());
    }

    std::vector<ptrdiff_t> row;
    std::vector<double> dr, dc;
    BOOST_REQUIRE(amgcl::preconditioner::detail::mlilu_matching(A, row, dr, dc));
    for(ptrdiff_t i = 0; i < n; ++i) BOOST_CHECK_EQUAL(row[perm[i]], i);

    // Same for any matrix: each row is used once, unit diagonal, nothing is larger than one.
    for(double &v : A.val) v = rnd(rng);
    BOOST_REQUIRE(amgcl::preconditioner::detail::mlilu_matching(A, row, dr, dc));
    std::vector<ptrdiff_t> s(row);
    std::sort(s.begin(), s.end());
    for(ptrdiff_t i = 0; i < n; ++i) BOOST_CHECK_EQUAL(s[i], i);
    double largest = 0;
    ptrdiff_t ones = 0;
    for(ptrdiff_t i = 0; i < n; ++i)
        for(ptrdiff_t k = A.ptr[i]; k < A.ptr[i+1]; ++k) {
            const double v = dr[i] * std::abs(A.val[k]) * dc[A.col[k]];
            largest = std::max(largest, v);
            if (row[A.col[k]] == i && std::abs(v - 1) < 1e-10) ++ones;
        }
    BOOST_CHECK_LT(largest, 1 + 1e-10);
    BOOST_CHECK_EQUAL(ones, n);

    // Two rows with a single common column
    amgcl::preconditioner::detail::mlilu_matrix<double> B(2, 2);
    B.ptr = {0, 1, 2};
    B.col = {0, 0};
    B.val = {1, 1};
    BOOST_CHECK(!amgcl::preconditioner::detail::mlilu_matching(B, row, dr, dc));
    B.col = {1, 1};
    BOOST_CHECK(!amgcl::preconditioner::detail::mlilu_matching(B, row, dr, dc));
}

// Without dropping this is an exact factorization on any number of levels.
BOOST_AUTO_TEST_CASE(exact)
{
    const auto p = stokes(16, 0, 1.0);
    for(const auto &q : {p, shuffle(p, 2)}) {
        for(double cond : {2.0, 5.0, 100.0}) {
            auto prm = params().precond;
            prm.tau  = 0;
            prm.fill = 1e6;
            prm.cond = cond;
            prm.dense_enough = 10;
            MLILU P(q.matrix(), prm);
            std::vector<double> x(q.n);
            P.apply(q.rhs, x);
            BOOST_CHECK_LT(q.residual(x), 1e-8);
        }
    }
}

BOOST_AUTO_TEST_CASE(saddle_point)
{
    for(int m : {24, 48}) {
        const auto p = stokes(m);
        const Solver S(p.matrix(), params());
        const size_t n1 = check(S, p);
        BOOST_TEST_MESSAGE(m << ": " << n1 << " iterations\n" << S.precond());
        BOOST_CHECK_LE(n1, 80);
        BOOST_CHECK_LT(S.precond().fill_ratio(), 10);
        BOOST_CHECK_GT(S.precond().bytes(), 0u);

        // Neither the diagonal nor the scale of the rows is known here.
        const auto q = shuffle(p, 3);
        BOOST_CHECK_LE(check(Solver(q.matrix(), params()), q), 80);
    }
}

// More fill means less iterations.
BOOST_AUTO_TEST_CASE(accuracy)
{
    const auto p = stokes(40);
    auto prm = params();
    const Solver S1(p.matrix(), prm);
    prm.precond.tau  = 1e-4;
    prm.precond.fill = 15;
    const Solver S2(p.matrix(), prm);
    BOOST_CHECK_LT(check(S2, p), check(S1, p));
    BOOST_CHECK_GT(S2.precond().fill_ratio(), S1.precond().fill_ratio());
}

#ifdef _OPENMP
BOOST_AUTO_TEST_CASE(threads)
{
    const auto p = stokes(32);
    const int nt = omp_get_max_threads();
    std::vector<double> x(p.n), y(p.n);

    omp_set_num_threads(1);
    MLILU(p.matrix(), params().precond).apply(p.rhs, x);
    omp_set_num_threads(4);
    MLILU(p.matrix(), params().precond).apply(p.rhs, y);
    omp_set_num_threads(nt);

    BOOST_CHECK(x == y);
}
#endif

BOOST_AUTO_TEST_CASE(complex_and_single_precision)
{
    const auto p = stokes(24, 0, 1.0);

    {
        typedef std::complex<double> C;
        typedef amgcl::backend::builtin<C> B;
        problem<C> q;
        q.n = p.n;
        q.nu = p.nu;
        q.ptr = p.ptr;
        q.col = p.col;
        for(double v : p.val) q.val.push_back(C(v, 0));
        for(double v : p.rhs) q.rhs.push_back(C(v, -2 * v));
        for(size_t i = 0; i < p.nu; ++i)
            for(ptrdiff_t j = q.ptr[i]; j < q.ptr[i+1]; ++j)
                if (q.col[j] == static_cast<ptrdiff_t>(i)) q.val[j] += C(0, 0.5);

        typedef amgcl::make_solver<amgcl::preconditioner::multilevel_ilu<B>, amgcl::solver::fgmres<B>> S;
        S::params prm;
        prm.solver.tol = 1e-8;
        prm.precond.dense_enough = 50;
        std::vector<C> x(q.n, C(0));
        S(q.matrix(), prm)(q.rhs, x);
        BOOST_CHECK_LT(q.residual(x), 1e-7);
    }

    {
        typedef amgcl::make_solver<
            amgcl::preconditioner::multilevel_ilu<amgcl::backend::builtin<float>>,
            amgcl::solver::fgmres<Backend>> S;
        S::params prm;
        prm.solver.tol = 1e-8;
        std::vector<double> x(p.n, 0.0);
        S s(p.matrix(), prm);
        s(p.matrix(), p.rhs, x);
        BOOST_CHECK_LT(p.residual(x), 1e-7);
    }
}

BOOST_AUTO_TEST_CASE(parameters_and_errors)
{
    boost::property_tree::ptree prm;
    prm.put("precond.tau", 1e-3);
    prm.put("precond.fill", 6);
    prm.put("precond.cond", 4);
    prm.put("precond.dense_enough", 100);
    prm.put("precond.sym_levels", 1);
    prm.put("solver.type", "gmres");
    const auto p = stokes(24);
    amgcl::make_solver<MLILU, amgcl::runtime::solver::wrapper<Backend>> S(p.matrix(), prm);
    BOOST_CHECK_EQUAL(S.precond().prm.sym_levels, 1);
    std::vector<double> x(p.n, 0.0);
    S(p.rhs, x);
    BOOST_CHECK_LT(p.residual(x), 1e-6);

    // An empty column in a matrix without symmetry, then an empty row and column
    auto small = params().precond;
    auto r = shuffle(p, 1);
    for(auto &c : r.col) if (c == 5) c = 6;
    BOOST_CHECK_THROW(MLILU(r.matrix(), small), std::runtime_error);
    auto q = p;
    for(auto &c : q.col) if (c == 5) c = 6;
    for(ptrdiff_t j = q.ptr[5]; j < q.ptr[6]; ++j) q.val[j] = 0;
    BOOST_CHECK_THROW(MLILU(q.matrix(), small), std::runtime_error);

    // Dense factorization only
    small.dense_enough = 10000;
    MLILU D(p.matrix(), small);
    D.apply(p.rhs, x);
    BOOST_CHECK_LT(p.residual(x), 1e-10);
}

BOOST_AUTO_TEST_SUITE_END()
