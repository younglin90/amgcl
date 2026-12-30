// Optimal coefficients and l1 scaling of the Chebyshev smoother.
#define BOOST_TEST_MODULE TestChebyshev
#include <boost/test/unit_test.hpp>

#include <algorithm>
#include <cmath>
#include <tuple>
#include <vector>

#include <amgcl/backend/builtin.hpp>
#include <amgcl/backend/builtin_sell.hpp>
#include <amgcl/value_type/static_matrix.hpp>
#include <amgcl/adapter/block_matrix.hpp>
#include <amgcl/adapter/crs_tuple.hpp>
#include <amgcl/make_solver.hpp>
#include <amgcl/amg.hpp>
#include <amgcl/coarsening/smoothed_aggregation.hpp>
#include <amgcl/relaxation/chebyshev.hpp>
#include <amgcl/solver/cg.hpp>

namespace {

typedef amgcl::backend::builtin<double> Backend;
typedef amgcl::relaxation::chebyshev<Backend> Smoother;

// Poisson problem on a cube. The coefficient is equal to `jump` in every other
// block of size b x b x b, so that the values of the diagonal differ a lot.
int jump_problem(int n, int b, double jump,
        std::vector<ptrdiff_t> &ptr, std::vector<ptrdiff_t> &col, std::vector<double> &val)
{
    auto K = [=](int i, int j, int k) { return (i / b + j / b + k / b) % 2 ? jump : 1.0; };
    ptr.assign(1, 0); col.clear(); val.clear();
    const int d[6][3] = {{0,0,-1}, {0,-1,0}, {-1,0,0}, {1,0,0}, {0,1,0}, {0,0,1}};

    for(int k = 0, idx = 0; k < n; ++k) for(int j = 0; j < n; ++j) for(int i = 0; i < n; ++i, ++idx) {
        const double c = K(i, j, k);
        double dia = 0;
        std::vector<std::pair<ptrdiff_t, double>> row;
        for(auto &s : d) {
            const int ii = i + s[0], jj = j + s[1], kk = k + s[2];
            if (ii < 0 || jj < 0 || kk < 0 || ii >= n || jj >= n || kk >= n) {
                dia += 2 * c;
            } else {
                const double h = 2 * c * K(ii, jj, kk) / (c + K(ii, jj, kk));
                row.push_back(std::make_pair((kk * n + jj) * n + ii, -h));
                dia += h;
            }
        }
        row.push_back(std::make_pair(idx, dia));
        std::sort(row.begin(), row.end());
        for(auto &r : row) { col.push_back(r.first); val.push_back(r.second); }
        ptr.push_back(col.size());
    }
    return n * n * n;
}

// The error propagation polynomial of the smoother at the points t.
std::vector<double> polynomial(const std::vector<double> &t, Smoother::params prm) {
    ptrdiff_t n = t.size();
    std::vector<ptrdiff_t> ptr(n + 1), col(n);
    for(ptrdiff_t i = 0; i < n; ++i) { ptr[i+1] = i + 1; col[i] = i; }

    amgcl::backend::crs<double> A(std::tie(n, ptr, col, t));
    Smoother S(A, prm, Backend::params());

    amgcl::backend::numa_vector<double> b(n), x(n), tmp(n);
    for(ptrdiff_t i = 0; i < n; ++i) { b[i] = 0; x[i] = 1; }
    S.apply_pre(A, b, x, tmp);
    return std::vector<double>(x.data(), x.data() + n);
}

// Maximum of t p^2 / (1 - p^2), which defines the bound for the V-cycle.
double quality(const std::vector<double> &t, const std::vector<double> &p) {
    double m = 0;
    for(size_t i = 0; i < t.size(); ++i) {
        BOOST_REQUIRE(std::abs(p[i]) < 1);
        m = std::max(m, t[i] * p[i] * p[i] / (1 - p[i] * p[i]));
    }
    return m;
}

} // namespace

BOOST_AUTO_TEST_SUITE( test_chebyshev )

BOOST_AUTO_TEST_CASE(optimal_coefficients)
{
    const double pi = 3.14159265358979323846;

    // The largest eigenvalue is found exactly for a diagonal matrix.
    std::vector<double> t(20000);
    for(size_t i = 0; i < t.size(); ++i) {
        const double s = std::sin(0.5 * pi * (i + 1) / t.size());
        t[i] = s * s;
    }

    for(unsigned k = 1; k <= 8; ++k) {
        Smoother::params prm;
        prm.degree = k;

        prm.kind = 4;
        const double c4 = quality(t, polynomial(t, prm));
        prm.optimal = true;
        const double o4 = quality(t, polynomial(t, prm));

        prm.kind = 1;
        const double o1 = quality(t, polynomial(t, prm));

        // Exact value for the fourth kind, and the estimate given by Lottes
        // for the optimized one.
        BOOST_CHECK_CLOSE(c4, 1 / (4.0 / 3 * k * (k + 1)), 0.1);
        BOOST_CHECK_CLOSE(o4, 1 / (4 / (pi * pi) * (2 * k + 1) * (2 * k + 1) - 2.0 / 3), 1.5);
        BOOST_CHECK_LT(o4, c4);
        BOOST_CHECK_LE(o4, o1 * (1 + 1e-6));

        // Any other interval is worse for the first kind.
        const float a = amgcl::relaxation::detail::optimal_chebyshev::lower(k);
        prm.optimal = false;
        for(float f : {0.9f, 1.1f}) {
            prm.lower = f * a;
            BOOST_CHECK_LT(o1, quality(t, polynomial(t, prm)));
        }
    }

    // Values given by D'Ambra et al.
    BOOST_CHECK_CLOSE(amgcl::relaxation::detail::optimal_chebyshev::lower(1), 1.0 / 3, 1e-8);
    BOOST_CHECK_CLOSE(amgcl::relaxation::detail::optimal_chebyshev::lower(4), 0.0820780660, 1e-6);

    Smoother::params prm;
    prm.kind = 4;
    prm.optimal = true;
    for(unsigned k : {0u, 9u}) {
        prm.degree = k;
        BOOST_CHECK_THROW(polynomial(t, prm), std::runtime_error);
    }
}

BOOST_AUTO_TEST_CASE(l1_bound)
{
    std::vector<ptrdiff_t> ptr, col;
    std::vector<double> val;
    ptrdiff_t n = jump_problem(12, 3, 1e4, ptr, col, val);
    amgcl::backend::crs<double> A(std::tie(n, ptr, col, val));

    auto M = amgcl::relaxation::l1_diagonal(A);
    for(ptrdiff_t i = 0; i < n; ++i) {
        double s = 0;
        for(ptrdiff_t j = ptr[i]; j < ptr[i+1]; ++j) s += std::abs(val[j]);
        BOOST_REQUIRE_CLOSE(1 / s, (*M)[i], 1e-10);
        for(ptrdiff_t j = ptr[i]; j < ptr[i+1]; ++j) A.val[j] = (*M)[i] * val[j];
    }
    BOOST_CHECK_LE(amgcl::backend::spectral_radius<false>(A, 50), 1 + 1e-12);

    // Zero, negative, and block values.
    using amgcl::relaxation::detail::l1_value;
    BOOST_CHECK_EQUAL(l1_value(0.0, 0.0), 1.0);
    BOOST_CHECK_EQUAL(l1_value(0.0, 2.0), 2.0);
    BOOST_CHECK_EQUAL(l1_value(-1.0, 2.0), -3.0);

    typedef amgcl::static_matrix<double, 2, 2> block;
    block a = {{3, 1, 1, 2}};
    block b = l1_value(a, 1.5);
    BOOST_CHECK_EQUAL(b(0,0), 4.5);
    BOOST_CHECK_EQUAL(b(0,1), 1);
    BOOST_CHECK_EQUAL(b(1,1), 3.5);
    BOOST_CHECK_EQUAL(l1_value(-1.0 * a, 1.5)(0,0), -4.5);
}

// The l1 scaling does not depend on the size of the coefficients.
BOOST_AUTO_TEST_CASE(jumping_coefficients)
{
    typedef amgcl::backend::builtin_sell<double> Sell;
    typedef amgcl::make_solver<
        amgcl::amg<Backend, amgcl::coarsening::smoothed_aggregation, amgcl::relaxation::chebyshev>,
        amgcl::solver::cg<Backend>
        > Solver;
    typedef amgcl::make_solver<
        amgcl::amg<Sell, amgcl::coarsening::smoothed_aggregation, amgcl::relaxation::chebyshev>,
        amgcl::solver::cg<Sell>
        > SellSolver;

    std::vector<ptrdiff_t> ptr, col;
    std::vector<double> val;
    ptrdiff_t n = jump_problem(24, 4, 1e4, ptr, col, val);
    auto A = std::tie(n, ptr, col, val);
    std::vector<double> f(n, 1.0);

    size_t prev = 100;
    for(unsigned degree : {1, 2, 4, 6}) {
        for(int kind : {1, 4}) {
            Solver::params prm;
            prm.precond.relax.degree  = degree;
            prm.precond.relax.kind    = kind;
            prm.precond.relax.optimal = true;
            prm.precond.relax.l1      = true;

            Solver S(A, prm);
            std::vector<double> x(n, 0.0);
            size_t iters; double error;
            std::tie(iters, error) = S(f, x);
            BOOST_TEST_MESSAGE("degree " << degree << " kind " << kind << ": " << iters);

            BOOST_CHECK_SMALL(error, 1e-8);
            BOOST_CHECK_LE(iters, prev + 1);
            BOOST_CHECK_LE(iters, degree == 1 ? 15 : 12);
            prev = iters;

            SellSolver::params sprm;
            sprm.precond.relax.degree  = degree;
            sprm.precond.relax.kind    = kind;
            sprm.precond.relax.optimal = true;
            sprm.precond.relax.l1      = true;
            SellSolver T(A, sprm);
            std::fill(x.begin(), x.end(), 0.0);
            BOOST_CHECK_LE(std::abs(int(iters) - int(std::get<0>(T(f, x)))), 1);
        }
    }
}

BOOST_AUTO_TEST_CASE(block_values)
{
    typedef amgcl::static_matrix<double, 2, 2> block;
    typedef amgcl::static_matrix<double, 2, 1> rhs_type;
    typedef amgcl::backend::builtin<block> BBackend;
    typedef amgcl::make_solver<
        amgcl::amg<BBackend, amgcl::coarsening::smoothed_aggregation, amgcl::relaxation::chebyshev>,
        amgcl::solver::cg<BBackend>
        > Solver;

    std::vector<ptrdiff_t> ptr, col;
    std::vector<double> val;
    ptrdiff_t n = jump_problem(16, 4, 1e2, ptr, col, val);
    std::vector<block> bval(val.size());
    for(size_t i = 0; i < val.size(); ++i) {
        bval[i](0,0) = val[i];
        bval[i](1,1) = 3 * val[i];
        bval[i](0,1) = bval[i](1,0) = 0.5 * val[i];
    }

    for(int kind : {1, 4}) {
        Solver::params prm;
        prm.precond.relax.degree  = 3;
        prm.precond.relax.kind    = kind;
        prm.precond.relax.optimal = true;
        prm.precond.relax.l1      = true;

        Solver S(std::tie(n, ptr, col, bval), prm);
        std::vector<rhs_type> f(n, amgcl::math::constant<rhs_type>(1.0)), x(n, amgcl::math::zero<rhs_type>());
        size_t iters; double error;
        std::tie(iters, error) = S(f, x);
        BOOST_TEST_MESSAGE("blocks, kind " << kind << ": " << iters);
        BOOST_CHECK_SMALL(error, 1e-8);
        BOOST_CHECK_LE(iters, 12);
    }
}

BOOST_AUTO_TEST_SUITE_END()
