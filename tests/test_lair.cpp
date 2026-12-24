#define BOOST_TEST_MODULE TestLAIR
#include <boost/test/unit_test.hpp>
#include <boost/property_tree/ptree.hpp>

#include <cmath>
#include <complex>
#include <vector>

#include <amgcl/backend/builtin.hpp>
#include <amgcl/value_type/static_matrix.hpp>
#include <amgcl/value_type/complex.hpp>
#include <amgcl/adapter/crs_tuple.hpp>
#include <amgcl/make_solver.hpp>
#include <amgcl/amg.hpp>
#include <amgcl/coarsening/lair.hpp>
#include <amgcl/coarsening/runtime.hpp>
#include <amgcl/relaxation/damped_jacobi.hpp>
#include <amgcl/solver/bicgstab.hpp>

namespace {

// Upwind scheme for the convection-diffusion in a recirculating flow.
template <class V>
struct problem {
    ptrdiff_t n;
    std::vector<ptrdiff_t> ptr, col;
    std::vector<V> val;

    problem(ptrdiff_t m, double eps, const V &one) : n(m * m), ptr(1, 0) {
        const double h = 1.0 / (m + 1);
        for(ptrdiff_t j = 0; j < m; ++j) {
            for(ptrdiff_t i = 0; i < m; ++i) {
                const double x = 2 * (i + 1) * h - 1, y = 2 * (j + 1) * h - 1;
                const double u = y * (1 - x * x) + 0.05, v = -x * (1 - y * y) + 0.05;
                const double d = eps / h;

                const double c[4] = {
                    d + std::max(v, 0.0), d + std::max(u, 0.0),
                    d + std::max(-u, 0.0), d + std::max(-v, 0.0)
                };
                const ptrdiff_t k = j * m + i;

                auto add = [&](bool inside, ptrdiff_t c, double v) {
                    if (inside) { col.push_back(c); val.push_back(v * one); }
                };

                add(j > 0,     k - m, -c[0]);
                add(i > 0,     k - 1, -c[1]);
                add(true,      k,     c[0] + c[1] + c[2] + c[3]);
                add(i + 1 < m, k + 1, -c[2]);
                add(j + 1 < m, k + m, -c[3]);
                ptr.push_back(col.size());
            }
        }
    }

    std::tuple<ptrdiff_t, std::vector<ptrdiff_t>, std::vector<ptrdiff_t>, std::vector<V>>
    matrix() const { return std::make_tuple(n, ptr, col, val); }
};

template <class V>
size_t solve(const problem<V> &p, unsigned degree, bool one_point) {
    typedef amgcl::backend::builtin<V> Backend;
    typedef typename amgcl::math::rhs_of<V>::type rhs_type;

    typedef amgcl::make_solver<
        amgcl::amg<Backend, amgcl::coarsening::lair, amgcl::relaxation::damped_jacobi>,
        amgcl::solver::bicgstab<Backend>
        > Solver;

    typename Solver::params prm;
    prm.precond.coarse_enough = 100;
    prm.precond.coarsening.degree = degree;
    prm.precond.coarsening.one_point = one_point;

    auto A = p.matrix();
    Solver S(A, prm);

    std::vector<rhs_type> f(p.n, amgcl::math::constant<rhs_type>(1.0));
    std::vector<rhs_type> x(p.n, amgcl::math::zero<rhs_type>()), r(p.n);

    size_t iters;
    double error;
    std::tie(iters, error) = S(f, x);

    amgcl::backend::residual(f, S.system_matrix(), x, r);
    BOOST_CHECK_SMALL(error, 1e-8);
    BOOST_CHECK_SMALL(
            std::sqrt(std::abs(
                    amgcl::backend::inner_product(r, r) /
                    amgcl::backend::inner_product(f, f))), 1e-7);

    // Rebuild with the same transfer operators.
    S.precond().rebuild(A);
    return iters;
}

} // namespace

BOOST_AUTO_TEST_SUITE( test_lair )

// The number of iterations should not depend on the Peclet number.
BOOST_AUTO_TEST_CASE(convection_diffusion)
{
    for(double eps : {1.0, 1e-2, 1e-4, 1e-8}) {
        problem<double> p(100, eps, 1.0);
        size_t i1 = solve(p, 1, false);
        size_t i2 = solve(p, 2, false);
        size_t i3 = solve(p, 1, true);

        BOOST_TEST_MESSAGE("eps = " << eps << ": " << i1 << " " << i2 << " " << i3);

        BOOST_CHECK_LE(i1, 25);
        BOOST_CHECK_LE(i2, 25);
        if (eps < 1e-3) BOOST_CHECK_LE(i3, 25);
    }
}

// Rows of R A should vanish at the F-points used by R.
BOOST_AUTO_TEST_CASE(ideal_restriction)
{
    typedef amgcl::static_matrix<double, 2, 2> Block;
    typedef amgcl::backend::builtin<Block> Backend;

    // Blocks do not commute with each other.
    Block one = amgcl::math::identity<Block>();
    problem<Block> p(20, 1e-2, one);
    for(size_t j = 0; j < p.val.size(); ++j) {
        p.val[j](0,1) += 0.3 * std::sin(1.0 * j);
        p.val[j](1,0) += 0.2 * std::cos(3.0 * j);
    }

    auto T = p.matrix();
    amgcl::backend::crs<Block> A(T);

    amgcl::coarsening::lair<Backend> C;
    auto PR = C.transfer_operators(A);
    auto &R = *std::get<1>(PR);
    auto RA = amgcl::backend::product(R, A);

    BOOST_REQUIRE_GT(R.nrows, 0);
    BOOST_REQUIRE_LT(R.nrows, A.nrows);

    double worst = 0;
    std::vector<ptrdiff_t> mark(A.nrows, -1);
    std::vector<char> coarse(A.nrows, 0);

    // C-points are the ones interpolated by the identity.
    auto &P = *std::get<0>(PR);
    for(size_t i = 0; i < A.nrows; ++i)
        coarse[i] = P.ptr[i+1] - P.ptr[i] == 1 &&
            amgcl::math::norm(static_cast<Block>(P.val[P.ptr[i]] - one)) == 0;

    size_t checked = 0;
    for(size_t i = 0; i < R.nrows; ++i) {
        for(ptrdiff_t j = R.ptr[i]; j < R.ptr[i+1]; ++j)
            if (!coarse[R.col[j]]) mark[R.col[j]] = i;
        for(ptrdiff_t j = RA->ptr[i]; j < RA->ptr[i+1]; ++j)
            if (mark[RA->col[j]] == static_cast<ptrdiff_t>(i)) {
                worst = std::max(worst, amgcl::math::norm(RA->val[j]));
                ++checked;
            }
    }

    BOOST_CHECK_GT(checked, R.nrows);
    BOOST_CHECK_SMALL(worst, 1e-12);
}

BOOST_AUTO_TEST_CASE(block_values)
{
    typedef amgcl::static_matrix<double, 2, 2> Block;
    Block one = amgcl::math::identity<Block>();
    one(0,1) = 0.2; one(1,0) = -0.1;

    problem<Block> p(60, 1e-4, one);
    BOOST_CHECK_LE(solve(p, 1, false), 25);
    BOOST_CHECK_LE(solve(p, 1, true), 25);
}

BOOST_AUTO_TEST_CASE(complex_values)
{
    problem<std::complex<double>> p(60, 1e-4, std::complex<double>(1.0, 0.5));
    size_t iters = solve(p, 1, false);
    BOOST_CHECK_LE(iters, 25);

    // Multiplication of the system by a complex constant does not change the
    // convergence. This also depends on the order of the arguments in the
    // inner products of the solver.
    problem<double> q(60, 1e-4, 1.0);
    size_t iters_real = solve(q, 1, false);
    BOOST_CHECK_LE(iters, iters_real + 1);
    BOOST_CHECK_LE(iters_real, iters + 1);
}

BOOST_AUTO_TEST_CASE(runtime)
{
    std::stringstream s("lair");
    amgcl::runtime::coarsening::type t;
    s >> t;
    BOOST_CHECK(t == amgcl::runtime::coarsening::lair);

    boost::property_tree::ptree prm;
    prm.put("type", t);
    prm.put("degree", 2);
    amgcl::runtime::coarsening::wrapper<amgcl::backend::builtin<double>> C(prm);

    problem<double> p(20, 1e-2, 1.0);
    auto T = p.matrix();
    amgcl::backend::crs<double> A(T);
    auto PR = C.transfer_operators(A);
    BOOST_CHECK_EQUAL(std::get<0>(PR)->ncols, std::get<1>(PR)->nrows);

    prm.put("type", t);
    prm.put("degree", 3);
    BOOST_CHECK_THROW(
            amgcl::runtime::coarsening::wrapper<amgcl::backend::builtin<double>> D(prm),
            std::runtime_error);
}

BOOST_AUTO_TEST_SUITE_END()
