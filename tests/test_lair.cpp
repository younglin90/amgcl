#define BOOST_TEST_MODULE TestLAIR
#include <boost/test/unit_test.hpp>
#include <boost/property_tree/ptree.hpp>

#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <vector>

#ifdef _OPENMP
#  include <omp.h>
#endif

#include <amgcl/backend/builtin.hpp>
#include <amgcl/backend/builtin_sell.hpp>
#include <amgcl/value_type/static_matrix.hpp>
#include <amgcl/value_type/complex.hpp>
#include <amgcl/adapter/crs_tuple.hpp>
#include <amgcl/make_solver.hpp>
#include <amgcl/amg.hpp>
#include <amgcl/coarsening/lair.hpp>
#include <amgcl/coarsening/runtime.hpp>
#include <amgcl/relaxation/damped_jacobi.hpp>
#include <amgcl/relaxation/fc_jacobi.hpp>
#include <amgcl/relaxation/runtime.hpp>
#include <amgcl/relaxation/as_preconditioner.hpp>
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

// Some of the fine points with the worst rows of A_FF become coarse.
BOOST_AUTO_TEST_CASE(dominance)
{
    typedef amgcl::backend::builtin<double> Backend;

    // Break the regular structure of the grid.
    problem<double> p(60, 1e-2, 1.0);
    for(ptrdiff_t i = 0; i < p.n; ++i)
        for(ptrdiff_t j = p.ptr[i]; j < p.ptr[i+1]; ++j)
            if (p.col[j] != i) p.val[j] *= 1 + 0.5 * std::sin(1.7 * j);

    auto T = p.matrix();
    amgcl::backend::crs<double> A(T);

    auto ratio = [&](const std::vector<char> &cf, ptrdiff_t i) {
        double dia = 0, off = 0;
        for(ptrdiff_t j = p.ptr[i]; j < p.ptr[i+1]; ++j) {
            if (p.col[j] == i) dia = p.val[j];
            else if (cf[p.col[j]] == 'F') off += std::abs(p.val[j]);
        }
        return off / dia;
    };

    amgcl::coarsening::lair<Backend>::params prm;
    amgcl::coarsening::lair<Backend> C0(prm);
    C0.transfer_operators(A);
    const std::vector<char> a = *C0.splitting();

    prm.dominance = 0.1f;
    amgcl::coarsening::lair<Backend> C1(prm);
    C1.transfer_operators(A);
    const std::vector<char> b = *C1.splitting();

    ptrdiff_t fine = 0, moved = 0;
    double least = std::numeric_limits<double>::max(), most = 0;
    for(ptrdiff_t i = 0; i < p.n; ++i) {
        if (a[i] == 'C') {
            BOOST_CHECK_EQUAL(b[i], 'C');
            continue;
        }

        ++fine;
        if (b[i] == 'C') {
            ++moved;
            least = std::min(least, ratio(a, i));
        } else {
            most = std::max(most, ratio(a, i));
        }
    }

    BOOST_CHECK_GT(moved, fine / 20);
    BOOST_CHECK_LE(moved, fine / 10);
    BOOST_CHECK_LE(most, least);

    prm.dominance = 1;
    BOOST_CHECK_THROW(amgcl::coarsening::lair<Backend> C2(prm), std::runtime_error);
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
    prm.put("dominance", 0.05);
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

//---------------------------------------------------------------------------
// F-F-C relaxation and removal of the small entries
//---------------------------------------------------------------------------
namespace {

template <class Backend>
struct reduction {
    typedef amgcl::amg<Backend, amgcl::coarsening::lair, amgcl::relaxation::fc_jacobi> AMG;
    typedef amgcl::make_solver<AMG, amgcl::solver::bicgstab<Backend>> Solver;

    static typename AMG::params params() {
        typename AMG::params prm;
        prm.coarse_enough = 100;
        prm.npre = 0;
        prm.allow_rebuild = true;
        prm.coarsening.drop_r = 0.05f;
        prm.coarsening.drop_a = 0.01f;
        return prm;
    }
};

// The matrices have another type than the ones used for the setup, so that the
// relaxation is not able to visit the selected rows only.
struct other_matrix : amgcl::backend::builtin<double, int, int> {
    typedef amgcl::backend::builtin<double, int, int> Base;
    typedef ptrdiff_t col_type;
    typedef ptrdiff_t ptr_type;
    typedef amgcl::backend::crs<double, col_type, ptr_type> build_matrix;

    static std::shared_ptr<matrix> copy_matrix(std::shared_ptr<build_matrix> A, const params&) {
        return std::make_shared<matrix>(*A);
    }

    static std::shared_ptr<direct_solver> create_solver(std::shared_ptr<build_matrix> A, const params&) {
        return std::make_shared<direct_solver>(*A);
    }
};

template <class V>
std::vector<typename amgcl::math::rhs_of<V>::type> some_rhs(ptrdiff_t n) {
    typedef typename amgcl::math::rhs_of<V>::type rhs_type;
    std::vector<rhs_type> f(n);
    for(ptrdiff_t i = 0; i < n; ++i)
        f[i] = amgcl::math::constant<rhs_type>(1 + std::sin(0.1 * i));
    return f;
}

template <class Backend, class AMG>
typename Backend::vector apply(const AMG &P, ptrdiff_t n) {
    typename Backend::vector f(some_rhs<typename Backend::value_type>(n)), x(n);
    P.apply(f, x);
    return x;
}

template <class Vector>
double difference(const Vector &x, const Vector &y) {
    double norm = 0, diff = 0;
    for(size_t i = 0; i < x.size(); ++i) {
        norm = std::max<double>(norm, amgcl::math::norm(x[i]));
        diff = std::max<double>(diff, amgcl::math::norm(x[i] - y[i]));
    }
    BOOST_REQUIRE_GT(norm, 0);
    return diff / norm;
}

template <class V>
size_t solve_reduction(const problem<V> &p, float drop_r, float drop_a) {
    typedef amgcl::backend::builtin<V> Backend;
    typedef typename amgcl::math::rhs_of<V>::type rhs_type;

    typename reduction<Backend>::Solver::params prm;
    prm.precond = reduction<Backend>::params();
    prm.precond.coarsening.drop_r = drop_r;
    prm.precond.coarsening.drop_a = drop_a;

    typename reduction<Backend>::Solver S(p.matrix(), prm);

    size_t iters = 0;
    for(int pass = 0; pass < 2; ++pass) {
        std::vector<rhs_type> f = some_rhs<V>(p.n), r(p.n);
        std::vector<rhs_type> x(p.n, amgcl::math::zero<rhs_type>());

        size_t i;
        double error;
        std::tie(i, error) = S(f, x);

        amgcl::backend::residual(f, S.system_matrix(), x, r);
        BOOST_CHECK_SMALL(error, 1e-8);
        BOOST_CHECK_SMALL(
                std::sqrt(std::abs(
                        amgcl::backend::inner_product(r, r) /
                        amgcl::backend::inner_product(f, f))), 1e-7);

        // The convergence should be the same after the rebuild.
        if (pass) BOOST_CHECK_EQUAL(i, iters);
        iters = i;
        S.precond().rebuild(p.matrix());
    }
    return iters;
}

} // namespace

BOOST_AUTO_TEST_CASE(fc_relaxation)
{
    for(double eps : {1e-2, 1e-4, 1e-8}) {
        problem<double> p(100, eps, 1.0);
        size_t i0 = solve(p, 1, false);
        size_t i1 = solve_reduction(p, 0, 0);
        size_t i2 = solve_reduction(p, 0.05f, 0.01f);

        BOOST_TEST_MESSAGE("eps = " << eps << ": " << i0 << " " << i1 << " " << i2);

        BOOST_CHECK_LE(i1, i0);
        BOOST_CHECK_LE(i2, i0);
    }
}

BOOST_AUTO_TEST_CASE(fc_relaxation_value_types)
{
    typedef amgcl::static_matrix<double, 2, 2> Block;
    Block one = amgcl::math::identity<Block>();
    one(0,1) = 0.2; one(1,0) = -0.1;

    BOOST_CHECK_LE(solve_reduction(problem<Block>(60, 1e-4, one), 0.05f, 0.01f), 20);
    BOOST_CHECK_LE(solve_reduction(problem<std::complex<double>>(
                    60, 1e-4, std::complex<double>(1.0, 0.5)), 0.05f, 0.01f), 20);
}

// Reference implementation of a sweep for the single level.
BOOST_AUTO_TEST_CASE(fc_sweeps)
{
    typedef amgcl::static_matrix<double, 2, 2> Block;
    typedef amgcl::math::rhs_of<Block>::type   Rhs;
    typedef amgcl::backend::builtin<Block>     Backend;
    typedef amgcl::relaxation::fc_jacobi<Backend> Relax;

    Block one = amgcl::math::identity<Block>();
    one(0,1) = 0.2; one(1,0) = -0.1;
    problem<Block> p(13, 1e-2, one);
    auto T = p.matrix();
    Backend::matrix A(T);

    std::vector<char> cf(p.n);
    for(ptrdiff_t i = 0; i < p.n; ++i) cf[i] = i % 3 ? 'F' : 'C';

    Relax::params prm;
    prm.damping = 0.9;
    Relax S(A, prm, Backend::params()), S0(A, prm, Backend::params());
    S.set_splitting(&cf, Backend::params());

    Relax S1(A, prm, Backend::params());
    S1.copy_splitting(S,  Backend::params());

    std::vector<Rhs> f = some_rhs<Block>(p.n);

    auto check = [&](const std::string &order, const Backend::vector &y) {
        std::vector<Rhs> x = f, r(p.n);
        for(char c : order) {
            amgcl::backend::residual(f, A, x, r);
            for(ptrdiff_t i = 0; i < p.n; ++i)
                if (c == 'A' || c == cf[i])
                    x[i] += 0.9 * amgcl::math::inverse(A.val[A.ptr[i] + (i >= 13) + (i % 13 > 0)]) * r[i];
        }
        BOOST_CHECK_SMALL(difference(Backend::vector(x), y), 1e-12);
    };

    const Backend::vector F(f);
    Backend::vector tmp(p.n);
    { Backend::vector x(f); S.apply_post(A, F, x, tmp);  check("FFC", x); }
    { Backend::vector x(f); S.apply_pre(A, F, x, tmp);   check("CFF", x); }
    { Backend::vector x(f); S1.apply_post(A, F, x, tmp); check("FFC", x); }

    // Without the splitting.
    { Backend::vector x(f); S0.apply_post(A, F, x, tmp); check("AA", x); }

    // Vectors with scalar values.
    {
        std::vector<double> b(2 * p.n), x(2 * p.n), t(2 * p.n);
        for(ptrdiff_t i = 0; i < 2 * p.n; ++i) b[i] = x[i] = f[i / 2](i % 2);
        S.apply_post(A, b, x, t);

        Backend::vector y(p.n);
        for(ptrdiff_t i = 0; i < 2 * p.n; ++i) y[i / 2](i % 2) = x[i];
        check("FFC", y);
    }
}

// The version for the backends without the access to the matrix rows.
BOOST_AUTO_TEST_CASE(fc_masks)
{
    typedef amgcl::backend::builtin<double> Backend;
    problem<double> p(60, 1e-4, 1.0), q(60, 2e-4, 1.0);

    reduction<Backend>::AMG      a(p.matrix(), reduction<Backend>::params());
    reduction<other_matrix>::AMG::params prm;
    prm.coarse_enough = 100;
    prm.npre = 0;
    prm.allow_rebuild = true;
    prm.coarsening.drop_r = 0.05f;
    prm.coarsening.drop_a = 0.01f;
    reduction<other_matrix>::AMG b(p.matrix(), prm);

    BOOST_CHECK_SMALL(difference(
                apply<Backend>(a, p.n), apply<other_matrix>(b, p.n)), 1e-12);

    a.rebuild(q.matrix());
    b.rebuild(q.matrix());
    BOOST_CHECK_SMALL(difference(
                apply<Backend>(a, p.n), apply<other_matrix>(b, p.n)), 1e-12);
}

BOOST_AUTO_TEST_CASE(fc_sell)
{
    typedef amgcl::backend::builtin<double>      Backend;
    typedef amgcl::backend::builtin_sell<double> SELL;
    problem<double> p(60, 1e-4, 1.0);

    reduction<Backend>::AMG a(p.matrix(), reduction<Backend>::params());
    reduction<SELL>::AMG    b(p.matrix(), reduction<SELL>::params());

    for(int pass = 0; pass < 2; ++pass) {
        BOOST_CHECK_SMALL(difference(
                    apply<Backend>(a, p.n), apply<SELL>(b, p.n)), 1e-12);
        a.rebuild(p.matrix());
        b.rebuild(p.matrix());
    }
}

// The zero initial guess allows to skip the residual when npre = 0.
BOOST_AUTO_TEST_CASE(zero_guess)
{
    typedef amgcl::backend::builtin<double> Backend;
    problem<double> p(60, 1e-4, 1.0);

    for(unsigned ncycle : {1, 2}) {
        auto prm = reduction<Backend>::params();
        prm.ncycle = ncycle;
        reduction<Backend>::AMG P(p.matrix(), prm);

        std::vector<double> f = some_rhs<double>(p.n);
        Backend::vector F(f), x(p.n), y(p.n), z(p.n);

        P.apply(F, x);

        amgcl::backend::clear(y);
        P.cycle(F, y);
        BOOST_CHECK_EQUAL(difference(x, y), 0);

        // The type of the right-hand side differs from the one of the backend.
        P.apply(f, z);
        BOOST_CHECK_EQUAL(difference(x, z), 0);
    }
}

BOOST_AUTO_TEST_CASE(drop_tolerances)
{
    typedef amgcl::static_matrix<double, 2, 2> Block;
    typedef amgcl::backend::builtin<Block> Backend;
    typedef amgcl::coarsening::lair<Backend> Coarsening;

    Block one = amgcl::math::identity<Block>();
    one(0,1) = 0.2; one(1,0) = -0.1;
    problem<Block> p(40, 1e-2, one);
    auto T = p.matrix();
    amgcl::backend::crs<Block> A(T);

    Coarsening::params prm;
    Coarsening C(prm);
    std::shared_ptr<Backend::matrix> P, R, Pd, Rd;
    std::tie(P, R) = C.transfer_operators(A);
    auto Ac = C.coarse_operator(A, *P, *R);

    prm.drop_r = 0.2f;
    prm.drop_a = 0.05f;
    Coarsening D(prm);
    std::tie(Pd, Rd) = D.transfer_operators(A);
    auto Ad = D.coarse_operator(A, *P, *R);

    BOOST_REQUIRE(C.splitting() && D.splitting());
    BOOST_REQUIRE_EQUAL(D.splitting()->size(), A.nrows);
    BOOST_CHECK(*C.splitting() == *D.splitting());
    BOOST_CHECK_EQUAL(std::count(D.splitting()->begin(), D.splitting()->end(), 'C'), P->ncols);

    // The interpolation does not change.
    BOOST_CHECK_EQUAL(P->nnz, Pd->nnz);
    BOOST_CHECK_LT(Rd->nnz, R->nnz);
    BOOST_CHECK_LT(Ad->nnz, Ac->nnz);

    auto check = [](const Backend::matrix &M, const Backend::matrix &N, double tol, bool lump,
            const std::vector<char> *cf)
    {
        BOOST_REQUIRE_EQUAL(M.nrows, N.nrows);
        BOOST_REQUIRE_EQUAL(M.ncols, N.ncols);
        size_t bad = 0;
        double worst = 0;
        for(ptrdiff_t i = 0; i < static_cast<ptrdiff_t>(M.nrows); ++i) {
            double m = 0;
            Block sum = amgcl::math::zero<Block>();
            for(ptrdiff_t j = M.ptr[i]; j < M.ptr[i+1]; ++j) {
                m = std::max(m, amgcl::math::norm(M.val[j]));
                sum += M.val[j];
            }
            ptrdiff_t k = N.ptr[i];
            for(ptrdiff_t j = M.ptr[i]; j < M.ptr[i+1]; ++j) {
                const bool kept = k < N.ptr[i+1] && N.col[k] == M.col[j];
                const double v = amgcl::math::norm(M.val[j]);
                const bool anchor = cf ? (*cf)[M.col[j]] == 'C' : M.col[j] == i;
                if (kept) {
                    sum -= N.val[k];
                    if (!anchor && v < 0.999 * tol * m) ++bad;
                    if (!(lump && anchor) && amgcl::math::norm(static_cast<Block>(N.val[k] - M.val[j])) > 0) ++bad;
                    ++k;
                } else if (anchor || v > 1.001 * tol * m) {
                    ++bad;
                }
            }
            if (k != N.ptr[i+1]) ++bad;
            if (lump) worst = std::max(worst, amgcl::math::norm(sum) / m);
        }
        BOOST_CHECK_EQUAL(bad, 0);
        BOOST_CHECK_SMALL(worst, 1e-12);
    };

    amgcl::backend::sort_rows(*Ac);
    amgcl::backend::sort_rows(*Ad);
    check(*Ac, *Ad, 0.05, true, nullptr);
    check(*R, *Rd, 0.2, false, D.splitting());

    // The set of the removed entries is kept, unless they become large.
    prm.drop_a = 0.01f;
    Coarsening E(prm);
    amgcl::coarsening::detail::galerkin_workspace<Backend::matrix> w;
    auto A1 = E.coarse_operator(A, *P, *R, w);
    check(*Ac, *A1, 0.01, true, nullptr);
    const size_t nnz = A1->nnz;
    const Backend::matrix *data = A1.get();
    A1.reset();

    problem<Block> q(40, 0.9e-2, one);
    auto Q = q.matrix();
    A1 = E.coarse_operator(amgcl::backend::crs<Block>(Q), *P, *R, w);
    BOOST_CHECK_EQUAL(A1->nnz, nnz);
    BOOST_CHECK_EQUAL(A1.get(), data);

    // The matrix is still used by someone, and so can not be updated in place.
    amgcl::backend::crs<Block> saved(*A1);
    auto A2 = A1, A3 = E.coarse_operator(A, *P, *R, w);
    BOOST_CHECK(A3.get() != data);
    BOOST_CHECK(std::equal(saved.val, saved.val + saved.nnz, A2->val,
                [](const Block &a, const Block &b) { return amgcl::math::norm(static_cast<Block>(a - b)) == 0; }));

    // Entirely different values of the same sparsity pattern.
    problem<Block> t(40, 1e-2, one);
    for(ptrdiff_t i = 0; i < t.n; ++i)
        for(ptrdiff_t j = t.ptr[i]; j < t.ptr[i+1]; ++j)
            if (t.col[j] != i) t.val[j] *= std::pow(10.0, 2 * std::sin(1.0 * j));
    A2.reset(); A3.reset(); A1.reset();
    auto TT = t.matrix();
    amgcl::backend::crs<Block> At(TT);
    A1 = E.coarse_operator(At, *P, *R, w);
    auto Bc = C.coarse_operator(At, *P, *R);
    amgcl::backend::sort_rows(*Bc);
    check(*Bc, *A1, 0.01, true, nullptr);
}

namespace {

// Largest difference between the matrices, relative to the largest value.
// Returns 1 when the patterns are not the same.
template <class Matrix>
double matrix_difference(Matrix A, Matrix B) {
    if (A.nrows != B.nrows || A.ncols != B.ncols || A.nnz != B.nnz) return 1;
    amgcl::backend::sort_rows(A);
    amgcl::backend::sort_rows(B);
    if (!std::equal(A.ptr, A.ptr + A.nrows + 1, B.ptr) || !std::equal(A.col, A.col + A.nnz, B.col)) return 1;

    double norm = 0, diff = 0;
    for(size_t j = 0; j < A.nnz; ++j) {
        typename Matrix::value_type d = A.val[j];
        d -= B.val[j];
        norm = std::max<double>(norm, amgcl::math::norm(A.val[j]));
        diff = std::max<double>(diff, amgcl::math::norm(d));
    }
    return diff / norm;
}

// The product and the removal of the small entries are done in one pass over the
// rows of the coarse matrix, and A P is not computed for the interpolation from
// a single point. The result should be the same as with the separate steps.
template <class V>
void single_pass(const V &one, double tol) {
    typedef amgcl::backend::builtin<V>            Backend;
    typedef typename Backend::matrix              Matrix;
    typedef amgcl::coarsening::lair<Backend>      Coarsening;
    typedef amgcl::coarsening::detail::galerkin_workspace<Matrix> Workspace;

    for(bool one_point : {true, false}) for(float drop_a : {0.0f, 0.01f, 0.1f}) {
        problem<V> p(40, 1e-2, one), q(40, 0.99e-2, one);
        auto Tp = p.matrix(), Tq = q.matrix();
        Matrix A(Tp), B(Tq);

        typename Coarsening::params prm;
        prm.one_point = one_point;
        prm.drop_r = 0.05f;
        prm.drop_a = drop_a;
        Coarsening C(prm);

        auto T = C.transfer_operators(A);
        const Matrix &P = *std::get<0>(T), &R = *std::get<1>(T);

        std::unique_ptr<int[]> c;
        BOOST_CHECK_EQUAL(amgcl::coarsening::detail::selected_points(P, c), one_point);

        auto reference = [&](const Matrix &M) {
            auto Mc = amgcl::backend::product(R, *amgcl::backend::product(M, P));
            return drop_a > 0 ? amgcl::coarsening::detail::lump_small(*Mc, drop_a) : Mc;
        };

        BOOST_CHECK_SMALL(matrix_difference(*C.coarse_operator(A, P, R), *reference(A)), tol);

        Workspace w;
        auto Ac = C.coarse_operator(A, P, R, w);
        BOOST_CHECK_SMALL(matrix_difference(*Ac, *reference(A)), tol);
        const Matrix *data = Ac.get();
        const size_t nnz = Ac->nnz;
        Ac.reset();

        // The memory and the pattern are used again, and the row sums are right.
        Ac = C.coarse_operator(B, P, R, w);
        BOOST_CHECK_EQUAL(Ac.get(), data);
        BOOST_CHECK_EQUAL(Ac->nnz, nnz);

        auto full = amgcl::backend::product(R, *amgcl::backend::product(B, P));
        typedef typename amgcl::math::rhs_of<V>::type rhs_type;
        std::vector<rhs_type> x(P.ncols, amgcl::math::constant<rhs_type>(1)), y(P.ncols), z(P.ncols);
        amgcl::backend::spmv(1.0, *full, x, 0.0, y);
        amgcl::backend::spmv(1.0, *Ac,   x, 0.0, z);
        BOOST_CHECK_SMALL(difference(y, z), 100 * tol);
        Ac.reset();

        // The matrix that is used by someone else is not changed.
        auto A1 = C.coarse_operator(A, P, R, w), user = A1;
        Matrix saved(*A1);
        auto A2 = C.coarse_operator(B, P, R, w);
        BOOST_CHECK(A1.get() != A2.get());
        BOOST_CHECK_EQUAL(matrix_difference(saved, *A1), 0);
        A1.reset(); A2.reset(); user.reset();

        // The pattern is selected again when a removed entry becomes large.
        for(ptrdiff_t j = 0; j < static_cast<ptrdiff_t>(B.nnz); ++j)
            B.val[j] = static_cast<typename amgcl::math::scalar_of<V>::type>(
                    std::pow(10.0, 2 * std::sin(1.0 * j))) * B.val[j];
        Ac = C.coarse_operator(B, P, R, w);
        if (Ac->nnz != nnz || !(drop_a > 0))
            BOOST_CHECK_SMALL(matrix_difference(*Ac, *reference(B)), tol);
    }
}

} // namespace

BOOST_AUTO_TEST_CASE(single_pass_product)
{
    typedef amgcl::static_matrix<double, 2, 2> Block;
    Block one = amgcl::math::identity<Block>();
    one(0,1) = 0.2; one(1,0) = -0.1;

    single_pass<double>(1.0, 1e-13);
    single_pass<float>(1.0f, 1e-5);
    single_pass<std::complex<double>>(std::complex<double>(1.0, 0.5), 1e-13);
    single_pass<Block>(one, 1e-13);
}

// A P that is not a selection of the coarse points.
BOOST_AUTO_TEST_CASE(scaled_interpolation)
{
    typedef amgcl::backend::builtin<double> Backend;
    problem<double> p(20, 1e-2, 1.0);
    auto T = p.matrix();
    Backend::matrix A(T);

    amgcl::coarsening::lair<Backend>::params prm;
    prm.one_point = true;
    amgcl::coarsening::lair<Backend> C(prm);
    auto PR = C.transfer_operators(A);
    Backend::matrix &P = *std::get<0>(PR), &R = *std::get<1>(PR);
    for(size_t j = 0; j < P.nnz; ++j) P.val[j] = 1 + 0.5 * std::sin(1.0 * j);

    BOOST_CHECK_SMALL(matrix_difference(*C.coarse_operator(A, P, R),
                *amgcl::backend::product(R, *amgcl::backend::product(A, P))), 1e-13);
}

// Neither of the new stages depends on the number of threads.
#ifdef _OPENMP
BOOST_AUTO_TEST_CASE(threads)
{
    typedef amgcl::backend::builtin<double> Backend;
    problem<double> p(100, 1e-3, 1.0);
    const int nt = omp_get_max_threads();

    omp_set_num_threads(1);
    reduction<Backend>::AMG a(p.matrix(), reduction<Backend>::params());
    Backend::vector x = apply<Backend>(a, p.n);

    omp_set_num_threads(4);
    reduction<Backend>::AMG b(p.matrix(), reduction<Backend>::params());
    Backend::vector y = apply<Backend>(b, p.n);

    omp_set_num_threads(nt);
    BOOST_CHECK_SMALL(difference(x, y), 1e-13);
}
#endif

BOOST_AUTO_TEST_CASE(fc_runtime)
{
    typedef amgcl::backend::builtin<double> Backend;
    typedef amgcl::amg<Backend,
            amgcl::runtime::coarsening::wrapper, amgcl::runtime::relaxation::wrapper> AMG;

    problem<double> p(60, 1e-4, 1.0), q(60, 2e-4, 1.0);

    boost::property_tree::ptree prm;
    prm.put("coarse_enough", 100);
    prm.put("npre", 0);
    prm.put("allow_rebuild", true);
    prm.put("coarsening.type", "lair");
    prm.put("coarsening.drop_r", 0.05f);
    prm.put("coarsening.drop_a", 0.01f);
    prm.put("relax.type", "fc_jacobi");

    AMG a(p.matrix(), prm);
    reduction<Backend>::AMG b(p.matrix(), reduction<Backend>::params());
    BOOST_CHECK_EQUAL(difference(apply<Backend>(a, p.n), apply<Backend>(b, p.n)), 0);

    a.rebuild(q.matrix());
    b.rebuild(q.matrix());
    BOOST_CHECK_EQUAL(difference(apply<Backend>(a, p.n), apply<Backend>(b, p.n)), 0);

    // Parameters are exported and imported.
    boost::property_tree::ptree e;
    b.prm.get(e);
    reduction<Backend>::AMG::params c(e);
    BOOST_CHECK_EQUAL(c.coarsening.drop_r, 0.05f);
    BOOST_CHECK_EQUAL(c.coarsening.drop_a, 0.01f);
    BOOST_CHECK_EQUAL(c.relax.f_sweeps, 2);
    BOOST_CHECK_EQUAL(c.relax.c_sweeps, 1);

    // The smoother instead of the direct solver.
    prm.put("direct_coarse", false);
    BOOST_CHECK_NO_THROW(apply<Backend>(AMG(p.matrix(), prm), p.n));

    // No splitting is available.
    prm.put("coarsening.type", "smoothed_aggregation");
    prm.get_child("coarsening").erase("drop_r");
    prm.get_child("coarsening").erase("drop_a");
    BOOST_CHECK_THROW(AMG(p.matrix(), prm), std::runtime_error);

    amgcl::relaxation::as_preconditioner<Backend, amgcl::relaxation::fc_jacobi> J(p.matrix());
    BOOST_CHECK_NO_THROW(apply<Backend>(J, p.n));

    boost::property_tree::ptree w;
    w.put("type", "lair");
    w.put("drop_a", 1.5);
    BOOST_CHECK_THROW(
            amgcl::runtime::coarsening::wrapper<Backend> D(w),
            std::runtime_error);
}

BOOST_AUTO_TEST_SUITE_END()
