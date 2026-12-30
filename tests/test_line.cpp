// Line relaxation and coarsening along the lines.
#define BOOST_TEST_MODULE TestLine
#include <boost/test/unit_test.hpp>

#include <algorithm>
#include <cmath>
#include <complex>
#include <memory>
#include <random>
#include <tuple>
#include <vector>

#ifdef _OPENMP
#  include <omp.h>
#endif

#include <boost/property_tree/ptree.hpp>

#include <amgcl/backend/builtin.hpp>
#include <amgcl/backend/builtin_sell.hpp>
#include <amgcl/value_type/complex.hpp>
#include <amgcl/value_type/static_matrix.hpp>
#include <amgcl/adapter/crs_tuple.hpp>
#include <amgcl/make_solver.hpp>
#include <amgcl/amg.hpp>
#include <amgcl/coarsening/line_aggregation.hpp>
#include <amgcl/coarsening/runtime.hpp>
#include <amgcl/preconditioner/runtime.hpp>
#include <amgcl/relaxation/ilu0.hpp>
#include <amgcl/relaxation/line.hpp>
#include <amgcl/relaxation/runtime.hpp>
#include <amgcl/solver/bicgstab.hpp>
#include <amgcl/solver/cg.hpp>
#include <amgcl/solver/runtime.hpp>

namespace {

using amgcl::coarsening::detail::matrix_lines;

template <class T>
struct problem {
    ptrdiff_t n;
    std::vector<ptrdiff_t> ptr, col;
    std::vector<T> val;

    problem() : n(0), ptr(1, 0) {}

    void add(ptrdiff_t c, const T &v) {
        col.push_back(c);
        val.push_back(v);
    }

    void close() {
        ptr.push_back(col.size());
        ++n;
    }

    std::shared_ptr< amgcl::backend::crs<T> > matrix() const {
        auto A = std::make_shared< amgcl::backend::crs<T> >(std::tie(n, ptr, col, val));
        amgcl::backend::sort_rows(*A);
        return A;
    }
};

template <class T> T scalar(double v) { return v * amgcl::math::identity<T>(); }

// Diffusion on m^3 cells. The height of the layers in the last dimension grows by
// the factor of exp(beta) from the wall to the top. The velocity is constant and
// is parallel to the wall.
template <class T = double>
problem<T> channel(ptrdiff_t m, double beta, double velocity = 0) {
    std::vector<double> z(m + 1), h(m);
    for(ptrdiff_t k = 0; k <= m; ++k)
        z[k] = beta > 0 ? std::expm1(beta * k / m) / std::expm1(beta) : 1.0 * k / m;
    for(ptrdiff_t k = 0; k < m; ++k) h[k] = z[k+1] - z[k];
    const double d = 1.0 / m;

    problem<T> p;
    for(ptrdiff_t k = 0, i = 0; k < m; ++k) {
        for(ptrdiff_t y = 0; y < m; ++y) {
            for(ptrdiff_t x = 0; x < m; ++x, ++i) {
                const double side = h[k];
                const double conv = velocity * d * h[k];
                const double down = d * d / (k     ? (h[k] + h[k-1]) / 2 : h[k] / 2);
                const double up   = d * d / (k+1<m ? (h[k] + h[k+1]) / 2 : h[k] / 2);

                if (k)         p.add(i - m * m, scalar<T>(-down));
                if (y)         p.add(i - m,     scalar<T>(-side));
                if (x)         p.add(i - 1,     scalar<T>(-side - conv));
                p.add(i, scalar<T>(4 * side + conv + down + up));
                if (x + 1 < m) p.add(i + 1,     scalar<T>(-side));
                if (y + 1 < m) p.add(i + m,     scalar<T>(-side));
                if (k + 1 < m) p.add(i + m * m, scalar<T>(-up));
                p.close();
            }
        }
    }
    return p;
}

template <class T>
double true_residual(const problem<T> &p, const std::vector<double> &f, const std::vector<double> &x) {
    double r = 0, b = 0;
    for(ptrdiff_t i = 0; i < p.n; ++i) {
        double s = f[i];
        for(ptrdiff_t j = p.ptr[i]; j < p.ptr[i+1]; ++j) s -= p.val[j] * x[p.col[j]];
        r += s * s;
        b += f[i] * f[i];
    }
    return std::sqrt(r / b);
}

boost::property_tree::ptree parameters(const char *coarsening, const char *relax, const char *solver) {
    boost::property_tree::ptree prm;
    prm.put("precond.coarsening.type", coarsening);
    prm.put("precond.relax.type", relax);
    prm.put("solver.type", solver);
    prm.put("solver.tol", 1e-8);
    prm.put("solver.maxiter", 200);
    return prm;
}

template <class PBackend, class SBackend>
size_t iterations(const problem<double> &p, const boost::property_tree::ptree &prm) {
    amgcl::make_solver<
        amgcl::runtime::preconditioner<PBackend>,
        amgcl::runtime::solver::wrapper<SBackend>
        > solve(std::tie(p.n, p.ptr, p.col, p.val), prm);

    std::vector<double> f(p.n, 1.0), x(p.n, 0.0);
    typename SBackend::matrix A(std::tie(p.n, p.ptr, p.col, p.val));

    size_t iters;
    double error;
    std::tie(iters, error) = solve(A, f, x);

    BOOST_CHECK_SMALL(true_residual(p, f, x), 2e-8);
    return iters;
}

} // namespace

BOOST_AUTO_TEST_SUITE( test_line )

BOOST_AUTO_TEST_CASE(test_lines_follow_columns)
{
    const ptrdiff_t m = 12;
    auto p = channel(m, 6);
    auto A = p.matrix();

    matrix_lines lines(*A, 2);

    // One line per column, starting at the wall.
    BOOST_REQUIRE_EQUAL(lines.count(), m * m);
    std::vector<int> seen(p.n, 0);

    for(size_t l = 0; l < lines.count(); ++l) {
        const ptrdiff_t beg = lines.ptr[l], end = lines.ptr[l+1];
        BOOST_CHECK_LT(lines.idx[beg], m * m);
        BOOST_CHECK_GE(end - beg, 2);

        for(ptrdiff_t k = beg; k < end; ++k) {
            const ptrdiff_t i = lines.idx[k];
            ++seen[i];
            if (k + 1 < end) {
                BOOST_CHECK_EQUAL(lines.idx[k+1], i + m * m);
                BOOST_CHECK_GE(lines.link[k], 2 * lines.side[k]);
            }
        }
    }
    BOOST_CHECK_EQUAL(*std::max_element(seen.begin(), seen.end()), 1);
}

BOOST_AUTO_TEST_CASE(test_no_lines_on_uniform_grid)
{
    auto A = channel(10, 0).matrix();

    // The elements next to the walls are the only ones that differ.
    matrix_lines lines(*A, 2);
    BOOST_CHECK_EQUAL(lines.idx.size(), 0);

    // The same operators as in the smoothed aggregation then.
    typedef amgcl::backend::builtin<double> B;
    auto P = std::get<0>(amgcl::coarsening::line_aggregation<B>().transfer_operators(*A));
    auto Q = std::get<0>(amgcl::coarsening::smoothed_aggregation<B>().transfer_operators(*A));

    BOOST_REQUIRE_EQUAL(P->nnz, Q->nnz);
    for(size_t j = 0; j < P->nnz; ++j) {
        BOOST_CHECK_EQUAL(P->col[j], Q->col[j]);
        BOOST_CHECK_EQUAL(P->val[j], Q->val[j]);
    }
}

BOOST_AUTO_TEST_CASE(test_closed_line)
{
    // Periodic one-dimensional problem.
    const ptrdiff_t n = 10;
    problem<double> p;
    for(ptrdiff_t i = 0; i < n; ++i) {
        p.add((i + n - 1) % n, -1);
        p.add(i, 2.1);
        p.add((i + 1) % n, -1);
        p.close();
    }
    matrix_lines lines(*p.matrix(), 2);
    BOOST_REQUIRE_EQUAL(lines.count(), 1);
    BOOST_CHECK_EQUAL(lines.idx.size(), n);

    std::vector<ptrdiff_t> idx = lines.idx;
    std::sort(idx.begin(), idx.end());
    for(ptrdiff_t i = 0; i < n; ++i) BOOST_CHECK_EQUAL(idx[i], i);
}

#ifdef _OPENMP
BOOST_AUTO_TEST_CASE(test_any_number_of_threads)
{
    auto A = channel(14, 5).matrix();
    typedef amgcl::backend::builtin<double> B;
    const int nt = omp_get_max_threads();

    omp_set_num_threads(1);
    matrix_lines a(*A, 2);
    auto P = std::get<0>(amgcl::coarsening::line_aggregation<B>().transfer_operators(*A));

    omp_set_num_threads(3);
    matrix_lines b(*A, 2);
    auto Q = std::get<0>(amgcl::coarsening::line_aggregation<B>().transfer_operators(*A));

    omp_set_num_threads(nt);

    BOOST_CHECK(a.ptr == b.ptr);
    BOOST_CHECK(a.idx == b.idx);
    BOOST_REQUIRE_EQUAL(P->nnz, Q->nnz);
    for(size_t j = 0; j < P->nnz; ++j) {
        BOOST_CHECK_EQUAL(P->col[j], Q->col[j]);
        BOOST_CHECK_EQUAL(P->val[j], Q->val[j]);
    }
}
#endif

// The relaxation is a direct solver for independent tridiagonal systems.
template <class T>
void exact_solution() {
    typedef amgcl::backend::builtin<T> B;
    typedef typename amgcl::math::rhs_of<T>::type rhs_type;

    std::mt19937 rng(1);
    std::uniform_real_distribution<double> rnd(0.5, 1);

    // More lines than there are in a group, with different lengths.
    problem<T> p;
    for(int l = 0; l < 41; ++l) {
        const int len = 2 + (l * 7) % 13;
        for(int k = 0; k < len; ++k) {
            const ptrdiff_t i = p.n;
            if (k)           p.add(i - 1, scalar<T>(-rnd(rng)));
            p.add(i, scalar<T>(2.5));
            if (k + 1 < len) p.add(i + 1, scalar<T>(-rnd(rng)));
            p.close();
        }
    }

    auto A = p.matrix();
    typename amgcl::relaxation::line<B>::params prm;
    prm.damping = 1;
    amgcl::relaxation::line<B> S(*A, prm, typename B::params());

    BOOST_CHECK_GT(S.line_points(), 0);
    BOOST_CHECK_GT(S.bytes(), 0);

    const ptrdiff_t n = p.n;
    amgcl::backend::numa_vector<rhs_type> x(n), y(n), z(n), t(n);
    for(ptrdiff_t i = 0; i < n; ++i) x[i] = rnd(rng) * amgcl::math::constant<rhs_type>(1);
    amgcl::backend::spmv(1.0, *A, x, 0.0, y);

    auto check = [&]() {
        for(ptrdiff_t i = 0; i < n; ++i)
            BOOST_CHECK_SMALL(amgcl::math::norm(rhs_type(x[i] - z[i])), 1e-12);
    };
    S.apply(*A, y, z);                                            check();
    S.apply_pre_zero(*A, y, z, t);                                check();
    amgcl::backend::clear(z);      S.apply_pre(*A, y, z, t);      check();
    amgcl::backend::copy(y, z);    S.apply_post(*A, y, z, t);     check();
}

BOOST_AUTO_TEST_CASE(test_exact_solution)
{
    exact_solution<double>();
    exact_solution< std::complex<double> >();
    exact_solution< amgcl::static_matrix<double, 3, 3> >();
}

BOOST_AUTO_TEST_CASE(test_interpolation)
{
    typedef amgcl::backend::builtin<double> B;
    const ptrdiff_t m = 16;
    auto A = channel(m, 7).matrix();

    std::shared_ptr< amgcl::backend::crs<double> > P, R;
    std::tie(P, R) = amgcl::coarsening::line_aggregation<B>().transfer_operators(*A);

    // Much less unknowns than the third part, which is the best that smoothed
    // aggregation does here.
    BOOST_CHECK_LT(P->ncols, P->nrows / 4);

    // A constant is interpolated exactly away from the boundary.
    for(ptrdiff_t k = 1; k + 1 < m; ++k) {
        for(ptrdiff_t y = 1; y + 1 < m; ++y) {
            for(ptrdiff_t x = 1; x + 1 < m; ++x) {
                const ptrdiff_t i = x + m * (y + m * k);
                double s = 0;
                for(auto a = amgcl::backend::row_begin(*P, i); a; ++a) s += a.value();
                BOOST_CHECK_SMALL(s - 1, 1e-6);
            }
        }
    }
}

BOOST_AUTO_TEST_CASE(test_convergence)
{
    typedef amgcl::backend::builtin<double>      D;
    typedef amgcl::backend::builtin_sell<double> SD;
    typedef amgcl::backend::builtin_sell<float>  SF;

    auto p = channel(24, 8);
    const auto line = parameters("line_aggregation", "line", "cg");

    const size_t a = iterations<D, D>(p, line);
    const size_t b = iterations<SF, SD>(p, line);
    const size_t c = iterations<D, D>(p, parameters("smoothed_aggregation", "spai0", "cg"));

    BOOST_CHECK_LE(a, 20);
    BOOST_CHECK_LE(b, 20);
    BOOST_CHECK_LT(a, c);

    // Dominating convection along the wall.
    auto q = channel(24, 8, 200);
    auto ilu = parameters("line_aggregation", "ilu0", "bicgstab");
    ilu.put("precond.npre", 0);
    BOOST_CHECK_LE((iterations<SF, SD>(q, ilu)), 20);

    // Looking for lines on more levels, and the parameters.
    auto prm = line;
    prm.put("precond.coarsening.line_levels", 3);
    prm.put("precond.coarsening.ratio", 1);
    prm.put("precond.coarsening.strength", 3);
    prm.put("precond.coarsening.min_part", 0.1);
    prm.put("precond.coarsening.aggr.parallel", true);
    prm.put("precond.relax.strength", 3);
    prm.put("precond.relax.damping", 0.7);
    BOOST_CHECK_LE((iterations<D, D>(p, prm)), 25);
}

BOOST_AUTO_TEST_CASE(test_block_values)
{
    typedef amgcl::static_matrix<double, 2, 2> block;
    typedef amgcl::static_matrix<double, 2, 1> rhs;
    typedef amgcl::backend::builtin<block> B;

    auto p = channel<block>(20, 8);
    // Weak coupling between the components.
    for(ptrdiff_t i = 0; i < p.n; ++i)
        for(ptrdiff_t j = p.ptr[i]; j < p.ptr[i+1]; ++j)
            if (p.col[j] == i) p.val[j](0, 1) = 0.1 * p.val[j](0, 0) / 10;

    typedef amgcl::make_solver<
        amgcl::amg<B, amgcl::coarsening::line_aggregation, amgcl::relaxation::line>,
        amgcl::solver::bicgstab<B>
        > Solver;

    Solver::params prm;
    prm.solver.tol = 1e-8;
    prm.precond.allow_rebuild = true;

    auto A = p.matrix();
    Solver solve(*A, prm);

    std::vector<rhs> f(p.n, amgcl::math::constant<rhs>(1)), x(p.n, amgcl::math::zero<rhs>());

    size_t iters;
    double error;
    std::tie(iters, error) = solve(f, x);
    BOOST_CHECK_LE(iters, 20);
    BOOST_CHECK_SMALL(error, 1e-8);

    // The transfer operators are kept, and the lines are factorized again.
    for(auto &v : p.val) v = 2.0 * v;
    solve.precond().rebuild(*p.matrix());
    std::fill(x.begin(), x.end(), amgcl::math::zero<rhs>());

    size_t again;
    std::tie(again, error) = solve(f, x);
    BOOST_CHECK_EQUAL(again, iters);
    BOOST_CHECK_SMALL(error, 1e-8);
}

BOOST_AUTO_TEST_SUITE_END()
