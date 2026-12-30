// Several matrix-vector products in a single pass, and the Chebyshev smoother that uses it.
#define BOOST_TEST_MODULE TestTemporalBlocking
#include <boost/test/unit_test.hpp>

#include <atomic>
#include <memory>
#include <random>
#include <tuple>
#include <vector>

#ifdef _OPENMP
#  include <omp.h>
#endif

#include <amgcl/backend/builtin.hpp>
#include <amgcl/backend/builtin_sell.hpp>
#include <amgcl/value_type/static_matrix.hpp>
#include <amgcl/adapter/crs_tuple.hpp>
#include <amgcl/make_solver.hpp>
#include <amgcl/amg.hpp>
#include <amgcl/coarsening/smoothed_aggregation.hpp>
#include <amgcl/relaxation/chebyshev.hpp>
#include <amgcl/solver/cg.hpp>

namespace {

typedef amgcl::relaxation::detail::temporal_blocking blocking;

struct threads {
    int saved;
    explicit threads(int n) : saved(1) {
#ifdef _OPENMP
        saved = omp_get_max_threads();
        omp_set_num_threads(n);
#else
        (void)n;
#endif
    }
    ~threads() {
#ifdef _OPENMP
        omp_set_num_threads(saved);
#endif
    }
};

int max_threads() {
#ifdef _OPENMP
    return omp_get_max_threads();
#else
    return 1;
#endif
}

struct matrix {
    ptrdiff_t n;
    std::vector<ptrdiff_t> ptr, col;
    std::vector<double> val;
};

// Diagonally dominant matrix with a nonsymmetric pattern inside of a band.
matrix band(ptrdiff_t n, ptrdiff_t width) {
    std::mt19937 rng(42);
    matrix A;
    A.n = n;
    A.ptr.push_back(0);
    for(ptrdiff_t i = 0; i < n; ++i) {
        for(ptrdiff_t j = std::max<ptrdiff_t>(0, i - width); j <= std::min(n - 1, i + width); ++j) {
            if (j != i && rng() % width > 3) continue;
            A.col.push_back(j);
            A.val.push_back(j == i ? 20 + rng() % 16 / 16.0 : -1.0 - rng() % 16 / 16.0);
        }
        A.ptr.push_back(A.col.size());
    }
    return A;
}

// Each step should only be done when the previous one is ready for all of the
// connected rows, and none of these are more than a step ahead.
void check_order(const matrix &m, int steps, ptrdiff_t rows, bool expected) {
    amgcl::backend::crs<double> A(std::tie(m.n, m.ptr, m.col, m.val));
    auto T = amgcl::backend::transpose(A);

    blocking B(A, steps, rows);
    BOOST_CHECK_EQUAL(B.valid(), expected);
    if (!B.valid()) return;

    std::vector<std::atomic<int>> done(m.n);
    for(auto &d : done) d = 0;
    std::atomic<int> errors(0);

    B.run([&](int k, ptrdiff_t beg, ptrdiff_t end) {
        if (beg < 0 || end > m.n || beg >= end) ++errors;
        for(ptrdiff_t i = beg; i < end; ++i) {
            if (done[i] != k) ++errors;
            for(auto p : {&A, T.get()})
                for(auto a = p->row_begin(i); a; ++a)
                    if (a.col() != i && (done[a.col()] < k || done[a.col()] > k + 1)) ++errors;
        }
        for(ptrdiff_t i = beg; i < end; ++i) ++done[i];
    });

    for(auto &d : done) if (d != steps) ++errors;
    BOOST_CHECK_EQUAL(errors, 0);
}

// The smoother with and without blocking should give the same bits.
template <class Backend, class Value, class Rhs>
void check_smoother(const matrix &m, const std::vector<Value> &val, bool extra_storage, int block_rows = 60) {
    typedef amgcl::relaxation::chebyshev<Backend> Smoother;

    auto C = std::make_shared<typename amgcl::backend::builtin<typename Backend::value_type>::matrix>(
            std::tie(m.n, m.ptr, m.col, val));
    auto A = Backend::copy_matrix(C, typename Backend::params());

    typename Backend::vector b(m.n), x(m.n), y(m.n), tmp(m.n);

    for(int degree = 1; degree <= 6; ++degree)
    for(int scaling = 0; scaling < 3; ++scaling)
    for(int kind : {1, 4}) {
        typename Smoother::params prm;
        prm.degree = degree;
        prm.kind   = kind;
        prm.scale  = scaling == 1;
        prm.l1     = scaling == 2;

        Smoother S(*C, prm, typename Backend::params());
        prm.block_rows = block_rows;
        Smoother R(*C, prm, typename Backend::params());

        if (extra_storage) BOOST_CHECK_GT(R.bytes(), S.bytes());

        for(int call = 0; call < 3; ++call) {
            for(ptrdiff_t i = 0; i < m.n; ++i) {
                b[i] = amgcl::math::constant<Rhs>(1.0 + i % 7);
                x[i] = y[i] = amgcl::math::constant<Rhs>(0.1 * (i % 5));
            }
            if (call == 0) {
                S.apply_pre(*A, b, x, tmp);
                R.apply_pre(*A, b, y, tmp);
            } else if (call == 1) {
                S.apply_pre_zero(*A, b, x, tmp);
                R.apply_pre_zero(*A, b, y, tmp);
            } else {
                S.apply(*A, b, x);
                R.apply(*A, b, y);
            }

            ptrdiff_t errors = 0;
            for(ptrdiff_t i = 0; i < m.n; ++i)
                if (!amgcl::math::is_zero(x[i] - y[i])) ++errors;
            BOOST_CHECK_EQUAL(errors, 0);
        }
    }
}

// The convergence is the same as well.
template <class Backend>
void check_solver(const matrix &A, const std::vector<double> &f) {
    typedef amgcl::make_solver<
        amgcl::amg<Backend, amgcl::coarsening::smoothed_aggregation, amgcl::relaxation::chebyshev>,
        amgcl::solver::cg<Backend>
        > Solver;

    size_t iters[2];
    for(int i = 0; i < 2; ++i) {
        typename Solver::params prm;
        prm.precond.relax.block_rows = i * 256;
        Solver S(std::tie(A.n, A.ptr, A.col, A.val), prm);

        std::vector<double> x(A.n, 0.0);
        double error;
        std::tie(iters[i], error) = S(f, x);
        BOOST_CHECK_SMALL(error, 1e-8);
    }
    BOOST_CHECK_EQUAL(iters[0], iters[1]);
}

} // namespace

BOOST_AUTO_TEST_SUITE( test_temporal_blocking )

BOOST_AUTO_TEST_CASE(order)
{
    const matrix A = band(6000, 40);

    for(int nt : {1, 2, 3, 4, 7}) {
        threads set(nt);
        for(int steps : {2, 3, 6})
            for(ptrdiff_t rows : {1, 50, 64})
                check_order(A, steps, rows, true);

        // Nothing to block.
        check_order(A, 1, 64, false);
    }

    {
        // The neighbors are too far.
        threads set(4);
        check_order(band(6000, 1200), 5, 64, max_threads() == 1);
        // There are less blocks than threads.
        check_order(A, 3, 4096, max_threads() <= 2);
        check_order(band(0, 1), 3, 64, false);
    }

#ifdef _OPENMP
    // The number of threads is changed after the setup.
    amgcl::backend::crs<double> M(std::tie(A.n, A.ptr, A.col, A.val));
    threads set(3);
    blocking B(M, 3, 64);
    BOOST_CHECK(B.valid());
    omp_set_num_threads(2);
    BOOST_CHECK(!B.valid());
#endif
}

BOOST_AUTO_TEST_CASE(nested)
{
    // There are no threads left for the parallel region inside of another one.
    const matrix A = band(3000, 20);
    threads set(2);
    std::atomic<int> count(0);
    amgcl::backend::crs<double> M(std::tie(A.n, A.ptr, A.col, A.val));
    blocking B(M, 4, 32);
#pragma omp parallel
    {
        std::vector<int> done(A.n, 0);
        B.run([&](int k, ptrdiff_t beg, ptrdiff_t end) {
            for(ptrdiff_t i = beg; i < end; ++i) if (done[i]++ == k) ++count;
        });
    }
    BOOST_CHECK_EQUAL(count, max_threads() * 4 * A.n);
}

BOOST_AUTO_TEST_CASE(smoother)
{
    const matrix A = band(6000, 40);

    typedef amgcl::static_matrix<double, 2, 2> block;
    std::vector<block> bval(A.val.size());
    for(size_t i = 0; i < bval.size(); ++i) {
        bval[i](0,0) = A.val[i];
        bval[i](1,1) = 2 * A.val[i];
        bval[i](0,1) = 0.25 * A.val[i];
        bval[i](1,0) = 0.5  * A.val[i];
    }

    for(int nt : {1, 2, 4}) {
        threads set(nt);
        check_smoother<amgcl::backend::builtin<double>, double, double>(A, A.val, true);
        check_smoother<amgcl::backend::builtin<float>, double, float>(A, A.val, true);
        check_smoother<amgcl::backend::builtin_sell<double>, double, double>(A, A.val, true);
        check_smoother<amgcl::backend::builtin_sell<float>, double, float>(A, A.val, true, 3);
        check_smoother<amgcl::backend::builtin_sell_bf16<float>, double, float>(A, A.val, true);
        check_smoother<amgcl::backend::builtin_sell<block>, block, amgcl::static_matrix<double, 2, 1>>(A, bval, true);
        check_smoother<amgcl::backend::builtin<block>, block, amgcl::static_matrix<double, 2, 1>>(A, bval, true);
    }

    // The usual order is used for the matrix with a large bandwidth.
    threads set(4);
    const matrix W = band(3000, 1500);
    check_smoother<amgcl::backend::builtin<double>, double, double>(W, W.val, false);
}

BOOST_AUTO_TEST_CASE(solver)
{
    const int m = 24;
    matrix A;
    A.n = m * m * m;
    A.ptr.push_back(0);
    for(int k = 0, i = 0; k < m; ++k) for(int j = 0; j < m; ++j) for(int l = 0; l < m; ++l, ++i) {
        auto add = [&](bool use, ptrdiff_t c, double v) {
            if (use) { A.col.push_back(c); A.val.push_back(v); }
        };
        add(k > 0, i - m * m, -1);
        add(j > 0, i - m, -1);
        add(l > 0, i - 1, -1);
        add(true, i, 6);
        add(l + 1 < m, i + 1, -1);
        add(j + 1 < m, i + m, -1);
        add(k + 1 < m, i + m * m, -1);
        A.ptr.push_back(A.col.size());
    }

    std::vector<double> f(A.n, 1.0);
    check_solver<amgcl::backend::builtin<double>>(A, f);
    check_solver<amgcl::backend::builtin_sell<double>>(A, f);
}

BOOST_AUTO_TEST_SUITE_END()
