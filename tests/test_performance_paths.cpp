#define BOOST_TEST_MODULE TestPerformancePaths
#include <boost/test/unit_test.hpp>

#include <vector>
#include <tuple>
#include <numeric>
#include <random>

#include <amgcl/backend/builtin.hpp>
#include <amgcl/adapter/crs_tuple.hpp>
#include <amgcl/make_solver.hpp>
#include <amgcl/amg.hpp>
#include <amgcl/coarsening/smoothed_aggregation.hpp>
#include <amgcl/relaxation/spai0.hpp>
#include <amgcl/relaxation/chebyshev.hpp>
#include <amgcl/relaxation/spai1.hpp>
#include <amgcl/value_type/complex.hpp>
#include <amgcl/solver/cg.hpp>
#include <amgcl/profiler.hpp>

#include "sample_problem.hpp"

namespace amgcl { profiler<> prof; }

namespace {

template <class T>
void test_inner_product(size_t n) {
    std::mt19937 rng(n);
    std::uniform_real_distribution<double> rnd(-1, 1);

    amgcl::backend::numa_vector<T> x(n);
    amgcl::backend::numa_vector<T> y(n);

    long double sum = 0, mag = 0;
    for(size_t i = 0; i < n; ++i) {
        x[i] = static_cast<T>(rnd(rng));
        y[i] = static_cast<T>(rnd(rng));

        long double v = static_cast<long double>(x[i]) * y[i];
        sum += v;
        mag += std::abs(v);
    }

    double tol = sizeof(T) == sizeof(float) ? 1e-6 : 1e-13;
    double res = amgcl::backend::inner_product(x, y);
    BOOST_CHECK_SMALL(static_cast<double>(res - sum), tol * static_cast<double>(1 + mag));

    // The result is reproducible.
    BOOST_CHECK_EQUAL(res, static_cast<double>(amgcl::backend::inner_product(x, y)));
}

template <class SBackend, class PBackend>
size_t solve() {
    typedef typename SBackend::col_type Col;
    typedef typename SBackend::ptr_type Ptr;

    std::vector<Ptr>    ptr;
    std::vector<Col>    col;
    std::vector<double> val, rhs;

    int n = sample_problem(24, val, col, ptr, rhs);
    auto A = std::tie(n, ptr, col, val);

    typedef amgcl::make_solver<
        amgcl::amg<PBackend, amgcl::coarsening::smoothed_aggregation, amgcl::relaxation::spai0>,
        amgcl::solver::cg<SBackend>
        > Solver;

    Solver S(A);
    typename SBackend::matrix M(A);
    std::vector<double> x(n, 0.0);

    size_t iters;
    double error;
    std::tie(iters, error) = S(M, rhs, x);
    BOOST_CHECK_SMALL(error, 1e-8);

    return iters;
}

} // namespace

BOOST_AUTO_TEST_SUITE( test_performance_paths )

BOOST_AUTO_TEST_CASE(inner_product)
{
    for(size_t n : {0, 1, 2, 15, 16, 17, 1000, 100003}) {
        test_inner_product<double>(n);
        test_inner_product<float >(n);
    }
}

BOOST_AUTO_TEST_CASE(mixed_precision_index_types)
{
    using amgcl::backend::builtin;

    size_t ref = solve< builtin<double>, builtin<double> >();

    size_t i64 = solve< builtin<double>, builtin<float> >();
    size_t i32 = solve< builtin<double, int>, builtin<float, int> >();
    size_t mix = solve< builtin<double, int, ptrdiff_t>, builtin<float, int, ptrdiff_t> >();

    BOOST_CHECK_LE(i64, ref + 1);
    BOOST_CHECK_LE(i32, ref + 1);
    BOOST_CHECK_LE(mix, ref + 1);
}

// Each row m of the approximate inverse minimizes |m A - e|, which means that the
// residual is orthogonal to the rows of A selected by the sparsity pattern.
template <class T>
void test_spai1(bool singular, double tol) {
    typedef amgcl::backend::builtin<T> Backend;

    std::vector<ptrdiff_t> ptr(1, 0), col;
    std::vector<T> val;
    const ptrdiff_t m = 12, n = m * m;

    std::mt19937 rng(42);
    std::uniform_real_distribution<double> rnd(-0.3, 0.3);

    for(ptrdiff_t k = 0; k < n; ++k) {
        const ptrdiff_t i = k % m, j = k / m;
        auto add = [&](bool inside, ptrdiff_t c, double v) {
            if (!inside) return;
            col.push_back(c);
            val.push_back(singular ? T(1) : T(v + rnd(rng)));
        };
        add(j > 0,     k - m, -1);
        add(i > 0,     k - 1, -1);
        add(true,      k,      4);
        add(i + 1 < m, k + 1, -1);
        add(j + 1 < m, k + m, -1);
        ptr.push_back(col.size());
    }

    // Make some of the local problems rank deficient.
    if (singular) {
        for(ptrdiff_t k = 0; k < n; k += 5)
            for(ptrdiff_t j = ptr[k]; j < ptr[k+1]; ++j) val[j] = T(0);
    }

    amgcl::backend::crs<T> A(std::tie(n, ptr, col, val));
    amgcl::relaxation::spai1<Backend> S(A, {}, {});
    const auto &M = *S.M;

    for(size_t j = 0; j < M.nnz; ++j)
        BOOST_REQUIRE(std::isfinite(std::abs(M.val[j])));

    // The minimizer is not unique here, and the QR fallback without pivoting
    // does not guarantee to find one.
    if (singular) return;

    double error = 0;
    std::vector<T> r(n);
    for(ptrdiff_t i = 0; i < n; ++i) {
        std::fill(r.begin(), r.end(), T(0));
        r[i] = T(-1);
        for(ptrdiff_t j = M.ptr[i]; j < M.ptr[i+1]; ++j)
            for(ptrdiff_t k = A.ptr[M.col[j]]; k < A.ptr[M.col[j]+1]; ++k)
                r[A.col[k]] += M.val[j] * A.val[k];

        for(ptrdiff_t j = M.ptr[i]; j < M.ptr[i+1]; ++j) {
            T s = T(0);
            for(ptrdiff_t k = A.ptr[M.col[j]]; k < A.ptr[M.col[j]+1]; ++k)
                s += r[A.col[k]] * amgcl::math::adjoint(A.val[k]);
            error = std::max<double>(error, std::abs(s));
        }
    }
    BOOST_CHECK_SMALL(error, tol);
}

BOOST_AUTO_TEST_CASE(spai1)
{
    test_spai1<double>(false, 1e-12);
    test_spai1<double>(true,  1e-12);
    test_spai1<float >(false, 1e-5);
    test_spai1< std::complex<double> >(false, 1e-12);
}

BOOST_AUTO_TEST_CASE(fourth_kind_chebyshev)
{
    typedef amgcl::backend::builtin<double> Backend;
    typedef amgcl::make_solver<
        amgcl::amg<Backend, amgcl::coarsening::smoothed_aggregation, amgcl::relaxation::chebyshev>,
        amgcl::solver::cg<Backend>
        > Solver;

    std::vector<ptrdiff_t> ptr, col;
    std::vector<double>    val, rhs;
    int n = sample_problem(24, val, col, ptr, rhs);

    for(bool scale : {false, true}) {
        for(unsigned degree = 1; degree <= 5; ++degree) {
            Solver::params prm;
            prm.precond.relax.kind   = 4;
            prm.precond.relax.degree = degree;
            prm.precond.relax.scale  = scale;

            Solver S(std::tie(n, ptr, col, val), prm);
            std::vector<double> x(n, 0.0);

            size_t iters;
            double error;
            std::tie(iters, error) = S(rhs, x);

            BOOST_CHECK_SMALL(error, 1e-8);
            BOOST_CHECK(iters < 25);
        }
    }

    Solver::params prm;
    prm.precond.relax.kind = 3;
    BOOST_CHECK_THROW(Solver(std::tie(n, ptr, col, val), prm), std::runtime_error);
}

BOOST_AUTO_TEST_SUITE_END()
