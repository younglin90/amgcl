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
