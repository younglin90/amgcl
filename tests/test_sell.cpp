#define BOOST_TEST_MODULE TestSell
#include <boost/test/unit_test.hpp>

#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <random>
#include <string>
#include <tuple>
#include <vector>

#include <boost/property_tree/ptree.hpp>

#include <amgcl/backend/builtin.hpp>
#include <amgcl/backend/builtin_sell.hpp>
#include <amgcl/value_type/complex.hpp>
#include <amgcl/value_type/static_matrix.hpp>
#include <amgcl/adapter/crs_tuple.hpp>
#include <amgcl/amg.hpp>
#include <amgcl/make_solver.hpp>
#include <amgcl/coarsening/runtime.hpp>
#include <amgcl/relaxation/runtime.hpp>
#include <amgcl/solver/runtime.hpp>
#include <amgcl/preconditioner/schur_pressure_correction.hpp>
#include <amgcl/relaxation/as_preconditioner.hpp>
#include <amgcl/profiler.hpp>

#include "sample_problem.hpp"

namespace amgcl { profiler<> prof; }

namespace {

namespace backend = amgcl::backend;
namespace fused   = amgcl::backend::fused;

std::mt19937 rng(42);

double rnd() { return std::uniform_real_distribution<double>(-1, 1)(rng); }

void fill(float  &v) { v = static_cast<float>(rnd()); }
void fill(double &v) { v = rnd(); }

template <class T>
void fill(std::complex<T> &v) { v = std::complex<T>(rnd(), rnd()); }

template <class T, int N, int M>
void fill(amgcl::static_matrix<T, N, M> &v) { for(int i = 0; i < N * M; ++i) fill(v(i)); }

template <class V>
backend::numa_vector<V> random_vector(size_t n) {
    std::vector<V> x(n);
    for(auto &v : x) fill(v);
    return backend::numa_vector<V>(x);
}

// The vectors have no copy constructor.
template <class V>
std::vector<V> copy(const backend::numa_vector<V> &x) {
    return std::vector<V>(x.data(), x.data() + x.size());
}

enum pattern { regular, uneven, dense_row, sparse_rows, empty };

template <class V>
backend::crs<V> random_matrix(size_t n, size_t m, pattern p) {
    std::vector<ptrdiff_t> ptr(1, 0), col;
    std::vector<V> val;

    for(size_t i = 0; i < n; ++i) {
        size_t w = 0;
        switch (p) {
            case regular:     w = 5; break;
            case uneven:      w = rng() % 12; break;
            case dense_row:   w = i % 40 == 7 ? m : rng() % 4; break;
            case sparse_rows: w = i % 9 == 0; break;
            case empty:       w = 0; break;
        }
        std::vector<char> used(m, 0);
        for(w = std::min(w, m); w; --w) used[rng() % m] = 1;
        for(size_t j = 0; j < m; ++j) {
            if (!used[j]) continue;
            V v; fill(v);
            col.push_back(j);
            val.push_back(v);
        }
        ptr.push_back(col.size());
    }

    return backend::crs<V>(n, m, ptr, col, val);
}

template <class Vec>
void check_close(const Vec &a, const Vec &b, double eps) {
    BOOST_REQUIRE_EQUAL(a.size(), b.size());

    size_t different = 0;
    for(size_t i = 0; i < a.size(); ++i)
        if (!(amgcl::math::norm(a[i] - b[i]) <= eps)) ++different;
    BOOST_CHECK_EQUAL(different, 0u);
}

// V: matrix values, X and Y: elements of the vectors.
template <class V, class X, class Y>
void test_products(size_t n, size_t m, pattern p) {
    typedef typename amgcl::math::scalar_of<Y>::type S;
    const S one = 1, zero = 0;

    // Low precision of any of the operands limits that of the result.
    const double eps = 200 * std::max<double>(
            std::numeric_limits<typename amgcl::math::scalar_of<V>::type>::epsilon(),
            std::numeric_limits<S>::epsilon());

    const backend::crs<V>  A = random_matrix<V>(n, m, p);
    const backend::sell<V> B(A);

    BOOST_CHECK_EQUAL(backend::rows(B), n);
    BOOST_CHECK_EQUAL(backend::cols(B), m);
    BOOST_CHECK_EQUAL(backend::nonzeros(B), A.nnz);

    // Rows hold the same values in the same order.
    size_t different = 0;
    for(size_t i = 0; i < n; ++i) {
        if (backend::row_nonzeros(A, i) != backend::row_nonzeros(B, i)) ++different;

        auto a = backend::row_begin(A, i);
        auto b = backend::row_begin(B, i);
        for(; a && b; ++a, ++b)
            if (a.col() != b.col() || amgcl::math::norm(a.value() - b.value()) != 0) ++different;
        if (a || b) ++different;
    }
    BOOST_CHECK_EQUAL(different, 0u);

    const auto x = random_vector<X>(m);
    const auto f = random_vector<Y>(n);
    const auto z = random_vector<Y>(n);

    const S coef[][2] = {{1, 0}, {1, 1}, {static_cast<S>(-0.5), static_cast<S>(0.3)}};
    for(auto &c : coef) {
        backend::numa_vector<Y> y1(copy(z)), y2(copy(z)), y3(copy(z));

        backend::spmv(c[0], A, x, c[1], y1);
        backend::spmv(c[0], B, x, c[1], y2);
        check_close(y1, y2, eps * m);

        // The operation is applied to the blocks of rows.
        backend::numa_vector<Y> w(n);
        backend::fuse(fused::spmv(c[0], B, x, c[1], y3), fused::axpby(one, y3, zero, w));
        check_close(y1, y3, eps * m);
        check_close(y1, w, eps * m);
    }

    backend::numa_vector<Y> r1(n), r2(n), r3(n), w(n);
    backend::residual(f, A, x, r1);
    backend::residual(f, B, x, r2);
    backend::fuse(fused::residual(f, B, x, r3), fused::axpby(one, r3, zero, w));
    check_close(r1, r2, eps * m);
    check_close(r1, r3, eps * m);
    check_close(r1, w,  eps * m);
}

// Calls f for each of the supported instruction sets.
template <class F>
void for_each_isa(F f) {
    auto &isa = backend::detail::sell_isa();
    const auto best = isa;
    BOOST_TEST_MESSAGE("Best instruction set: " << best);

    for(int i = best; i >= 0; --i) {
        isa = static_cast<backend::detail::sell_isa_type>(i);
        BOOST_TEST_CONTEXT("Instruction set " << i) f();
    }
    isa = best;
}

template <class V, class X, class Y>
void test_sizes() {
    for(pattern p : {regular, uneven, dense_row, sparse_rows, empty})
        for(size_t n : {1, 3, 16, 17, 1000})
            for(size_t m : {1, 40, 500})
                BOOST_TEST_CONTEXT("Pattern " << p << ", " << n << " x " << m)
                    test_products<V, X, Y>(n, m, p);
}

template <class T, class U, int N>
void test_blocks() {
    test_sizes<
        amgcl::static_matrix<T, N, N>, amgcl::static_matrix<U, N, 1>, amgcl::static_matrix<U, N, 1>
        >();
}

struct problem {
    std::vector<ptrdiff_t> ptr, col;
    std::vector<double>    val, rhs;
    ptrdiff_t n;

    problem() { n = sample_problem(20, val, col, ptr, rhs); }
};

template <class PBackend, class SBackend>
std::tuple<size_t, double> solve(const problem &p, const boost::property_tree::ptree &prm, std::vector<double> &x) {
    typedef amgcl::make_solver<
        amgcl::amg<PBackend, amgcl::runtime::coarsening::wrapper, amgcl::runtime::relaxation::wrapper>,
        amgcl::runtime::solver::wrapper<SBackend>
        > Solver;

    Solver S(std::tie(p.n, p.ptr, p.col, p.val), prm);
    x.assign(p.n, 0.0);
    return S(p.rhs, x);
}

} // namespace

BOOST_AUTO_TEST_SUITE( test_sell )

BOOST_AUTO_TEST_CASE(scalar_products)
{
    for_each_isa([]{
        test_sizes<double, double, double>();
        test_sizes<float,  float,  float >();
        test_sizes<float,  double, double>();
        test_sizes<float,  double, float >();
        test_sizes<float,  float,  double>();
        test_sizes<double, float,  float >();
        test_sizes<std::complex<double>, std::complex<double>, std::complex<double> >();
    });
}

BOOST_AUTO_TEST_CASE(block_products)
{
    for_each_isa([]{
        test_blocks<double, double, 2>();
        test_blocks<float,  float,  3>();
        test_blocks<float,  double, 4>();
        test_blocks<double, double, 5>();
    });
}

BOOST_AUTO_TEST_CASE(block_matrix_with_scalar_vectors)
{
    typedef amgcl::static_matrix<double, 3, 3> block;

    for_each_isa([]{
        const backend::crs<block>  A = random_matrix<block>(100, 100, uneven);
        const backend::sell<block> B(A);

        const auto x = random_vector<double>(300);
        const auto f = random_vector<double>(300);
        backend::numa_vector<double> y1(copy(f)), y2(copy(f));

        backend::spmv(0.5, A, x, 2.0, y1);
        backend::spmv(0.5, B, x, 2.0, y2);
        check_close(y1, y2, 1e-12);

        backend::residual(f, A, x, y1);
        backend::residual(f, B, x, y2);
        check_close(y1, y2, 1e-12);
    });
}

// The padding should not read outside of the vector.
BOOST_AUTO_TEST_CASE(padding_refers_to_existing_columns)
{
    for(pattern p : {uneven, dense_row, sparse_rows, empty}) {
        const backend::sell<double> A(random_matrix<double>(1001, 77, p));
        const ptrdiff_t n = A.ptr.data()[A.nchunks];
        BOOST_CHECK(std::all_of(A.col.data(), A.col.data() + n,
                    [](int32_t c) { return 0 <= c && c < 77; }));
        BOOST_CHECK(100 * n <= A.fill_limit * static_cast<ptrdiff_t>(A.nnz));
    }
}

BOOST_AUTO_TEST_CASE(same_iterations_as_builtin)
{
    problem p;

    for(std::string relax : {"spai0", "ilu0", "gauss_seidel", "chebyshev", "spai1"}) {
        for(std::string coarsening : {"smoothed_aggregation", "ruge_stuben"}) {
            BOOST_TEST_CONTEXT(relax << ", " << coarsening) {
                boost::property_tree::ptree prm;
                prm.put("solver.type", "bicgstab");
                prm.put("precond.relax.type", relax);
                prm.put("precond.coarsening.type", coarsening);
                prm.put("precond.coarse_enough", 100);

                std::vector<double> x, y, z;

                auto a = solve< backend::builtin<double>,      backend::builtin<double>      >(p, prm, x);
                auto b = solve< backend::builtin_sell<double>, backend::builtin_sell<double> >(p, prm, y);
                auto c = solve< backend::builtin_sell<float>,  backend::builtin<double>      >(p, prm, z);

                BOOST_CHECK_EQUAL(std::get<0>(a), std::get<0>(b));
                BOOST_CHECK_SMALL(std::get<1>(b), 1e-7);
                BOOST_CHECK_SMALL(std::get<1>(c), 1e-7);

                double d = 0, s = 0;
                for(size_t i = 0; i < x.size(); ++i) {
                    d = std::max(d, std::abs(x[i] - y[i]));
                    s = std::max(s, std::abs(x[i]));
                }
                BOOST_CHECK_SMALL(d, 1e-9 * s);
            }
        }
    }
}

BOOST_AUTO_TEST_CASE(rebuild)
{
    typedef backend::builtin_sell<double> Backend;
    typedef amgcl::make_solver<
        amgcl::amg<Backend, amgcl::runtime::coarsening::wrapper, amgcl::runtime::relaxation::wrapper>,
        amgcl::runtime::solver::wrapper<Backend>
        > Solver;

    problem p;
    boost::property_tree::ptree prm;
    prm.put("precond.allow_rebuild", true);

    Solver S(std::tie(p.n, p.ptr, p.col, p.val), prm);

    for(double &v : p.val) v *= 2;
    S.precond().rebuild(std::tie(p.n, p.ptr, p.col, p.val));

    std::vector<double> x(p.n, 0.0), r(p.n);
    S(p.rhs, x);

    backend::residual(p.rhs, backend::crs<double>(std::tie(p.n, p.ptr, p.col, p.val)), x, r);
    BOOST_CHECK_SMALL(
            std::sqrt(backend::inner_product(r, r) / backend::inner_product(p.rhs, p.rhs)), 1e-7);
}

// The common backend for the blocks and the scalars.
BOOST_AUTO_TEST_CASE(mixed_backends)
{
    typedef amgcl::static_matrix<float, 2, 2> block;
    using backend::builtin;
    using backend::builtin_sell;

    BOOST_CHECK((std::is_same<
            backend::detail::common_scalar_backend< builtin_sell<block>, builtin_sell<double> >::type,
            builtin_sell<double> >::value));
    BOOST_CHECK((std::is_same<
            backend::detail::common_scalar_backend< builtin_sell<block>, builtin_sell<float> >::type,
            builtin_sell<float> >::value));
    BOOST_CHECK((backend::backends_compatible< builtin<double>, builtin_sell<block> >::value));
}

BOOST_AUTO_TEST_SUITE_END()
