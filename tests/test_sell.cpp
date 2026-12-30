#define BOOST_TEST_MODULE TestSell
#include <boost/test/unit_test.hpp>

#include <algorithm>
#include <cmath>
#include <cstring>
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

enum pattern { regular, uneven, dense_row, sparse_rows, empty, diagonals };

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
            case diagonals:   w = 0; break;
        }
        std::vector<char> used(m, 0);
        if (p == diagonals) {
            // Some of the nonzeros are missing.
            for(ptrdiff_t d : {-20, -4, -1, 0, 1, 3, 20}) {
                const ptrdiff_t j = static_cast<ptrdiff_t>(i) + d;
                if (0 <= j && j < static_cast<ptrdiff_t>(m) && rng() % 10) used[j] = 1;
            }
        }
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

// Rounds the elements to those representable by the type used to store them.
template <class S, class T>
typename std::enable_if<std::is_arithmetic<T>::value>::type
round_to(T &v) { v = static_cast<T>(static_cast<S>(v)); }

template <class S, class T, int N>
void round_to(amgcl::static_matrix<T, N, N> &v) { for(int i = 0; i < N * N; ++i) round_to<S>(v(i)); }

template <class S, class T>
void round_to(std::complex<T>&) {}

// V: matrix values, X and Y: elements of the vectors.
template <class V, class X, class Y, class Storage>
void test_products(size_t n, size_t m, pattern p) {
    typedef typename amgcl::math::scalar_of<Y>::type S;
    const S one = 1, zero = 0;

    // Low precision of any of the operands limits that of the result.
    const double eps = 200 * std::max<double>(
            std::numeric_limits<typename amgcl::math::scalar_of<V>::type>::epsilon(),
            std::numeric_limits<S>::epsilon());

    backend::crs<V> A = random_matrix<V>(n, m, p);
    for(size_t j = 0; j < A.nnz; ++j) round_to<Storage>(A.val[j]);

    const backend::sell<V, Storage> B(A);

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

template <class V, class X, class Y, class Storage = typename backend::sell<V>::storage_type>
void test_sizes() {
    for(pattern p : {regular, uneven, dense_row, sparse_rows, empty, diagonals})
        for(size_t n : {1, 3, 16, 17, 1000})
            for(size_t m : {1, 40, 500})
                BOOST_TEST_CONTEXT("Pattern " << p << ", " << n << " x " << m)
                    test_products<V, X, Y, Storage>(n, m, p);
}

template <class T, class U, int N, class Storage = T>
void test_blocks() {
    test_sizes<
        amgcl::static_matrix<T, N, N>, amgcl::static_matrix<U, N, 1>, amgcl::static_matrix<U, N, 1>, Storage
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

        test_sizes<float,  float,  float,  backend::bfloat16>();
        test_sizes<float,  double, float,  backend::bfloat16>();
        test_sizes<double, double, double, backend::bfloat16>();
    });
}

BOOST_AUTO_TEST_CASE(block_products)
{
    for_each_isa([]{
        test_blocks<double, double, 2>();
        test_blocks<float,  float,  3>();
        test_blocks<float,  double, 4>();
        test_blocks<double, double, 5>();
        test_blocks<float,  float,  3, backend::bfloat16>();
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

// Number of chunks with the given layout.
template <class Matrix>
size_t count(const Matrix &A, backend::detail::sell_layout l) {
    return std::count_if(A.chunks.data(), A.chunks.data() + A.nchunks,
            [l](const backend::detail::sell_chunk &c) { return c.layout == l; });
}

BOOST_AUTO_TEST_CASE(storage)
{
    for(pattern p : {regular, uneven, dense_row, sparse_rows, empty}) {
        const backend::sell<double> A(random_matrix<double>(1001, 77, p));
        const auto &end = A.chunks.data()[A.nchunks];

        BOOST_CHECK(100 * end.val <= A.fill_limit * static_cast<ptrdiff_t>(A.nnz));
        BOOST_CHECK_EQUAL(count(A, backend::detail::sell_long), 0u);

        // The last chunk is not complete, and is better stored by rows.
        if (p == empty)
            BOOST_CHECK_EQUAL(count(A, backend::detail::sell_short), A.nchunks);
        else if (p == regular)
            BOOST_CHECK_EQUAL(count(A, backend::detail::sell_short), A.nchunks - 1);
        else if (p == sparse_rows)
            BOOST_CHECK(count(A, backend::detail::sell_by_rows) > 0);

        // The padding should not read outside of the vector.
        for(size_t c = 0; c < A.nchunks; ++c) {
            const auto &h = A.chunks.data()[c];
            if (h.layout != backend::detail::sell_short) continue;

            const uint16_t *col = A.col.data() + h.col;
            for(int32_t j = 0; j < h.width; ++j) {
                for(int32_t r = 0; r < A.chunk; ++r) {
                    const int32_t k = backend::detail::sell_int32(col + 2 * j) + col[2 * h.width + j * A.chunk + r];
                    BOOST_REQUIRE(0 <= k && k < 77);
                }
            }
        }
    }
}

// Chunks stored by diagonals.
template <class V, class S, class X>
void test_diagonals(ptrdiff_t n) {
    typedef backend::sell<V, S> Matrix;

    // Poisson problem in 3D.
    const ptrdiff_t n3 = n * n * n;
    std::vector<ptrdiff_t> ptr(1, 0), col;
    std::vector<V> val;
    for(ptrdiff_t i = 0; i < n3; ++i) {
        const ptrdiff_t x = i % n, y = i / n % n, z = i / n / n;
        auto add = [&](bool use, ptrdiff_t j) {
            if (!use) return;
            V v; fill(v); round_to<S>(v);
            col.push_back(j);
            val.push_back(v);
        };
        add(z > 0, i - n * n);
        add(y > 0, i - n);
        add(x > 0, i - 1);
        add(true, i);
        add(x + 1 < n, i + 1);
        add(y + 1 < n, i + n);
        add(z + 1 < n, i + n * n);
        ptr.push_back(col.size());
    }

    const backend::crs<V> A(n3, n3, ptr, col, val);
    const Matrix B(A);

    // This is most of the matrix.
    BOOST_CHECK_GT(count(B, backend::detail::sell_diagonal), B.nchunks / 2);

    // The diagonals should not go outside of the vector.
    for(size_t c = 0; c < B.nchunks; ++c) {
        const auto &h = B.chunks.data()[c];
        if (h.layout != backend::detail::sell_diagonal) continue;
        for(int32_t j = 0; j < h.width; ++j) {
            const int32_t k = backend::detail::sell_int32(B.col.data() + h.col + 2 * j);
            BOOST_REQUIRE(0 <= k && k + B.chunk <= n3);
        }
    }

    // Same matrix with the opposite order of the nonzeros in each row.
    for(ptrdiff_t i = 0; i < n3; ++i) {
        std::reverse(col.begin() + ptr[i], col.begin() + ptr[i+1]);
        std::reverse(val.begin() + ptr[i], val.begin() + ptr[i+1]);
    }
    const backend::crs<V> C(n3, n3, ptr, col, val);
    const Matrix D(C);
    BOOST_CHECK_EQUAL(count(D, backend::detail::sell_diagonal), 0u);
    BOOST_CHECK_LT(B.bytes(), D.bytes());

    const auto x = random_vector<X>(n3);
    backend::numa_vector<X> y1(n3), y2(n3);
    for(auto p : {std::make_pair(&A, &B), std::make_pair(&C, &D)}) {
        backend::spmv(1, *p.first,  x, 0, y1);
        backend::spmv(1, *p.second, x, 0, y2);
        check_close(y1, y2, 1e-4);

        size_t different = 0;
        for(ptrdiff_t i = 0; i < n3; ++i) {
            auto b = backend::row_begin(*p.second, i);
            for(auto a = backend::row_begin(*p.first, i); a; ++a, ++b)
                if (!b || a.col() != b.col() || amgcl::math::norm(a.value() - b.value()) != 0) ++different;
            if (b) ++different;
        }
        BOOST_CHECK_EQUAL(different, 0u);
    }
}

template <class V, class S>
void test_update() {
    typedef backend::sell<V, S> matrix;

    for(auto p : {regular, uneven, dense_row, sparse_rows, empty, diagonals}) {
        auto A = random_matrix<V>(333, 333, p);
        matrix B(A);

        for(size_t j = 0; j < A.nnz; ++j) fill(A.val[j]);
        BOOST_REQUIRE(B.update(A));

        const matrix C(A);
        BOOST_REQUIRE_EQUAL(B.bytes(), C.bytes());
        BOOST_CHECK(std::memcmp(B.val.data(), C.val.data(), C.val.bytes()) == 0);
        BOOST_CHECK(std::memcmp(B.col.data(), C.col.data(), C.col.bytes()) == 0);

        if (p == empty) continue;

        // One of the columns is not the same.
        const ptrdiff_t j = A.nnz / 3, c = A.col[j];
        A.col[j] = c ? c - 1 : 1;
        BOOST_CHECK(!B.update(A));
        A.col[j] = c;
        BOOST_CHECK(B.update(A));

        // One more nonzero or one less.
        BOOST_CHECK(!B.update(random_matrix<V>(333, 333, empty)));
        BOOST_CHECK(!matrix(random_matrix<V>(333, 333, empty)).update(A));
        BOOST_CHECK(!B.update(random_matrix<V>(332, 333, p)));
    }
}

BOOST_AUTO_TEST_CASE(update_in_place)
{
    test_update<double, double>();
    test_update<float,  float>();
    test_update<float,  backend::bfloat16>();
    test_update< amgcl::static_matrix<double, 3, 3>, double>();
    test_update< amgcl::static_matrix<float,  4, 4>, backend::bfloat16>();
}

BOOST_AUTO_TEST_CASE(diagonal_chunks)
{
    typedef amgcl::static_matrix<double, 3, 3> block;
    typedef amgcl::static_matrix<double, 3, 1> rhs;

    for_each_isa([]{
        for(ptrdiff_t n : {15, 16, 25}) {
            test_diagonals<double, double, double>(n);
            test_diagonals<float,  float,  float >(n);
            test_diagonals<float,  float,  double>(n);
            test_diagonals<float,  backend::bfloat16, float>(n);
            test_diagonals<double, backend::bfloat16, double>(n);
        }
        test_diagonals<block, float, rhs>(15);
    });

    // Fewer columns than rows in a chunk.
    std::vector<ptrdiff_t> ptr = {0, 1, 2, 3}, col = {0, 1, 2};
    std::vector<float> val = {1, 2, 3};
    const backend::sell<float> A(backend::crs<float>(3, 3, ptr, col, val));
    BOOST_CHECK_EQUAL(count(A, backend::detail::sell_diagonal), 0u);
}

// The distance between the columns may need more than 16 bits.
BOOST_AUTO_TEST_CASE(wide_matrix)
{
    const ptrdiff_t n = 640, m = 1000000;

    for(ptrdiff_t limit : {65535, 65536}) {
        std::vector<ptrdiff_t> ptr(1, 0), col;
        std::vector<double> val;
        for(ptrdiff_t i = 0; i < n; ++i) {
            // Two groups of columns, there is only one in some of the rows.
            const ptrdiff_t c[] = {
                i / 64 * 1000 + (i % 7 == 3 ? limit : i % 5), 900000 + i
            };
            for(int k = 0; k < (i % 11 ? 2 : 1); ++k) {
                col.push_back(c[k]);
                val.push_back(rnd());
            }
            ptr.push_back(col.size());
        }

        const backend::crs<double>  A(n, m, ptr, col, val);
        const backend::sell<double> B(A);
        BOOST_CHECK_EQUAL(count(B, backend::detail::sell_long) > 0, limit > 65535);

        const auto x = random_vector<double>(m);
        backend::numa_vector<double> y1(n), y2(n);

        for_each_isa([&]{
            backend::spmv(1, A, x, 0, y1);
            backend::spmv(1, B, x, 0, y2);
            check_close(y1, y2, 1e-14);
        });
    }
}

BOOST_AUTO_TEST_CASE(bfloat16_rounding)
{
    using backend::bfloat16;

    auto round = [](double v) { return static_cast<double>(static_cast<float>(bfloat16(v))); };

    for(double v : {0.0, 1.0, -1.0, 0.5, 1.0078125, 1e38, -3.0})
        BOOST_CHECK_SMALL(round(v) / (v ? v : 1) - (v != 0), 1.0 / 256);

    // Exact numbers, ties go to the even ones.
    BOOST_CHECK_EQUAL(round(1.0078125), 1.0078125);
    BOOST_CHECK_EQUAL(round(1.00390625), 1.0);
    BOOST_CHECK_EQUAL(round(1.01171875), 1.015625);
    BOOST_CHECK_EQUAL(round(1.004), 1.0078125);
    BOOST_CHECK_EQUAL(round(-1.004), -1.0078125);

    const double inf = std::numeric_limits<double>::infinity();
    BOOST_CHECK_EQUAL(round(inf), inf);
    BOOST_CHECK(std::isnan(round(std::numeric_limits<double>::quiet_NaN())));

    for(int i = 0; i < 1000; ++i) {
        const double v = std::ldexp(rnd(), static_cast<int>(rng() % 200) - 100);
        BOOST_CHECK(std::abs(round(v) - v) <= std::abs(v) / 256);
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

// The solver uses the exact matrix, so the solution has the full precision.
BOOST_AUTO_TEST_CASE(bfloat16_preconditioner)
{
    typedef amgcl::make_solver<
        amgcl::amg<
            backend::builtin_sell_bf16<float>,
            amgcl::runtime::coarsening::wrapper,
            amgcl::runtime::relaxation::wrapper
            >,
        amgcl::runtime::solver::wrapper< backend::builtin_sell<double> >
        > Solver;

    problem p;
    auto A = std::tie(p.n, p.ptr, p.col, p.val);

    for(std::string relax : {"spai0", "ilu0", "chebyshev", "gauss_seidel", "spai1"}) {
        BOOST_TEST_CONTEXT(relax) {
            boost::property_tree::ptree prm;
            prm.put("solver.type", "bicgstab");
            prm.put("solver.tol", 1e-10);
            prm.put("precond.relax.type", relax);
            prm.put("precond.coarse_enough", 100);

            std::vector<double> x, y(p.n, 0.0), r(p.n);
            const auto a = solve< backend::builtin<double>, backend::builtin<double> >(p, prm, x);

            Solver S(A, prm);
            const auto b = S(backend::sell<double>(A), p.rhs, y);
            BOOST_CHECK(std::get<0>(b) <= std::get<0>(a) + 2);

            backend::residual(p.rhs, backend::crs<double>(A), y, r);
            BOOST_CHECK_SMALL(
                    std::sqrt(backend::inner_product(r, r) / backend::inner_product(p.rhs, p.rhs)), 1e-9);
        }
    }

    BOOST_CHECK((backend::approximate_matrix< backend::builtin_sell_bf16<float> >::value));
    BOOST_CHECK((!backend::approximate_matrix< backend::builtin_sell<float> >::value));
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
