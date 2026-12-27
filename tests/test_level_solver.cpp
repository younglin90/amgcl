#define BOOST_TEST_MODULE TestLevelSolver
#include <boost/test/unit_test.hpp>

#include <complex>
#include <cstddef>
#include <memory>
#include <random>
#include <set>
#include <vector>

#ifdef _OPENMP
#  include <omp.h>
#endif

#include <amgcl/backend/builtin.hpp>
#include <amgcl/relaxation/detail/level_solver.hpp>
#include <amgcl/value_type/complex.hpp>
#include <amgcl/value_type/static_matrix.hpp>

namespace detail = amgcl::relaxation::detail;

// Compares the solver that processes several rows at once with the substitution
// in the natural order.

namespace {

struct threads {
#ifdef _OPENMP
    int previous;
    explicit threads(int n) : previous(omp_get_max_threads()) { omp_set_num_threads(n); }
    ~threads() { omp_set_num_threads(previous); }
#else
    explicit threads(int) {}
#endif
};

typedef amgcl::static_matrix<double, 2, 2> block;

template <class T>
struct make_value {
    static T get(double v) { return static_cast<T>(v); }
};

template <class T>
struct make_value< std::complex<T> > {
    static std::complex<T> get(double v) { return std::complex<T>(v, 0.5 * v); }
};

template <>
struct make_value<block> {
    static block get(double v) {
        block b;
        for(int i = 0; i < 2; ++i) for(int j = 0; j < 2; ++j) b(i, j) = v / (1 + i + 2 * j);
        return b;
    }
};

// Strictly triangular matrix.
struct pattern {
    bool lower;
    std::vector<ptrdiff_t> ptr, col;

    explicit pattern(bool lower) : lower(lower), ptr(1, 0) {}

    void next() { ptr.push_back(col.size()); }

    template <class V>
    amgcl::backend::crs<V, ptrdiff_t, ptrdiff_t> matrix() const {
        std::mt19937 rng(13);
        std::vector<V> val;
        for(size_t j = 0; j < col.size(); ++j)
            val.push_back(make_value<V>::get(1e-3 * (rng() % 100) - 0.05));
        const ptrdiff_t n = ptr.size() - 1;
        return amgcl::backend::crs<V, ptrdiff_t, ptrdiff_t>(n, n, ptr, col, val);
    }
};

// 7-point stencil in the lexicographic order
pattern grid(ptrdiff_t nx, ptrdiff_t ny, ptrdiff_t nz, bool lower) {
    pattern p(lower);
    for(ptrdiff_t k = 0; k < nz; ++k)
        for(ptrdiff_t j = 0; j < ny; ++j)
            for(ptrdiff_t i = 0; i < nx; ++i) {
                const ptrdiff_t idx = (k * ny + j) * nx + i;
                if (lower) {
                    if (k > 0) p.col.push_back(idx - nx * ny);
                    if (j > 0) p.col.push_back(idx - nx);
                    if (i > 0) p.col.push_back(idx - 1);
                } else {
                    if (i + 1 < nx) p.col.push_back(idx + 1);
                    if (j + 1 < ny) p.col.push_back(idx + nx);
                    if (k + 1 < nz) p.col.push_back(idx + nx * ny);
                }
                p.next();
            }
    return p;
}

// Rows of different length, and some of these are empty.
pattern scattered(ptrdiff_t n, bool lower) {
    std::mt19937 rng(42);
    pattern p(lower);
    for(ptrdiff_t i = 0; i < n; ++i) {
        const ptrdiff_t m = lower ? i : n - 1 - i;
        std::set<ptrdiff_t> c;
        if (m)
            for(int k = rng() % (i % 50 ? 6 : 40); k > 0; --k)
                c.insert(lower ? rng() % m : i + 1 + rng() % m);
        p.col.insert(p.col.end(), c.begin(), c.end());
        p.next();
    }
    return p;
}

template <class Vector>
double difference(const Vector &a, const Vector &b) {
    double d = 0, s = 0;
    for(size_t i = 0; i < a.size(); ++i) {
        d = std::max<double>(d, amgcl::math::norm(a[i] - b[i]));
        s = std::max<double>(s, amgcl::math::norm(b[i]));
    }
    return d / s;
}

template <class V, class Index, class X, bool lower>
void check(const pattern &p, double tol) {
    typedef typename amgcl::math::rhs_of<V>::type rhs_type;

    const auto A = p.matrix<V>();
    const ptrdiff_t n = A.nrows;

    std::vector<V> D(n);
    std::vector<X> f(n);
    for(ptrdiff_t i = 0; i < n; ++i) {
        D[i] = make_value<V>::get(0.5 + 0.01 * (i % 13));
        f[i] = amgcl::math::constant<X>(1.0 + i % 7);
    }

    std::vector<X> expected = f;
    for(ptrdiff_t k = 0; k < n; ++k) {
        const ptrdiff_t i = lower ? k : n - 1 - k;
        rhs_type s = amgcl::math::zero<rhs_type>();
        for(ptrdiff_t j = A.ptr[i]; j < A.ptr[i+1]; ++j) s += A.val[j] * expected[A.col[j]];
        if (lower)
            expected[i] -= s;
        else
            expected[i] = D[i] * (expected[i] - s);
    }

    for(int setup : {1, 2, 3, 4, 8}) {
        std::unique_ptr< detail::level_solver<V, Index, lower> > S;
        {
            threads t(setup);
            detail::level_schedule levels(A, lower, setup);
            S.reset(new detail::level_solver<V, Index, lower>(levels, A, D));
        }

        for(int solve : {1, 3, 4}) {
            BOOST_TEST_CONTEXT("n: " << n << ", lower: " << lower << ", threads: " << setup << ", " << solve) {
                threads t(solve);
                std::vector<X> x = f;
                S->solve(x);
                BOOST_CHECK_SMALL(difference(x, expected), tol);
            }
        }
    }
}

template <class V, class Index, class X>
void check(double tol) {
    for(bool lower : {true, false}) {
        std::vector<pattern> problems;
        problems.push_back(grid(32, 24, 24, lower)); // blocks of rows
        problems.push_back(grid(37, 25, 21, lower)); // blocks of different size
        problems.push_back(grid(2000, 9, 3, lower)); // few blocks in a level
        problems.push_back(scattered(3000, lower));
        for(int n : {1, 2, 9, 33}) problems.push_back(scattered(n, lower));

        for(const auto &p : problems) {
            if (lower)
                check<V, Index, X, true >(p, tol);
            else
                check<V, Index, X, false>(p, tol);
        }
    }
}

} // namespace

BOOST_AUTO_TEST_SUITE( test_level_solver )

BOOST_AUTO_TEST_CASE(double_precision) { check<double, int, double>(1e-14); }
BOOST_AUTO_TEST_CASE(single_precision) { check<float,  int, float >(1e-6);  }
BOOST_AUTO_TEST_CASE(mixed_precision)  { check<float,  int, double>(1e-6);  }
BOOST_AUTO_TEST_CASE(large_indices)    { check<double, ptrdiff_t, double>(1e-14); }
BOOST_AUTO_TEST_CASE(complex_values)   { check<std::complex<double>, int, std::complex<double>>(1e-14); }

BOOST_AUTO_TEST_CASE(block_values) {
    typedef amgcl::math::rhs_of<block>::type rhs;
    check<block, int,       rhs>(1e-14);
    check<block, ptrdiff_t, rhs>(1e-14);
}

// Each of the rows belongs to a single task, and only depends on the rows of
// the preceding levels, or on the preceding steps of the same lane.
BOOST_AUTO_TEST_CASE(storage) {
    typedef detail::interleaved_rows<int, 8> rows_type;

    for(const auto &p : {grid(32, 24, 24, true), grid(37, 25, 21, true), scattered(3000, true)}) {
        const auto A = p.matrix<double>();
        const ptrdiff_t n = A.nrows;

        for(int ntasks : {1, 3, 4}) {
            detail::level_schedule levels(A, true, ntasks);
            if (n == 3000)
                BOOST_CHECK(!levels.has_blocks());
            else if (ntasks == 1)
                BOOST_CHECK(levels.has_blocks());

            std::vector<ptrdiff_t> level(n, -1), lane(n, -1), step(n, -1);
            ptrdiff_t lanes = 0, full = 0;

            for(int id = 0; id < ntasks; ++id) {
                rows_type R(levels, id, ntasks, [&](ptrdiff_t i) { return A.ptr[i+1] - A.ptr[i]; });
                BOOST_CHECK_EQUAL(R.levels(), levels.size());

                ptrdiff_t steps = 0, slots = 0;
                for(ptrdiff_t l = 0; l < R.levels(); ++l) {
                    R.for_each(l, [&](const rows_type::group &g, const int *first) {
                        BOOST_CHECK_EQUAL(g.step, steps);
                        BOOST_CHECK_EQUAL(g.slot, slots);
                        steps += g.steps;
                        slots += g.steps * g.lanes;
                        if (g.lanes > 1) full += g.steps * g.lanes;

                        for(int k = 0; k < g.lanes; ++k, ++lanes) {
                            if (k > 0 && first[k] == first[0]) continue;
                            for(int s = 0; s < g.steps; ++s) {
                                const ptrdiff_t i = first[k] + s;
                                BOOST_REQUIRE_EQUAL(level[i], -1);
                                level[i] = l; lane[i] = lanes; step[i] = s;
                            }
                        }
                    });
                }
                BOOST_CHECK_EQUAL(R.steps(), steps);
                BOOST_CHECK_EQUAL(R.slots(), slots);
            }

            ptrdiff_t missing = 0, bad = 0;
            for(ptrdiff_t i = 0; i < n; ++i) {
                if (level[i] < 0) ++missing;
                for(ptrdiff_t j = A.ptr[i]; j < A.ptr[i+1]; ++j) {
                    const ptrdiff_t c = A.col[j];
                    if (level[c] >= level[i] && !(lane[c] == lane[i] && step[c] < step[i])) ++bad;
                }
            }
            BOOST_CHECK_EQUAL(missing, 0);
            BOOST_CHECK_EQUAL(bad, 0);
            BOOST_CHECK_GT(full, n / 2); // most of the rows are processed together
        }
    }
}

BOOST_AUTO_TEST_SUITE_END()
