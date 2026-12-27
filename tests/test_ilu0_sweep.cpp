#define BOOST_TEST_MODULE TestIlu0Sweep
#include <boost/test/unit_test.hpp>

#include <algorithm>
#include <complex>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <vector>

#ifdef _OPENMP
#  include <omp.h>
#endif

#include <amgcl/adapter/crs_tuple.hpp>
#include <amgcl/amg.hpp>
#include <amgcl/backend/builtin.hpp>
#include <amgcl/coarsening/smoothed_aggregation.hpp>
#include <amgcl/make_solver.hpp>
#include <amgcl/relaxation/detail/ilu0_sweep.hpp>
#include <amgcl/relaxation/ilu0.hpp>
#include <amgcl/solver/bicgstab.hpp>
#include <amgcl/value_type/complex.hpp>
#include <amgcl/value_type/static_matrix.hpp>

#include "convection_diffusion.hpp"

// ILU0 may compute the residual together with the triangular solutions. This
// should be the same as doing that separately.

namespace detail = amgcl::relaxation::detail;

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

const int thread_counts[] = {1, 2, 3, 4, 8};

// The off-diagonal blocks are not symmetric and do not commute.
template <class T>
struct make_value {
    static T get(double v, bool) { return static_cast<T>(v); }
};

template <class T>
struct make_value< std::complex<T> > {
    static std::complex<T> get(double v, bool diagonal) {
        return std::complex<T>(v, diagonal ? 0.5 : 0.1 * v);
    }
};

template <class T, int N>
struct make_value< amgcl::static_matrix<T, N, N> > {
    static amgcl::static_matrix<T, N, N> get(double v, bool diagonal) {
        amgcl::static_matrix<T, N, N> x;
        for(int i = 0; i < N; ++i)
            for(int j = 0; j < N; ++j)
                x(i, j) = i == j ? v : (diagonal ? 0.1 : 0.05 * v) * (i - 2 * j);
        return x;
    }
};

struct problem {
    std::vector<ptrdiff_t> ptr, col;
    std::vector<double>    val;

    ptrdiff_t rows() const { return ptr.size() - 1; }

    template <class V>
    std::shared_ptr< amgcl::backend::crs<V, ptrdiff_t, ptrdiff_t> > matrix() const {
        std::vector<V> v;
        for(ptrdiff_t i = 0; i < rows(); ++i)
            for(ptrdiff_t j = ptr[i]; j < ptr[i+1]; ++j)
                v.push_back(val[j] == 0 ? amgcl::math::zero<V>() : make_value<V>::get(val[j], col[j] == i));

        auto A = std::make_shared< amgcl::backend::crs<V, ptrdiff_t, ptrdiff_t> >(rows(), rows(), ptr, col, v);
        amgcl::backend::sort_rows(*A);
        return A;
    }
};

problem grid(ptrdiff_t m) {
    problem p;
    convection_diffusion(m, 10, true, p.ptr, p.col, p.val);
    return p;
}

// Convection on a 2D grid, the size does not divide into full blocks.
problem grid2d(ptrdiff_t nx, ptrdiff_t ny) {
    problem p;
    p.ptr.push_back(0);
    for(ptrdiff_t j = 0; j < ny; ++j)
        for(ptrdiff_t i = 0; i < nx; ++i) {
            const ptrdiff_t idx = j * nx + i;
            auto add = [&](bool inside, ptrdiff_t c, double v) {
                if (inside) { p.col.push_back(c); p.val.push_back(v); }
            };
            add(j > 0,      idx - nx, -1.3);
            add(i > 0,      idx - 1,  -1.7 - 0.01 * (j % 5));
            add(true,       idx,      5);
            add(i + 1 < nx, idx + 1,  -0.6);
            add(j + 1 < ny, idx + nx, -0.8 + 0.01 * (i % 3));
            p.ptr.push_back(p.col.size());
        }
    return p;
}

// The rows of the matrix in a random order.
problem shuffled(const problem &p) {
    const ptrdiff_t n = p.rows();
    std::vector<ptrdiff_t> order(n), number(n);

    std::iota(order.begin(), order.end(), 0);
    std::shuffle(order.begin(), order.end(), std::mt19937(42));
    for(ptrdiff_t i = 0; i < n; ++i) number[order[i]] = i;

    problem q;
    q.ptr.push_back(0);
    for(ptrdiff_t i : order) {
        for(ptrdiff_t j = p.ptr[i]; j < p.ptr[i+1]; ++j) {
            q.col.push_back(number[p.col[j]]);
            q.val.push_back(p.val[j]);
        }
        q.ptr.push_back(q.col.size());
    }
    return q;
}

// Explicit zeros in some of the rows, or both in the rows and the columns.
problem decoupled(problem p, ptrdiff_t k, bool symmetric) {
    for(ptrdiff_t i = 0; i < p.rows(); ++i)
        for(ptrdiff_t j = p.ptr[i]; j < p.ptr[i+1]; ++j)
            if (p.col[j] != i && (i % k == 0 || (symmetric && p.col[j] % k == 0))) p.val[j] = 0;
    return p;
}

// The sparsity pattern is not symmetric.
problem one_way(const problem &p) {
    problem q;
    q.ptr.push_back(0);
    for(ptrdiff_t i = 0; i < p.rows(); ++i) {
        for(ptrdiff_t j = p.ptr[i]; j < p.ptr[i+1]; ++j) {
            if (p.col[j] != i && (i + 2 * p.col[j]) % 5 == 0) continue;
            q.col.push_back(p.col[j]);
            q.val.push_back(p.val[j]);
        }
        q.ptr.push_back(q.col.size());
    }
    return q;
}

// There is a fill-in with the nine-point stencil.
problem nine_points(ptrdiff_t m) {
    problem p;
    p.ptr.push_back(0);
    for(ptrdiff_t j = 0; j < m; ++j)
        for(ptrdiff_t i = 0; i < m; ++i) {
            for(ptrdiff_t k = std::max<ptrdiff_t>(j - 1, 0); k < std::min(j + 2, m); ++k)
                for(ptrdiff_t l = std::max<ptrdiff_t>(i - 1, 0); l < std::min(i + 2, m); ++l) {
                    p.col.push_back(k * m + l);
                    p.val.push_back(k == j && l == i ? 9 : -1 - 0.1 * (l - i));
                }
            p.ptr.push_back(p.col.size());
        }
    return p;
}

template <class X>
std::vector<X> vec(ptrdiff_t n, double a, int m) {
    std::vector<X> x(n);
    for(ptrdiff_t i = 0; i < n; ++i) x[i] = amgcl::math::constant<X>(a + 0.1 * (i % m));
    return x;
}

template <class Vector>
double difference(const Vector &a, const Vector &b) {
    double d = 0, s = 0;
    for(size_t i = 0; i < a.size(); ++i) {
        const double e = amgcl::math::norm(a[i] - b[i]);
        if (!(e == e)) return e;
        d = std::max<double>(d, e);
        s = std::max<double>(s, amgcl::math::norm(b[i]));
    }
    return d / s;
}

// Compares the relaxation with the serial version, which works with the
// residual. If the matrix is spoiled after the setup, then the former does not
// use it when the residual is computed on the fly.
template <class V, class X>
void check(const problem &p, bool fused, double tol, double damping = 1) {
    typedef amgcl::backend::builtin<V>       Backend;
    typedef amgcl::relaxation::ilu0<Backend> ilu0;

    const ptrdiff_t n = p.rows();
    const auto A = p.matrix<V>();
    const auto f = vec<X>(n, 1, 7), x0 = vec<X>(n, -0.5, 11);

    typename ilu0::params prm;
    typename Backend::params bprm;
    prm.damping = damping;

    std::vector<X> tmp(n), relaxed = x0, solved(n), zero(n);
    prm.solve.serial = true;
    {
        ilu0 R(*A, prm, bprm);
        R.apply_post(*A, f, relaxed, tmp);
        R.apply_pre_zero(*A, f, zero, tmp);
        R.apply(*A, f, solved);
    }

    prm.solve.serial = false;
    for(int nt : thread_counts) {
        BOOST_TEST_CONTEXT("n: " << n << ", threads: " << nt) {
            threads t(nt);
            auto B = p.matrix<V>();
            ilu0 R(*B, prm, bprm);

            std::vector<X> x = x0;
            R.apply_post(*B, f, x, tmp);
            BOOST_CHECK_SMALL(difference(x, relaxed), tol);

            x = x0;
            R.apply_pre(*B, f, x, tmp);
            BOOST_CHECK_SMALL(difference(x, relaxed), tol);

            R.apply_pre_zero(*B, f, x, tmp);
            BOOST_CHECK_SMALL(difference(x, zero), tol);

            R.apply(*B, f, x);
            BOOST_CHECK_SMALL(difference(x, solved), tol);

            // The right-hand side may be stored in the temporary vector.
            x = x0; tmp = f;
            R.apply_post(*B, tmp, x, tmp);
            BOOST_CHECK_SMALL(difference(x, relaxed), tol);

            // Another matrix
            x = x0;
            R.apply_post(*A, f, x, tmp);
            BOOST_CHECK_SMALL(difference(x, relaxed), tol);

#ifdef _OPENMP
            if (nt == 2 || nt == 3) {
                typedef typename amgcl::math::scalar_of<V>::type S;
                B->val[0] = std::numeric_limits<S>::quiet_NaN() * B->val[0];
                x = x0;
                R.apply_post(*B, f, x, tmp);
                // Under passive waiting, a narrow unblocked wavefront
                // deliberately reads A instead of using the saved sweep.
                // Predict that choice from the unmodified sparsity pattern.
                bool expected = fused;
                const char *policy = std::getenv("OMP_WAIT_POLICY");
                if (expected && policy) {
                    policy += std::strspn(policy, " \t");
                    if (*policy == 'p' || *policy == 'P') {
                        detail::level_schedule levels(*A, true, nt);
                        ptrdiff_t lower = 0;
                        for (ptrdiff_t i = 0; i < n; ++i)
                            for (auto j = A->ptr[i]; j < A->ptr[i+1]; ++j)
                                if (A->col[j] < i && !amgcl::math::is_zero(A->val[j])) ++lower;
                        expected = levels.has_blocks() ||
                            lower + 4.0*n > 1024.0*nt*levels.size();
                    }
                }
                BOOST_CHECK_EQUAL(difference(x, relaxed) <= tol, expected);
            }
#else
            (void)fused;
#endif
        }
    }
}

template <class V, class Index>
void check_storage(const problem &p, int setup, int solve) {
    typedef typename amgcl::math::rhs_of<V>::type X;
    typedef amgcl::backend::builtin<V>       Backend;
    typedef typename Backend::matrix         matrix;

    const auto A = p.matrix<V>();
    const ptrdiff_t n = p.rows();

    // Split the matrix and compute the diagonal of the factorization.
    std::vector<ptrdiff_t> lptr(1, 0), uptr(1, 0), lcol, ucol;
    std::vector<V> lval, uval, a(n), D(n);
    for(ptrdiff_t i = 0; i < n; ++i) {
        for(ptrdiff_t j = A->ptr[i]; j < A->ptr[i+1]; ++j) {
            const ptrdiff_t c = A->col[j];
            if (c < i)  { lcol.push_back(c); lval.push_back(A->val[j]); }
            if (c > i)  { ucol.push_back(c); uval.push_back(A->val[j]); }
            if (c == i) { a[i] = A->val[j]; }
        }
        lptr.push_back(lcol.size());
        uptr.push_back(ucol.size());

        D[i] = a[i];
        for(ptrdiff_t j = lptr[i]; j < lptr[i+1]; ++j)
            for(ptrdiff_t k = uptr[lcol[j]]; k < uptr[lcol[j]+1]; ++k)
                if (ucol[k] == i) D[i] -= lval[j] * D[lcol[j]] * uval[k];
        D[i] = amgcl::math::inverse(D[i]);
    }

    matrix L(n, n, lptr, lcol, lval), U(n, n, uptr, ucol, uval);

    std::unique_ptr< detail::ilu0_sweep<V, Index> > S;
    {
        threads t(setup);
        detail::level_schedule levels(*A, true, setup);
        BOOST_REQUIRE(levels.reversible(*A));
        S.reset(new detail::ilu0_sweep<V, Index>(levels, L, a, U, D));
    }

    // Do the same step by step
    const auto f = vec<X>(n, 1, 7);
    std::vector<X> x = vec<X>(n, -0.5, 11), y = x, r(n), w = f;

    amgcl::backend::residual(f, *A, y, r);
    for(std::vector<X> *z : {&r, &w}) {
        for(ptrdiff_t i = 0; i < n; ++i) {
            for(ptrdiff_t j = lptr[i]; j < lptr[i+1]; ++j) (*z)[i] -= lval[j] * (*z)[lcol[j]];
            (*z)[i] = D[i] * (*z)[i];
        }
        for(ptrdiff_t i = n; i-- > 0; ) {
            X s = amgcl::math::zero<X>();
            for(ptrdiff_t j = uptr[i]; j < uptr[i+1]; ++j) s += uval[j] * (*z)[ucol[j]];
            (*z)[i] -= D[i] * s;
        }
    }
    for(ptrdiff_t i = 0; i < n; ++i) y[i] += r[i];

    BOOST_TEST_CONTEXT("n: " << n << ", threads: " << setup << ", " << solve) {
        threads t(solve);

        std::vector<X> tmp(n);
        S->relax(f, x, tmp);
        BOOST_CHECK_SMALL(difference(x, y), 1e-13);

        x = f;
        S->solve(x);
        BOOST_CHECK_SMALL(difference(x, w), 1e-13);
    }
}

typedef amgcl::static_matrix<double, 3, 3> block;
typedef amgcl::static_matrix<double, 3, 1> block_rhs;

} // namespace

BOOST_AUTO_TEST_SUITE( test_ilu0_sweep )

BOOST_AUTO_TEST_CASE(structured_grids) {
    check<double, double>(grid(32), true, 1e-12);
    check<double, double>(grid2d(1001, 67), true, 1e-12);
}

BOOST_AUTO_TEST_CASE(scattered_rows) { check<double, double>(shuffled(grid(24)), true, 1e-12); }

BOOST_AUTO_TEST_CASE(fill_in) { check<double, double>(nine_points(120), false, 1e-12); }

BOOST_AUTO_TEST_CASE(nonsymmetric_pattern) { check<double, double>(one_way(shuffled(grid(24))), false, 1e-12); }

BOOST_AUTO_TEST_CASE(damping) { check<double, double>(grid(32), true, 1e-12, 0.8); }

BOOST_AUTO_TEST_CASE(explicit_zeros) {
    check<double, double>(decoupled(grid(32), 5, true), true, 1e-12);
    check<double, double>(decoupled(shuffled(grid(24)), 5, false), true, 1e-12);
}

BOOST_AUTO_TEST_CASE(small_matrices) {
    for(int m = 1; m < 5; ++m) check<double, double>(grid(m), false, 1e-12);
}

BOOST_AUTO_TEST_CASE(other_value_types) {
    check<float, float >(grid(32), true, 1e-5);
    check<float, double>(grid(32), true, 1e-5);
    check<std::complex<double>, std::complex<double>>(grid(24), true, 1e-12);
    check<block, block_rhs>(grid(24), true, 1e-12);
    check<block, block_rhs>(shuffled(grid(16)), true, 1e-12);
}

BOOST_AUTO_TEST_CASE(storage) {
    for(const auto &p : {grid(32), shuffled(grid(16)), grid2d(1001, 21), grid2d(5, 5)}) {
        for(int setup : {1, 3, 4}) {
            for(int solve : {1, 4, 5}) {
                check_storage<double, int      >(p, setup, solve);
                check_storage<double, ptrdiff_t>(p, setup, solve);
            }
        }
        check_storage<block, ptrdiff_t>(p, 4, 4);
    }
}

// The number of iterations should not change.
BOOST_AUTO_TEST_CASE(amg) {
    typedef amgcl::backend::builtin<double> Backend;
    typedef amgcl::make_solver<
        amgcl::amg<Backend, amgcl::coarsening::smoothed_aggregation, amgcl::relaxation::ilu0>,
        amgcl::solver::bicgstab<Backend>
        > Solver;

    const problem p = grid(32);
    const ptrdiff_t n = p.rows();
    const std::vector<double> f(n, 1.0);

    size_t expected = 0;
    for(int serial = 1; serial >= 0; --serial) {
        for(int nt : {2, 4}) {
            threads t(nt);

            Solver::params prm;
            prm.precond.relax.solve.serial = serial;
            Solver solve(std::tie(n, p.ptr, p.col, p.val), prm);

            size_t iters;
            double error;
            std::vector<double> x(n, 0.0);
            std::tie(iters, error) = solve(f, x);

            BOOST_CHECK_SMALL(error, 1e-8);
            if (!expected) expected = iters;
            BOOST_CHECK_EQUAL(iters, expected);
        }
    }
}

BOOST_AUTO_TEST_SUITE_END()
