#define BOOST_TEST_MODULE TestIlu0Setup
#include <boost/test/unit_test.hpp>

#include <algorithm>
#include <complex>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#ifdef _OPENMP
#  include <omp.h>
#endif

#include <amgcl/backend/builtin.hpp>
#include <amgcl/relaxation/ilu0.hpp>
#include <amgcl/relaxation/iluk.hpp>
#include <amgcl/relaxation/ilut.hpp>
#include <amgcl/value_type/complex.hpp>
#include <amgcl/value_type/static_matrix.hpp>

#include "convection_diffusion.hpp"

// Compares ILU0 and the parallel triangular solver with the simplest possible
// serial implementations for several numbers of threads.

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

// Allowed difference, in the units of the machine precision.
// The results do not depend on the number of threads with deterministic
// reductions, unless the compiler uses fused multiply-add instructions in some
// of the loops and not in the others.
#if !defined(AMGCL_DETERMINISTIC_REDUCTIONS) || defined(__FMA__) || defined(__FP_FAST_FMA)
const double rounding = 100;
#else
const double rounding = 0;
#endif

template <class V>
double epsilon() {
    return std::numeric_limits<typename amgcl::math::scalar_of<V>::type>::epsilon();
}

// Values of the test matrices are made of scalars. The off-diagonal blocks are
// not symmetric and do not commute.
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

    double& at(ptrdiff_t i, ptrdiff_t c) {
        for(ptrdiff_t j = ptr[i]; j < ptr[i+1]; ++j) if (col[j] == c) return val[j];
        BOOST_FAIL("not in the sparsity pattern");
        return val[0];
    }

    void drop(ptrdiff_t i, ptrdiff_t c) {
        ptrdiff_t j = &at(i, c) - val.data();
        col.erase(col.begin() + j);
        val.erase(val.begin() + j);
        for(ptrdiff_t k = i; k < rows(); ++k) --ptr[k+1];
    }

    template <class V, class C, class P>
    std::shared_ptr< amgcl::backend::crs<V, C, P> > matrix() const {
        std::vector<V> v;
        for(ptrdiff_t i = 0; i < rows(); ++i)
            for(ptrdiff_t j = ptr[i]; j < ptr[i+1]; ++j)
                v.push_back(val[j] == 0 ? amgcl::math::zero<V>() : make_value<V>::get(val[j], col[j] == i));

        auto A = std::make_shared< amgcl::backend::crs<V, C, P> >(rows(), rows(), ptr, col, v);
        amgcl::backend::sort_rows(*A);
        return A;
    }
};

// Convection-diffusion in the lexicographic order: the levels are made of
// blocks of rows if there are enough of these.
problem grid(ptrdiff_t m) {
    problem p;
    convection_diffusion(m, 10, true, p.ptr, p.col, p.val);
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

// Explicit zeros in the matrix: some of the unknowns are decoupled.
problem decoupled(problem p, ptrdiff_t k) {
    for(ptrdiff_t i = 0; i < p.rows(); i += k)
        for(ptrdiff_t j = p.ptr[i]; j < p.ptr[i+1]; ++j)
            if (p.col[j] != i) p.val[j] = 0;
    return p;
}

// Diagonally dominant matrix with random columns.
problem random_matrix(ptrdiff_t n, int width) {
    std::mt19937 rng(7);
    problem p;
    p.ptr.push_back(0);
    for(ptrdiff_t i = 0; i < n; ++i) {
        std::vector<ptrdiff_t> c(1, i);
        for(int j = 0; j < width; ++j) c.push_back(rng() % n);
        std::sort(c.begin(), c.end());
        c.erase(std::unique(c.begin(), c.end()), c.end());
        for(ptrdiff_t j : c) {
            p.col.push_back(j);
            p.val.push_back(j == i ? width : -0.5 - 1e-3 * (rng() % 500));
        }
        p.ptr.push_back(p.col.size());
    }
    return p;
}

// Every row depends on the previous one: there is nothing to parallelize.
problem tridiagonal(ptrdiff_t n) {
    problem p;
    p.ptr.push_back(0);
    for(ptrdiff_t i = 0; i < n; ++i) {
        for(ptrdiff_t j = std::max<ptrdiff_t>(i - 1, 0); j < std::min(i + 2, n); ++j) {
            p.col.push_back(j);
            p.val.push_back(i == j ? 2 : -1);
        }
        p.ptr.push_back(p.col.size());
    }
    return p;
}

template <class V>
std::vector<typename amgcl::math::rhs_of<V>::type> rhs(ptrdiff_t n) {
    typedef typename amgcl::math::rhs_of<V>::type R;
    std::vector<R> f(n);
    for(ptrdiff_t i = 0; i < n; ++i)
        f[i] = amgcl::math::constant<R>(1.0 + i % 7);
    return f;
}

// Solves LUx = f where L and U are the textbook ILU0 factors.
template <class V, class C, class P>
std::vector<typename amgcl::math::rhs_of<V>::type> reference(const amgcl::backend::crs<V, C, P> &A) {
    const ptrdiff_t n = A.nrows;
    std::vector<V> a(A.val, A.val + A.nnz);
    std::vector<ptrdiff_t> dia(n);

    auto find = [&](ptrdiff_t i, ptrdiff_t c) -> ptrdiff_t {
        auto j = std::lower_bound(A.col + A.ptr[i], A.col + A.ptr[i+1], static_cast<C>(c));
        return j != A.col + A.ptr[i+1] && *j == c ? j - A.col : -1;
    };

    for(ptrdiff_t i = 0; i < n; ++i) dia[i] = find(i, i);

    for(ptrdiff_t i = 0; i < n; ++i) {
        for(ptrdiff_t j = A.ptr[i]; j < dia[i]; ++j) {
            const ptrdiff_t c = A.col[j];
            a[j] = a[j] * amgcl::math::inverse(a[dia[c]]);
            for(ptrdiff_t k = dia[c] + 1; k < A.ptr[c+1]; ++k) {
                const ptrdiff_t p = find(i, A.col[k]);
                if (p >= 0) a[p] -= a[j] * a[k];
            }
        }
    }

    auto x = rhs<V>(n);
    for(ptrdiff_t i = 0; i < n; ++i)
        for(ptrdiff_t j = A.ptr[i]; j < dia[i]; ++j) x[i] -= a[j] * x[A.col[j]];
    for(ptrdiff_t i = n; i-- > 0; ) {
        for(ptrdiff_t j = dia[i] + 1; j < A.ptr[i+1]; ++j) x[i] -= a[j] * x[A.col[j]];
        x[i] = amgcl::math::inverse(a[dia[i]]) * x[i];
    }
    return x;
}

template <class Vector>
double difference(const Vector &a, const Vector &b) {
    // This is called from parallel regions, and the Boost.Test macros are not
    // thread-safe.
    if (a.size() != b.size()) return std::numeric_limits<double>::infinity();

    double d = 0, s = 0;
    for(size_t i = 0; i < a.size(); ++i) {
        d = std::max<double>(d, amgcl::math::norm(a[i] - b[i]));
        s = std::max<double>(s, amgcl::math::norm(b[i]));
    }
    return d / s;
}

template <class Relax, class Matrix>
std::vector<typename amgcl::math::rhs_of<typename Matrix::value_type>::type>
relax(const Relax &R, const Matrix &A) {
    auto x = rhs<typename Matrix::value_type>(A.nrows);
    auto f = x;
    R.apply(A, f, x);
    return x;
}

template <class V, class C, class P>
void check(const problem &p, double tol = 1e-12) {
    typedef amgcl::backend::builtin<V, C, P> Backend;
    typedef amgcl::relaxation::ilu0<Backend> ilu0;

    auto A = p.template matrix<V, C, P>();
    const auto expected = reference(*A);

    typename ilu0::params prm;
    typename Backend::params bprm;

    // First, the same solver for the factors that should be the same, then
    // the solver that depends on the number of threads.
    for(int serial = 1; serial >= 0; --serial) {
        prm.solve.serial = serial;
        prm.balance_setup = !serial;
        std::vector<typename amgcl::math::rhs_of<V>::type> first;

        for(int nt : thread_counts) {
            BOOST_TEST_CONTEXT("threads: " << nt << ", serial: " << serial) {
                threads t(nt);
                ilu0 R(*A, prm, bprm);
                auto x = relax(R, *A);

                BOOST_CHECK_SMALL(difference(x, expected), tol);

                if (first.empty())
                    first = x;
                else
                    BOOST_CHECK_LE(difference(x, first), rounding * epsilon<V>());
            }
        }
    }
}

typedef amgcl::backend::builtin<double>    Backend;
typedef amgcl::relaxation::ilu0<Backend>   ilu0;

std::string error(const problem &p) {
    auto A = p.matrix<double, ptrdiff_t, ptrdiff_t>();
    try {
        ilu0 R(*A, ilu0::params(), Backend::params());
    } catch(const std::exception &e) {
        return e.what();
    }
    return "";
}

} // namespace

BOOST_AUTO_TEST_SUITE( test_ilu0_setup )

BOOST_AUTO_TEST_CASE(spectral_damping)
{
    // SPD with positive pivots, but rho((LU)^-1 A) is about 10.49.
    const problem p = {
        {0,3,7,10,14,17},
        {0,1,2, 0,1,3,4, 0,2,3, 1,2,3,4, 1,3,4},
        {1,.7,.4, .7,1,-.2,-.3, .4,1,.8, -.2,.8,1,-.2, -.3,-.2,1}
    };
    auto A = p.matrix<double, ptrdiff_t, ptrdiff_t>();
    for (bool serial : {true, false}) {
        ilu0::params prm;
        prm.solve.serial = serial;
        ilu0 plain(*A, prm, Backend::params());
        prm.damping_iters = 12;
        ilu0 limited(*A, prm, Backend::params());
        BOOST_CHECK_EQUAL(plain.prm.damping, 1.0);
        BOOST_CHECK_CLOSE(limited.prm.damping, 1.5 / 10.49386779, 0.001);

        // Start along the unstable mode and apply one homogeneous sweep.
        std::vector<double> x{.056268,-.426467,.605647,-.620207,-.251981};
        std::vector<double> y(x), rhs(5,0), tmp(5);
        plain.apply_pre(*A,rhs,x,tmp);
        limited.apply_pre(*A,rhs,y,tmp);
        BOOST_CHECK_GT(amgcl::backend::inner_product(x,x), 80.0);
        BOOST_CHECK_LT(amgcl::backend::inner_product(y,y), 0.3);

        prm.damping = 0.1;
        ilu0 capped(*A, prm, Backend::params());
        BOOST_CHECK_EQUAL(capped.prm.damping, 0.1);
    }

    ilu0::params prm;
    prm.damping_iters = -1;
    BOOST_CHECK_THROW(ilu0(*A, prm, Backend::params()), std::runtime_error);
    prm.damping_iters = 12;
    prm.solve.iters = 2;
    BOOST_CHECK_THROW(ilu0(*A, prm, Backend::params()), std::runtime_error);

#ifndef AMGCL_NO_BOOST
    boost::property_tree::ptree tree;
    prm.get(tree, "");
    BOOST_CHECK_EQUAL(ilu0::params(tree).damping_iters, 12);
#endif
}

BOOST_AUTO_TEST_CASE(blocks_of_rows)  { check<double, ptrdiff_t, ptrdiff_t>(grid(40)); }
BOOST_AUTO_TEST_CASE(scattered_rows)  { check<double, ptrdiff_t, ptrdiff_t>(shuffled(grid(24))); }
BOOST_AUTO_TEST_CASE(dense_rows)      { check<double, ptrdiff_t, ptrdiff_t>(random_matrix(5000, 30)); }
BOOST_AUTO_TEST_CASE(narrow_levels)   { check<double, ptrdiff_t, ptrdiff_t>(tridiagonal(3000), 1e-9); }
BOOST_AUTO_TEST_CASE(explicit_zeros)  { check<double, ptrdiff_t, ptrdiff_t>(decoupled(grid(24), 5)); }
BOOST_AUTO_TEST_CASE(small_matrices)  { for(int n = 1; n < 5; ++n) check<double, ptrdiff_t, ptrdiff_t>(grid(n)); }
BOOST_AUTO_TEST_CASE(small_indices)   { check<double, int, int>(random_matrix(5000, 30)); }
BOOST_AUTO_TEST_CASE(single_precision){ check<float, int, ptrdiff_t>(grid(24), 1e-4); }
BOOST_AUTO_TEST_CASE(complex_values)  { check<std::complex<double>, ptrdiff_t, ptrdiff_t>(grid(24)); }

BOOST_AUTO_TEST_CASE(block_values) {
    typedef amgcl::static_matrix<double, 3, 3> block;
    check<block, ptrdiff_t, ptrdiff_t>(grid(24));
    check<block, int, int>(decoupled(shuffled(grid(16)), 5));
}

// The error of the first of the bad rows is reported.
BOOST_AUTO_TEST_CASE(errors) {
    const std::string pivot = "Zero pivot", diagonal = "No diagonal";

    for(int m : {24, 40}) {
        const problem p = grid(m);
        const ptrdiff_t n = p.rows(), i = n / 2 + 3, k = n / 3;

        for(int nt : thread_counts) {
            BOOST_TEST_CONTEXT("grid: " << m << ", threads: " << nt) {
                threads t(nt);

                problem q = p;
                q.at(0, 0) = 0;
                BOOST_CHECK(error(q).find(pivot) == 0);

                q = decoupled(p, k); // rows 0, k, 2k
                q.at(k, k) = 0;
                BOOST_CHECK(error(q).find(pivot) == 0);

                q.drop(i, i);
                BOOST_CHECK(error(q).find(pivot) == 0);

                q = p;
                q.drop(i, i);
                BOOST_CHECK(error(q).find(diagonal) == 0);

                q = decoupled(p, k);
                q.at(2 * k, 2 * k) = 0;
                q.drop(i, i);
                BOOST_CHECK(error(q).find(diagonal) == 0);

                // There is nothing to the right of the diagonal here
                q = p;
                q.drop(n - 1, n - 1);
                BOOST_CHECK(error(q).find(diagonal) == 0);

                BOOST_CHECK(error(p).empty());
            }
        }
    }
}

#ifdef _OPENMP
// The number of threads may change after the setup.
BOOST_AUTO_TEST_CASE(another_number_of_threads) {
    auto A = shuffled(grid(24)).matrix<double, ptrdiff_t, ptrdiff_t>();
    ilu0::params prm;
    prm.solve.serial = false;

    for(int setup : {2, 4, 8}) {
        std::unique_ptr<ilu0> R;
        std::vector<double> expected;
        {
            threads t(setup);
            R.reset(new ilu0(*A, prm, Backend::params()));
            expected = relax(*R, *A);
        }

        for(int solve : thread_counts) {
            threads t(solve);
            BOOST_CHECK_LE(difference(relax(*R, *A), expected), rounding * epsilon<double>());
        }

        int bad = 0;
#pragma omp parallel num_threads(4) reduction(+:bad)
        {
            std::vector<double> f = rhs<double>(A->nrows), x = f;
            R->apply(*A, f, x);
            bad += !(difference(x, expected) <= rounding * epsilon<double>());
        }
        BOOST_CHECK_EQUAL(bad, 0);
    }
}

BOOST_AUTO_TEST_CASE(inside_of_parallel_region) {
    threads t(4);
    auto A = shuffled(grid(24)).matrix<double, ptrdiff_t, ptrdiff_t>();
    ilu0::params prm;
    prm.solve.serial = false;

    const auto expected = relax(ilu0(*A, prm, Backend::params()), *A);

    int bad = 0;
#pragma omp parallel num_threads(4) reduction(+:bad)
    {
        ilu0 R(*A, prm, Backend::params());
        std::vector<double> f = rhs<double>(A->nrows), x = f;
        R.apply(*A, f, x);
        bad += !(difference(x, expected) <= rounding * epsilon<double>());
    }
    BOOST_CHECK_EQUAL(bad, 0);
}
#endif

// These share the triangular solver with ILU0.
template <class Relax>
void check_solver(const problem &p) {
    auto A = p.matrix<double, ptrdiff_t, ptrdiff_t>();

    typename Relax::params prm;
    prm.solve.serial = true;
    const auto expected = relax(Relax(*A, prm, Backend::params()), *A);

    prm.solve.serial = false;
    for(int nt : thread_counts) {
        threads t(nt);
        BOOST_CHECK_SMALL(difference(relax(Relax(*A, prm, Backend::params()), *A), expected), 1e-12);
    }
}

BOOST_AUTO_TEST_CASE(other_factorizations) {
    check_solver< amgcl::relaxation::iluk<Backend> >(grid(24));
    check_solver< amgcl::relaxation::iluk<Backend> >(shuffled(grid(16)));
    check_solver< amgcl::relaxation::ilut<Backend> >(grid(24));
    check_solver< amgcl::relaxation::ilut<Backend> >(shuffled(grid(16)));
}

BOOST_AUTO_TEST_SUITE_END()
