#define BOOST_TEST_MODULE TestSparseProducts
#include <boost/test/unit_test.hpp>

#include <algorithm>
#include <complex>
#include <memory>
#include <random>
#include <tuple>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#include <amgcl/backend/builtin.hpp>
#include <amgcl/adapter/crs_tuple.hpp>
#include <amgcl/coarsening/smoothed_aggregation.hpp>
#include <amgcl/value_type/complex.hpp>
#include <amgcl/value_type/static_matrix.hpp>

#include "convection_diffusion.hpp"

// Checks the matrix operations used during the setup against the simplest
// possible serial implementations for several numbers of threads.

namespace {

template <class T>
struct random_value {
    static T get(std::mt19937 &rng) {
        return static_cast<T>(std::uniform_real_distribution<double>(-1, 1)(rng));
    }
};

template <class T>
struct random_value< std::complex<T> > {
    static std::complex<T> get(std::mt19937 &rng) {
        const T re = random_value<T>::get(rng);
        return std::complex<T>(re, random_value<T>::get(rng));
    }
};

template <class T, int N, int M>
struct random_value< amgcl::static_matrix<T, N, M> > {
    static amgcl::static_matrix<T, N, M> get(std::mt19937 &rng) {
        amgcl::static_matrix<T, N, M> x;
        for(int i = 0; i < N * M; ++i) x(i) = random_value<T>::get(rng);
        return x;
    }
};

// Random matrix with up to max_width nonzeros in a row. The columns are not
// sorted, some of the rows are empty, and some are much wider than the others.
template <class V, class C, class P>
std::shared_ptr< amgcl::backend::crs<V, C, P> >
random_matrix(ptrdiff_t n, ptrdiff_t m, int max_width, int seed) {
    std::mt19937 rng(seed);
    std::vector<P> ptr(1, 0);
    std::vector<C> col;
    std::vector<V> val;

    std::vector<ptrdiff_t> last(m, -1);
    for(ptrdiff_t i = 0; i < n; ++i) {
        ptrdiff_t w = m ? rng() % (max_width + 1) : 0;
        if (i % 1000 == 17) w *= 30;
        for(ptrdiff_t j = 0; j < w; ++j) {
            const ptrdiff_t c = rng() % m;
            if (last[c] == i) continue;
            last[c] = i;
            col.push_back(static_cast<C>(c));
            val.push_back(random_value<V>::get(rng));
        }
        ptr.push_back(static_cast<P>(col.size()));
    }

    return std::make_shared< amgcl::backend::crs<V, C, P> >(n, m, ptr, col, val);
}

template <class V, class C, class P>
std::shared_ptr< amgcl::backend::crs<V, C, P> >
simple_transpose(const amgcl::backend::crs<V, C, P> &A) {
    std::vector< std::vector<C> > col(A.ncols);
    std::vector< std::vector<V> > val(A.ncols);
    for(size_t i = 0; i < A.nrows; ++i) {
        for(P j = A.ptr[i]; j < A.ptr[i+1]; ++j) {
            col[A.col[j]].push_back(static_cast<C>(i));
            val[A.col[j]].push_back(amgcl::math::adjoint(A.val[j]));
        }
    }

    auto T = std::make_shared< amgcl::backend::crs<V, C, P> >();
    T->set_size(A.ncols, A.nrows, true);
    for(size_t i = 0; i < A.ncols; ++i) T->ptr[i+1] = static_cast<P>(col[i].size());
    T->set_nonzeros(T->scan_row_sizes());
    for(size_t i = 0; i < A.ncols; ++i) {
        std::copy(col[i].begin(), col[i].end(), T->col + T->ptr[i]);
        std::copy(val[i].begin(), val[i].end(), T->val + T->ptr[i]);
    }
    return T;
}

// The columns are in the order of their appearance.
template <class V, class C, class P>
std::shared_ptr< amgcl::backend::crs<V, C, P> >
simple_product(const amgcl::backend::crs<V, C, P> &A, const amgcl::backend::crs<V, C, P> &B) {
    std::vector<P> ptr(1, 0);
    std::vector<C> col;
    std::vector<V> val;

    std::vector<ptrdiff_t> pos(B.ncols, -1);
    for(size_t i = 0; i < A.nrows; ++i) {
        const ptrdiff_t beg = ptr.back();
        for(P ja = A.ptr[i]; ja < A.ptr[i+1]; ++ja) {
            for(P jb = B.ptr[A.col[ja]]; jb < B.ptr[A.col[ja]+1]; ++jb) {
                const V v = A.val[ja] * B.val[jb];
                if (pos[B.col[jb]] < beg) {
                    pos[B.col[jb]] = col.size();
                    col.push_back(B.col[jb]);
                    val.push_back(v);
                } else {
                    val[pos[B.col[jb]]] += v;
                }
            }
        }
        ptr.push_back(static_cast<P>(col.size()));
    }

    return std::make_shared< amgcl::backend::crs<V, C, P> >(A.nrows, B.ncols, ptr, col, val);
}

template <class V, class C, class P>
void check_equal(
        const amgcl::backend::crs<V, C, P> &A,
        const amgcl::backend::crs<V, C, P> &B,
        double tol = 0
        )
{
    BOOST_REQUIRE_EQUAL(A.nrows, B.nrows);
    BOOST_REQUIRE_EQUAL(A.ncols, B.ncols);
    BOOST_REQUIRE_EQUAL(A.nnz,   B.nnz);

    size_t wrong = 0;
    for(size_t i = 0; i <= A.nrows; ++i)
        if (A.ptr[i] != B.ptr[i]) ++wrong;
    BOOST_REQUIRE_EQUAL(wrong, 0);

    double diff = 0;
    for(size_t j = 0; j < A.nnz; ++j) {
        if (A.col[j] != B.col[j]) ++wrong;
        diff = std::max<double>(diff, amgcl::math::norm(static_cast<V>(A.val[j] - B.val[j])));
    }
    BOOST_CHECK_EQUAL(wrong, 0);
    BOOST_CHECK_LE(diff, tol);
}

struct threads {
    int previous;
#ifdef _OPENMP
    explicit threads(int n) : previous(omp_get_max_threads()) { omp_set_num_threads(n); }
    ~threads() { omp_set_num_threads(previous); }
#else
    explicit threads(int) : previous(1) {}
#endif
};

// Above 16 threads the product needs sorted matrices.
const int thread_counts[] = {1, 2, 3, 4, 7, 16};

template <class V, class C, class P>
void test_operations(double tol) {
    struct { ptrdiff_t n, k, m; int wa, wb; } sizes[] = {
        {    0,     0,    0,  0,  0},
        {    1,     1,    1,  1,  1},
        {    3,     2,    5,  2,  5},
        {   10,     0,   10,  0,  0},
        {  500,   300,  700,  8, 12},
        {20000, 20000, 3000, 10,  6},
        { 3000, 20000, 3000, 50, 10}
    };

    int seed = 0;
    for(auto s : sizes) {
        auto A = random_matrix<V, C, P>(s.n, s.k, s.wa, ++seed);
        auto B = random_matrix<V, C, P>(s.k, s.m, s.wb, ++seed);

        auto T  = simple_transpose(*A);
        auto AB = simple_product(*A, *B);
        auto S  = std::make_shared< amgcl::backend::crs<V, C, P> >(*AB);
        amgcl::backend::sort_rows(*S);

        for(int nt : thread_counts) {
            threads scope(nt);

            check_equal(*amgcl::backend::transpose(*A), *T);
            check_equal(*amgcl::backend::product(*A, *B), *AB, tol);
            check_equal(*amgcl::backend::product(*A, *B, /*sort*/true), *S, tol);
        }
    }
}

// Same as above, but the columns are close to the diagonal.
template <class V, class C, class P>
std::shared_ptr< amgcl::backend::crs<V, C, P> >
banded_matrix(ptrdiff_t n, ptrdiff_t m, ptrdiff_t band, int width, int seed) {
    std::mt19937 rng(seed);
    std::vector<P> ptr(1, 0);
    std::vector<C> col;
    std::vector<V> val;

    std::vector<ptrdiff_t> last(m, -1);
    for(ptrdiff_t i = 0; i < n; ++i) {
        for(ptrdiff_t j = 0, w = rng() % (width + 1); j < w; ++j) {
            const ptrdiff_t c = i * m / n + static_cast<ptrdiff_t>(rng() % (2 * band + 1)) - band;
            if (c < 0 || c >= m || last[c] == i) continue;
            last[c] = i;
            col.push_back(static_cast<C>(c));
            val.push_back(random_value<V>::get(rng));
        }
        ptr.push_back(static_cast<P>(col.size()));
    }

    return std::make_shared< amgcl::backend::crs<V, C, P> >(n, m, ptr, col, val);
}

template <class V, class C, class P>
void test_triple_product() {
    typedef amgcl::backend::crs<V, C, P> matrix;

    // The rows of the first operator refer to the rows far from each other in
    // the last two cases.
    struct { ptrdiff_t nc, n, band; int width; bool window; } cases[] = {
        {   10,   100,    1,  3, true },
        { 1000, 10000,   40, 12, true },
        { 1000, 10000,  200, 40, true },
        { 9000,  9000,    3,  1, true },
        { 1000, 10000, 9000, 12, false},
        { 1000,     0,    1,  3, false}
    };

    int seed = 100;
    for(auto c : cases) {
        auto R  = banded_matrix<V, C, P>(c.nc, c.n, c.band, c.width, ++seed);
        auto A  = banded_matrix<V, C, P>(c.n, c.n, c.band, 7, ++seed);
        auto Pr = banded_matrix<V, C, P>(c.n, c.nc, 2, 4, ++seed);

        for(int nt : thread_counts) {
            threads scope(nt);

            // The results should have the same bits.
            auto S = amgcl::backend::product(*R, *amgcl::backend::product(*A, *Pr));
            check_equal(*amgcl::backend::product(*R, *A, *Pr), *S);

            if (nt > 4) continue;

            matrix D;
            BOOST_CHECK_EQUAL(amgcl::backend::triple_product(*R, *A, *Pr, D), c.window);
            if (c.window) check_equal(D, *S);

#ifdef _OPENMP
            // The team has a single thread in a nested region.
            std::shared_ptr<matrix> N;
#pragma omp parallel num_threads(2)
#pragma omp single
            N = amgcl::backend::product(*R, *A, *Pr);
            check_equal(*N, *S);
#endif
        }
    }
}

// P = (I - w D^-1 A_f) P_tent
void test_smoothing(float relax, int nullspace) {
    typedef amgcl::backend::builtin<double> Backend;
    typedef Backend::matrix matrix;

    std::vector<ptrdiff_t> ptr, col;
    std::vector<double>    val;
    ptrdiff_t n = convection_diffusion(20, 2.0, true, ptr, col, val);

    // Some of the connections are weak.
    for(size_t j = 0; j < val.size(); j += 5)
        if (val[j] < 0) val[j] *= 0.01;

    matrix A(std::tie(n, ptr, col, val));

    typedef amgcl::coarsening::smoothed_aggregation<Backend> Coarsening;
    Coarsening::params prm;
    prm.relax = relax;
    if (nullspace) {
        prm.nullspace.cols = nullspace;
        for(ptrdiff_t i = 0; i < n; ++i)
            for(int k = 0; k < nullspace; ++k)
                prm.nullspace.B.push_back(k ? (i * k) % 7 : 1);
    }

    std::shared_ptr<matrix> P;
    {
        auto ns = prm.nullspace;
        amgcl::coarsening::pointwise_aggregates aggr(A, prm.aggr, nullspace);
        auto P_tent = amgcl::coarsening::tentative_prolongation<matrix>(
                n, aggr.count, aggr.id, ns, prm.aggr.block_size);

        const double w = relax * (2.0 / 3);
        std::vector<ptrdiff_t> sptr(1, 0), scol;
        std::vector<double>    sval;
        for(ptrdiff_t i = 0; i < n; ++i) {
            double dia = 0;
            for(ptrdiff_t j = ptr[i]; j < ptr[i+1]; ++j)
                if (col[j] == i || !aggr.strong_connection[j]) dia += val[j];
            for(ptrdiff_t j = ptr[i]; j < ptr[i+1]; ++j) {
                if (col[j] != i && !aggr.strong_connection[j]) continue;
                scol.push_back(col[j]);
                sval.push_back(col[j] == i ? 1 - w : -w / dia * val[j]);
            }
            sptr.push_back(scol.size());
        }

        P = simple_product(matrix(std::tie(n, sptr, scol, sval)), *P_tent);
    }
    auto R = simple_transpose(*P);

    for(int nt : thread_counts) {
        threads scope(nt);

        Coarsening C(prm);
        std::shared_ptr<matrix> p, r;
        std::tie(p, r) = C.transfer_operators(A);

        // omega is computed in single precision when relax is not one.
        check_equal(*p, *P, 1e-6);
        check_equal(*r, *R, 1e-6);
    }
}

} // namespace

BOOST_AUTO_TEST_SUITE( test_sparse_products )

BOOST_AUTO_TEST_CASE(scalar)
{
    test_operations<double, ptrdiff_t, ptrdiff_t>(1e-13);
    test_operations<float,  ptrdiff_t, ptrdiff_t>(1e-4);
}

BOOST_AUTO_TEST_CASE(index_types)
{
    test_operations<double, int, int>(1e-13);
    test_operations<double, int, ptrdiff_t>(1e-13);
}

BOOST_AUTO_TEST_CASE(complex_values)
{
    test_operations<std::complex<double>, ptrdiff_t, ptrdiff_t>(1e-13);
}

BOOST_AUTO_TEST_CASE(block_values)
{
    test_operations<amgcl::static_matrix<double, 2, 2>, ptrdiff_t, ptrdiff_t>(1e-13);
    test_operations<amgcl::static_matrix<double, 3, 3>, int, int>(1e-13);
}

BOOST_AUTO_TEST_CASE(triple_product)
{
    test_triple_product<double, ptrdiff_t, ptrdiff_t>();
    test_triple_product<float, int, ptrdiff_t>();
    test_triple_product<std::complex<double>, int, int>();
    test_triple_product<amgcl::static_matrix<double, 3, 3>, ptrdiff_t, ptrdiff_t>();
}

BOOST_AUTO_TEST_CASE(prolongation_smoothing)
{
    test_smoothing(1.0f, 0);
    test_smoothing(0.7f, 0);
    test_smoothing(1.0f, 2);
}

BOOST_AUTO_TEST_SUITE_END()
