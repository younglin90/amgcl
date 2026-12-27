#define BOOST_TEST_MODULE TestQualityAggregates
#include <boost/test/unit_test.hpp>

#include <algorithm>
#include <cmath>
#include <complex>
#include <random>
#include <tuple>
#include <vector>

#ifdef _OPENMP
#  include <omp.h>
#endif

#include <amgcl/backend/builtin.hpp>
#include <amgcl/value_type/complex.hpp>
#include <amgcl/value_type/static_matrix.hpp>
#include <amgcl/adapter/crs_tuple.hpp>
#include <amgcl/coarsening/quality_aggregation.hpp>
#include <amgcl/profiler.hpp>

#include "convection_diffusion.hpp"

namespace amgcl { profiler<> prof; }

namespace {

typedef amgcl::backend::builtin<double>::matrix Matrix;
typedef amgcl::coarsening::quality_aggregates   Aggregates;

Matrix make_matrix(ptrdiff_t n, double peclet, bool recirculating) {
    std::vector<ptrdiff_t> ptr, col;
    std::vector<double> val;
    n = convection_diffusion(n, peclet, recirculating, ptr, col, val);
    return Matrix(std::tie(n, ptr, col, val));
}

double get(const Matrix &A, ptrdiff_t i, ptrdiff_t j) {
    for(auto k = A.ptr[i]; k < A.ptr[i+1]; ++k)
        if (static_cast<ptrdiff_t>(A.col[k]) == j) return A.val[k];
    return 0;
}

// The smallest eigenvalue of a symmetric matrix (Jacobi method).
double smallest_eigenvalue(std::vector< std::vector<double> > a) {
    const int n = a.size();
    for(int sweep = 0; sweep < 50; ++sweep) {
        for(int p = 0; p < n; ++p) {
            for(int q = p + 1; q < n; ++q) {
                if (a[p][q] == 0) continue;
                const double t = 0.5 * std::atan2(2 * a[p][q], a[p][p] - a[q][q]);
                const double c = std::cos(t), s = std::sin(t);
                for(int k = 0; k < n; ++k) {
                    const double x = a[p][k], y = a[q][k];
                    a[p][k] = c * x + s * y;
                    a[q][k] = c * y - s * x;
                }
                for(int k = 0; k < n; ++k) {
                    const double x = a[k][p], y = a[k][q];
                    a[k][p] = c * x + s * y;
                    a[k][q] = c * y - s * x;
                }
            }
        }
    }
    double m = a[0][0];
    for(int i = 1; i < n; ++i) m = std::min(m, a[i][i]);
    return m;
}

// Checks the definition of the aggregate quality directly.
void check_quality(const Matrix &A, const Aggregates &aggr, double kappa, size_t max_size) {
    auto T = amgcl::backend::transpose(A);

    std::vector< std::vector<ptrdiff_t> > members(aggr.count);
    for(size_t i = 0; i < aggr.id.size(); ++i) {
        BOOST_REQUIRE(aggr.id[i] == Aggregates::removed ||
                (aggr.id[i] >= 0 && aggr.id[i] < static_cast<ptrdiff_t>(aggr.count)));
        if (aggr.id[i] >= 0) members[aggr.id[i]].push_back(i);
    }

    double worst = 1;
    for(const auto &G : members) {
        const size_t n = G.size();
        BOOST_REQUIRE(n > 0);
        BOOST_REQUIRE(n <= max_size);
        if (n == 1) continue;

        double d = 0;
        for(auto i : G) d += get(A, i, i);

        std::vector< std::vector<double> > M(n, std::vector<double>(n, 0.0));
        for(size_t i = 0; i < n; ++i) {
            const double di = get(A, G[i], G[i]);
            double sum = 0;
            for(int k = 0; k < 2; ++k) {
                const Matrix &B = k ? *T : A;
                for(auto j = B.ptr[G[i]]; j < B.ptr[G[i]+1]; ++j) {
                    const ptrdiff_t c = B.col[j];
                    if (c != G[i] && std::find(G.begin(), G.end(), c) == G.end())
                        sum += 0.5 * std::abs(B.val[j]);
                }
            }

            for(size_t j = 0; j < n; ++j) {
                M[i][j] = 0.25 * kappa * (get(A, G[i], G[j]) + get(A, G[j], G[i]))
                        + di * get(A, G[j], G[j]) / d;
            }
            M[i][i] -= 0.5 * kappa * sum + di;
        }
        worst = std::min(worst, smallest_eigenvalue(M));
    }
    BOOST_CHECK(worst > -1e-8);
}

} // namespace

BOOST_AUTO_TEST_SUITE( test_quality_aggregates )

BOOST_AUTO_TEST_CASE(quality)
{
    // The symmetric part is diagonally dominant with the constant velocity.
    for(double peclet : {0.0, 1.0, 10.0, 1e4}) {
        Matrix A = make_matrix(16, peclet, false);

        for(unsigned npass : {1, 2, 3}) {
            for(float kappa : {8.0f, 10.0f}) {
                Aggregates::params prm;
                prm.quality = kappa;
                prm.npass   = npass;
                prm.ratio   = 1 << npass;

                Aggregates a(A, prm);
                check_quality(A, a, kappa, 1 << npass);
                BOOST_CHECK(!a.stalled);
                BOOST_CHECK(a.count < 0.7 * A.nrows);
            }
        }
    }
}

BOOST_AUTO_TEST_CASE(strong_diagonal)
{
    // The first variables are dominated by the diagonal.
    Matrix A = make_matrix(12, 0, false);
    const ptrdiff_t m = 100;
    for(ptrdiff_t i = 0; i < m; ++i)
        for(auto j = A.ptr[i]; j < A.ptr[i+1]; ++j)
            if (static_cast<ptrdiff_t>(A.col[j]) == i) A.val[j] *= 10;

    // That is also true for the edges of the domain, where two or three of the
    // six neighbors are missing.
    Aggregates a(A, Aggregates::params());
    size_t wrong = 0;
    for(ptrdiff_t i = 0; i < static_cast<ptrdiff_t>(A.nrows); ++i)
        wrong += (a.id[i] < 0) != (i < m || A.ptr[i+1] - A.ptr[i] < 6);
    BOOST_CHECK_EQUAL(wrong, 0);

    check_quality(A, a, 10, 4);

    // There is nothing to aggregate.
    for(size_t j = 0; j < A.nnz; ++j)
        if (A.val[j] > 0) A.val[j] *= 10;

    BOOST_CHECK_EQUAL(Aggregates(A, Aggregates::params()).count, 0);

    amgcl::coarsening::quality_aggregation< amgcl::backend::builtin<double> > C;
    BOOST_CHECK_THROW(C.transfer_operators(A), amgcl::error::empty_level);
}

BOOST_AUTO_TEST_CASE(threads)
{
#ifdef _OPENMP
    const int nt = omp_get_max_threads();

    for(double peclet : {0.0, 10.0}) {
        Matrix A = make_matrix(40, peclet, true);

        omp_set_num_threads(1);
        Aggregates a(A, Aggregates::params());

        for(int t : {2, 3, 4}) {
            omp_set_num_threads(t);
            Aggregates b(A, Aggregates::params());
            BOOST_CHECK_EQUAL(a.count, b.count);
            BOOST_CHECK(a.id == b.id);
        }
        omp_set_num_threads(nt);
    }
#endif
}

BOOST_AUTO_TEST_CASE(ordering)
{
    // The variables are numbered randomly.
    Matrix A = make_matrix(24, 10, true);
    const ptrdiff_t n = A.nrows;

    std::vector<ptrdiff_t> perm(n), inv(n);
    for(ptrdiff_t i = 0; i < n; ++i) perm[i] = i;
    std::shuffle(perm.begin(), perm.end(), std::mt19937(1));
    for(ptrdiff_t i = 0; i < n; ++i) inv[perm[i]] = i;

    std::vector<ptrdiff_t> ptr(1, 0), col;
    std::vector<double> val;
    for(ptrdiff_t i = 0; i < n; ++i) {
        for(auto j = A.ptr[perm[i]]; j < A.ptr[perm[i]+1]; ++j) {
            col.push_back(inv[A.col[j]]);
            val.push_back(A.val[j]);
        }
        ptr.push_back(col.size());
    }
    Matrix B(std::tie(n, ptr, col, val));
    amgcl::backend::sort_rows(B);

    Aggregates a(A, Aggregates::params()), b(B, Aggregates::params());
    BOOST_CHECK(b.count < 1.3 * a.count);
}

BOOST_AUTO_TEST_CASE(blocks)
{
    typedef amgcl::static_matrix<double, 2, 2> block;
    typedef std::complex<double> complex;

    Matrix A = make_matrix(14, 10, true);
    const ptrdiff_t n = A.nrows, m = 2 * n;
    const Aggregates a(A, Aggregates::params());

    // Block values and complex values
    std::vector<block>   bval;
    std::vector<complex> cval;
    for(size_t j = 0; j < A.nnz; ++j) {
        block v;
        v(0, 0) = 0.5 * A.val[j]; v(1, 1) = 1.5 * A.val[j];
        v(0, 1) = 3;              v(1, 0) = -2;
        bval.push_back(v);
        cval.push_back(complex(A.val[j], 7));
    }
    std::vector<ptrdiff_t> ptr(A.ptr, A.ptr + n + 1), col(A.col, A.col + A.nnz);

    const Aggregates b(amgcl::backend::builtin<block  >::matrix(std::tie(n, ptr, col, bval)), Aggregates::params());
    const Aggregates c(amgcl::backend::builtin<complex>::matrix(std::tie(n, ptr, col, cval)), Aggregates::params());

    BOOST_CHECK_EQUAL(a.count, b.count);
    BOOST_CHECK_EQUAL(a.count, c.count);
    BOOST_CHECK(a.id == b.id);
    BOOST_CHECK(a.id == c.id);

    // The same block matrix in the scalar format
    std::vector<ptrdiff_t> sptr(1, 0), scol;
    std::vector<double> sval;
    for(ptrdiff_t i = 0; i < n; ++i) {
        for(int k = 0; k < 2; ++k) {
            for(auto j = ptr[i]; j < ptr[i+1]; ++j) {
                for(int l = 0; l < 2; ++l) {
                    scol.push_back(2 * col[j] + l);
                    sval.push_back(bval[j](k, l));
                }
            }
            sptr.push_back(scol.size());
        }
    }

    Aggregates::params prm;
    prm.block_size = 2;
    const Aggregates s(Matrix(std::tie(m, sptr, scol, sval)), prm);

    BOOST_CHECK_EQUAL(2 * a.count, s.count);
    for(ptrdiff_t i = 0; i < m; ++i) {
        const ptrdiff_t id = a.id[i / 2];
        BOOST_REQUIRE_EQUAL(s.id[i], id < 0 ? id : 2 * id + i % 2);
    }
}

BOOST_AUTO_TEST_SUITE_END()
