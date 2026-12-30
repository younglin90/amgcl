#define BOOST_TEST_MODULE TestClassical
#include <boost/test/unit_test.hpp>
#include <boost/property_tree/ptree.hpp>

#include <algorithm>
#include <cmath>
#include <tuple>
#include <vector>

#ifdef _OPENMP
#  include <omp.h>
#endif

#include <amgcl/backend/builtin.hpp>
#include <amgcl/value_type/static_matrix.hpp>
#include <amgcl/adapter/crs_tuple.hpp>
#include <amgcl/make_solver.hpp>
#include <amgcl/amg.hpp>
#include <amgcl/coarsening/classical.hpp>
#include <amgcl/coarsening/runtime.hpp>
#include <amgcl/relaxation/spai0.hpp>
#include <amgcl/relaxation/runtime.hpp>
#include <amgcl/solver/cg.hpp>
#include <amgcl/solver/runtime.hpp>

#include "sample_problem.hpp"

namespace {

typedef amgcl::backend::builtin<double> Backend;
typedef Backend::matrix Matrix;
typedef amgcl::coarsening::classical<Backend> Coarsening;

// Diffusion on a square with random coefficients, or upwind convection-diffusion.
// Rows next to the boundary have nonzero sums.
Matrix grid(ptrdiff_t m, double pe, double spread = 0) {
    std::vector<ptrdiff_t> ptr(1, 0), col;
    std::vector<double> val;

    // Symmetric, depends on the edge only.
    auto edge = [spread](ptrdiff_t a, ptrdiff_t b) {
        return 1 + spread * std::sin(12.9898 * std::min(a, b) + 78.233 * std::max(a, b));
    };

    for(ptrdiff_t j = 0; j < m; ++j) {
        for(ptrdiff_t i = 0; i < m; ++i) {
            const ptrdiff_t k = j * m + i;
            const double u = pe * (2.0 * j / m - 1), v = pe * (1 - 2.0 * i / m);
            double dia = 0;

            auto add = [&](bool inside, ptrdiff_t c, double w) {
                w += edge(k, c);
                dia += w;
                if (inside) { col.push_back(c); val.push_back(-w); }
            };

            add(j > 0,     k - m, std::max(v, 0.0));
            add(i > 0,     k - 1, std::max(u, 0.0));
            const size_t d = val.size();
            col.push_back(k); val.push_back(0);
            add(i + 1 < m, k + 1, std::max(-u, 0.0));
            add(j + 1 < m, k + m, std::max(-v, 0.0));
            val[d] = dia;
            ptr.push_back(col.size());
        }
    }

    return Matrix(std::make_tuple(m * m, ptr, col, val));
}

std::vector<double> dense(const Matrix &A) {
    std::vector<double> D(A.nrows * A.ncols, 0.0);
    for(size_t i = 0; i < A.nrows; ++i)
        for(ptrdiff_t j = A.ptr[i]; j < A.ptr[i+1]; ++j)
            D[i * A.ncols + A.col[j]] += A.val[j];
    return D;
}

void check_same(const Matrix &A, const Matrix &B) {
    BOOST_REQUIRE_EQUAL(A.nrows, B.nrows);
    BOOST_REQUIRE_EQUAL(A.ncols, B.ncols);
    BOOST_REQUIRE_EQUAL_COLLECTIONS(A.ptr, A.ptr + A.nrows + 1, B.ptr, B.ptr + B.nrows + 1);
    BOOST_CHECK_EQUAL_COLLECTIONS(A.col, A.col + A.nnz, B.col, B.col + B.nnz);
    BOOST_CHECK_EQUAL_COLLECTIONS(A.val, A.val + A.nnz, B.val, B.val + B.nnz);
}

struct threads {
#ifdef _OPENMP
    int saved;
    threads(int n) : saved(omp_get_max_threads()) { omp_set_num_threads(n); }
    ~threads() { omp_set_num_threads(saved); }
#else
    threads(int) {}
#endif
};

} // namespace

BOOST_AUTO_TEST_SUITE( test_classical )

// W = -(D_FF + D_g)^-1 (A^s_FF + D_b) D_b^-1 A^s_FC with dense matrices.
BOOST_AUTO_TEST_CASE(formula)
{
    for(double pe : {0.0, 3.0}) {
        const Matrix A = grid(12, pe, 0.6);
        const ptrdiff_t n = A.nrows;
        const std::vector<double> D = dense(A);

        Coarsening::params prm;
        prm.eps_strong = 0.5f;
        prm.max_elements = 0;
        Coarsening C(prm);

        const auto P = std::get<0>(C.transfer_operators(A));
        const std::vector<char> cf = *C.splitting();
        const ptrdiff_t nc = P->ncols;

        std::vector<ptrdiff_t> cpt;
        for(ptrdiff_t i = 0; i < n; ++i) if (cf[i] == 'C') cpt.push_back(i);
        BOOST_REQUIRE_EQUAL(cpt.size(), nc);
        BOOST_REQUIRE_GT(nc, 0);
        BOOST_REQUIRE_LT(nc, n);

        auto strong = [&](ptrdiff_t i, ptrdiff_t j) {
            double m = 0;
            for(ptrdiff_t k = 0; k < n; ++k) if (k != i) m = std::max(m, -D[i*n+k]);
            return i != j && -D[i*n+j] > 0 && -D[i*n+j] >= 0.5 * m;
        };

        std::vector<double> beta(n, 0.0);
        for(ptrdiff_t i = 0; i < n; ++i)
            for(ptrdiff_t c : cpt) if (strong(i, c)) beta[i] += D[i*n+c];

        const std::vector<double> W = dense(*P);
        double worst = 0;

        for(ptrdiff_t i = 0; i < n; ++i) {
            double dia = D[i*n+i];
            for(ptrdiff_t k = 0; k < n; ++k)
                if (k != i && (!strong(i, k) || (cf[k] == 'F' && beta[k] == 0))) dia += D[i*n+k];

            for(ptrdiff_t c = 0; c < nc; ++c) {
                double w = 0;
                if (cf[i] == 'C') {
                    w = cpt[c] == i;
                } else {
                    if (strong(i, cpt[c])) w += D[i*n+cpt[c]];
                    for(ptrdiff_t k = 0; k < n; ++k)
                        if (cf[k] == 'F' && beta[k] != 0 && strong(i, k) && strong(k, cpt[c]))
                            w += D[i*n+k] * D[k*n+cpt[c]] / beta[k];
                    w /= -dia;
                }
                worst = std::max(worst, std::abs(w - W[i*nc+c]));
            }
        }

        BOOST_CHECK_SMALL(worst, 1e-12);
    }
}

BOOST_AUTO_TEST_CASE(splitting)
{
    const Matrix A = grid(60, 0);

    Coarsening::params prm;
    Coarsening one(prm);
    one.transfer_operators(A);
    const std::vector<char> cf1 = *one.splitting();

    prm.aggressive_levels = 1;
    Coarsening two(prm);
    two.transfer_operators(A);
    const std::vector<char> cf2 = *two.splitting();

    size_t n1 = 0, n2 = 0;
    for(size_t i = 0; i < A.nrows; ++i) {
        if (cf1[i] == 'C') ++n1;
        if (cf2[i] == 'C') { ++n2; BOOST_CHECK_EQUAL(cf1[i], 'C'); }

        // All connections of this matrix are strong.
        bool has_coarse = false;
        for(ptrdiff_t j = A.ptr[i]; j < A.ptr[i+1]; ++j)
            if (A.col[j] != static_cast<ptrdiff_t>(i) && cf1[A.col[j]] == 'C') has_coarse = true;
        BOOST_CHECK_EQUAL(has_coarse, cf1[i] == 'F');
    }

    BOOST_CHECK_GT(n2, 0);
    BOOST_CHECK_LT(3 * n2, 2 * n1);

    // Only the first level is aggressive.
    two.transfer_operators(A);
    BOOST_CHECK(*two.splitting() == cf1);
}

BOOST_AUTO_TEST_CASE(interpolation_rows)
{
    const Matrix A = grid(50, 5.0, 0.9);

    for(unsigned levels : {0u, 1u}) {
        for(unsigned width : {2u, 4u}) {
            Coarsening::params prm;
            prm.aggressive_levels = levels;
            prm.max_elements = width;
            Coarsening C(prm);

            std::shared_ptr<Matrix> P, R;
            std::tie(P, R) = C.transfer_operators(A);
            const std::vector<char> &cf = *C.splitting();

            check_same(*R, *amgcl::backend::transpose(*P));

            for(size_t i = 0; i < A.nrows; ++i) {
                double sa = 0, sp = 0;
                bool inner = true;
                for(ptrdiff_t j = A.ptr[i]; j < A.ptr[i+1]; ++j) {
                    sa += A.val[j];

                    // Constants are interpolated in several steps.
                    for(ptrdiff_t k = A.ptr[A.col[j]]; k < A.ptr[A.col[j]+1]; ++k)
                        if (A.ptr[A.col[k]+1] - A.ptr[A.col[k]] != 5) inner = false;
                }

                const ptrdiff_t w = P->ptr[i+1] - P->ptr[i];
                BOOST_CHECK_LE(w, width);
                BOOST_CHECK_GT(w, 0);
                for(ptrdiff_t j = P->ptr[i]; j < P->ptr[i+1]; ++j) sp += P->val[j];

                if (cf[i] == 'C') {
                    BOOST_CHECK_EQUAL(w, 1);
                    BOOST_CHECK_EQUAL(sp, 1);
                } else if (inner && std::abs(sa) < 1e-12) {
                    BOOST_CHECK_CLOSE(sp, 1.0, 1e-8);
                }
            }
        }
    }
}

#ifdef _OPENMP
BOOST_AUTO_TEST_CASE(same_for_any_number_of_threads)
{
    const Matrix A = grid(80, 2.0, 0.5);

    Coarsening::params prm;
    prm.aggressive_levels = 1;

    std::shared_ptr<Matrix> P[2][2];
    for(int k = 0; k < 2; ++k) {
        threads t(k ? 4 : 1);
        Coarsening C(prm);
        for(int l = 0; l < 2; ++l) P[k][l] = std::get<0>(C.transfer_operators(A));
    }

    for(int l = 0; l < 2; ++l) check_same(*P[0][l], *P[1][l]);
}
#endif

BOOST_AUTO_TEST_CASE(poisson)
{
    typedef amgcl::make_solver<
        amgcl::amg<Backend, amgcl::coarsening::classical, amgcl::relaxation::spai0>,
        amgcl::solver::cg<Backend>
        > Solver;

    std::vector<ptrdiff_t> ptr, col;
    std::vector<double> val, rhs;

    for(double anisotropy : {1.0, 1e-3}) {
        for(unsigned levels : {0u, 10u}) {
            if (anisotropy < 1 && levels) continue;

            size_t iters[2];
            for(int k = 0; k < 2; ++k) {
                const ptrdiff_t n = sample_problem(k ? 40 : 20, val, col, ptr, rhs, anisotropy);

                Solver::params prm;
                prm.precond.coarse_enough = 100;
                prm.precond.allow_rebuild = true;
                prm.precond.coarsening.aggressive_levels = levels;
                Solver S(std::tie(n, ptr, col, val), prm);

                double error;
                std::vector<double> x(n, 0.0);
                std::tie(iters[k], error) = S(rhs, x);
                BOOST_CHECK_SMALL(error, 1e-8);

                S.precond().rebuild(std::tie(n, ptr, col, val));
                std::fill(x.begin(), x.end(), 0.0);
                BOOST_CHECK_EQUAL(std::get<0>(S(rhs, x)), iters[k]);
            }

            BOOST_TEST_MESSAGE(anisotropy << " " << levels << ": " << iters[0] << " " << iters[1]);
            BOOST_CHECK_LE(iters[1], levels ? 35 : 20);
        }
    }
}

BOOST_AUTO_TEST_CASE(runtime_interface)
{
    typedef amgcl::make_solver<
        amgcl::amg<amgcl::backend::builtin<float>, amgcl::runtime::coarsening::wrapper, amgcl::runtime::relaxation::wrapper>,
        amgcl::runtime::solver::wrapper<Backend>
        > Solver;

    // fc_jacobi needs the C/F splitting.
    for(std::string relax : {"spai0", "ilu0", "fc_jacobi"}) {
        for(double pe : {1.0, 1e3}) {
            const Matrix A = grid(100, pe);

            boost::property_tree::ptree prm;
            prm.put("solver.type", "bicgstab");
            prm.put("precond.relax.type", relax);
            prm.put("precond.coarse_enough", 100);
            prm.put("precond.coarsening.type", "classical");
            prm.put("precond.coarsening.eps_strong", 0.5);
            prm.put("precond.coarsening.max_elements", 4);
            prm.put("precond.coarsening.eps_trunc", 0.1);
            prm.put("precond.coarsening.aggressive_levels", 0);
            Solver S(A, prm);

            std::vector<double> f(A.nrows, 1.0), x(A.nrows, 0.0);
            size_t iters;
            double error;
            std::tie(iters, error) = S(f, x);

            BOOST_TEST_MESSAGE(relax << " " << pe << ": " << iters);
            BOOST_CHECK_SMALL(error, 1e-8);
            BOOST_CHECK_LE(iters, 40);
        }
    }

    typedef amgcl::backend::builtin<amgcl::static_matrix<double, 2, 2>> Block;
    boost::property_tree::ptree prm;
    prm.put("type", "classical");
    BOOST_CHECK_THROW(amgcl::runtime::coarsening::wrapper<Block> C(prm), std::logic_error);
}

// Points without connections, and decoupled blocks.
BOOST_AUTO_TEST_CASE(decoupled)
{
    const ptrdiff_t n = 3000;
    std::vector<ptrdiff_t> ptr(1, 0), col;
    std::vector<double> val;

    // Pairs of the coupled points separated with the uncoupled ones.
    for(ptrdiff_t i = 0; i < n; ++i) {
        if (i % 3 == 1) { col.push_back(i - 1); val.push_back(-1.0); }
        col.push_back(i); val.push_back(1.001);
        if (i % 3 == 0) { col.push_back(i + 1); val.push_back(-1.0); }
        ptr.push_back(col.size());
    }

    const Matrix A(std::tie(n, ptr, col, val));

    for(unsigned levels : {0u, 1u}) {
        Coarsening::params prm;
        prm.aggressive_levels = levels;
        Coarsening C(prm);
        const auto P = std::get<0>(C.transfer_operators(A));

        BOOST_CHECK_EQUAL(P->ncols, n / 3);
        for(ptrdiff_t i = 0; i < n; ++i)
            BOOST_CHECK_EQUAL(P->ptr[i+1] - P->ptr[i], i % 3 == 2 ? 0 : 1);
    }

    // Nothing to coarsen.
    std::vector<ptrdiff_t> p(n + 1), c(n);
    std::vector<double> v(n, 1.0);
    for(ptrdiff_t i = 0; i < n; ++i) { p[i+1] = i + 1; c[i] = i; }
    const Matrix I(std::tie(n, p, c, v));
    Coarsening C;
    BOOST_CHECK_THROW(C.transfer_operators(I), amgcl::error::empty_level);
}

BOOST_AUTO_TEST_SUITE_END()
