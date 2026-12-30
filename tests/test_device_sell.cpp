// Tests for the sliced ELLPACK format of the CUDA and HIP backends.
// Compiled as .cu or .hip file, see CMakeLists.txt.

#define BOOST_TEST_MODULE TestDeviceSell
#include <boost/test/unit_test.hpp>

#include <random>
#include <set>

#include "gpu_problem.hpp"
#include <amgcl/backend/device_sell.hpp>

namespace {

using namespace amgcl;

// Row i has width(i) nonzeros.
template <typename real, class Width>
std::shared_ptr< typename backend::builtin<real>::matrix >
random_matrix(size_t n, size_t m, Width width) {
    typedef typename math::scalar_of<real>::type scalar;
    static const int B = math::static_rows<real>::value;

    std::mt19937 rng(42);
    std::uniform_int_distribution<size_t> rnd_col(0, m - 1);
    std::uniform_real_distribution<scalar> rnd_val(-1, 1);

    std::vector<ptrdiff_t> ptr(1, 0), col;
    for(size_t i = 0; i < n; ++i) {
        std::set<ptrdiff_t> c;
        for(size_t w = std::min<size_t>(width(i), m); c.size() < w; ) c.insert(rnd_col(rng));
        col.insert(col.end(), c.begin(), c.end());
        ptr.push_back(col.size());
    }

    auto A = std::make_shared< typename backend::builtin<real>::matrix >(
            n, m, ptr, col, std::vector<real>(col.size()));
    scalar *v = reinterpret_cast<scalar*>(A->val);
    for(size_t i = 0; i < A->nnz * B * B; ++i) v[i] = rnd_val(rng);
    return A;
}

// Compares the products with the ones computed on the host.
template <typename Store, typename Col, typename Ptr, typename real>
void check_product(const backend::crs<real> &A, bool csr, bool sorted, bool wide)
{
    static const int N = math::static_rows<real>::value;
    typedef backend::device_csr<real, Col, Ptr> csr_matrix;

    backend::device_sell_matrix<real, Store, Col, Ptr> S(std::make_shared<csr_matrix>(A));

    BOOST_CHECK_EQUAL(S.rows(), A.nrows);
    BOOST_CHECK_EQUAL(S.cols(), A.ncols);
    BOOST_CHECK_EQUAL(S.nonzeros(), A.nnz);
    BOOST_CHECK_EQUAL(S.is_csr(), csr);
    BOOST_CHECK_EQUAL(S.is_sorted(), sorted);
    BOOST_CHECK_EQUAL(S.long_columns() > 0, wide);

    const size_t n = A.nrows * N, m = A.ncols * N;
    std::vector<double> x(m), f(n);
    for(size_t i = 0; i < m; ++i) x[i] = std::sin(1.0 + i);
    for(size_t i = 0; i < n; ++i) f[i] = std::cos(1.0 + i);

    // sum(A * x) and sum(|A| * |x|)
    std::vector<double> s(n, 0.0), t(n, 1.0);
    const typename math::scalar_of<real>::type *v =
        reinterpret_cast<const typename math::scalar_of<real>::type*>(A.val);
    for(size_t i = 0; i < A.nrows; ++i)
        for(ptrdiff_t j = A.ptr[i]; j < A.ptr[i+1]; ++j)
            for(int k = 0; k < N; ++k)
                for(int l = 0; l < N; ++l) {
                    const double d = double(v[(j * N + k) * N + l]) * x[A.col[j] * N + l];
                    s[i * N + k] += d;
                    t[i * N + k] += std::abs(d);
                }

    const double eps = std::is_same<Store, double>::value ? 1e-13 :
        std::is_same<Store, float>::value || csr ? 1e-6 : 1.0 / 256;

    dvec gx(x.begin(), x.end()), gf(f.begin(), f.end());

    auto compare = [&](const dvec &g, double alpha, double beta) {
        std::vector<double> y(n);
        backend::copy(g, y);
        double err = 0;
        for(size_t i = 0; i < n; ++i)
            err = std::max(err, std::abs(y[i] - alpha * s[i] - beta * f[i]) / t[i]);
        BOOST_CHECK_LE(err, 3 * eps);
    };

    dvec r(n, std::numeric_limits<double>::quiet_NaN());
    backend::spmv(1.0, S, gx, 0.0, r);
    compare(r, 1, 0);

    backend::copy(gf, r);
    backend::spmv(2.0, S, gx, -0.5, r);
    compare(r, 2, -0.5);

    backend::residual(gf, S, gx, r);
    compare(r, -1, 1);
}

// The system matrix is passed to the solver explicitly, since the one stored by
// the preconditioner may be rounded.
template <class S, class D, int B, class Matrix, class BackendParams>
size_t check_solver(const problem<B> &p, const Matrix &A, const BackendParams &bprm,
        size_t *bytes = 0, bool rebuild = false)
{
    typename S::params prm;
    prm.solver.tol = 1e-8;
    prm.precond.coarse_enough = 100;
    if (rebuild) prm.precond.allow_rebuild = true;

    S solve(A, prm, bprm);
    if (bytes) *bytes = solve.precond().bytes();

    auto G = D::copy_matrix(std::make_shared<
            typename backend::builtin<typename D::value_type>::matrix>(A), bprm);

    dvec f(p.rhs.begin(), p.rhs.end()), x(p.size(), 0);
    const size_t iters = std::get<0>(solve(*G, f, x));

    std::vector<double> y(p.size());
    backend::copy(x, y);
    BOOST_CHECK_SMALL(p.error(y), 1e-7);

    if (rebuild) {
        solve.precond().rebuild(A, bprm);
        backend::clear(x);
        BOOST_CHECK_EQUAL(iters, std::get<0>(solve(*G, f, x)));
    }

    return iters;
}

} // namespace

BOOST_AUTO_TEST_SUITE( test_device_sell )

BOOST_AUTO_TEST_CASE(numbers)
{
    typedef backend::device_bfloat16 H;
    BOOST_CHECK_EQUAL(float(H(0.0f)), 0.0f);
    BOOST_CHECK_EQUAL(float(H(-1.5f)), -1.5f);
    BOOST_CHECK_EQUAL(float(H(1.0f + 1.0f / 256)), 1.0f);             // to even
    BOOST_CHECK_EQUAL(float(H(1.0f + 3.0f / 256)), 1.0f + 1.0f / 64); // to even
    BOOST_CHECK(std::isnan(float(H(std::numeric_limits<float>::quiet_NaN()))));
    BOOST_CHECK(std::isinf(float(H(std::numeric_limits<float>::infinity()))));
    BOOST_CHECK_CLOSE(float(H(1e-30f)), 1e-30f, 0.4);
    BOOST_CHECK_CLOSE(float(H(-3.14159e30f)), -3.14159e30f, 0.4);
}

BOOST_AUTO_TEST_CASE(products)
{
    typedef backend::device_bfloat16 half;
    typedef static_matrix<double, 3, 3> block;

    auto same    = [](size_t)   { return 7; };
    auto varying = [](size_t i) { return i % 11 == 3 ? 0 : 1 + i * 7919 % 23; };
    auto dense   = [](size_t i) { return i % 100 == 5 ? 900 : 1; };
    auto empty   = [](size_t)   { return 0; };

    {
        auto A = random_matrix<double>(1000, 900, same);
        check_product<double, int, int>(*A, false, false, false);
        check_product<float,  int, ptrdiff_t>(*A, false, false, false);
        check_product<half,   int, int>(*A, false, false, false);
    }
    {
        // The last window and the last slice are not full
        auto A = random_matrix<double>(1003, 900, varying);
        check_product<double, int, int>(*A, false, true, false);
        check_product<half, ptrdiff_t, ptrdiff_t>(*A, false, true, false);
    }
    {
        // The distances do not fit into 16 bits
        auto A = random_matrix<double>(700, 300000, varying);
        check_product<double, int, int>(*A, false, true, true);
        check_product<half,   int, int>(*A, false, true, true);
    }
    {
        // Too much padding
        auto A = random_matrix<double>(1000, 900, dense);
        check_product<double, int, int>(*A, true, false, false);
        check_product<half,   int, int>(*A, true, false, false);
    }
    {
        auto A = random_matrix<double>(10, 900, empty);
        check_product<half, int, int>(*A, false, false, false);
    }
    {
        auto A = random_matrix<block>(500, 400, varying);
        check_product<double, int, int>(*A, false, true, false);
        check_product<half,   int, int>(*A, false, true, false);
    }
}

BOOST_AUTO_TEST_CASE(solvers)
{
    handle_holder h;
    problem<1> p(20);
    auto A = p.matrix();

    typedef GPU_BACKEND<double> D;
    typedef GPU_BACKEND<float>  F;
    typedef backend::device_sell<D> SD;
    typedef backend::device_sell<F> SF;
    typedef backend::device_sell<F, backend::device_bfloat16> SH;

    D::params bprm(h.h);

    size_t csr, sell, half;
    const size_t ref = check_solver<cg_solver<F, D, relaxation::spai0>, D>(p, A, bprm, &csr);

    close(ref, check_solver<cg_solver<SD, SD, relaxation::spai0>, SD>(p, A, bprm));
    close(ref, check_solver<cg_solver<SF, SD, relaxation::spai0>, SD>(p, A, bprm, &sell));
    close(ref, check_solver<cg_solver<SH, SD, relaxation::spai0>, SD>(p, A, bprm, &half));
    close(ref, check_solver<cg_solver<SH, D,  relaxation::spai0>, D >(p, A, bprm));

    BOOST_TEST_MESSAGE("bytes: " << csr << " (CSR), " << sell << " (SELL), " << half << " (16 bits)");
    BOOST_CHECK_LT(sell, csr);
    BOOST_CHECK_LT(half, sell);

    // The factors are also stored in the new format.
    check_solver<cg_solver<SH, D, relaxation::ilu0>, D>(p, A, bprm);
    check_solver<cg_solver<SH, D, relaxation::chebyshev>, D>(p, A, bprm);
}

BOOST_AUTO_TEST_CASE(device_setup)
{
    handle_holder h;
    problem<1> p(20);
    auto A = p.matrix();

    typedef GPU_BACKEND<double> D;
    typedef GPU_BACKEND<float>  F;
    typedef backend::device_setup<F> DF;
    typedef backend::device_setup< backend::device_sell<F, backend::device_bfloat16> > SH;
    typedef cg_solver<SH, D, relaxation::spai0> solver;

    D::params bprm(h.h);

    // The CSR matrices are not kept for the rebuild unless asked for.
    BOOST_CHECK(!solver::params().precond.allow_rebuild);

    const size_t ref = check_solver<cg_solver<DF, D, relaxation::spai0>, D>(p, A, bprm);
    close(ref, check_solver<solver, D>(p, A, bprm));
    close(ref, check_solver<solver, D>(p, A, bprm, 0, true));
}

BOOST_AUTO_TEST_CASE(blocks)
{
    handle_holder h;
    problem<3> p(10);

    typedef static_matrix<double, 3, 3> dblock;
    typedef static_matrix<float,  3, 3> fblock;
    typedef GPU_BACKEND<dblock> D;
    typedef GPU_BACKEND<fblock> F;
    typedef backend::device_sell<F, backend::device_bfloat16> SH;

    auto S = p.matrix();
    auto A = adapter::block_matrix<dblock>(S);

    close(  check_solver<cg_solver<F,  D, relaxation::spai0>, D>(p, A, D::params(h.h)),
            check_solver<cg_solver<SH, D, relaxation::spai0>, D>(p, A, D::params(h.h)));
}

BOOST_AUTO_TEST_SUITE_END()
