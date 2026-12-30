// Tests for the multicolor DILU relaxation of the CUDA and HIP backends.
// Compiled as .cu or .hip file, see CMakeLists.txt.

#define BOOST_TEST_MODULE TestMulticolor
#include <boost/test/unit_test.hpp>

#include <random>

#include "gpu_problem.hpp"
#include "gpu_counters.hpp"
#include <amgcl/backend/device_sell.hpp>
#include <amgcl/relaxation/multicolor_dilu.hpp>

namespace {

using namespace amgcl;

typedef std::vector<std::vector<double>> dense;

dense inverse(dense a) {
    const size_t n = a.size();
    dense b(n, std::vector<double>(n, 0.0));
    for(size_t i = 0; i < n; ++i) b[i][i] = 1;
    for(size_t k = 0; k < n; ++k) {
        size_t p = k;
        for(size_t i = k; i < n; ++i) if (std::abs(a[i][k]) > std::abs(a[p][k])) p = i;
        std::swap(a[p], a[k]);
        std::swap(b[p], b[k]);
        const double d = 1 / a[k][k];
        for(size_t j = 0; j < n; ++j) { a[k][j] *= d; b[k][j] *= d; }
        for(size_t i = 0; i < n; ++i) {
            if (i == k) continue;
            const double f = a[i][k];
            for(size_t j = 0; j < n; ++j) { a[i][j] -= f * a[k][j]; b[i][j] -= f * b[k][j]; }
        }
    }
    return b;
}

// By definition, the (block) diagonal of the preconditioner is the same as in
// the matrix. When the graph has no triangles, so are the other nonzeros.
template <typename real>
size_t check_definition(const typename backend::builtin<real>::matrix &A, bool triangles) {
    typedef GPU_BACKEND<real> G;
    typedef relaxation::multicolor_dilu<G> R;
    static const int B = math::static_rows<real>::value;

    R relax(A, typename R::params(), typename G::params());

    const size_t n = A.nrows * B;
    dense inv(n, std::vector<double>(n));
    for(size_t j = 0; j < n; ++j) {
        std::vector<double> e(n, 0.0);
        e[j] = 1;
        dvec b(e.begin(), e.end()), x(n);
        relax.apply(A, b, x);
        backend::copy(x, e);
        for(size_t i = 0; i < n; ++i) inv[i][j] = e[i];
    }

    const dense M = inverse(inv);
    const double *val = reinterpret_cast<const double*>(A.val);

    double err = 0;
    for(ptrdiff_t i = 0; i < static_cast<ptrdiff_t>(A.nrows); ++i)
        for(ptrdiff_t j = A.ptr[i]; j < A.ptr[i+1]; ++j)
            if (A.col[j] == i || !triangles)
                for(int k = 0; k < B; ++k)
                    for(int l = 0; l < B; ++l)
                        err = std::max(err, std::abs(
                                    val[(j * B + k) * B + l] - M[i * B + k][A.col[j] * B + l]));
    BOOST_CHECK_SMALL(err, 1e-10);
    return relax.colors();
}

// Number of dependent steps in the triangular solves with the natural ordering.
template <int B>
size_t levels(const problem<B> &p) {
    const size_t n = p.size();
    size_t total = 0;
    for(bool upper : {false, true}) {
        std::vector<size_t> l(n, 1);
        size_t m = 0;
        for(size_t k = 0; k < n; ++k) {
            const ptrdiff_t i = upper ? n - 1 - k : k;
            for(ptrdiff_t j = p.ptr[i]; j < p.ptr[i+1]; ++j)
                if (upper ? p.col[j] > i : p.col[j] < i) l[i] = std::max(l[i], l[p.col[j]] + 1);
            m = std::max(m, l[i]);
        }
        total += m;
    }
    return total;
}

} // namespace

BOOST_AUTO_TEST_SUITE( test_multicolor )

BOOST_AUTO_TEST_CASE(definition)
{
    typedef backend::builtin<double>::matrix matrix;

    problem<1> p(5);

    // Nonsymmetric values, then nonsymmetric pattern
    for(size_t i = 0; i < p.size(); ++i)
        for(ptrdiff_t j = p.ptr[i]; j < p.ptr[i+1]; ++j)
            if (p.col[j] > static_cast<ptrdiff_t>(i)) p.val[j] *= 0.1 * (1 + j % 5);

    matrix A(p.matrix());
    backend::sort_rows(A);
    BOOST_CHECK_LE(check_definition<double>(A, false), 7);

    std::vector<ptrdiff_t> ptr(1, 0), col;
    std::vector<double> val;
    for(size_t i = 0; i < p.size(); ++i) {
        for(ptrdiff_t j = p.ptr[i]; j < p.ptr[i+1]; ++j) {
            if (p.col[j] > static_cast<ptrdiff_t>(i) && j % 3 == 0) continue;
            col.push_back(p.col[j]);
            val.push_back(p.val[j]);
        }
        ptr.push_back(col.size());
    }
    matrix B(p.size(), p.size(), ptr, col, val);
    backend::sort_rows(B);
    check_definition<double>(B, false);

    // More colors than there are bits in the mask
    const size_t n = 100;
    std::mt19937 rng(1);
    std::uniform_real_distribution<double> rnd(-1, 1);
    ptr.assign(1, 0);
    col.clear();
    val.clear();
    for(size_t i = 0; i < n; ++i) {
        for(size_t j = 0; j < n; ++j) {
            col.push_back(j);
            val.push_back(i == j ? 100 : rnd(rng));
        }
        ptr.push_back(col.size());
    }
    matrix C(n, n, ptr, col, val);
    BOOST_CHECK_EQUAL(check_definition<double>(C, true), n);

    typedef static_matrix<double, 3, 3> block;
    problem<3> q(4);
    auto S = q.matrix();
    backend::builtin<block>::matrix D(adapter::block_matrix<block>(S));
    backend::sort_rows(D);
    check_definition<block>(D, false);
}

BOOST_AUTO_TEST_CASE(solvers)
{
    handle_holder h;
    problem<1> p(20);
    auto A = p.matrix();

    typedef GPU_BACKEND<double> D;
    typedef GPU_BACKEND<float>  F;
    typedef backend::device_setup<F> DF;

    D::params bprm(h.h);

    const size_t jacobi = check<cg_solver<F, D, relaxation::spai0>, dvec>(p, A, bprm);
    const size_t ilu0   = check<cg_solver<F, D, relaxation::ilu0 >, dvec>(p, A, bprm);
    const size_t dilu   = check<cg_solver<F, D, relaxation::multicolor_dilu>, dvec>(p, A, bprm);
    check<cg_solver<D,  D, relaxation::multicolor_dilu>, dvec>(p, A, bprm);
    check<cg_solver<DF, D, relaxation::multicolor_dilu>, dvec>(p, A, bprm);

    BOOST_TEST_MESSAGE("iterations: " << jacobi << " (SPAI0), " << ilu0 << " (ILU0), " << dilu << " (multicolor DILU)");
    BOOST_CHECK_LT(dilu, jacobi);

    // Dependent steps of a single application
    backend::builtin<double>::matrix M(A);
    backend::sort_rows(M);
    typedef relaxation::multicolor_dilu<D> R;
    R relax(M, R::params(), bprm);
    const size_t steps = 2 * relax.colors() - 1;
    BOOST_TEST_MESSAGE("dependent steps: " << levels(p) << " (levels), " << steps << " (colors)");
    BOOST_CHECK_LE(relax.colors(), 7);

    dvec f(p.rhs.begin(), p.rhs.end()), x(p.size());
    backend::copy(f, x);
    gpu_counters::reset();
    relax.apply(M, f, x);
    if (gpu_counters::enabled) {
        BOOST_TEST_MESSAGE("one application: " << gpu_counters::now());
        // One of them copies the vector.
        BOOST_CHECK_LE(gpu_counters::now().kernels, steps + 1);
    }

    // The hierarchy may use another matrix format.
    typedef backend::device_sell<F> SF;
    check<cg_solver<SF, D, relaxation::multicolor_dilu>, dvec>(p, A, bprm);
}

BOOST_AUTO_TEST_CASE(blocks)
{
    handle_holder h;
    problem<3> p(10);

    typedef static_matrix<double, 3, 3> block;
    typedef GPU_BACKEND<block> D;

    auto S = p.matrix();
    auto A = adapter::block_matrix<block>(S);

    check<cg_solver<D, D, relaxation::multicolor_dilu>, dvec>(p, A, D::params(h.h));
    check<cg_solver<backend::device_setup<D>, D, relaxation::multicolor_dilu>, dvec>(p, A, D::params(h.h));
}

BOOST_AUTO_TEST_SUITE_END()
