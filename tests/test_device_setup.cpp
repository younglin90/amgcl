// Tests for the AMG setup on the device.
// Compiled as .cu or .hip file, see CMakeLists.txt.

#define BOOST_TEST_MODULE TestDeviceSetup
#include <boost/test/unit_test.hpp>

#include <set>

#include "gpu_problem.hpp"

#include <amgcl/backend/device_setup.hpp>
#include <amgcl/coarsening/aggregation.hpp>
#include <amgcl/coarsening/detail/drop.hpp>
#include <amgcl/coarsening/ruge_stuben.hpp>

namespace {

using namespace amgcl;

template <typename real>
using host_matrix = typename backend::builtin<real>::matrix;

// Pseudorandom rectangular matrix with rows of different width, some of them empty.
template <typename real>
std::shared_ptr< host_matrix<real> > random_matrix(size_t n, size_t m, size_t width, unsigned seed) {
    typedef typename math::scalar_of<real>::type scalar;
    static const int B = math::static_rows<real>::value;

    std::mt19937 rng(seed);
    std::uniform_int_distribution<size_t> rnd_width(0, width), rnd_col(0, m - 1);
    std::uniform_real_distribution<scalar> rnd_val(-1, 1);

    std::vector<ptrdiff_t> ptr(1, 0), col;
    for(size_t i = 0; i < n; ++i) {
        std::set<ptrdiff_t> c;
        for(size_t j = 0, w = i % 7 == 3 ? 0 : rnd_width(rng); j < w; ++j) c.insert(rnd_col(rng));
        col.insert(col.end(), c.begin(), c.end());
        ptr.push_back(col.size());
    }

    auto A = std::make_shared< host_matrix<real> >(n, m, ptr, col, std::vector<real>(col.size()));
    scalar *v = reinterpret_cast<scalar*>(A->val);
    for(size_t i = 0; i < A->nnz * B * B; ++i) v[i] = rnd_val(rng);
    return A;
}

template <typename real, typename Col, typename Ptr>
void check_equal(const host_matrix<real> &A, const backend::device_csr<real, Col, Ptr> &D) {
    typedef typename math::scalar_of<real>::type scalar;
    static const int B = math::static_rows<real>::value;

    BOOST_REQUIRE_EQUAL(A.nrows, D.nrows);
    BOOST_REQUIRE_EQUAL(A.ncols, D.ncols);
    BOOST_REQUIRE_EQUAL(A.nnz,   D.nnz);

    auto H = D.to_host();
    BOOST_CHECK(std::equal(A.ptr, A.ptr + A.nrows + 1, H->ptr));
    BOOST_CHECK(std::equal(A.col, A.col + A.nnz, H->col));

    const scalar *a = reinterpret_cast<const scalar*>(A.val);
    const scalar *h = reinterpret_cast<const scalar*>(H->val);
    scalar diff = 0;
    for(size_t i = 0; i < A.nnz * B * B; ++i) diff = std::max(diff, std::abs(a[i] - h[i]));
    BOOST_CHECK_SMALL(diff, 100 * std::numeric_limits<scalar>::epsilon());
}

template <typename real>
void check_equal(const backend::numa_vector<real> &a, const thrust::device_vector<typename math::scalar_of<real>::type> &d) {
    typedef typename math::scalar_of<real>::type scalar;
    BOOST_REQUIRE_EQUAL(a.size() * sizeof(real), d.size() * sizeof(scalar));

    std::vector<scalar> h(d.size());
    thrust::copy(d.begin(), d.end(), h.begin());

    const scalar *p = reinterpret_cast<const scalar*>(a.data());
    scalar diff = 0, norm = 0;
    for(size_t i = 0; i < h.size(); ++i) {
        diff = std::max(diff, std::abs(p[i] - h[i]));
        norm = std::max(norm, std::abs(p[i]));
    }
    BOOST_CHECK_SMALL(diff / norm, 100 * std::numeric_limits<scalar>::epsilon());
}

template <typename T>
const thrust::device_vector<T>& values(const thrust::device_vector<T> &x) { return x; }

template <typename B>
const thrust::device_vector<typename math::scalar_of<B>::type>&
values(const backend::device_block_diagonal<B> &x) { return x.val; }

template <typename real, typename Col, typename Ptr>
void test_products() {
    typedef backend::device_csr<real, Col, Ptr> D;

    auto A = random_matrix<real>(500, 300, 20, 1);
    auto B = random_matrix<real>(300, 400, 15, 2);
    auto C = backend::product(*A, *B, true);
    auto T = backend::transpose(*A);

    D a(*A), b(*B);

    check_equal(*A, a);
    check_equal(*T, *transpose(a));

    // All rows at once, several rows in a batch, one row in a batch.
    for(size_t slots : {1 << 26, 5000, 1}) {
        auto c = product(a, b, true, slots);
        check_equal(*C, *c);

        thrust::fill(c->val.begin(), c->val.end(), 42);
        BOOST_CHECK(spgemm_numeric(a, b, *c));
        check_equal(*C, *c);
    }

    // The pattern does not fit.
    auto c = product(a, b);
    thrust::fill(c->col.begin(), c->col.end(), 0);
    BOOST_CHECK(!spgemm_numeric(a, b, *c));

    // Unsorted rows.
    auto U = std::make_shared< host_matrix<real> >(*A);
    for(size_t i = 0; i < U->nrows; ++i) {
        std::reverse(U->col + U->ptr[i], U->col + U->ptr[i+1]);
        std::reverse(U->val + U->ptr[i], U->val + U->ptr[i+1]);
    }
    D u(*U);
    sort_rows(u);
    check_equal(*A, u);

    // No nonzeros at all.
    auto Z = random_matrix<real>(10, 500, 0, 3);
    auto z = product(D(*Z), a);
    BOOST_CHECK_EQUAL(z->rows(), 10);
    BOOST_CHECK_EQUAL(z->cols(), 300);
    BOOST_CHECK_EQUAL(z->nonzeros(), 0);
    BOOST_CHECK_EQUAL(transpose(*z)->rows(), 300);
}

template <typename real, class Matrix>
void test_diagonals(const Matrix &M) {
    host_matrix<real> A(M);
    backend::sort_rows(A);
    backend::device_csr<real> D(A);

    check_equal(*backend::diagonal(A),            values(*diagonal(D)));
    check_equal(*backend::diagonal(A, true),      values(*diagonal(D, true)));
    check_equal(*relaxation::spai0_diagonal(A),   values(*spai0_diagonal(D)));
    check_equal(*relaxation::spai0_diagonal(A, 1.2), values(*spai0_diagonal(D, 1.2)));

    BOOST_CHECK_CLOSE(backend::spectral_radius<true >(A), backend::spectral_radius<true >(D), 1e-3);
    BOOST_CHECK_CLOSE(backend::spectral_radius<false>(A), backend::spectral_radius<false>(D), 1e-3);

    // The initial vectors are different.
    BOOST_CHECK_CLOSE(backend::spectral_radius<true >(A, 50), backend::spectral_radius<true >(D, 50), 5);
    BOOST_CHECK_CLOSE(backend::spectral_radius<false>(A, 50), backend::spectral_radius<false>(D, 50), 5);
}

template <class P, template <class> class Coarsening, template <class> class Relax>
using device_solver = make_solver<
    amg<backend::device_setup<P>, Coarsening, Relax>,
    solver::cg<GPU_BACKEND<typename math::replace_scalar<typename P::value_type, double>::type>>
    >;

template <class Solver, int B>
double solution_error(const Solver &solve, const problem<B> &p) {
    dvec f(p.rhs.begin(), p.rhs.end()), x(p.size(), 0);
    solve(f, x);
    std::vector<double> y(p.size());
    backend::copy(x, y);
    return p.error(y);
}

} // namespace

BOOST_AUTO_TEST_SUITE( test_device_setup )

BOOST_AUTO_TEST_CASE(products)
{
    test_products<double, int, int>();
    test_products<float,  int, ptrdiff_t>();
    test_products<double, ptrdiff_t, ptrdiff_t>();
    test_products<static_matrix<double, 3, 3>, int, int>();
}

BOOST_AUTO_TEST_CASE(diagonals)
{
    typedef static_matrix<double, 3, 3> block;

    problem<1> p(12);
    test_diagonals<double>(p.matrix());

    problem<3> b(8);
    auto S = b.matrix();
    test_diagonals<block>(adapter::block_matrix<block>(S));
}

BOOST_AUTO_TEST_CASE(aggregates)
{
    problem<1> p(16);
    size_t n = p.size();

    // Decouple some of the unknowns (Dirichlet conditions).
    for(size_t i = 0; i < n; i += 11)
        for(ptrdiff_t j = p.ptr[i]; j < p.ptr[i+1]; ++j)
            if (p.col[j] != static_cast<ptrdiff_t>(i)) p.val[j] = 0;

    host_matrix<double> A(p.matrix());
    backend::sort_rows(A);

    coarsening::plain_aggregates::params prm;
    coarsening::plain_aggregates h(A, prm);
    backend::device_aggregates   d(backend::device_csr<double>(A), prm.eps_strong);

    std::vector<char> strong(A.nnz);
    std::vector<ptrdiff_t> id(n);
    thrust::copy(d.strong_connection.begin(), d.strong_connection.end(), strong.begin());
    thrust::copy(d.id.begin(), d.id.end(), id.begin());

    BOOST_CHECK(strong == h.strong_connection);

    // The host version of the same algorithm.
    coarsening::plain_aggregates::params mis2;
    mis2.mis2 = true;
    coarsening::plain_aggregates m(A, mis2);
    BOOST_CHECK_EQUAL(d.count, m.count);
    BOOST_CHECK(id == m.id);

    // The same nodes are left out, all others belong to some aggregate.
    std::vector<size_t> size(d.count, 0);
    for(size_t i = 0; i < n; ++i) {
        BOOST_REQUIRE_EQUAL(id[i] < 0, h.id[i] < 0);
        BOOST_REQUIRE_LT(id[i], static_cast<ptrdiff_t>(d.count));
        if (id[i] >= 0) ++size[id[i]];
    }

    BOOST_CHECK_GT(*std::min_element(size.begin(), size.end()), 1);

    BOOST_TEST_MESSAGE("aggregates: " << h.count << " / " << d.count);
    BOOST_CHECK_LT(d.count, 2 * h.count);
    BOOST_CHECK_LT(h.count, 2 * d.count);
}

// Strong connections and aggregates of a nonsymmetric matrix.
template <typename real>
void test_strength(const host_matrix<real> &A) {
    std::vector<char> plain;

    for(int type : {0, 1, 2}) {
        coarsening::plain_aggregates::params prm;
        prm.mis2       = true;
        prm.symmetrize = (type == 1);
        prm.eps_signed = (type == 2) ? 0.32f : 0;
        coarsening::plain_aggregates h(A, prm);
        backend::device_aggregates   d(backend::device_csr<real>(A),
                prm.eps_strong, prm.symmetrize, prm.eps_signed);

        std::vector<char> strong(A.nnz);
        std::vector<ptrdiff_t> id(A.nrows);
        thrust::copy(d.strong_connection.begin(), d.strong_connection.end(), strong.begin());
        thrust::copy(d.id.begin(), d.id.end(), id.begin());

        BOOST_CHECK_EQUAL(d.count, h.count);
        BOOST_CHECK(id == h.id);
        BOOST_CHECK(strong == h.strong_connection);

        // Make sure that the options make a difference here.
        BOOST_CHECK(plain != strong);
        plain = strong;

        // The aggregates are the same, and so is the prolongation.
        backend::device_csr<real> D(A);
        for(bool lumping : {false, true}) {
            typedef coarsening::smoothed_aggregation< backend::builtin<real> > SA;
            typename SA::params sprm;
            static_cast<coarsening::plain_aggregates::params&>(sprm.aggr) = prm;
            sprm.distributed_lumping = lumping;

            auto P = std::get<0>(SA(sprm).transfer_operators(A));
            backend::sort_rows(*P);

            auto T = d.template tentative_prolongation< backend::device_csr<real> >();
            const double omega = 2.0 / 3;
            check_equal(*P, *product(*prolongation_smoother(D, d.strong_connection, omega, lumping), *T));
        }
    }
}

BOOST_AUTO_TEST_CASE(symmetrized_strength)
{
    typedef static_matrix<double, 3, 3> block;

    problem<1> p(16);
    // Upwinding, weaker connections in two of the directions, and a few
    // connections that are missing in one of the rows.
    std::vector<ptrdiff_t> ptr(1, 0), col;
    std::vector<double> val;
    for(ptrdiff_t i = 0; i < static_cast<ptrdiff_t>(p.size()); ++i) {
        for(ptrdiff_t j = p.ptr[i]; j < p.ptr[i+1]; ++j) {
            if (p.col[j] > i && (i + p.col[j]) % 13 == 0) continue;
            const ptrdiff_t dist = std::abs(p.col[j] - i);
            const double scale = dist == 1 ? 0.4 : dist == 16 * 16 ? 0.2 : 1;
            col.push_back(p.col[j]);
            val.push_back((p.col[j] > i ? 0.02 * (1 + i % 9) : 1) * scale * p.val[j]);
        }
        ptr.push_back(col.size());
    }

    host_matrix<double> A(p.size(), p.size(), ptr, col, val);
    backend::sort_rows(A);
    test_strength<double>(A);

    std::vector<block> bval(val.size());
    for(size_t j = 0; j < val.size(); ++j) {
        bval[j] = val[j] * math::identity<block>();
        bval[j](0,1) = 0.1 * val[j];
    }
    host_matrix<block> B(p.size(), p.size(), ptr, col, bval);
    backend::sort_rows(B);
    test_strength<block>(B);
}

// Removal of the small entries, some of the rows have no diagonal.
template <typename real, typename Col, typename Ptr>
void test_lumping() {
    namespace host = coarsening::detail;
    typedef backend::device_csr<real, Col, Ptr> D;
    static const float tol = 0.2f;

    // The rows have a diagonal and a few small entries.
    auto M = random_matrix<real>(300, 300, 40, 4);
    std::vector<ptrdiff_t> ptr(1, 0), col;
    std::vector<real> val;
    for(ptrdiff_t i = 0; i < 300; ++i) {
        bool dia = i % 5 == 0;
        auto add = [&]() { dia = true; col.push_back(i); val.push_back(3 * math::identity<real>()); };
        for(ptrdiff_t j = M->ptr[i]; j < M->ptr[i+1]; ++j) {
            if (!dia && M->col[j] >= i) add();
            if (M->col[j] == i) continue;
            col.push_back(M->col[j]);
            val.push_back((j % 3 ? 1 : 0.01) * M->val[j]);
        }
        if (!dia) add();
        ptr.push_back(col.size());
    }
    auto A = std::make_shared< host_matrix<real> >(300, 300, ptr, col, val);
    D a(*A);

    auto H = host::lump_coarse(*A, tol);
    auto d = host::lump_coarse(a, tol);
    BOOST_CHECK_LT(H->nnz, A->nnz);
    check_equal(*H, *d);

    // Other values, with the same pattern.
    backend::scale(*A, 0.5);
    A->val[7] = 1.01 * A->val[7];
    D b(*A);
    auto K = host::lump_coarse(*A, tol, H, true);
    BOOST_CHECK(K == H);

    // d is only updated in place when this is allowed.
    auto e = host::lump_coarse(b, tol, d, false);
    BOOST_CHECK(e != d);
    check_equal(*K, *e);
    auto f = host::lump_coarse(b, tol, d, true);
    BOOST_CHECK(f == d);
    check_equal(*K, *f);

    // One of the removed entries becomes large, so the pattern has to change.
    ptrdiff_t row = -1, pos = -1;
    for(ptrdiff_t i = 0; i < 300 && pos < 0; ++i)
        for(ptrdiff_t j = A->ptr[i], k = K->ptr[i]; j < A->ptr[i+1] && pos < 0; ++j) {
            if (k < K->ptr[i+1] && K->col[k] == A->col[j]) ++k; else { row = i; pos = j; }
        }
    BOOST_REQUIRE_GE(row, 0);
    A->val[pos] = 100 * math::identity<real>();
    D c(*A);
    auto L = host::lump_coarse(*A, 0.01f, K, false);
    auto g = host::lump_coarse(c, 0.01f, f, false);
    BOOST_CHECK(L->nnz != K->nnz);
    check_equal(*L, *g);
}

BOOST_AUTO_TEST_CASE(lumping)
{
    test_lumping<double, int, int>();
    test_lumping<float, int, ptrdiff_t>();
    test_lumping<static_matrix<double, 3, 3>, int, int>();
}

BOOST_AUTO_TEST_CASE(transfer_operators)
{
    // Pointwise aggregation is performed on the host, so that the operators
    // should be the same in this case.
    typedef GPU_BACKEND<double> G;
    typedef coarsening::smoothed_aggregation<G> C;
    typedef backend::device_csr<double> D;

    problem<3> p(8);
    host_matrix<double> A(p.matrix());
    backend::sort_rows(A);

    C::params prm;
    prm.aggr.block_size = 3;

    for(int nv : {0, 3}) {
        prm.nullspace.cols = nv;
        prm.nullspace.B.resize(p.size() * nv);
        for(size_t i = 0; i < p.size() * nv; ++i)
            prm.nullspace.B[i] = (i / nv) % 3 == i % nv;

        for(bool rho : {false, true}) {
            prm.estimate_spectral_radius = rho;

            C hc(prm), dc(prm);
            D d(A);

            auto h = hc.transfer_operators(A);
            auto t = backend::setup_ops<D>::transfer_operators(dc, d);

            backend::sort_rows(*std::get<0>(h));
            backend::sort_rows(*std::get<1>(h));

            check_equal(*std::get<0>(h), *std::get<0>(t));
            check_equal(*std::get<1>(h), *std::get<1>(t));
            BOOST_CHECK_EQUAL(hc.prm.aggr.eps_strong, dc.prm.aggr.eps_strong);

            auto Ah = hc.coarse_operator(A, *std::get<0>(h), *std::get<1>(h));
            auto Ad = dc.coarse_operator(d, *std::get<0>(t), *std::get<1>(t));
            backend::sort_rows(*Ah);
            check_equal(*Ah, *Ad);
        }
    }
}

BOOST_AUTO_TEST_CASE(solvers)
{
    using namespace amgcl::coarsening;
    using namespace amgcl::relaxation;

    handle_holder h;
    problem<1> p(20);
    auto A = p.matrix();

    typedef GPU_BACKEND<double> D;
    typedef GPU_BACKEND<float>  F;
    typedef GPU_BACKEND<double, GPU_DIRECT<double>, int, ptrdiff_t> P64;

    D::params bprm(h.h);

    // Different aggregates result in a different number of iterations.
    size_t ref = check<cg_solver<D, D, spai0>, dvec>(p, A, bprm);
    size_t n   = check<device_solver<D, smoothed_aggregation, spai0>, dvec>(p, A, bprm);
    BOOST_TEST_MESSAGE("iterations: " << ref << " / " << n);
    BOOST_CHECK_LE(n, ref + ref / 2);

    close(n, check<device_solver<F, smoothed_aggregation, spai0>, dvec>(p, A, bprm));
    close(n, check<make_solver<
                amg<backend::device_setup<P64>, smoothed_aggregation, spai0>,
                solver::cg<P64>
                >, dvec>(p, A, bprm));

    check<device_solver<D, aggregation,          spai0>,         dvec>(p, A, bprm);
    check<device_solver<D, smoothed_aggregation, damped_jacobi>, dvec>(p, A, bprm);
    check<device_solver<D, smoothed_aggregation, chebyshev>,     dvec>(p, A, bprm);
    {
        typedef device_solver<D, smoothed_aggregation, chebyshev> S;
        S::params prm;
        prm.precond.relax.degree  = 2;
        prm.precond.relax.kind    = 4;
        prm.precond.relax.optimal = true;
        prm.precond.relax.l1      = true;
        BOOST_CHECK_LE((check<S, dvec>(p, A, bprm, prm)), n);
    }

    // These are partially constructed on the host.
    check<device_solver<D, smoothed_aggregation, ilu0>, dvec>(p, A, bprm);
    close(  check<make_solver<amg<D, ruge_stuben, spai0>, solver::cg<D>>, dvec>(p, A, bprm),
            check<device_solver<D, ruge_stuben, spai0>, dvec>(p, A, bprm));
}

BOOST_AUTO_TEST_CASE(block_solvers)
{
    using namespace amgcl::coarsening;
    using namespace amgcl::relaxation;

    typedef static_matrix<double, 3, 3> dblock;
    typedef static_matrix<float,  3, 3> fblock;

    typedef GPU_BACKEND<dblock> D;
    typedef GPU_BACKEND<fblock> F;

    handle_holder h;
    problem<3> p(12);
    auto S = p.matrix();
    auto A = adapter::block_matrix<dblock>(S);

    D::params bprm(h.h);

    size_t ref = check<cg_solver<D, D, spai0>, dvec>(p, A, bprm);
    size_t n   = check<device_solver<D, smoothed_aggregation, spai0>, dvec>(p, A, bprm);
    BOOST_TEST_MESSAGE("iterations: " << ref << " / " << n);
    BOOST_CHECK_LE(n, ref + ref / 2);

    close(n, check<device_solver<F, smoothed_aggregation, spai0>, dvec>(p, A, bprm));
    check<device_solver<D, smoothed_aggregation, damped_jacobi>, dvec>(p, A, bprm);
    {
        typedef device_solver<D, smoothed_aggregation, chebyshev> S;
        S::params prm;
        prm.precond.relax.degree  = 2;
        prm.precond.relax.optimal = true;
        prm.precond.relax.l1      = true;
        check<S, dvec>(p, A, bprm, prm);
    }
}

BOOST_AUTO_TEST_CASE(input_formats)
{
    typedef GPU_BACKEND<double> D;
    typedef GPU_BACKEND<float>  F;
    typedef device_solver<D, coarsening::smoothed_aggregation, relaxation::spai0> Solver;
    typedef device_solver<F, coarsening::smoothed_aggregation, relaxation::spai0> SolverF;

    handle_holder h;
    problem<1> p(16);

    auto host = std::make_shared< host_matrix<double> >(p.matrix());
    backend::sort_rows(*host);
    auto device = std::make_shared< backend::device_csr<double> >(*host);

    Solver::params prm;
    prm.solver.tol = 1e-8;
    prm.precond.coarse_enough = 100;
    SolverF::params prmf;
    prmf.solver.tol = 1e-8;
    prmf.precond.coarse_enough = 100;
    D::params bprm(h.h);

    BOOST_CHECK_SMALL(solution_error(Solver(host,     prm, bprm), p), 1e-7);
    BOOST_CHECK_SMALL(solution_error(Solver(device,   prm, bprm), p), 1e-7);
    BOOST_CHECK_SMALL(solution_error(Solver(*device,  prm, bprm), p), 1e-7);
    // The system matrix is stored in the preconditioner, hence the tolerance.
    BOOST_CHECK_SMALL(solution_error(SolverF(*device, prmf, bprm), p), 1e-6);
}

BOOST_AUTO_TEST_CASE(rebuild)
{
    typedef GPU_BACKEND<double> D;
    typedef amg<backend::device_setup<D>, coarsening::smoothed_aggregation, relaxation::spai0> AMG;

    handle_holder h;
    problem<1> p1(16), p2(p1), p3(p1);
    for(size_t i = 0; i < p1.size(); ++i) {
        for(ptrdiff_t j = p1.ptr[i]; j < p1.ptr[i+1]; ++j) {
            if (p1.col[j] != static_cast<ptrdiff_t>(i)) continue;
            p2.val[j] *= 1.1 + 0.1 * (i % 3);
            p3.val[j] *= 2.0;
        }
    }

    AMG::params prm;
    prm.coarse_enough = 100;
    BOOST_CHECK(prm.allow_rebuild);
    D::params bprm(h.h);

    auto check_same = [&p1](const AMG &a, const AMG &b, bool same) {
        dvec f(p1.rhs.begin(), p1.rhs.end()), x(p1.size()), y(p1.size());
        a.apply(f, x);
        b.apply(f, y);
        std::vector<double> u(x.size()), v(y.size());
        backend::copy(x, u);
        backend::copy(y, v);
        double diff = 0, norm = 0;
        for(size_t i = 0; i < u.size(); ++i) {
            diff = std::max(diff, std::abs(u[i] - v[i]));
            norm = std::max(norm, std::abs(u[i]));
        }
        if (same)
            BOOST_CHECK_SMALL(diff / norm, 1e-12);
        else
            BOOST_CHECK_GT(diff / norm, 1e-3);
    };

    // The first rebuild computes the full product, the following ones only
    // update the values. The results should be the same.
    AMG a(p1.matrix(), prm, bprm), b(p1.matrix(), prm, bprm);

    a.rebuild(p2.matrix(), bprm);
    a.rebuild(p3.matrix(), bprm);
    check_same(a, b, false);
    a.rebuild(p2.matrix(), bprm);
    b.rebuild(p2.matrix(), bprm);
    check_same(a, b, true);

    // A copy should not be affected when the original is rebuilt.
    AMG c(a);
    a.rebuild(std::make_shared< host_matrix<double> >(p3.matrix()), bprm);
    check_same(c, b, true);
    check_same(a, b, false);

    a.rebuild(backend::device_csr<double>(host_matrix<double>(p2.matrix())), bprm);
    check_same(a, b, true);

    // Changed sparsity pattern of the system matrix.
    problem<1> p4(p2);
    p4.ptr.assign(1, 0); p4.col.clear(); p4.val.clear();
    for(size_t i = 0; i < p2.size(); ++i) {
        for(ptrdiff_t j = p2.ptr[i]; j < p2.ptr[i+1]; ++j) {
            if (i % 7 == 0 && p2.col[j] == static_cast<ptrdiff_t>(i) + 1) continue;
            p4.col.push_back(p2.col[j]);
            p4.val.push_back(p2.val[j]);
        }
        p4.ptr.push_back(p4.col.size());
    }

    a.rebuild(p4.matrix(), bprm);
    b = AMG(p1.matrix(), prm, bprm);
    b.rebuild(p4.matrix(), bprm);
    check_same(a, b, true);
    a.rebuild(p2.matrix(), bprm);
    check_same(a, c, true);
}

BOOST_AUTO_TEST_CASE(diagonal_matrix)
{
    // There is nothing to coarsen here.
    typedef GPU_BACKEND<double> D;
    typedef device_solver<D, coarsening::smoothed_aggregation, relaxation::spai0> Solver;

    handle_holder h;
    problem<1> p(12);
    for(size_t i = 0; i < p.size(); ++i)
        for(ptrdiff_t j = p.ptr[i]; j < p.ptr[i+1]; ++j)
            if (p.col[j] != static_cast<ptrdiff_t>(i)) p.val[j] = 0;

    Solver::params prm;
    prm.solver.tol = 1e-8;
    prm.precond.coarse_enough = 100;
    BOOST_CHECK_SMALL(solution_error(Solver(p.matrix(), prm, D::params(h.h)), p), 1e-7);
}

BOOST_AUTO_TEST_SUITE_END()
