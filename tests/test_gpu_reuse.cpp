// Rebuild of the preconditioners with reuse_pattern set in the parameters of
// the CUDA and HIP backends. The results should be the same as without it.
// Compiled as .cu or .hip file, see CMakeLists.txt.

#define BOOST_TEST_MODULE TestGPUReuse
#include <boost/test/unit_test.hpp>

#include "reservoir_problem.hpp"
#include "stokes_problem.hpp"
#include "gpu_problem.hpp"
#include "gpu_counters.hpp"
#include "convection_problem.hpp"

#include <amgcl/backend/device_sell.hpp>
#include <amgcl/backend/device_setup.hpp>
#include <amgcl/coarsening/lair.hpp>
#include <amgcl/coarsening/runtime.hpp>
#include <amgcl/coarsening/unknown_based.hpp>
#include <amgcl/preconditioner/cpr.hpp>
#include <amgcl/preconditioner/cpr_drs.hpp>
#include <amgcl/preconditioner/cptr.hpp>
#include <amgcl/preconditioner/pressure_transform.hpp>
#include <amgcl/preconditioner/schur_pressure_correction.hpp>
#include <amgcl/relaxation/as_preconditioner.hpp>
#include <amgcl/relaxation/runtime.hpp>
#include <amgcl/solver/device_dense.hpp>
#include <amgcl/solver/preonly.hpp>

namespace {

using namespace amgcl;

template <class T, int N> using block = static_matrix<T, N, N>;

typedef GPU_BACKEND<double>          D1;
typedef GPU_BACKEND<float>           F1;
typedef GPU_BACKEND<block<float, 2>> F2;
typedef GPU_BACKEND<block<float, 3>> F3;

// The coarsest level is solved on the device as well.
typedef GPU_BACKEND<float, solver::device_dense<float>> FD;

template <class B> using sell   = backend::device_sell<B>;
template <class B> using sell16 = backend::device_sell<B, backend::device_bfloat16>;

typedef backend::crs<double> host_matrix;

template <class B> using smoother = relaxation::as_preconditioner<B, relaxation::spai0>;
template <class B> using ilu      = relaxation::as_preconditioner<B, relaxation::ilu0>;
template <class B> using smoothed = amg<B, coarsening::smoothed_aggregation, relaxation::spai0>;
template <class B> using air      = amg<B, coarsening::lair, relaxation::spai0>;
template <class P> using once     = make_solver<P, solver::preonly<typename P::backend_type>>;

template <class Precond>
std::vector<double> apply(const Precond &P, size_t n) {
    std::vector<double> f(n), x(n);
    for(size_t i = 0; i < n; ++i) f[i] = 1 + std::sin(3.0 * i);
    dvec F(f.begin(), f.end()), X(n, 0.0);
    P.apply(F, X);
    backend::copy(X, x);
    return x;
}

double difference(const std::vector<double> &a, const std::vector<double> &b) {
    double d = 0, s = 0;
    for(size_t i = 0; i < a.size(); ++i) {
        d += (a[i] - b[i]) * (a[i] - b[i]);
        s += b[i] * b[i];
    }
    return std::sqrt(d / s);
}

// Rebuilds Precond for several matrices with and without reuse_pattern.
template <class Precond, class Matrix, class Configure>
void compare(const char *name, size_t n, const std::vector<Matrix> &A, Configure &&configure, long allocs = -1) {
    handle_holder h;
    typename Precond::backend_params plain(h.h), reuse(h.h);
    reuse.reuse_pattern = true;

    typename Precond::params prm;
    configure(prm);

    Precond P(A[0], prm, plain), Q(A[0], prm, reuse);
    BOOST_CHECK_SMALL(difference(apply(Q, n), apply(P, n)), 1e-12);

    gpu_counters p, q;
    for(size_t k = 0; k < 2 * A.size(); ++k) {
        const Matrix &K = A[(k + 1) % A.size()];

        gpu_counters::reset();
        P.rebuild(K, plain);
        p = gpu_counters::now();

        gpu_counters::reset();
        Q.rebuild(K, reuse);
        q = gpu_counters::now();

        // One more time after the preconditioner was in use
        BOOST_CHECK_SMALL(difference(apply(Q, n), apply(P, n)), 1e-12);
    }

    if (gpu_counters::enabled) {
        BOOST_TEST_MESSAGE(name << "\n  before: " << p << "\n  after:  " << q);
        BOOST_CHECK_LE(q.kernels, p.kernels);
        BOOST_CHECK_LT(q.allocs,  p.allocs);
        BOOST_CHECK_LE(q.upload_bytes,   p.upload_bytes);
        // The kernels report a changed pattern with a single number.
        BOOST_CHECK_LE(q.download_bytes, p.download_bytes + 4 * sizeof(int));
        if (allocs >= 0) BOOST_CHECK_LE(q.allocs, allocs);
    } else {
        BOOST_TEST_MESSAGE(name);
    }
}

struct plain_params {
    template <class P>
    void operator()(P &prm) const {
        prm.allow_rebuild = true;
        prm.coarse_enough = 200;
    }
};

// The bound is active in most of the rows.
struct limited_params {
    template <class P>
    void operator()(P &prm) const {
        plain_params()(prm);
        prm.relax.l1_limit = 0.5;
    }
};

struct air_params {
    template <class P>
    void operator()(P &prm) const {
        prm.allow_rebuild = true;
        prm.coarse_enough = 200;
        prm.coarsening.drop_r = 0.05f;
        prm.coarsening.drop_a = 0.01f;
        prm.coarsening.one_point = true;
    }
};

// Only the CUDA version of ILU(0) has this.
template <class P>
auto set_analysis(P &prm, int) -> decltype(prm.reuse_analysis, void()) { prm.reuse_analysis = true; }
template <class P> void set_analysis(P&, long) {}

std::vector<host_matrix> flow() {
    std::vector<host_matrix> A;
    for(double pe : {100, 110, 120}) A.push_back(convection(16, pe));
    return A;
}

} // namespace

BOOST_AUTO_TEST_SUITE( test_gpu_reuse )

template <class B>
void check_update(const host_matrix &A, const host_matrix &B1, const host_matrix &C) {
    typedef typename B::value_type value;
    typedef typename backend::builtin<value>::matrix matrix;

    handle_holder h;
    typename B::params prm(h.h);
    const size_t n = A.nrows;

    auto product = [&](const typename B::matrix &M) {
        std::vector<double> x(n);
        for(size_t i = 0; i < n; ++i) x[i] = std::sin(1.0 + i);
        thrust::device_vector<value> X(x.begin(), x.end()), Y(n);
        backend::spmv(1.0, M, X, 0.0, Y);
        backend::copy(Y, x);
        return x;
    };

    // This has to be asked for.
    auto M = B::copy_matrix(std::make_shared<matrix>(A), prm);
    BOOST_CHECK(!B::update_matrix(*M, matrix(B1), prm));

    // Also when the matrix is created.
    prm.reuse_pattern = true;
    BOOST_CHECK(!B::update_matrix(*M, matrix(B1), prm));

    M = B::copy_matrix(std::make_shared<matrix>(A), prm);
    const auto a = product(*M);
    BOOST_CHECK(!B::update_matrix(*M, matrix(C), prm));
    BOOST_CHECK(product(*M) == a);

    for(int k = 0; k < 2; ++k) {
        BOOST_CHECK(B::update_matrix(*M, matrix(B1), prm));
        const auto b = product(*M);
        BOOST_CHECK(b == product(*B::copy_matrix(std::make_shared<matrix>(B1), prm)));
        BOOST_CHECK(b != a);
        BOOST_CHECK(B::update_matrix(*M, matrix(A), prm));
        BOOST_CHECK(product(*M) == a);
    }

    // The same for the time loop of the user.
    const auto *p = M.get();
    backend::update_matrix<B>(M, B1, prm);
    BOOST_CHECK(M.get() == p);
    backend::update_matrix<B>(M, A, prm);
    BOOST_CHECK(product(*M) == a);
    backend::update_matrix<B>(M, C, prm);
    BOOST_CHECK(product(*M) == product(*B::copy_matrix(std::make_shared<matrix>(C), prm)));
}

BOOST_AUTO_TEST_CASE(matrices)
{
    const host_matrix A = convection(12, 1), B = convection(12, 3);

    // Same size and number of nonzeros
    host_matrix C(A);
    C.col[C.ptr[5]] = 0;

    check_update<D1>(A, B, C);
    check_update<F1>(A, B, C);
    check_update<sell<D1>>(A, B, C);
    check_update<sell16<F1>>(A, B, C);

    // Rows of different length are sorted, a few long rows result in the CSR format.
    for(int wide : {7, 40}) {
        std::vector<ptrdiff_t> ptr(1, 0), col;
        std::vector<double> val;
        for(ptrdiff_t i = 0; i < 1000; ++i) {
            const int w = wide == 7 ? 1 + i * 7919 % 23 : i % 100 == 5 ? 900 : 1;
            for(int j = 0; j < w; ++j) { col.push_back(j); val.push_back(std::cos(1.0 * i * j)); }
            ptr.push_back(col.size());
        }
        const host_matrix K(1000, 1000, ptr, col, val);
        host_matrix L(K), M(K);
        backend::scale(L, 2.0);
        M.col[M.nnz - 1] = 999;
        check_update<sell<D1>>(K, L, M);
        check_update<sell16<F1>>(K, L, M);
    }
}

BOOST_AUTO_TEST_CASE(setup_on_host)
{
    const auto A = flow();
    const size_t n = A[0].nrows;

    compare<smoothed<D1>>("double", n, A, plain_params(), 0);
    compare<smoothed<F1>>("float",  n, A, plain_params(), 0);
    compare<smoothed<sell<F1>>>("SELL", n, A, plain_params(), 0);
    compare<smoothed<F1>>("l1_limit", n, A, limited_params(), 0);
    compare<air<sell16<F1>>>("lAIR, SELL, 16 bits", n, A, air_params(), 0);
    compare<smoothed<FD>>("dense coarse level", n, A, plain_params(), 0);
    compare<amg<F1, coarsening::smoothed_aggregation, runtime::relaxation::wrapper>>("runtime", n, A,
            [](auto &prm) { plain_params()(prm); prm.relax.put("type", "spai0"); }, 0);
}

BOOST_AUTO_TEST_CASE(setup_on_device)
{
    using backend::device_setup;
    const auto A = flow();
    const size_t n = A[0].nrows;

    compare<smoothed<device_setup<F1>>>("float", n, A, plain_params(), 0);
    compare<smoothed<device_setup<F1>>>("l1_limit", n, A, limited_params(), 0);
    compare<air<device_setup<sell16<F1>>>>("lAIR, SELL, 16 bits", n, A, air_params(), 0);

    // The new values are computed on the device.
    std::vector< backend::device_csr<double> > G;
    for(const auto &a : A) G.emplace_back(a);
    compare<smoothed<device_setup<F1>>>("float, matrix on the device", n, G, plain_params(), 0);
    compare<smoothed<device_setup<sell16<FD>>>>("SELL, 16 bits, matrix on the device", n, G, plain_params(), 0);
    compare<air<device_setup<sell16<FD>>>>("lAIR, SELL, 16 bits, matrix on the device", n, G, air_params(), 0);
}

BOOST_AUTO_TEST_CASE(coupled_systems)
{
    using namespace preconditioner;
    {
        const ptrdiff_t m = 16;
        std::vector<ptrdiff_t> part = {0, m * m}, dom;
        std::vector<strip> A;
        for(double change : {0.0, 0.3, 0.7}) {
            crs_problem p = reservoir(m, part, false, dom, change);
            A.push_back(p.part(0, p.rows()));
        }
        const size_t n = 3 * m * m;

        auto cpr_params = [](auto &prm) { prm.block_size = 3; plain_params()(prm.pprecond); };
        compare<cpr<smoothed<D1>, smoother<D1>>>("CPR", n, A, cpr_params, 0);
        compare<cpr_drs<smoothed<sell16<F1>>, smoother<sell16<F1>>>>("CPR-DRS, SELL, 16 bits", n, A, cpr_params, 0);
        compare<cpr<smoothed<F1>, ilu<F1>>>("CPR, ILU(0)", n, A,
                [&](auto &prm) { cpr_params(prm); set_analysis(prm.sprecond, 0); });
        compare<cptr<smoothed<F2>, smoother<F1>>>("CPTR", n, A,
                [](auto &prm) { prm.block_size = 3; plain_params()(prm.eprecond); }, 0);
    }
    {
        std::vector< std::tuple<size_t, std::vector<ptrdiff_t>, std::vector<ptrdiff_t>, std::vector<double>> > A;
        for(double mass : {50, 60, 70}) A.push_back(stokes(16, 0.1, mass).matrix());
        const auto p = stokes(16, 0.1, 50);

        for(int adjust_p : {1, 2}) {
            auto conf = [&](auto &prm) {
                prm.type = 2;
                prm.adjust_p = adjust_p;
                prm.approx_schur = true;
                prm.simplec_dia = false;
                prm.pmask.assign(p.n, 0);
                std::fill(prm.pmask.begin() + p.nu, prm.pmask.end(), 1);
                plain_params()(prm.psolver.precond);
            };
            compare<schur_pressure_correction<once<smoother<F1>>, once<smoothed<F1>>>>("Schur", p.n, A, conf, 0);
            compare<schur_pressure_correction<once<smoother<sell16<F1>>>, once<smoothed<sell16<F1>>>>>(
                    "Schur, SELL, 16 bits", p.n, A, conf, 0);
        }

        typedef amg<F1, coarsening::unknown_based<coarsening::smoothed_aggregation>::type, relaxation::spai0> AMG;
        compare<pressure_transform<AMG>>("pressure_transform", p.n, A, [&](auto &prm) {
                plain_params()(prm.precond);
                prm.pmask.assign(p.n, 0);
                prm.precond.coarsening.kind.assign(p.n, 0);
                for(size_t i = 0; i < p.n; ++i) {
                    const int k = i < 256 ? 0 : i < p.nu ? 1 : 2;
                    prm.pmask[i] = k == 2;
                    prm.precond.coarsening.kind[i] = k;
                }
            }, 0);
    }
}

// Whoever refers to the matrices of the hierarchy does not see the change.
template <class B>
void check_sharing() {
    const auto A = flow();
    const size_t n = A[0].nrows;
    handle_holder h;
    const typename B::params plain(h.h);
    typename B::params bprm(h.h);
    bprm.reuse_pattern = true;

    typedef smoothed<B> AMG;
    typename AMG::params prm;
    plain_params()(prm);

    AMG P(A[0], prm, bprm);
    P.rebuild(A[0], bprm);
    P.rebuild(A[0], bprm);

    auto residual = [&](const typename AMG::matrix &M) {
        dvec f(n, 1.0), x(n, 1.0), r(n);
        backend::residual(f, M, x, r);
        std::vector<double> v(n);
        backend::copy(r, v);
        return v;
    };

    auto K = P.system_matrix_ptr();
    const AMG C(P);
    const auto a = residual(*K), x = apply(C, n);
    P.rebuild(A[2], bprm);
    BOOST_CHECK(residual(*K) == a);
    BOOST_CHECK(apply(C, n) == x);
    BOOST_CHECK(residual(P.system_matrix()) != a);

    // Another pattern
    host_matrix Z(A[1]);
    for(ptrdiff_t j = Z.ptr[10]; j < Z.ptr[11]; ++j)
        if (j + 1 == Z.ptr[11]) Z.col[j] += 1;
    AMG Q(A[0], prm, bprm), R(A[0], prm, bprm);
    Q.rebuild(A[1], bprm);
    Q.rebuild(Z, bprm);
    R.rebuild(Z, plain);
    BOOST_CHECK_SMALL(difference(apply(Q, n), apply(R, n)), 1e-12);
    Q.rebuild(A[2], bprm);
    BOOST_CHECK_SMALL(difference(apply(Q, n), apply(P, n)), 1e-12);
}

BOOST_AUTO_TEST_CASE(sharing)
{
    check_sharing<F1>();
    check_sharing<sell16<F1>>();
    check_sharing<backend::device_setup<F1>>();
    check_sharing<backend::device_setup<sell16<F1>>>();
}

BOOST_AUTO_TEST_SUITE_END()
