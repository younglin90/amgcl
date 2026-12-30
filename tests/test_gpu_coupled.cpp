// The preconditioners for coupled systems with the CUDA and HIP backends: a
// single application should give the same result as with the builtin backend.
// Compiled as .cu or .hip file, see CMakeLists.txt.

#define BOOST_TEST_MODULE TestGPUCoupled
#include <boost/test/unit_test.hpp>

#include "reservoir_problem.hpp"
#include "stokes_problem.hpp"
#include "gpu_problem.hpp"
#include "gpu_counters.hpp"

#include <amgcl/backend/device_sell.hpp>
#include <amgcl/backend/device_setup.hpp>
#include <amgcl/coarsening/aggregation.hpp>
#include <amgcl/coarsening/unknown_based.hpp>
#include <amgcl/make_block_solver.hpp>
#include <amgcl/preconditioner/cpr.hpp>
#include <amgcl/preconditioner/cpr_drs.hpp>
#include <amgcl/preconditioner/cptr.hpp>
#include <amgcl/preconditioner/pressure_transform.hpp>
#include <amgcl/preconditioner/schur_pressure_correction.hpp>
#include <amgcl/relaxation/as_block.hpp>
#include <amgcl/relaxation/as_preconditioner.hpp>
#include <amgcl/relaxation/multicolor_dilu.hpp>
#include <amgcl/solver/preonly.hpp>

namespace {

using namespace amgcl;

template <class T, int N> using block = static_matrix<T, N, N>;

// The one from gpu_problem.hpp
typedef problem<2> pair_problem;

typedef backend::builtin<double>           H1;
typedef backend::builtin<block<double, 2>> H2;
typedef backend::builtin<block<double, 3>> H3;

typedef GPU_BACKEND<double>           D1;
typedef GPU_BACKEND<block<double, 2>> D2;
typedef GPU_BACKEND<block<double, 3>> D3;

typedef GPU_BACKEND<float>            F1;
typedef GPU_BACKEND<block<float, 2>>  F2;
typedef GPU_BACKEND<block<float, 3>>  F3;

template <class B> using sell   = backend::device_sell<B>;
template <class B> using sell16 = backend::device_sell<B, backend::device_bfloat16>;

template <class B> using smoother = relaxation::as_preconditioner<B, relaxation::spai0>;
template <class B> using ilu      = relaxation::as_preconditioner<B, relaxation::ilu0>;
template <class B> using multigrid = amg<B, coarsening::aggregation, relaxation::spai0>;

template <class P> using once = make_solver<P, solver::preonly<typename P::backend_type>>;

// Largest relative difference of the results
const double eps_double = 1e-10, eps_float = 1e-4, eps_half = 2e-2;

// The aggregates do not depend on the values of the matrix
template <class P>
auto setup(P &prm, int) -> decltype(prm.coarsening, void()) {
    prm.coarsening.aggr.eps_strong = 0;
    prm.coarse_enough = 20;
    prm.allow_rebuild = true;
}
template <class P> void setup(P&, long) {}

std::vector<double> input(size_t n) {
    std::vector<double> f(n);
    for(size_t i = 0; i < n; ++i) f[i] = 1 + std::sin(3.0 * i);
    return f;
}

// Result of a single application of the preconditioner.
template <class Precond>
std::vector<double> apply_host(const Precond &P, size_t n) {
    typedef typename Precond::backend_type::value_type value_type;
    typedef typename math::rhs_of<value_type>::type rhs_type;
    const size_t m = n / math::static_rows<value_type>::value;

    std::vector<double> f = input(n), x(n, 0.0);
    backend::numa_vector<rhs_type> F(m), X(m);
    std::copy_n(reinterpret_cast<const rhs_type*>(f.data()), m, F.data());
    P.apply(F, X);
    std::copy_n(X.data(), m, reinterpret_cast<rhs_type*>(x.data()));
    return x;
}

template <class Precond>
std::vector<double> apply_device(const Precond &P, size_t n) {
    std::vector<double> f = input(n), x(n);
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

// The matrix in the form expected by the preconditioner
template <class Matrix> const Matrix& as(const Matrix &A, std::integral_constant<int, 1>) { return A; }
template <class Matrix, int N>
auto as(const Matrix &A, std::integral_constant<int, N>) -> decltype(adapter::block_matrix<block<double, N>>(A)) {
    return adapter::block_matrix<block<double, N>>(A);
}

template <class P>
using block_of = std::integral_constant<int, math::static_rows<typename P::backend_type::value_type>::value>;

// Host and Device are the same preconditioner with different backends. Both are
// created for the matrix A, and then rebuilt for B.
template <class Host, class Device, class Matrix, class Configure>
void compare(const char *name, const Matrix &A, const Matrix &B, double eps, Configure &&configure) {
    handle_holder h;
    const typename Device::backend_params bprm(h.h);
    const size_t n = std::get<0>(A);

    typename Host::params   hprm;
    typename Device::params dprm;
    configure(hprm);
    configure(dprm);

    Host   P(as(A, block_of<Host>()),   hprm);
    Device Q(as(A, block_of<Device>()), dprm, bprm);

    const auto a = apply_host(P, n);
    const double e1 = difference(apply_device(Q, n), a);

    P.rebuild(as(B, block_of<Host>()));
    Q.rebuild(as(A, block_of<Device>()), bprm);
    gpu_counters::reset();
    Q.rebuild(as(B, block_of<Device>()), bprm);
    const gpu_counters rebuild = gpu_counters::now();

    const auto b = apply_host(P, n);
    BOOST_REQUIRE_GT(difference(a, b), 2 * eps);

    gpu_counters::reset();
    const double e2 = difference(apply_device(Q, n), b);
    const gpu_counters apply = gpu_counters::now();

    BOOST_TEST_MESSAGE(name << ": " << e1 << ", " << e2);
    if (gpu_counters::enabled)
        BOOST_TEST_MESSAGE("  rebuild: " << rebuild << "\n  apply:   " << apply);

    BOOST_CHECK_SMALL(e1, eps);
    BOOST_CHECK_SMALL(e2, eps);
}

// Three unknowns in a cell, the first one is the pressure.
struct reservoir_pair {
    strip A, B;
    reservoir_pair() {
        const ptrdiff_t m = 16;
        std::vector<ptrdiff_t> part = {0, m * m}, dom;
        crs_problem p1 = reservoir(m, part, false, dom), p2 = reservoir(m, part, false, dom, 0.7);
        A = p1.part(0, p1.rows());
        B = p2.part(0, p2.rows());
    }
};

struct configure_cpr {
    bool pressure_residual;
    configure_cpr(bool pressure_residual = false) : pressure_residual(pressure_residual) {}

    template <class P>
    void operator()(P &prm) const {
        prm.block_size = 3;
        prm.pressure_residual = pressure_residual;
        setup(prm.pprecond, 0);
    }
};

struct configure_cptr {
    template <class P>
    void operator()(P &prm) const {
        prm.block_size = 3;
        setup(prm.eprecond, 0);
    }
};

template <template <class, class> class CPR>
void test_cpr() {
    const reservoir_pair p;
    const configure_cpr conf;

    typedef CPR<multigrid<H1>, ilu<H1>>      ilu_scalar;
    typedef CPR<multigrid<H1>, smoother<H1>> scalar;
    typedef CPR<multigrid<H1>, smoother<H3>> blocks;

    compare<ilu_scalar, CPR<multigrid<D1>, ilu<D1>>>("double, ILU(0)", p.A, p.B, eps_double, conf);
    compare<scalar, CPR<multigrid<D1>, smoother<D1>>>("double", p.A, p.B, eps_double, conf);
    compare<scalar, CPR<multigrid<F1>, smoother<F1>>>("float", p.A, p.B, eps_float, conf);
    compare<scalar, CPR<multigrid<F1>, smoother<D1>>>("float for the pressure", p.A, p.B, eps_float, conf);
    compare<scalar, CPR<multigrid<sell<F1>>, smoother<sell<F1>>>>("SELL", p.A, p.B, eps_float, conf);
    compare<scalar, CPR<multigrid<sell16<F1>>, smoother<sell16<F1>>>>("SELL, 16 bits", p.A, p.B, eps_half, conf);
    compare<blocks, CPR<multigrid<D1>, smoother<D3>>>("double, blocks", p.A, p.B, eps_double, conf);
    compare<blocks, CPR<multigrid<F1>, smoother<F3>>>("float, blocks", p.A, p.B, eps_float, conf);
    compare<blocks, CPR<multigrid<sell16<F1>>, smoother<sell16<F3>>>>("SELL, 16 bits, blocks", p.A, p.B, eps_half, conf);

    const configure_cpr pres(true);
    compare<scalar, CPR<multigrid<D1>, smoother<D1>>>("double, pressure residual", p.A, p.B, eps_double, pres);
    compare<scalar, CPR<multigrid<sell16<F1>>, smoother<sell16<F1>>>>("SELL, 16 bits, pressure residual", p.A, p.B, eps_half, pres);
    compare<blocks, CPR<multigrid<D1>, smoother<D3>>>("double, blocks, pressure residual", p.A, p.B, eps_double, pres);
    compare<blocks, CPR<multigrid<sell16<F1>>, smoother<sell16<F3>>>>("SELL, 16 bits, blocks, pressure residual", p.A, p.B, eps_half, pres);
}

} // namespace

BOOST_AUTO_TEST_SUITE( test_gpu_coupled )

BOOST_AUTO_TEST_CASE(with_cpr)
{
    test_cpr<preconditioner::cpr>();
}

BOOST_AUTO_TEST_CASE(with_cpr_drs)
{
    test_cpr<preconditioner::cpr_drs>();
}

BOOST_AUTO_TEST_CASE(with_cptr)
{
    using preconditioner::cptr;
    const reservoir_pair p;
    const configure_cptr conf;

    typedef cptr<multigrid<H2>, smoother<H1>> scalar;
    typedef cptr<multigrid<H2>, smoother<H3>> blocks;

    compare<scalar, cptr<multigrid<D2>, smoother<D1>>>("double", p.A, p.B, eps_double, conf);
    compare<scalar, cptr<multigrid<F2>, smoother<F1>>>("float", p.A, p.B, eps_float, conf);
    compare<scalar, cptr<multigrid<sell<F2>>, smoother<sell<F1>>>>("SELL", p.A, p.B, eps_float, conf);
    compare<blocks, cptr<multigrid<D2>, smoother<D3>>>("double, blocks", p.A, p.B, eps_double, conf);
    compare<blocks, cptr<multigrid<F2>, smoother<F3>>>("float, blocks", p.A, p.B, eps_float, conf);
    compare<blocks, cptr<multigrid<sell16<F2>>, smoother<sell16<F3>>>>("SELL, 16 bits, blocks", p.A, p.B, eps_half, conf);
}

BOOST_AUTO_TEST_CASE(with_schur)
{
    using preconditioner::schur_pressure_correction;
    const auto p = stokes(16, 0.05, 1.0), q = stokes(16, 0.2, 200.0);
    typedef schur_pressure_correction<once<smoother<H1>>, once<multigrid<H1>>> scalar;

    for(int adjust_p = 1; adjust_p <= 2; ++adjust_p) {
        // adjust_p = 2 has the settings suggested for the compressible flow
        auto conf = [&](auto &prm) {
            prm.type = adjust_p;
            prm.adjust_p = adjust_p;
            prm.approx_schur = true;
            prm.simplec_dia = adjust_p == 1;
            prm.pmask.assign(p.n, 0);
            std::fill(prm.pmask.begin() + p.nu, prm.pmask.end(), 1);
            setup(prm.usolver.precond, 0);
            setup(prm.psolver.precond, 0);
        };
        const auto A = p.matrix(), B = q.matrix();

        compare<scalar, schur_pressure_correction<once<smoother<D1>>, once<multigrid<D1>>>>("double", A, B, eps_double, conf);
        compare<scalar, schur_pressure_correction<once<smoother<F1>>, once<multigrid<F1>>>>("float", A, B, eps_float, conf);
        compare<scalar, schur_pressure_correction<once<smoother<sell<F1>>>, once<multigrid<sell<F1>>>>>("SELL", A, B, eps_float, conf);
        compare<scalar, schur_pressure_correction<once<smoother<sell16<F1>>>, once<multigrid<sell16<F1>>>>>("SELL, 16 bits", A, B, eps_half, conf);
    }
}

// Velocity components of a node are solved for together.
BOOST_AUTO_TEST_CASE(schur_with_blocks)
{
    using preconditioner::schur_pressure_correction;
    const auto p = stokes(16, 0.05, 1.0), q = stokes(16, 0.2, 200.0);

    auto conf = [&](auto &prm) {
        prm.pmask.assign(p.n, 0);
        std::fill(prm.pmask.begin() + p.nu, prm.pmask.end(), 1);
        setup(prm.usolver.precond, 0);
        setup(prm.psolver.precond, 0);
    };

    typedef schur_pressure_correction<
        make_block_solver<multigrid<H2>, solver::preonly<H2>>, once<smoother<H1>>> host;

    compare<host, schur_pressure_correction<
        make_block_solver<multigrid<D2>, solver::preonly<D2>>, once<smoother<D1>>
        >>("double", p.matrix(), q.matrix(), eps_double, conf);
    compare<host, schur_pressure_correction<
        make_block_solver<multigrid<sell16<F2>>, solver::preonly<sell16<F2>>>, once<smoother<sell16<F1>>>
        >>("SELL, 16 bits", p.matrix(), q.matrix(), eps_half, conf);
}

// Iterations with the preconditioner Precond, where the hierarchy is built on
// the device. The aggregates are not the same as on the host.
template <class Precond, class Matrix, class Configure>
void check_solution(const char *name, const Matrix &A, const Matrix &B, size_t limit, Configure &&configure) {
    typedef make_solver<Precond, solver::bicgstab<D1>> Solver;
    handle_holder h;
    const D1::params bprm(h.h);
    const size_t n = std::get<0>(A);

    typename Solver::params prm;
    prm.solver.tol = 1e-8;
    configure(prm.precond);
    Solver solve(A, prm, bprm);
    solve.precond().rebuild(A, bprm);
    gpu_counters::reset();
    solve.precond().rebuild(B, bprm);
    if (gpu_counters::enabled) BOOST_TEST_MESSAGE("  rebuild: " << gpu_counters::now());

    const backend::crs<double> K(B);
    auto G = D1::copy_matrix(std::make_shared<backend::crs<double>>(K), bprm);

    const std::vector<double> f = input(n);
    std::vector<double> y(n), r(n);
    dvec F(f.begin(), f.end()), X(n, 0.0);
    const size_t iters = std::get<0>(solve(*G, F, X));
    backend::copy(X, y);
    backend::residual(f, K, y, r);
    BOOST_TEST_MESSAGE(name << ": " << iters << " iterations");
    BOOST_CHECK_LE(iters, limit);
    BOOST_CHECK_SMALL(std::sqrt(backend::inner_product(r, r) / backend::inner_product(f, f)), 1e-7);
}

template <class B>
using smoothed = amg<backend::device_setup<B>, coarsening::smoothed_aggregation, relaxation::spai0>;

BOOST_AUTO_TEST_CASE(setup_on_device)
{
    using namespace preconditioner;
    const reservoir_pair p;
    typedef sell16<F1> S1;

    check_solution<cpr<smoothed<D1>, ilu<D1>>>("CPR, double", p.A, p.B, 20, configure_cpr());
    check_solution<cpr_drs<smoothed<S1>, ilu<F1>>>("CPR-DRS, SELL, 16 bits", p.A, p.B, 20, configure_cpr());
    check_solution<cptr<smoothed<F2>, smoother<F1>>>("CPTR, float", p.A, p.B, 40, configure_cptr());

    const auto a = stokes(16, 0.05, 50.0), b = stokes(16, 0.05, 60.0);
    check_solution<schur_pressure_correction<once<ilu<F1>>, once<smoothed<S1>>>>(
            "Schur, SELL, 16 bits", a.matrix(), b.matrix(), 60, [&](auto &prm) {
                prm.type = 2;
                prm.adjust_p = 2;
                prm.approx_schur = true;
                prm.simplec_dia = false;
                prm.pmask.assign(a.n, 0);
                std::fill(prm.pmask.begin() + a.nu, prm.pmask.end(), 1);
                prm.psolver.precond.allow_rebuild = true;
            });
}

// The solution should not end up in a temporary copy of the vector.
BOOST_AUTO_TEST_CASE(block_solver)
{
    typedef solver::bicgstab<D2> K;
    handle_holder h;
    const pair_problem p(12);

    typedef make_block_solver<amg<D2, coarsening::smoothed_aggregation, relaxation::spai0>, K> Blocks;
    Blocks::params prm;
    prm.solver.tol = 1e-8;
    prm.precond.coarse_enough = 100;
    const auto A = p.matrix();
    const Blocks solve(A, prm, D2::params(h.h));

    dvec f(p.rhs.begin(), p.rhs.end()), x(p.size(), 0);
    solve(f, x);
    std::vector<double> y(p.size());
    backend::copy(x, y);
    BOOST_CHECK_SMALL(p.error(y), 1e-7);

    // Block-valued smoother of a scalar hierarchy
    typedef make_solver<
        amg<D1, coarsening::smoothed_aggregation, relaxation::as_block<D2, relaxation::spai0>::type>,
        solver::bicgstab<D1>
        > Scalar;
    check<Scalar, dvec>(p, A, D1::params(h.h));
}

template <class B> using unknown_aggregation = coarsening::unknown_based<coarsening::aggregation>::type<B>;

template <class B, template <class> class R>
using transformed = preconditioner::pressure_transform<amg<B, unknown_aggregation, R>>;

BOOST_AUTO_TEST_CASE(with_pressure_transform)
{
    const int m = 16;
    const auto p = stokes(m, 0.05, 1.0), q = stokes(m, 0.2, 200.0);
    const auto A = p.matrix(), B = q.matrix();

    auto conf = [&](auto &prm) {
        setup(prm.precond, 0);
        prm.pmask.resize(p.n);
        prm.precond.coarsening.kind.resize(p.n);
        for(size_t i = 0; i < p.n; ++i) {
            const int k = i < m * m ? 0 : i < p.nu ? 1 : 2;
            prm.pmask[i] = k == 2;
            prm.precond.coarsening.kind[i] = k;
        }
    };

    typedef transformed<H1, relaxation::ilu0>  ilu0;
    typedef transformed<H1, relaxation::spai0> spai0;

    compare<ilu0,  transformed<D1, relaxation::ilu0>>("double, ILU(0)", A, B, eps_double, conf);
    compare<spai0, transformed<D1, relaxation::spai0>>("double", A, B, eps_double, conf);
    compare<spai0, transformed<F1, relaxation::spai0>>("float", A, B, eps_float, conf);
    compare<spai0, transformed<sell<F1>, relaxation::spai0>>("SELL", A, B, eps_float, conf);
    compare<spai0, transformed<sell16<F1>, relaxation::spai0>>("SELL, 16 bits", A, B, eps_half, conf);
}

BOOST_AUTO_TEST_SUITE_END()
