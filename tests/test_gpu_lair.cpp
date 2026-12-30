// lAIR with the CUDA and HIP backends: storage formats, setup on the device,
// and rebuild. Compiled as .cu or .hip file, see CMakeLists.txt.

#define BOOST_TEST_MODULE TestGPULair
#include <boost/test/unit_test.hpp>

#include "gpu_problem.hpp"
#include "gpu_counters.hpp"
#include "convection_problem.hpp"
#include <amgcl/backend/device_sell.hpp>
#include <amgcl/backend/device_setup.hpp>
#include <amgcl/coarsening/lair.hpp>
#include <amgcl/coarsening/runtime.hpp>
#include <amgcl/relaxation/runtime.hpp>
#include <amgcl/relaxation/fc_jacobi.hpp>

namespace {

using namespace amgcl;

typedef GPU_BACKEND<double> D;
typedef GPU_BACKEND<float>  F;
typedef backend::device_sell<F, backend::device_bfloat16> SH;
typedef backend::builtin<double> H;
typedef backend::builtin<double>::matrix host_matrix;

// The settings suggested in SOLVER_GUIDE.md for convection
template <class P>
void advise(P &p) {
    p.drop_r = 0.05f;
    p.drop_a = 0.01f;
    p.one_point = true;
}

void advise(boost::property_tree::ptree &p) {
    p.put("type", "lair");
    p.put("drop_r", 0.05f);
    p.put("drop_a", 0.01f);
    p.put("one_point", true);
}

template <class P>
void relax(P&, long) {}

void relax(boost::property_tree::ptree &p, int) { p.put("type", "spai0"); }

template <class P, class S,
    template <class> class Coarsening = coarsening::lair,
    template <class> class Relax = relaxation::spai0>
using lair_solver = make_solver<amg<P, Coarsening, Relax>, solver::bicgstab<S>>;

template <class Solver>
typename Solver::params parameters() {
    typename Solver::params prm;
    prm.solver.tol = 1e-8;
    prm.precond.coarse_enough = 200;
    prm.precond.allow_rebuild = true;
    advise(prm.precond.coarsening);
    relax(prm.precond.relax, 0);
    return prm;
}

double error(const host_matrix &A, const std::vector<double> &f, const std::vector<double> &x) {
    std::vector<double> r(f.size());
    backend::residual(f, A, x, r);
    return std::sqrt(backend::inner_product(r, r) / backend::inner_product(f, f));
}

// Iterations with the initial hierarchy, and with the one rebuilt for B.
struct counts { size_t setup, rebuild; };

template <class P, class S>
counts host(const host_matrix &A, const host_matrix &B) {
    typedef lair_solver<P, S> Solver;
    Solver solve(A, parameters<Solver>());
    std::vector<double> f(A.nrows, 1.0), x(A.nrows, 0.0);
    counts c;
    c.setup = std::get<0>(solve(A, f, x));
    BOOST_CHECK_SMALL(error(A, f, x), 1e-7);
    solve.precond().rebuild(B);
    backend::clear(x);
    c.rebuild = std::get<0>(solve(B, f, x));
    BOOST_CHECK_SMALL(error(B, f, x), 1e-7);
    return c;
}

// Is the hierarchy built in the device memory?
template <class T> struct on_device : std::false_type {};
template <class P, class S, template <class> class C, template <class> class R>
struct on_device< make_solver<amg<backend::device_setup<P>, C, R>, S> > : std::true_type {};

const host_matrix& get_input(const host_matrix &A, std::false_type) { return A; }
backend::device_csr<double> get_input(const host_matrix &A, std::true_type) { return backend::device_csr<double>(A); }

template <class Solver>
counts device(const host_matrix &A, const host_matrix &B) {
    handle_holder h;
    const D::params bprm(h.h);
    const size_t n = A.nrows;

    Solver solve(A, parameters<Solver>(), bprm);

    counts c;
    std::vector<double> f(n, 1.0), y(n);
    dvec gf(n, 1.0), x(n, 0.0);

    auto GA = D::copy_matrix(std::make_shared<host_matrix>(A), bprm);
    c.setup = std::get<0>(solve(*GA, gf, x));
    backend::copy(x, y);
    BOOST_CHECK_SMALL(error(A, f, y), 1e-7);

    // The patterns are saved by the first call.
    solve.precond().rebuild(A, bprm);

    // The setup on the device accepts the matrices that are already there.
    const auto &DB = get_input(B, on_device<Solver>());
    gpu_counters::reset();
    solve.precond().rebuild(DB, bprm);
    if (gpu_counters::enabled) {
        BOOST_TEST_MESSAGE("rebuild: " << gpu_counters::now());
        // Only the matrix of the coarsest level goes to the host.
        if (on_device<Solver>::value) {
            BOOST_CHECK_LT(gpu_counters::now().upload_bytes,   1024);
            BOOST_CHECK_LT(gpu_counters::now().download_bytes, 4 * B.nnz);
        }
    }

    auto GB = D::copy_matrix(std::make_shared<host_matrix>(B), bprm);
    backend::clear(x);
    gpu_counters::reset();
    c.rebuild = std::get<0>(solve(*GB, gf, x));
    if (gpu_counters::enabled) BOOST_TEST_MESSAGE(c.rebuild << " iterations: " << gpu_counters::now());
    backend::copy(x, y);
    BOOST_CHECK_SMALL(error(B, f, y), 1e-7);
    return c;
}

void near(const counts &a, const counts &b) {
    close(a.setup, b.setup);
    close(a.rebuild, b.rebuild);
}

} // namespace

BOOST_AUTO_TEST_SUITE( test_gpu_lair )

BOOST_AUTO_TEST_CASE(advised_settings)
{
    const auto A = convection(16, 100), B = convection(16, 120);
    const counts ref = host<H, H>(A, B);

    BOOST_TEST_MESSAGE("double");
    near(ref, device<lair_solver<D, D>>(A, B));
    BOOST_TEST_MESSAGE("float");
    near(ref, device<lair_solver<F, D>>(A, B));
    BOOST_TEST_MESSAGE("SELL");
    near(ref, device<lair_solver<backend::device_sell<F>, D>>(A, B));
    BOOST_TEST_MESSAGE("SELL with 16-bit values");
    near(ref, device<lair_solver<SH, D>>(A, B));
}

BOOST_AUTO_TEST_CASE(device_setup)
{
    const auto A = convection(16, 100), B = convection(16, 120);
    const counts ref = host<H, H>(A, B);

    BOOST_TEST_MESSAGE("float");
    near(ref, device<lair_solver<backend::device_setup<F>, D>>(A, B));
    BOOST_TEST_MESSAGE("SELL with 16-bit values");
    near(ref, device<lair_solver<backend::device_setup<SH>, D>>(A, B));
}

BOOST_AUTO_TEST_CASE(runtime_interface)
{
    const auto A = convection(16, 100), B = convection(16, 120);
    const counts ref = host<H, H>(A, B);

    near(ref, device<lair_solver<SH, D, runtime::coarsening::wrapper, runtime::relaxation::wrapper>>(A, B));
    near(ref, device<lair_solver<backend::device_setup<SH>, D,
            runtime::coarsening::wrapper, runtime::relaxation::wrapper>>(A, B));
}

BOOST_AUTO_TEST_SUITE_END()
