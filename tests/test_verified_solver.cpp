#define BOOST_TEST_MODULE TestVerifiedSolver
#include <boost/test/unit_test.hpp>

#include <cmath>
#include <complex>
#include <string>
#include <vector>

#include <boost/property_tree/ptree.hpp>

#include <amgcl/backend/builtin.hpp>
#include <amgcl/value_type/complex.hpp>
#include <amgcl/adapter/crs_tuple.hpp>
#include <amgcl/amg.hpp>
#include <amgcl/make_solver.hpp>
#include <amgcl/coarsening/runtime.hpp>
#include <amgcl/relaxation/runtime.hpp>
#include <amgcl/solver/bicgstabl.hpp>
#include <amgcl/solver/cg.hpp>
#include <amgcl/solver/runtime.hpp>
#include <amgcl/solver/verified_solver.hpp>

#include "convection_diffusion.hpp"

namespace {

typedef amgcl::backend::builtin<double> Backend;
typedef boost::property_tree::ptree ptree;

struct problem {
    ptrdiff_t n;
    std::vector<ptrdiff_t> ptr, col;
    std::vector<double> val, rhs;

    problem(ptrdiff_t m, double peclet = 0) {
        n = convection_diffusion(m, peclet, true, ptr, col, val);
        for(ptrdiff_t i = 0; i < n; ++i) rhs.push_back(1.5 + std::sin(0.01 * i));
    }

    Backend::matrix matrix() const { return Backend::matrix(std::tie(n, ptr, col, val)); }

    double residual(const std::vector<double> &x) const {
        std::vector<double> r(n);
        amgcl::backend::residual(rhs, matrix(), x, r);
        return std::sqrt(amgcl::backend::inner_product(r, r) / amgcl::backend::inner_product(rhs, rhs));
    }
};

template <class IterativeSolver>
struct amg_solver {
    typedef amgcl::make_solver<
        amgcl::amg<Backend, amgcl::runtime::coarsening::wrapper, amgcl::runtime::relaxation::wrapper>,
        IterativeSolver> type;
};

typedef amg_solver< amgcl::runtime::solver::wrapper<Backend> >::type Runtime;

struct result { size_t iters; double error, residual; };

template <class Solver>
result solve(const problem &p, const ptree &prm) {
    Solver S(p.matrix(), prm);
    std::vector<double> x(p.n, 0.0);
    result r;
    std::tie(r.iters, r.error) = S(p.rhs, x);
    r.residual = p.residual(x);
    return r;
}

ptree krylov_cycle() {
    ptree prm;
    prm.put("precond.coarsening.type", "quality_aggregation");
    prm.put("precond.cycle.type", "krylov");
    prm.put("precond.coarse_enough", 100);
    return prm;
}

struct identity {
    template <class V1, class V2>
    void apply(const V1 &x, V2 &&y) const { amgcl::backend::copy(x, y); }
};

} // namespace

BOOST_AUTO_TEST_SUITE( test_verified_solver )

BOOST_AUTO_TEST_CASE(false_convergence)
{
    // BiCGStab(L) needs a fixed preconditioner, and the K-cycle is not.
    problem p(24);
    ptree prm = krylov_cycle();
    prm.put("solver.type", "bicgstabl");

    result r = solve<Runtime>(p, prm);
    BOOST_CHECK_LE(r.error, 1e-8);
    BOOST_CHECK_GT(r.residual, 1e-5);

    prm.put("solver.verify", true);
    r = solve<Runtime>(p, prm);
    BOOST_CHECK_LE(r.error, 1e-8);
    BOOST_CHECK_CLOSE(r.error, r.residual, 1e-3);

    // The same without the runtime interface.
    prm.get_child("solver").erase("type");
    prm.get_child("solver").erase("verify");
    result s = solve< amg_solver<
        amgcl::solver::verified_solver< amgcl::solver::bicgstabl<Backend> > >::type >(p, prm);
    BOOST_CHECK_EQUAL(s.iters, r.iters);
    BOOST_CHECK_CLOSE(s.error, r.error, 1e-3);
}

BOOST_AUTO_TEST_CASE(all_solvers)
{
    problem p(16);

    for(const char *type : {"cg", "bicgstab", "bicgstabl", "gmres", "lgmres", "fgmres", "idrs", "minres", "richardson"}) {
        BOOST_TEST_MESSAGE("solver: " << type);
        ptree prm;
        prm.put("precond.coarse_enough", 100);
        prm.put("solver.type", type);
        // Checks if there are unknown parameters left.
        result a = solve<Runtime>(p, prm);
        prm.put("solver.verify", true);
        result b = solve<Runtime>(p, prm);

        // Nothing changes when the solver is right.
        BOOST_CHECK_LE(a.residual, 1e-8);
        BOOST_CHECK_EQUAL(a.iters, b.iters);
        BOOST_CHECK_LE(b.error, 1e-8);
        BOOST_CHECK_CLOSE(b.error, b.residual, 1e-3);

        // The iterations are over: reports that, and does not start again.
        prm.put("solver.maxiter", 2);
        b = solve<Runtime>(p, prm);
        BOOST_CHECK_LE(b.iters, 4);
        BOOST_CHECK_GT(b.error, 1e-8);
        BOOST_CHECK_CLOSE(b.error, b.residual, 1e-3);
    }
}

BOOST_AUTO_TEST_CASE(unreachable_tolerance)
{
    // The residual found by recurrence goes below the precision.
    problem p(16, 5);
    ptree prm;
    prm.put("precond.coarse_enough", 100);
    prm.put("solver.type", "bicgstab");
    prm.put("solver.tol", 1e-17);

    result a = solve<Runtime>(p, prm);
    BOOST_CHECK_LE(a.error, 1e-17);
    BOOST_CHECK_GT(a.residual, 1e-17);

    prm.put("solver.verify", true);
    result b = solve<Runtime>(p, prm);
    BOOST_CHECK_GT(b.error, 1e-17);
    BOOST_CHECK_LE(b.residual, 1.01 * a.residual);
    BOOST_CHECK_LE(b.iters, 4 * a.iters);
}

BOOST_AUTO_TEST_CASE(trivial_and_breakdown)
{
    problem p(8);
    Backend::matrix A = p.matrix();
    typedef amgcl::solver::verified_solver< amgcl::solver::bicgstab<Backend> > Solver;

    Solver S(p.n);
    std::vector<double> f(p.n, 0.0), x(p.n, 1.0);
    size_t iters; double error;
    std::tie(iters, error) = S(A, identity(), f, x);
    BOOST_CHECK_EQUAL(iters, 0);
    BOOST_CHECK_EQUAL(amgcl::backend::inner_product(x, x), 0);

    // The method can not make the first step with a skew-symmetric matrix, and
    // this should be reported in one way or another.
    ptrdiff_t n = 2;
    std::vector<ptrdiff_t> ptr = {0, 1, 2}, col = {1, 0};
    std::vector<double> val = {1, -1}, g = {1, 0}, y(2, 0.0);
    Solver T(n);
    try {
        std::tie(iters, error) = T(Backend::matrix(std::tie(n, ptr, col, val)), identity(), g, y);
        // Not a number compares false to anything.
        BOOST_CHECK(!(error <= 1e-8));
    } catch(const std::runtime_error&) {}
}

BOOST_AUTO_TEST_CASE(flexible_cg)
{
    problem p(24);

    // The K-cycle that often stops after the first step.
    ptree prm = krylov_cycle();
    prm.put("precond.cycle.tol", 0.5);
    prm.put("solver.type", "cg");
    result a = solve<Runtime>(p, prm);
    prm.put("solver.flexible", true);
    result b = solve<Runtime>(p, prm);
    BOOST_CHECK_LT(b.iters, a.iters);
    BOOST_CHECK_LE(b.residual, 1.001e-8);

    // A single sweep of Gauss-Seidel is not symmetric.
    prm = ptree();
    prm.put("precond.coarse_enough", 100);
    prm.put("precond.relax.type", "gauss_seidel");
    prm.put("precond.npre", 0);
    prm.put("solver.type", "cg");
    a = solve<Runtime>(p, prm);
    prm.put("solver.flexible", true);
    b = solve<Runtime>(p, prm);
    BOOST_CHECK_LT(2 * b.iters, a.iters);
    BOOST_CHECK_LE(b.residual, 1.001e-8);

    // Does nothing when the preconditioner is symmetric.
    prm = ptree();
    prm.put("precond.coarse_enough", 100);
    prm.put("solver.type", "cg");
    a = solve<Runtime>(p, prm);
    prm.put("solver.flexible", true);
    b = solve<Runtime>(p, prm);
    BOOST_CHECK_EQUAL(b.iters, a.iters);
    BOOST_CHECK_CLOSE(b.error, a.error, 1e-2);
}

BOOST_AUTO_TEST_CASE(complex_flexible_cg)
{
    // Hermitian positive definite matrix.
    typedef std::complex<double> complex;
    typedef amgcl::backend::builtin<complex> B;
    const ptrdiff_t n = 200;
    std::vector<ptrdiff_t> ptr(1, 0), col;
    std::vector<complex> val, f, x(n), r(n);
    for(ptrdiff_t i = 0; i < n; ++i) {
        if (i > 0)     { col.push_back(i - 1); val.push_back(complex(-0.6,  0.8)); }
        col.push_back(i); val.push_back(2.1 + 0.01 * i);
        if (i + 1 < n) { col.push_back(i + 1); val.push_back(complex(-0.6, -0.8)); }
        ptr.push_back(col.size());
        f.push_back(complex(1, std::sin(i)));
    }
    B::matrix A(std::tie(n, ptr, col, val));

    size_t ref = 0;
    for(bool flexible : {false, true}) for(bool energy : {false, true}) {
        amgcl::solver::cg<B>::params prm;
        prm.flexible = flexible;
        prm.energy_norm = energy;
        prm.maxiter = 500;
        amgcl::solver::cg<B> S(n, prm);
        std::fill(x.begin(), x.end(), complex());
        size_t iters; double error;
        std::tie(iters, error) = S(A, identity(), f, x);
        amgcl::backend::residual(f, A, x, r);
        BOOST_CHECK_LE(error, 1e-8);
        BOOST_CHECK_SMALL(std::sqrt(std::abs(amgcl::backend::inner_product(r, r) / amgcl::backend::inner_product(f, f))), 1e-7);
        if (ref == 0) ref = iters;
        BOOST_CHECK_LE(iters, ref + 3);
    }
}

BOOST_AUTO_TEST_CASE(energy_norm)
{
    // The solution is known.
    problem p(24);
    // Coefficient jumps: D A D is still symmetric and positive definite.
    std::vector<double> d(p.n);
    for(ptrdiff_t i = 0; i < p.n; ++i) d[i] = std::pow(10, (i * 7919) % 100 / 50.0 - 1);
    for(ptrdiff_t i = 0; i < p.n; ++i)
        for(ptrdiff_t j = p.ptr[i]; j < p.ptr[i+1]; ++j) p.val[j] *= d[i] * d[p.col[j]];

    Backend::matrix A = p.matrix();
    std::vector<double> x0(p.n), e(p.n), w(p.n);
    for(ptrdiff_t i = 0; i < p.n; ++i) x0[i] = std::cos(0.003 * i) + 2;
    amgcl::backend::spmv(1, A, x0, 0, p.rhs);
    const double norm = std::sqrt(amgcl::backend::inner_product(x0, p.rhs));

    typedef amg_solver< amgcl::solver::cg<Backend> >::type Solver;

    for(double start : {0.0, 1.0}) {
        for(double tol : {1e-3, 1e-6, 1e-9}) {
            ptree prm;
            prm.put("precond.coarse_enough", 100);
            prm.put("solver.tol", tol);
            prm.put("solver.maxiter", 500);
            prm.put("solver.energy_norm", true);
            Solver S(A, prm);

            std::vector<double> x(p.n, start);
            size_t iters; double error;
            std::tie(iters, error) = S(p.rhs, x);

            for(ptrdiff_t i = 0; i < p.n; ++i) e[i] = x[i] - x0[i];
            amgcl::backend::spmv(1, A, e, 0, w);
            const double exact = std::sqrt(amgcl::backend::inner_product(e, w)) / norm;

            BOOST_CHECK_GT(iters, 1);
            BOOST_CHECK_LE(error, tol);
            BOOST_TEST_MESSAGE("energy norm: tol " << tol << ", iterations " << iters << ", estimate " << error << ", exact " << exact);
            BOOST_CHECK_LE(exact, 1.5 * error);
            BOOST_CHECK_GE(exact, 0.01 * error);
        }
    }

    // The exact solution after a single iteration.
    ptrdiff_t n = 3;
    std::vector<ptrdiff_t> ptr = {0, 1, 2, 3}, col = {0, 1, 2};
    std::vector<double> val = {2, 2, 2}, f = {1, 2, 3}, x(3, 0.0);
    amgcl::solver::cg<Backend>::params prm;
    prm.energy_norm = true;
    amgcl::solver::cg<Backend> S(n, prm);
    size_t iters; double error;
    std::tie(iters, error) = S(Backend::matrix(std::tie(n, ptr, col, val)), identity(), f, x);
    BOOST_CHECK_LE(iters, 2);
    BOOST_CHECK_SMALL(error, 1e-8);
}

// The vectors passed to the solver have another precision.
BOOST_AUTO_TEST_CASE(mixed_precision)
{
    typedef amgcl::backend::builtin<float> Single;
    problem p(24);

    for(std::string opt : {"verify", "flexible", "energy_norm"}) {
        ptree prm;
        prm.put("solver.type", "cg");
        prm.put("solver.tol", 1e-4);
        prm.put("solver." + opt, true);

        amgcl::make_solver<
            amgcl::amg<Single, amgcl::runtime::coarsening::wrapper, amgcl::runtime::relaxation::wrapper>,
            amgcl::runtime::solver::wrapper<Single>
            > S(std::tie(p.n, p.ptr, p.col, p.val), prm);

        std::vector<double> x(p.n, 1.0), r(p.n);
        size_t iters; float error;
        std::tie(iters, error) = S(p.rhs, x);
        BOOST_CHECK_LE(error, 1e-4);

        amgcl::backend::residual(p.rhs, p.matrix(), x, r);
        BOOST_CHECK_LE(std::sqrt(amgcl::backend::inner_product(r, r) /
                    amgcl::backend::inner_product(p.rhs, p.rhs)), 1e-3);
    }
}

BOOST_AUTO_TEST_SUITE_END()
