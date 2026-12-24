#define BOOST_TEST_MODULE TestMinres
#include <boost/test/unit_test.hpp>

#include <cmath>
#include <complex>
#include <memory>
#include <stdexcept>
#include <tuple>
#include <vector>

#include <amgcl/adapter/crs_tuple.hpp>
#include <amgcl/amg.hpp>
#include <amgcl/backend/builtin.hpp>
#include <amgcl/coarsening/smoothed_aggregation.hpp>
#include <amgcl/make_solver.hpp>
#include <amgcl/preconditioner/dummy.hpp>
#include <amgcl/preconditioner/schur_pressure_correction.hpp>
#include <amgcl/profiler.hpp>
#include <amgcl/relaxation/as_preconditioner.hpp>
#include <amgcl/relaxation/spai0.hpp>
#include <amgcl/solver/gmres.hpp>
#include <amgcl/solver/minres.hpp>
#include <amgcl/solver/preonly.hpp>
#include <amgcl/value_type/complex.hpp>

#include "stokes_problem.hpp"

namespace amgcl { profiler<> prof; }

typedef amgcl::backend::builtin<double> Backend;

// Diagonal matrix, solution is a vector of ones.
template <class T>
problem<T> diagonal_problem(const std::vector<T> &d) {
    problem<T> p;
    p.n = p.nu = d.size();
    p.ptr.push_back(0);
    for(size_t i = 0; i < p.n; ++i) {
        p.col.push_back(i);
        p.val.push_back(d[i]);
        p.ptr.push_back(i + 1);
    }
    p.rhs = d;
    return p;
}

// Block-diagonal Schur preconditioner with fixed symmetric nested solvers.
template <class Solver>
struct stokes_solver {
    typedef amgcl::make_solver<
        amgcl::preconditioner::schur_pressure_correction<
            amgcl::make_solver<
                amgcl::amg<Backend, amgcl::coarsening::smoothed_aggregation, amgcl::relaxation::spai0>,
                amgcl::solver::preonly<Backend>
                >,
            amgcl::make_solver<
                amgcl::relaxation::as_preconditioner<Backend, amgcl::relaxation::spai0>,
                amgcl::solver::preonly<Backend>
                >
            >,
        Solver
        > type;
};

template <class Solver>
typename stokes_solver<Solver>::type::params stokes_params(const problem<double> &p, int type) {
    typename stokes_solver<Solver>::type::params prm;
    prm.precond.type = type;
    prm.precond.pmask.assign(p.n, 0);
    for(size_t i = p.nu; i < p.n; ++i) prm.precond.pmask[i] = 1;
    prm.solver.maxiter = 500;
    return prm;
}

BOOST_AUTO_TEST_SUITE( test_minres )

BOOST_AUTO_TEST_CASE(stokes_block_diagonal)
{
    typedef amgcl::solver::minres<Backend> Minres;
    typedef amgcl::solver::gmres<Backend>  Gmres;

    size_t prev = 0;
    for(int m = 16; m <= 64; m *= 2) {
        auto p = stokes(m);

        auto mprm = stokes_params<Minres>(p, 3);
        stokes_solver<Minres>::type minres(p.matrix(), mprm);

        size_t iters;
        double error;
        std::vector<double> x(p.n, 0.0);
        std::tie(iters, error) = minres(p.rhs, x);

        BOOST_TEST_MESSAGE("m = " << m << ", MINRES: " << iters << " " << error);

        // The reported error is the true relative residual.
        BOOST_CHECK_SMALL(error, 1.01e-8);
        BOOST_CHECK_CLOSE(error, p.residual(x), 1e-2);

        // MINRES and full GMRES minimize the residual over the same subspace,
        // though in slightly different norms.
        auto gprm = stokes_params<Gmres>(p, 3);
        gprm.solver.M = 500;
        stokes_solver<Gmres>::type gmres(p.matrix(), gprm);

        size_t giters;
        std::vector<double> y(p.n, 0.0);
        std::tie(giters, error) = gmres(p.rhs, y);
        BOOST_TEST_MESSAGE("m = " << m << ", GMRES:  " << giters << " " << error);

        BOOST_CHECK_LE(iters, giters + giters / 5 + 2);

        // The convergence should not degrade much with the problem size.
        if (prev) BOOST_CHECK_LE(iters, 2 * prev);
        prev = iters;
    }
}

BOOST_AUTO_TEST_CASE(exact_initial_guess)
{
    auto p = diagonal_problem<double>({2, 3, -4});
    amgcl::make_solver<
        amgcl::preconditioner::dummy<Backend>,
        amgcl::solver::minres<Backend>
        > solve(p.matrix());

    size_t iters;
    double error;
    std::vector<double> x(p.n, 1.0);
    std::tie(iters, error) = solve(p.rhs, x);

    BOOST_CHECK_EQUAL(iters, 0);
    BOOST_CHECK_SMALL(error, 1e-14);
    for(double v : x) BOOST_CHECK_CLOSE(v, 1.0, 1e-10);
}

BOOST_AUTO_TEST_CASE(zero_rhs)
{
    auto p = diagonal_problem<double>({2, 3, -4});
    amgcl::make_solver<
        amgcl::preconditioner::dummy<Backend>,
        amgcl::solver::minres<Backend>
        > solve(p.matrix());

    std::vector<double> f(p.n, 0.0), x(p.n, 1.0);
    size_t iters;
    double error;
    std::tie(iters, error) = solve(f, x);

    BOOST_CHECK_EQUAL(iters, 0);
    for(double v : x) BOOST_CHECK_EQUAL(v, 0.0);
}

// The Krylov subspace is exhausted after as many steps as there are distinct
// eigenvalues.
BOOST_AUTO_TEST_CASE(finite_termination)
{
    auto p = diagonal_problem<double>({1, 1, 1, -2, -2, 5});
    amgcl::make_solver<
        amgcl::preconditioner::dummy<Backend>,
        amgcl::solver::minres<Backend>
        > solve(p.matrix());

    size_t iters;
    double error;
    std::vector<double> x(p.n, 0.0);
    std::tie(iters, error) = solve(p.rhs, x);

    BOOST_CHECK_EQUAL(iters, 3);
    BOOST_CHECK_SMALL(error, 1e-8);
}

// Inconsistent singular system: should stop at the least squares solution.
BOOST_AUTO_TEST_CASE(singular_system)
{
    auto p = diagonal_problem<double>({1, -2, 0});
    p.rhs[2] = 1;
    amgcl::make_solver<
        amgcl::preconditioner::dummy<Backend>,
        amgcl::solver::minres<Backend>
        > solve(p.matrix());

    size_t iters;
    double error;
    std::vector<double> x(p.n, 0.0);
    std::tie(iters, error) = solve(p.rhs, x);

    BOOST_CHECK_CLOSE(error, 1 / std::sqrt(6.0), 1e-3);
}

struct negated {
    typedef Backend::matrix matrix;
    std::shared_ptr<matrix> A;

    template <class Vec1, class Vec2>
    void apply(const Vec1 &rhs, Vec2 &&x) const {
        amgcl::backend::axpby(-1.0, rhs, 0.0, x);
    }

    const matrix& system_matrix() const { return *A; }
};

BOOST_AUTO_TEST_CASE(indefinite_preconditioner)
{
    auto p = diagonal_problem<double>({2, 3, -4});
    negated P{std::make_shared<Backend::matrix>(p.matrix())};
    amgcl::solver::minres<Backend> solve(p.n);

    std::vector<double> x(p.n, 0.0);
    BOOST_CHECK_THROW(solve(P, p.rhs, x), std::runtime_error);
}

BOOST_AUTO_TEST_CASE(complex_hermitian)
{
    typedef std::complex<double> C;
    typedef amgcl::backend::builtin<C> CBackend;

    // Hermitian indefinite tridiagonal matrix
    const int n = 50;
    problem<C> p;
    p.n = p.nu = n;
    p.ptr.push_back(0);
    for(int i = 0; i < n; ++i) {
        if (i > 0) {
            p.col.push_back(i - 1);
            p.val.push_back(C(0.3, -0.4));
        }
        p.col.push_back(i);
        p.val.push_back(C(i % 2 ? 2 : -3, 0));
        if (i + 1 < n) {
            p.col.push_back(i + 1);
            p.val.push_back(C(0.3, 0.4));
        }
        p.ptr.push_back(p.col.size());
        p.rhs.push_back(C(1, std::sin(i)));
    }

    amgcl::make_solver<
        amgcl::preconditioner::dummy<CBackend>,
        amgcl::solver::minres<CBackend>
        > solve(p.matrix());

    size_t iters;
    double error;
    std::vector<C> x(p.n, C(0, 0));
    std::tie(iters, error) = solve(p.rhs, x);

    BOOST_TEST_MESSAGE("Hermitian: " << iters << " " << error);
    BOOST_CHECK_SMALL(p.residual(x), 1.01e-8);
}

BOOST_AUTO_TEST_CASE(unsupported_schur_type)
{
    typedef amgcl::solver::minres<Backend> Minres;
    auto p = stokes(4);
    auto prm = stokes_params<Minres>(p, 4);
    BOOST_CHECK_THROW(stokes_solver<Minres>::type(p.matrix(), prm), std::runtime_error);
}

BOOST_AUTO_TEST_SUITE_END()
