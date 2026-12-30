#define BOOST_TEST_MODULE TestAdaptiveSolver
#include <boost/test/unit_test.hpp>

#include <algorithm>
#include <cmath>
#include <functional>
#include <limits>
#include <string>
#include <tuple>
#include <vector>

#include <boost/property_tree/ptree.hpp>

#include <amgcl/adapter/block_matrix.hpp>
#include <amgcl/adapter/crs_tuple.hpp>
#include <amgcl/adaptive_solver.hpp>
#include <amgcl/amg.hpp>
#include <amgcl/backend/builtin.hpp>
#include <amgcl/backend/builtin_sell.hpp>
#include <amgcl/coarsening/smoothed_aggregation.hpp>
#include <amgcl/forcing_term.hpp>
#include <amgcl/make_solver.hpp>
#include <amgcl/preconditioner/cpr.hpp>
#include <amgcl/preconditioner/runtime.hpp>
#include <amgcl/preconditioner/schur_pressure_correction.hpp>
#include <amgcl/profiler.hpp>
#include <amgcl/relaxation/as_preconditioner.hpp>
#include <amgcl/relaxation/ilu0.hpp>
#include <amgcl/relaxation/spai0.hpp>
#include <amgcl/setup_schedule.hpp>
#include <amgcl/solver/bicgstab.hpp>
#include <amgcl/solver/fgmres.hpp>
#include <amgcl/solver/preonly.hpp>
#include <amgcl/solver/runtime.hpp>
#include <amgcl/value_type/static_matrix.hpp>

#include "convection_diffusion.hpp"
#include "reservoir_problem.hpp"
#include "stokes_problem.hpp"

namespace amgcl { profiler<> prof; }

namespace action = amgcl::setup_action;

namespace {

typedef amgcl::backend::builtin<double> Backend;
typedef amgcl::backend::builtin<float>  Single;

// Cost of the solution i with the last complete setup at s and the last rebuild at r.
typedef std::function<double(int i, int s, int r)> model;

struct history {
    double total;
    int    setups, rebuilds;
    std::vector<int> actions;
};

history simulate(amgcl::setup_schedule &plan, int n, double setup, double rebuild, const model &cost) {
    history h = {0, 0, 0, {}};
    for(int i = 0, s = 0, r = 0; i < n; ++i) {
        const action::type a = plan.next();
        h.actions.push_back(a);
        if (a == action::setup) {
            ++h.setups;
            s = r = i;
            h.total += setup;
            plan.renewed(a, setup);
        } else if (a == action::rebuild) {
            ++h.rebuilds;
            r = i;
            h.total += rebuild;
            plan.renewed(a, rebuild);
        }
        h.total += cost(i, s, r);
        plan.solved(cost(i, s, r));
    }
    return h;
}

// The best of the schedules with fixed periods.
double best_fixed(int n, double setup, double rebuild, const model &cost) {
    double best = std::numeric_limits<double>::max();
    for(int ks = 1; ks <= n; ks = std::max(ks + 1, ks * 5 / 4)) {
        for(int kr = 1; kr <= ks; kr = std::max(kr + 1, kr * 5 / 4)) {
            double c = 0;
            for(int i = 0; i < n; ++i) {
                const int s = i - i % ks, r = i - (i % ks) % kr;
                c += (i == s ? setup : i == r ? rebuild : 0) + cost(i, s, r);
            }
            best = std::min(best, c);
        }
    }
    return best;
}

template <class Matrix>
double residual(const Matrix &A, const std::vector<double> &f, const std::vector<double> &x) {
    amgcl::backend::crs<double> K(A);
    std::vector<double> r(f.size());
    amgcl::backend::residual(f, K, x, r);
    return std::sqrt(amgcl::backend::inner_product(r, r) / amgcl::backend::inner_product(f, f));
}

strip reservoir_matrix(ptrdiff_t m, double change) {
    std::vector<ptrdiff_t> part = {0, m * m}, dom;
    const crs_problem p = reservoir(m, part, false, dom, change);
    return p.part(0, p.rows());
}

template <class PBackend, class SBackend>
void check_backends() {
    typedef amgcl::make_solver<
        amgcl::preconditioner::cpr<
            amgcl::amg<PBackend, amgcl::coarsening::smoothed_aggregation, amgcl::relaxation::spai0>,
            amgcl::relaxation::as_preconditioner<PBackend, amgcl::relaxation::ilu0>
            >,
        amgcl::solver::bicgstab<SBackend>
        > Solver;
    typename amgcl::adaptive_solver<Solver>::params prm;
    prm.solver.precond.block_size = 3;
    prm.solver.precond.pprecond.allow_rebuild = true;
    prm.solver.solver.tol = 1e-10;
    prm.setup_cost = 2;
    prm.rebuild_cost = 1;
    prm.schedule.max_reuse = 2;
    amgcl::adaptive_solver<Solver> S(prm);
    for(int step = 0; step < 6; ++step) {
        const strip A = reservoir_matrix(16, 0.1 * step);
        std::vector<double> f(std::get<0>(A), 1.0), x(f.size(), 0.0);
        S(A, f, x);
        BOOST_CHECK_SMALL(residual(A, f, x), 1e-9);
        BOOST_CHECK_EQUAL(S.last().action,
                step % 2 ? action::reuse : step ? action::rebuild : action::setup);
    }
}

typedef amgcl::make_solver<
    amgcl::amg<Backend, amgcl::coarsening::smoothed_aggregation, amgcl::relaxation::spai0>,
    amgcl::solver::bicgstab<Backend>
    > AMGSolver;

typedef amgcl::make_solver<
    amgcl::preconditioner::cpr<
        amgcl::amg<Backend, amgcl::coarsening::smoothed_aggregation, amgcl::relaxation::spai0>,
        amgcl::relaxation::as_preconditioner<Backend, amgcl::relaxation::ilu0>
        >,
    amgcl::solver::bicgstab<Backend>
    > CPRSolver;

} // namespace

BOOST_AUTO_TEST_SUITE( test_setup_schedule )

BOOST_AUTO_TEST_CASE( constant_cost )
{
    amgcl::setup_schedule plan;
    history h = simulate(plan, 1000, 10, 1, [](int, int, int) { return 1.0; });
    BOOST_CHECK_EQUAL(h.setups, 1);
    BOOST_CHECK_EQUAL(h.rebuilds, 0);
}

BOOST_AUTO_TEST_CASE( stops_at_the_minimum_of_the_average )
{
    // The first renewal is right after the solution that increases the average.
    for(double T : {0.5, 5.0, 50.0}) {
        for(double d : {0.01, 0.1, 1.0}) {
            auto cost = [d](int i, int s, int) { return 1 + d * (i - s); };

            int m = 1;
            double sum = T + cost(0, 0, 0), avg = sum;
            for(;; ++m) {
                sum += cost(m, 0, 0);
                if (sum / (m + 1) >= avg) break;
                avg = sum / (m + 1);
            }

            amgcl::setup_schedule::params prm;
            prm.rebuild = false;
            amgcl::setup_schedule plan(prm);
            history h = simulate(plan, 200, T, 0, cost);
            const int second = std::find(h.actions.begin() + 1, h.actions.end(), action::setup) - h.actions.begin();
            BOOST_CHECK_EQUAL(second, m + 1 + (sum / (m + 1) == avg));
        }
    }
}

BOOST_AUTO_TEST_CASE( close_to_the_best_period )
{
    struct { double setup, rebuild; model cost; } cases[] = {
        // the rebuild helps
        {1.0, 0.4, [](int i, int s, int r) { return 2 * (1 + 0.02 * (i - r) + 0.001 * (i - s)); }},
        {10., 4.0, [](int i, int s, int r) { return 1 * (1 + 0.02 * (i - r) + 0.010 * (i - s)); }},
        // the rebuild does not help
        {1.0, 0.4, [](int i, int s, int) { return 2 * (1 + 0.02 * (i - s)); }},
        // complete setup before each solution
        {0.3, 0.2, [](int i, int s, int) { return 2 * (1 + 0.30 * (i - s)); }},
        // the problem gets easier or harder
        {1.0, 0.4, [](int i, int s, int r) { return 2 * (1 - 0.002 * i) * (1 + 0.01 * (i - r) + 0.001 * (i - s)); }},
        {1.0, 0.4, [](int i, int s, int r) { return 2 * (1 + 0.005 * i) * (1 + 0.01 * (i - r) + 0.001 * (i - s)); }}
    };

    for(const auto &c : cases) {
        amgcl::setup_schedule plan;
        const history h = simulate(plan, 400, c.setup, c.rebuild, c.cost);
        const double best = best_fixed(400, c.setup, c.rebuild, c.cost);
        BOOST_TEST_MESSAGE("best period: " << best << ", schedule: " << h.total
                << " (" << h.setups << " setups, " << h.rebuilds << " rebuilds)");
        BOOST_CHECK_LE(h.total, 1.06 * best);
    }
}

BOOST_AUTO_TEST_CASE( limits_and_failures )
{
    amgcl::setup_schedule::params prm;
    prm.max_reuse = 5;
    prm.rebuild = false;
    amgcl::setup_schedule plan(prm);
    BOOST_CHECK_EQUAL(simulate(plan, 100, 1, 1, [](int, int, int) { return 1.0; }).setups, 20);

    plan = amgcl::setup_schedule();
    BOOST_CHECK_EQUAL(plan.next(), action::setup);
    plan.renewed(plan.next(), 1);
    plan.solved(1);
    BOOST_CHECK_EQUAL(plan.next(), action::reuse);
    BOOST_CHECK_EQUAL(plan.age(), 1);
    plan.failed(1);
    BOOST_CHECK_EQUAL(plan.next(), action::setup);

    boost::property_tree::ptree p;
    p.put("rebuild", false);
    p.put("max_reuse", 3);
    BOOST_CHECK_EQUAL(amgcl::setup_schedule::params(p).max_reuse, 3);
}

BOOST_AUTO_TEST_SUITE_END()

BOOST_AUTO_TEST_SUITE( test_adaptive_solver )

BOOST_AUTO_TEST_CASE( changing_values )
{
    // The costs are counted in iterations, so that the decisions are always the same.
    amgcl::adaptive_solver<CPRSolver>::params prm;
    prm.solver.precond.block_size = 3;
    prm.solver.precond.pprecond.coarse_enough = 50;
    prm.setup_cost   = 5;
    prm.rebuild_cost = 2;

    std::vector<int> actions[2];
    for(auto &a : actions) {
        amgcl::adaptive_solver<CPRSolver> S(prm);
        for(int step = 0; step < 40; ++step) {
            const strip A = reservoir_matrix(24, 0.05 * step);
            std::vector<double> f(std::get<0>(A), 1.0), x(f.size(), 0.0);
            size_t iters; double error;
            std::tie(iters, error) = S(A, f, x);
            BOOST_CHECK_SMALL(residual(A, f, x), 1e-7);
            a.push_back(S.last().action);
        }
    }
    BOOST_CHECK(actions[0] == actions[1]);

    const int setups   = std::count(actions[0].begin(), actions[0].end(), action::setup);
    const int rebuilds = std::count(actions[0].begin(), actions[0].end(), action::rebuild);
    BOOST_TEST_MESSAGE(setups << " setups, " << rebuilds << " rebuilds");
    BOOST_CHECK_LT(setups + rebuilds, 20);
    BOOST_CHECK_GT(rebuilds, 0);
}

BOOST_AUTO_TEST_CASE( constant_matrix )
{
    amgcl::adaptive_solver<AMGSolver>::params prm;
    prm.setup_cost = 10;
    amgcl::adaptive_solver<AMGSolver> S(prm);

    std::vector<ptrdiff_t> ptr, col;
    std::vector<double> val;
    const ptrdiff_t n = convection_diffusion(16, 1.0, true, ptr, col, val);
    for(int step = 0; step < 10; ++step) {
        std::vector<double> f(n, 1.0), x(n, 0.0);
        S(std::tie(n, ptr, col, val), f, x);
        BOOST_CHECK_EQUAL(S.last().action, step ? action::reuse : action::setup);
        BOOST_CHECK(!S.last().repeated);
        BOOST_CHECK_GT(S.last().solve, 0);
    }
    // Trivial solutions are not taken into account.
    for(int step = 0; step < 5; ++step) {
        std::vector<double> f(n, 0.0), x(n, 0.0);
        S(std::tie(n, ptr, col, val), f, x);
        BOOST_CHECK_EQUAL(S.last().action, action::reuse);
        BOOST_CHECK_EQUAL(S.schedule().age(), 10);
    }

    S.reset();
    std::vector<double> f(n, 1.0), x(n, 0.0);
    S(std::tie(n, ptr, col, val), f, x);
    BOOST_CHECK_EQUAL(S.last().action, action::setup);
}

BOOST_AUTO_TEST_CASE( abrupt_change )
{
    // The preconditioner for the first matrix is useless for the second one.
    for(double patience : {0.0, 2.0}) {
        amgcl::adaptive_solver<AMGSolver>::params prm;
        prm.solver.solver.maxiter = 30;
        prm.setup_cost = 5;
        prm.rebuild_cost = 2;
        prm.patience = patience;
        amgcl::adaptive_solver<AMGSolver> S(prm);

        std::vector<ptrdiff_t> ptr, col;
        std::vector<double> val;
        const ptrdiff_t n = convection_diffusion(16, 0.0, false, ptr, col, val);
        const auto A = std::tie(n, ptr, col, val);

        std::vector<double> f(n, 1.0), x(n, 0.0);
        const size_t it1 = std::get<0>(S(A, f, x));

        for(ptrdiff_t i = 0; i < n; ++i)
            for(ptrdiff_t j = ptr[i]; j < ptr[i+1]; ++j)
                if (col[j] == i) val[j] += std::pow(10.0, i % 7);

        std::fill(x.begin(), x.end(), 0.0);
        const size_t it2 = std::get<0>(S(A, f, x));
        BOOST_TEST_MESSAGE("patience " << patience << ": " << it1 << ", " << it2);
        BOOST_CHECK(S.last().repeated);
        BOOST_CHECK_EQUAL(S.last().action, action::setup);
        BOOST_CHECK_SMALL(residual(A, f, x), 1e-7);
        BOOST_CHECK_GT(it2, it1);

        // The new preconditioner is fine.
        std::fill(x.begin(), x.end(), 0.0);
        S(A, f, x);
        BOOST_CHECK(!S.last().repeated);
        BOOST_CHECK_SMALL(residual(A, f, x), 1e-7);
    }
}

BOOST_AUTO_TEST_CASE( changing_pattern )
{
    // The pattern changes in the middle, and the last matrices have another size.
    amgcl::adaptive_solver<CPRSolver>::params prm;
    prm.solver.precond.block_size = 3;
    prm.setup_cost = 2;
    prm.rebuild_cost = 1;
    prm.schedule.max_reuse = 1;
    amgcl::adaptive_solver<CPRSolver> S(prm);

    std::vector<int> actions;
    for(int step = 0; step < 9; ++step) {
        const ptrdiff_t m = step < 6 ? 16 : 20;
        crs_problem p;
        const strip A = reservoir_matrix(m, 0.1 * step);
        const auto &ptr = std::get<1>(A); const auto &col = std::get<2>(A); const auto &val = std::get<3>(A);
        for(ptrdiff_t i = 0; i < std::get<0>(A); ++i) {
            for(ptrdiff_t j = ptr[i]; j < ptr[i+1]; ++j)
                if (step < 3 || col[j] != i + 3 || i % 5) p.add(col[j], val[j]);
            p.end_row();
        }
        const strip B = p.part(0, p.rows());

        std::vector<double> f(p.rows(), 1.0), x(p.rows(), 0.0);
        S(B, f, x);
        BOOST_CHECK_SMALL(residual(B, f, x), 1e-7);
        actions.push_back(S.last().action);
    }
    BOOST_CHECK_EQUAL(actions[1], action::rebuild);
    BOOST_CHECK_EQUAL(actions[3], action::setup); // the pattern is different
    BOOST_CHECK_EQUAL(actions[6], action::setup); // the size is different
    BOOST_CHECK_EQUAL(actions[7], action::rebuild);
}

// The solution is smooth in time, and the matrix changes slowly.
template <class PBackend, class SBackend>
void check_guess(bool sorted) {
    typedef amgcl::make_solver<
        amgcl::amg<PBackend, amgcl::coarsening::smoothed_aggregation, amgcl::relaxation::spai0>,
        amgcl::solver::bicgstab<SBackend>
        > Solver;
    typedef amgcl::adaptive_solver<Solver> Adaptive;

    size_t total[2] = {0, 0};
    std::vector<int> actions[2];
    for(unsigned M : {0u, 3u}) {
        typename Adaptive::params prm;
        BOOST_CHECK_EQUAL(prm.guess.M, 0);
        prm.solver.precond.allow_rebuild = true;
        prm.solver.precond.coarse_enough = 100;
        prm.setup_cost   = 5;
        prm.rebuild_cost = 2;
        prm.schedule.max_reuse = 3;
        prm.guess.M = M;
        Adaptive S(prm);

        for(int step = 0; step < 12; ++step) {
            std::vector<ptrdiff_t> ptr, col;
            std::vector<double> val;
            const ptrdiff_t n = convection_diffusion(12, 1.0 + 0.01 * step, true, ptr, col, val);
            const auto A = std::tie(n, ptr, col, val);
            if (!sorted) {
                for(ptrdiff_t i = 0; i < n; ++i) {
                    std::reverse(col.begin() + ptr[i], col.begin() + ptr[i+1]);
                    std::reverse(val.begin() + ptr[i], val.begin() + ptr[i+1]);
                }
            }

            std::vector<double> f(n), x(n, 0.0);
            for(ptrdiff_t i = 0; i < n; ++i) f[i] = 1 + std::sin(0.01 * i + 0.05 * step);

            total[M > 0] += std::get<0>(S(A, f, x));
            BOOST_CHECK_SMALL(residual(A, f, x), 1e-7);
            BOOST_CHECK_EQUAL(S.last().guess, std::min<unsigned>(M, step));
            actions[M > 0].push_back(S.last().action);
        }

        BOOST_CHECK_GT(std::count(actions[M > 0].begin(), actions[M > 0].end(), action::rebuild), 0);
        BOOST_CHECK_GT(std::count(actions[M > 0].begin(), actions[M > 0].end(), action::reuse), 0);

        // The history is dropped together with the preconditioner, and when the size changes.
        for(int m : {12, 12, 14}) {
            if (m == 12) S.reset();
            std::vector<ptrdiff_t> ptr, col;
            std::vector<double> val;
            const ptrdiff_t n = convection_diffusion(m, 1.0, true, ptr, col, val);
            std::vector<double> f(n, 1.0), x(n, 0.0);
            S(std::tie(n, ptr, col, val), f, x);
            BOOST_CHECK_SMALL(residual(std::tie(n, ptr, col, val), f, x), 1e-7);
            BOOST_CHECK_EQUAL(S.last().guess, 0);
            BOOST_CHECK_EQUAL(S.last().action, action::setup);
        }
    }
    BOOST_TEST_MESSAGE("iterations: " << total[0] << ", with the initial guess: " << total[1]);
    BOOST_CHECK_LT(total[1], 0.8 * total[0]);
}

BOOST_AUTO_TEST_CASE( guess )
{
    for(bool sorted : {true, false}) {
        check_guess<Backend, Backend>(sorted);
        check_guess<Single,  Backend>(sorted);
        check_guess<amgcl::backend::builtin_sell<double>,     amgcl::backend::builtin_sell<double>>(sorted);
        check_guess<amgcl::backend::builtin_sell_bf16<float>, amgcl::backend::builtin_sell<double>>(sorted);
    }

    boost::property_tree::ptree p;
    BOOST_CHECK_EQUAL(amgcl::adaptive_solver<AMGSolver>::params(p).guess.M, 0);
    p.put("guess.M", 4);
    p.put("guess.symmetric", true);
    const amgcl::adaptive_solver<AMGSolver>::params prm(p);
    BOOST_CHECK_EQUAL(prm.guess.M, 4);
    BOOST_CHECK(prm.guess.symmetric);

    boost::property_tree::ptree q;
    prm.get(q, "");
    BOOST_CHECK_EQUAL(q.get<unsigned>("guess.M"), 4);
}

BOOST_AUTO_TEST_CASE( other_solvers )
{
    // Different formats and precisions of the preconditioner and of the solver
    check_backends<Backend, Backend>();
    check_backends<Single,  Backend>();
    check_backends<amgcl::backend::builtin_sell<double>,      amgcl::backend::builtin_sell<double>>();
    check_backends<amgcl::backend::builtin_sell<float>,       amgcl::backend::builtin_sell<double>>();
    check_backends<amgcl::backend::builtin_sell_bf16<float>,  amgcl::backend::builtin_sell<double>>();
    check_backends<amgcl::backend::builtin_sell_bf16<double>, amgcl::backend::builtin_sell<double>>();

    // Block values, the matrix in the internal format is not copied.
    {
        typedef amgcl::static_matrix<double, 3, 3> Block;
        typedef amgcl::static_matrix<double, 3, 1> Rhs;
        typedef amgcl::backend::builtin<Block> Blocks;
        typedef amgcl::make_solver<
            amgcl::preconditioner::cpr<
                amgcl::amg<Backend, amgcl::coarsening::smoothed_aggregation, amgcl::relaxation::spai0>,
                amgcl::relaxation::as_preconditioner<Blocks, amgcl::relaxation::ilu0>
                >,
            amgcl::solver::bicgstab<Blocks>
            > Solver;
        amgcl::adaptive_solver<Solver> S;
        for(int step = 0; step < 6; ++step) {
            const strip A = reservoir_matrix(16, 0.1 * step);
            auto K = std::make_shared<amgcl::backend::crs<Block>>(amgcl::adapter::block_matrix<Block>(A));
            std::vector<Rhs> f(K->nrows, amgcl::math::constant<Rhs>(1.0)), x(K->nrows, amgcl::math::zero<Rhs>());
            S(K, f, x);
            std::vector<double> F(3 * K->nrows, 1.0), X(&x[0](0), &x[0](0) + 3 * K->nrows);
            BOOST_CHECK_SMALL(residual(A, F, X), 1e-7);
        }
    }

    // Schur pressure correction
    {
        typedef amgcl::make_solver<
            amgcl::amg<Backend, amgcl::coarsening::smoothed_aggregation, amgcl::relaxation::spai0>,
            amgcl::solver::preonly<Backend>
            > Nested;
        typedef amgcl::make_solver<
            amgcl::preconditioner::schur_pressure_correction<Nested, Nested>,
            amgcl::solver::fgmres<Backend>
            > Solver;
        amgcl::adaptive_solver<Solver>::params prm;
        prm.setup_cost = 5;
        prm.rebuild_cost = 2;
        prm.schedule.max_reuse = 2;
        prm.solver.solver.maxiter = 300;

        std::unique_ptr<amgcl::adaptive_solver<Solver>> S;
        int rebuilds = 0;
        for(int step = 0; step < 6; ++step) {
            const auto p = stokes(16, 0.05, 100.0 * (1 + 0.2 * step));
            if (!S) {
                prm.solver.precond.pmask.assign(p.n, 0);
                std::fill(prm.solver.precond.pmask.begin() + p.nu, prm.solver.precond.pmask.end(), 1);
                S.reset(new amgcl::adaptive_solver<Solver>(prm));
            }
            std::vector<double> x(p.n, 0.0);
            (*S)(p.matrix(), p.rhs, x);
            BOOST_CHECK_SMALL(p.residual(x), 1e-7);
            rebuilds += S->last().action == action::rebuild;
        }
        BOOST_CHECK_GT(rebuilds, 0);
    }

    // Runtime interface
    for(std::string solver : {"bicgstab", "gmres", "fgmres", "idrs", "bicgstabl", "lgmres"}) {
        typedef amgcl::make_solver<
            amgcl::runtime::preconditioner<Backend>,
            amgcl::runtime::solver::wrapper<Backend>
            > Solver;
        boost::property_tree::ptree prm;
        prm.put("solver.solver.type", solver);
        prm.put("solver.precond.class", "amg");
        prm.put("solver.precond.relax.type", "ilu0");
        prm.put("solver.precond.coarse_enough", 100);
        prm.put("setup_cost", 5);
        prm.put("rebuild_cost", 2);
        prm.put("schedule.max_reuse", 2);
        amgcl::adaptive_solver<Solver> S(prm);

        std::vector<int> actions;
        for(int step = 0; step < 6; ++step) {
            std::vector<ptrdiff_t> ptr, col;
            std::vector<double> val;
            const ptrdiff_t n = convection_diffusion(12, 1.0 + step, true, ptr, col, val);
            const auto A = std::tie(n, ptr, col, val);
            std::vector<double> f(n, 1.0), x(n, 0.0);
            S(A, f, x);
            BOOST_CHECK_SMALL(residual(A, f, x), 1e-7);
            actions.push_back(S.last().action);
        }
        BOOST_CHECK_EQUAL(std::count(actions.begin(), actions.end(), action::rebuild) > 0, true);
    }
}

BOOST_AUTO_TEST_CASE( forcing_term )
{
    amgcl::forcing_term eta;
    BOOST_CHECK_EQUAL(eta(1.0), 0.1);
    BOOST_CHECK_CLOSE(eta(0.1), 0.9 * 0.01, 1e-8);
    BOOST_CHECK_CLOSE(eta(0.001), 0.9 * 1e-4, 1e-8);
    BOOST_CHECK_EQUAL(eta(0.01), 0.1);                 // the residual has grown
    BOOST_CHECK_CLOSE(eta(1e-4, 1e-6), 5e-3, 1e-8);    // the target is close
    BOOST_CHECK_EQUAL(eta(1e-14), 1e-10);
    BOOST_CHECK_EQUAL(eta(std::numeric_limits<double>::quiet_NaN()), 0.1);
    BOOST_CHECK_EQUAL(eta(1.0), 0.1);
    eta.reset();
    BOOST_CHECK_EQUAL(eta(1e-3), 0.1);

    // The tolerance does not decrease too fast while it is large.
    boost::property_tree::ptree p;
    p.put("max", 0.9);
    amgcl::forcing_term slow{amgcl::forcing_term::params(p)};
    BOOST_CHECK_EQUAL(slow(1.0), 0.9);
    BOOST_CHECK_CLOSE(slow(0.1), 0.9 * 0.81, 1e-8);

    p.put("max", 1.5);
    BOOST_CHECK_THROW(amgcl::forcing_term{amgcl::forcing_term::params(p)}, std::runtime_error);
}

// Newton iterations for u - lap(u + u^3) = 1 in a cube.
template <class Adaptive>
void check_newton(typename Adaptive::params prm) {
    std::vector<ptrdiff_t> ptr, col;
    std::vector<double> lap;
    const ptrdiff_t n = convection_diffusion(12, 0.0, false, ptr, col, lap);

    int    steps[2];
    size_t iters[2];
    for(int inexact : {0, 1}) {
        Adaptive S(prm);
        amgcl::forcing_term eta;

        std::vector<double> u(n, 0.0), F(n), dx(n), J(lap.size());
        double target = 0;
        steps[inexact] = iters[inexact] = 0;

        for(int k = 0; k < 30; ++k) {
            double norm = 0;
            for(ptrdiff_t i = 0; i < n; ++i) {
                F[i] = 1 - u[i];
                for(ptrdiff_t j = ptr[i]; j < ptr[i+1]; ++j) {
                    const double v = u[col[j]];
                    F[i] -= lap[j] * (v + v * v * v);
                    J[j] = lap[j] * (1 + 3 * v * v) + (col[j] == i);
                }
                norm += F[i] * F[i];
            }
            norm = std::sqrt(norm);

            if (!k) target = 1e-9 * norm;
            if (norm <= target) break;

            if (inexact) S.tolerance(eta(norm, target));
            std::fill(dx.begin(), dx.end(), 0.0);
            iters[inexact] += std::get<0>(S(std::tie(n, ptr, col, J), F, dx));
            ++steps[inexact];
            for(ptrdiff_t i = 0; i < n; ++i) u[i] += dx[i];
        }
    }

    BOOST_TEST_MESSAGE("Newton iterations: " << steps[0] << ", " << steps[1] << "; linear: " << iters[0] << ", " << iters[1]);
    BOOST_CHECK_LT(steps[0], 10);
    BOOST_CHECK_LE(steps[1], steps[0] + 2);
    BOOST_CHECK_LT(iters[1], 0.7 * iters[0]);
}

BOOST_AUTO_TEST_CASE( inexact_newton )
{
    {
        amgcl::adaptive_solver<AMGSolver>::params prm;
        prm.solver.precond.coarse_enough = 100;
        prm.setup_cost   = 5;
        prm.rebuild_cost = 2;
        check_newton<amgcl::adaptive_solver<AMGSolver>>(prm);
        BOOST_CHECK_THROW(amgcl::adaptive_solver<AMGSolver>(prm).tolerance(0), std::runtime_error);
    }

    typedef amgcl::make_solver<
        amgcl::runtime::preconditioner<Backend>,
        amgcl::runtime::solver::wrapper<Backend>
        > Solver;

    for(std::string solver : {"bicgstab", "bicgstabl", "gmres", "lgmres", "fgmres", "idrs"}) {
        for(bool verify : {false, true}) {
            boost::property_tree::ptree prm;
            prm.put("solver.solver.type", solver);
            prm.put("solver.solver.verify", verify);
            prm.put("solver.precond.class", "amg");
            prm.put("solver.precond.coarse_enough", 100);
            prm.put("setup_cost", 5);
            prm.put("rebuild_cost", 2);
            check_newton<amgcl::adaptive_solver<Solver>>(prm);
        }
    }

    // There is nothing to change here.
    amgcl::solver::preonly<Backend> S(1);
    BOOST_CHECK(!amgcl::detail::set_tolerance(S, 0.1));
}

BOOST_AUTO_TEST_SUITE_END()
