#define BOOST_TEST_MODULE TestOnlineSolver
#include <boost/test/unit_test.hpp>

#include <chrono>
#include <memory>
#include <stdexcept>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include <amgcl/backend/builtin.hpp>
#include <amgcl/value_type/static_matrix.hpp>
#include <amgcl/adapter/crs_tuple.hpp>
#include <amgcl/adapter/block_matrix.hpp>
#include <amgcl/initial_guess.hpp>
#include <amgcl/make_solver.hpp>
#include <amgcl/preconditioner/runtime.hpp>
#include <amgcl/relaxation/as_preconditioner.hpp>
#include <amgcl/relaxation/spai0.hpp>
#include <amgcl/solver/bicgstab.hpp>
#include <amgcl/solver/runtime.hpp>
#include <amgcl/online_solver.hpp>
#include <amgcl/profiler.hpp>

#ifdef _OPENMP
#  include <omp.h>
#endif

#include "convection_diffusion.hpp"
#include "fake_clock.hpp"

namespace amgcl { profiler<> prof; }

// The problems are tiny.
struct single_thread {
    single_thread() {
#ifdef _OPENMP
        omp_set_num_threads(1);
#endif
    }
};
BOOST_GLOBAL_FIXTURE(single_thread);

// Most of the tests should not depend on the real time.
struct test_context : amgcl::detail::online_context {
    typedef fake_clock clock;
};

static_assert(std::is_same<
        amgcl::detail::online_context::clock, std::chrono::steady_clock
        >::value, "The real time is used by default");

// Takes 5 ms for the setup, and 1 ms for each application.
template <class Precond>
struct metered : Precond {
    template <class... Args>
    metered(Args&&... args) : Precond(std::forward<Args>(args)...) {
        fake_clock::work(5);
    }

    template <class Vec1, class Vec2>
    void apply(const Vec1 &rhs, Vec2 &&x) const {
        fake_clock::work(1);
        Precond::apply(rhs, x);
    }
};

typedef amgcl::backend::builtin<double> Backend;
typedef boost::property_tree::ptree     ptree;

typedef amgcl::make_solver<
    metered< amgcl::runtime::preconditioner<Backend> >,
    amgcl::runtime::solver::wrapper<Backend>
    > Solver;

struct problem {
    ptrdiff_t n;
    std::vector<ptrdiff_t> ptr, col;
    std::vector<double>    val, rhs;

    problem(ptrdiff_t m, double peclet) {
        n = convection_diffusion(m, peclet, true, ptr, col, val);
        rhs.assign(n, 1.0);
    }

    std::tuple<ptrdiff_t&, std::vector<ptrdiff_t>&, std::vector<ptrdiff_t>&, std::vector<double>&>
    matrix() { return std::tie(n, ptr, col, val); }

    double residual(const std::vector<double> &x) const {
        double r = 0, f = 0;
        for(ptrdiff_t i = 0; i < n; ++i) {
            double s = rhs[i];
            for(ptrdiff_t j = ptr[i]; j < ptr[i+1]; ++j) s -= val[j] * x[col[j]];
            r += s * s;
            f += rhs[i] * rhs[i];
        }
        return std::sqrt(r / f);
    }
};

ptree amg_config(const char *coarsening, const char *relaxation) {
    ptree p;
    p.put("precond.class", "amg");
    p.put("precond.coarsening.type", coarsening);
    p.put("precond.relax.type", relaxation);
    p.put("precond.coarse_enough", 200);
    p.put("solver.type", "bicgstab");
    p.put("solver.tol", 1e-8);
    return p;
}

// Does nothing, but may be slow or may fail.
template <class B>
struct fake {
    typedef B backend_type;
    typedef typename B::matrix matrix;
    typedef typename B::params backend_params;
    typedef amgcl::backend::crs<double> build_matrix;

    struct params {
        int  setup, apply; // milliseconds
        bool fail;
        params(int setup = 0, int apply = 0, bool fail = false)
            : setup(setup), apply(apply), fail(fail) {}
        params(const ptree&) : setup(0), apply(0), fail(false) {}
        void get(ptree&, const std::string&) const {}
    } prm;

    std::shared_ptr<matrix> A;

    static int &alive() { static int n = 0; return n; }
    static int &peak()  { static int n = 0; return n; }
    static int &total() { static int n = 0; return n; }

    // Additional delay for the configurations that are otherwise not delayed.
    static int &extra() { static int n = 0; return n; }

    fake(std::shared_ptr<build_matrix> A, const params &prm, const backend_params& = backend_params())
        : prm(prm), A(A)
    {
        fake_clock::work(prm.setup);
        if (prm.fail) throw std::runtime_error("fake failure");
        ++total();
        peak() = std::max(peak(), ++alive());
    }

    ~fake() { --alive(); }

    template <class Vec1, class Vec2>
    void apply(const Vec1 &rhs, Vec2 &&x) const {
        fake_clock::work(prm.apply ? prm.apply : extra());
        amgcl::backend::copy(rhs, x);
    }

    const matrix& system_matrix() const { return *A; }
    std::shared_ptr<matrix> system_matrix_ptr() const { return A; }
};

typedef amgcl::make_solver<fake<Backend>, amgcl::solver::bicgstab<Backend>> FakeSolver;

FakeSolver::params fake_config(int setup, int apply, bool fail = false) {
    FakeSolver::params p;
    p.precond = fake<Backend>::params(setup, apply, fail);
    return p;
}

//---------------------------------------------------------------------------
// Emulates solution with known times. Returns the number of uses.
struct emulator {
    amgcl::config_selector s;
    std::vector<bool> ready;
    std::vector<int> uses;
    double spent;

    emulator(size_t n, double explore = 0.03)
        : s(n, amgcl::config_selector::params(explore)), ready(n, false), uses(n, 0), spent(0) {}

    size_t step(const std::vector<double> &setup, const std::vector<double> &solve) {
        size_t i = s.select(ready);
        s.add_setup(i, setup[i]);
        s.add_solve(i, solve[i]);
        ++uses[i];
        spent += setup[i] + solve[i];
        return i;
    }
};

BOOST_AUTO_TEST_SUITE( test_online_solver )

BOOST_AUTO_TEST_CASE(selector_finds_the_best)
{
    // The best one has neither the fastest setup, nor the fastest solution.
    std::vector<double> setup = {1, 2, 4, 9}, solve = {9, 4, 3, 1};

    emulator e(4);
    for(size_t i = 0; i < 4; ++i) BOOST_CHECK_EQUAL(e.step(setup, solve), i);

    double initial = e.spent;
    for(int i = 0; i < 2000; ++i) e.step(setup, solve);

    BOOST_CHECK_EQUAL(e.s.best(e.ready), 1);
    for(int u : e.uses) BOOST_CHECK_GT(u, 1);

    // Trials cost no more than allowed.
    BOOST_CHECK_LT(e.spent - initial, 1.031 * 2000 * 6);
}

BOOST_AUTO_TEST_CASE(selector_without_trials)
{
    std::vector<double> setup = {1, 1, 1}, solve = {2, 1, 3};
    emulator e(3, 0);
    for(int i = 0; i < 100; ++i) e.step(setup, solve);
    BOOST_CHECK_EQUAL(e.uses[0], 1);
    BOOST_CHECK_EQUAL(e.uses[1], 98);
    BOOST_CHECK_EQUAL(e.uses[2], 1);
}

BOOST_AUTO_TEST_CASE(selector_follows_changes)
{
    std::vector<double> setup = {1, 1, 1}, solve = {2, 3, 4};
    emulator e(3);
    for(int i = 0; i < 100; ++i) e.step(setup, solve);
    BOOST_CHECK_EQUAL(e.s.best(e.ready), 0);

    // The current one gets slow.
    solve[0] = 10;
    for(int i = 0; i < 10; ++i) e.step(setup, solve);
    BOOST_CHECK_EQUAL(e.s.best(e.ready), 1);

    // Another one gets fast, which may only be found with a trial.
    solve[2] = 1;
    for(int i = 0; i < 100; ++i) e.step(setup, solve);
    BOOST_CHECK_EQUAL(e.s.best(e.ready), 2);
}

BOOST_AUTO_TEST_CASE(selector_ignores_outliers)
{
    std::vector<double> setup = {1, 1}, solve = {2, 3};
    emulator e(2, 0);
    for(int i = 0; i < 10; ++i) e.step(setup, solve);

    solve[0] = 100;
    BOOST_CHECK_EQUAL(e.step(setup, solve), 0);
    solve[0] = 2;
    for(int i = 0; i < 10; ++i) BOOST_CHECK_EQUAL(e.step(setup, solve), 0);
}

BOOST_AUTO_TEST_CASE(selector_reuses_setup)
{
    // An expensive setup pays off after several solves only.
    amgcl::config_selector s(2);
    s.add_setup(0, 1);  s.add_solve(0, 5);
    s.add_setup(1, 10); s.add_solve(1, 1);

    std::vector<bool> none = {false, false}, both = {true, true};
    BOOST_CHECK_EQUAL(s.best(none, 1),  0);
    BOOST_CHECK_EQUAL(s.best(none, 10), 1);
    BOOST_CHECK_EQUAL(s.best(both, 1),  1);
}

BOOST_AUTO_TEST_CASE(selector_backs_off_after_failures)
{
    amgcl::config_selector s(2, amgcl::config_selector::params(0.1));
    std::vector<bool> none = {false, false};

    int failures = 0, last = 0, gap = 0;
    for(int i = 0; i < 3000; ++i) {
        size_t c = s.select(none);
        if (c == 1) {
            s.add_failure(1, 1, 1);
            s.add_setup(0, 0.5);
            s.add_solve(0, 0.5);
            BOOST_CHECK_GE(i - last, gap); // Waits longer each time.
            gap  = i - last;
            last = i;
            ++failures;
        } else {
            s.add_setup(0, 0.5);
            s.add_solve(0, 0.5);
        }
        BOOST_CHECK_EQUAL(s.best(none), 0);
    }
    BOOST_CHECK_GT(failures, 2);
    BOOST_CHECK_LT(failures, 12);
}

//---------------------------------------------------------------------------
BOOST_AUTO_TEST_CASE(sequence_with_failures)
{
    // Diverges when convection dominates, is not able to converge, throws,
    // and works.
    std::vector<Solver::params> configs = {
        amg_config("smoothed_aggregation", "spai0"),
        amg_config("smoothed_aggregation", "ilu0"),
        amg_config("smoothed_aggregation", "ilu0"),
        amg_config("ruge_stuben",          "spai0")
    };
    configs[1].solver.put("maxiter", 1);

    amgcl::online_solver<Solver, test_context> solve(configs);

    size_t failures = 0;
    std::vector<size_t> choices;
    std::vector<std::vector<double>> result;

    auto run = [&](amgcl::online_solver<Solver, test_context> &solve) {
        result.clear();
        failures = 0;
        for(double peclet : {0.1, 1.0, 10.0, 100.0, 1e3, 1e4, 1e4, 1e4}) {
            problem p(16, peclet);
            std::vector<double> x(p.n, 0.0);

            solve.setup(p.matrix());

            size_t iters; double error;
            std::tie(iters, error) = solve(p.rhs, x);

            BOOST_CHECK_GT(iters, 0);
            BOOST_CHECK_SMALL(error, 1e-8);
            BOOST_CHECK_SMALL(p.residual(x), 2e-8);
            BOOST_CHECK_NE(solve.last().config, 1);

            failures += solve.last().failures;
            result.push_back(x);
        }
    };

    run(solve);
    BOOST_CHECK_GT(failures, 0);
    BOOST_CHECK_GT(solve.timings().failures(1), 0);
    BOOST_CHECK_EQUAL(solve.choices().size(), 8);

    // The same choices lead to the same number of steps and to close solutions.
    auto first = result;
    amgcl::online_solver<Solver, test_context> again(configs);
    again.replay(solve.choices());
    run(again);
    BOOST_CHECK_EQUAL(failures, 0);
    BOOST_CHECK(again.choices() == solve.choices());
    for(size_t i = 0; i < first.size(); ++i)
        for(size_t j = 0; j < first[i].size(); ++j)
            BOOST_REQUIRE_SMALL(first[i][j] - result[i][j], 1e-8);
}

BOOST_AUTO_TEST_CASE(slow_trial_is_stopped)
{
    problem p(8, 1);

    // The second one takes much longer to solve.
    std::vector<FakeSolver::params> configs = {
        fake_config(0, 1), fake_config(0, 1000), fake_config(0, 0, true)
    };
    amgcl::online_solver<FakeSolver, test_context> solve(configs);

    std::vector<size_t> first;
    for(int i = 0; i < 6; ++i) {
        std::vector<double> x(p.n, 0.0);
        solve.setup(p.matrix());
        solve(p.rhs, x);
        BOOST_CHECK_SMALL(p.residual(x), 2e-8);
        BOOST_CHECK_EQUAL(solve.last().config, 0);
        first.push_back(solve.last().first);

        if (i == 1) {
            BOOST_CHECK_EQUAL(solve.last().failures, 1);
            BOOST_CHECK_LT(solve.last().solve, 1.1); // is over 20 s without the limit
        }
        if (i == 2) BOOST_CHECK_EQUAL(solve.last().error, "fake failure");
    }
    std::vector<size_t> expected = {0, 1, 2, 0, 0, 0};
    BOOST_CHECK(first == expected);
}

BOOST_AUTO_TEST_CASE(trial_limit)
{
    problem p(8, 1);

    // The trials are stopped when those take twice as long as the best one.
    for(int apply : {15, 19, 21, 25, 40}) {
        amgcl::online_solver<FakeSolver, test_context> solve({fake_config(0, 10), fake_config(0, apply)});

        for(int i = 0; i < 2; ++i) {
            std::vector<double> x(p.n, 0.0);
            solve.setup(p.matrix());
            solve(p.rhs, x);
            BOOST_CHECK_SMALL(p.residual(x), 2e-8);
        }
        BOOST_CHECK_EQUAL(solve.last().first, 1);
        BOOST_CHECK_EQUAL(solve.last().failures, apply > 20 ? 1 : 0);
        BOOST_CHECK_EQUAL(solve.last().config,   apply > 20 ? 0 : 1);
    }
}

BOOST_AUTO_TEST_CASE(best_configuration_gets_slow)
{
    problem p(8, 1);
    typedef amgcl::online_solver<FakeSolver, test_context> Online;

    Online::params prm;
    prm.explore = 0;
    prm.trial_limit = 0;
    Online solve({fake_config(0, 0), fake_config(0, 5)}, prm);

    for(int i = 0; i < 5; ++i) {
        std::vector<double> x(p.n, 0.0);

        // The first one is the best until it gets very slow in the third step.
        fake<Backend>::extra() = i == 2 ? 1000 : 0;
        solve.setup(p.matrix());
        solve(p.rhs, x);
        BOOST_CHECK_SMALL(p.residual(x), 2e-8);
        BOOST_CHECK_EQUAL(solve.last().config, i == 0 ? 0 : 1);
        BOOST_CHECK_EQUAL(solve.last().failures, i == 2 ? 1 : 0);
        BOOST_CHECK_LT(solve.last().solve, 2.5); // is stopped after two steps
    }
    fake<Backend>::extra() = 0;
}

BOOST_AUTO_TEST_CASE(many_solves_per_setup)
{
    problem p(8, 1);

    // Slow setup and fast solution against the opposite.
    std::vector<FakeSolver::params> configs = {
        fake_config(0, 5), fake_config(100, 0), fake_config(0, 6)
    };

    for(unsigned keep : {1, 2, 3}) {
        fake<Backend>::total() = 0;
        fake<Backend>::peak()  = 0;

        {
            amgcl::online_solver<FakeSolver, test_context>::params prm;
            prm.keep = keep;
            amgcl::online_solver<FakeSolver, test_context> solve(configs, prm);

            solve.setup(p.matrix());
            for(int i = 0; i < 40; ++i) {
                std::vector<double> x(p.n, 0.0);
                solve(p.rhs, x);
                BOOST_CHECK_SMALL(p.residual(x), 2e-8);
            }
            BOOST_CHECK_EQUAL(solve.last().config, 1);
            BOOST_CHECK_EQUAL(&solve.last_solver().system_matrix(), &solve.last_solver().precond().system_matrix());
        }

        BOOST_CHECK_LE(fake<Backend>::peak(), static_cast<int>(keep));
        BOOST_CHECK_LE(fake<Backend>::total(), 8);
        BOOST_CHECK_EQUAL(fake<Backend>::alive(), 0);
    }
}

BOOST_AUTO_TEST_CASE(changed_matrix_with_old_setup)
{
    std::vector<Solver::params> configs = {
        amg_config("smoothed_aggregation", "ilu0"), amg_config("ruge_stuben", "spai0")
    };
    amgcl::online_solver<Solver> solve(configs);

    problem p(16, 1), q(16, 1.5);
    std::vector<double> x(p.n, 0.0);

    solve.setup(p.matrix());
    solve(p.rhs, x);

    Backend::matrix Q(q.matrix());
    solve(Q, q.rhs, x);
    BOOST_CHECK_SMALL(q.residual(x), 2e-8);
}

BOOST_AUTO_TEST_CASE(with_initial_guess)
{
    amgcl::online_solver<Solver> solve({
            amg_config("smoothed_aggregation", "ilu0"), amg_config("ruge_stuben", "spai0")});

    problem p(16, 1);
    amgcl::initial_guess<Backend> guess(p.n);
    std::vector<double> x(p.n, 0.0);

    size_t iters = 0;
    for(int i = 0; i < 6; ++i) {
        for(ptrdiff_t j = 0; j < p.n; ++j) p.rhs[j] = 1 + 0.1 * i * (j % 3);
        solve.setup(p.matrix());
        guess(*solve.system_matrix_ptr(), p.rhs, x);
        std::tie(iters, std::ignore) = solve(p.rhs, x);
        guess.update(x);
        BOOST_CHECK_SMALL(p.residual(x), 2e-8);
    }
    BOOST_CHECK_LE(iters, 1); // The solution is linear in time.
    BOOST_CHECK(solve.timings().used(1));
}

BOOST_AUTO_TEST_CASE(block_values_and_mixed_precision)
{
    problem p(16, 1);
    {
        typedef amgcl::static_matrix<double, 2, 2> block;
        typedef amgcl::static_matrix<double, 2, 1> block_rhs;
        typedef amgcl::backend::builtin<block> BlockBackend;
        typedef amgcl::make_solver<
            metered< amgcl::relaxation::as_preconditioner<BlockBackend, amgcl::relaxation::spai0> >,
            amgcl::solver::bicgstab<BlockBackend>
            > BlockSolver;

        BlockSolver::params a, b;
        a.solver.maxiter = b.solver.maxiter = 500;
        b.solver.pside = amgcl::preconditioner::side::left;

        amgcl::online_solver<BlockSolver, test_context> solve({a, b});
        for(int i = 0; i < 3; ++i) {
            std::vector<double> x(p.n, 0.0);
            auto F = amgcl::make_iterator_range(
                    reinterpret_cast<const block_rhs*>(p.rhs.data()),
                    reinterpret_cast<const block_rhs*>(p.rhs.data()) + p.n / 2);
            auto X = amgcl::make_iterator_range(
                    reinterpret_cast<block_rhs*>(x.data()),
                    reinterpret_cast<block_rhs*>(x.data()) + p.n / 2);
            solve.setup(amgcl::adapter::block_matrix<block>(p.matrix()));
            solve(F, X);
            BOOST_CHECK_EQUAL(solve.last().failures, 0);
            BOOST_CHECK_SMALL(p.residual(x), 1e-6);
        }
    }
    {
        typedef amgcl::backend::builtin<float> FloatBackend;
        typedef amgcl::make_solver<
            metered< amgcl::relaxation::as_preconditioner<FloatBackend, amgcl::relaxation::spai0> >,
            amgcl::solver::bicgstab<Backend>
            > MixedSolver;

        MixedSolver::params a;
        a.solver.maxiter = 500;

        amgcl::online_solver<MixedSolver, test_context> solve({a, a});
        Backend::matrix A(p.matrix());
        for(int i = 0; i < 3; ++i) {
            std::vector<double> x(p.n, 0.0);
            solve.setup(p.matrix());
            solve(A, p.rhs, x);
            BOOST_CHECK_EQUAL(solve.last().failures, 0);
            BOOST_CHECK_SMALL(p.residual(x), 2e-8);
        }
    }
}

BOOST_AUTO_TEST_CASE(special_cases)
{
    problem p(8, 1);
    std::vector<double> x(p.n, 0.0);

    typedef amgcl::online_solver<FakeSolver, test_context> Online;

    std::vector<FakeSolver::params> nothing;
    BOOST_CHECK_THROW(Online solve(nothing), std::runtime_error);
    {
        Online solve({fake_config(0, 0)});
        BOOST_CHECK_THROW(solve(p.rhs, x), std::runtime_error); // no matrix

        // An exact initial approximation tells nothing about the time.
        solve.setup(p.matrix());
        solve(p.rhs, x);
        Online other({fake_config(0, 0), fake_config(0, 0)});
        other.setup(p.matrix());
        std::vector<double> y = x;
        BOOST_CHECK_EQUAL(std::get<0>(other(p.rhs, y)), 0);
        BOOST_CHECK(!other.timings().used(0));
    }
    {
        // Nothing works. The initial approximation is preserved.
        Online solve({fake_config(0, 0, true), fake_config(0, 0, true)});
        solve.setup(p.matrix());
        std::vector<double> y(p.n, 42.0);
        BOOST_CHECK_THROW(solve(p.rhs, y), std::runtime_error);
        BOOST_CHECK(y == std::vector<double>(p.n, 42.0));
        BOOST_CHECK_THROW(solve(p.rhs, y), std::runtime_error);
    }
    {
        // Nothing converges. The result of the last one is returned, as an
        // ordinary solver does.
        auto c = fake_config(0, 0);
        c.solver.maxiter = 2;
        Online solve({c, c});
        solve.setup(p.matrix());
        std::vector<double> y(p.n, 0.0);
        auto r = solve(p.rhs, y);
        BOOST_CHECK_EQUAL(std::get<0>(r), 2);
        BOOST_CHECK_CLOSE(std::get<1>(r), p.residual(y), 1e-3);

        // Absolute tolerance is enough.
        c.solver.maxiter = 100;
        c.solver.abstol = 1e-2 * std::sqrt(1.0 * p.n);
        Online loose({c, c});
        loose.setup(p.matrix());
        std::fill(y.begin(), y.end(), 0.0);
        r = loose(p.rhs, y);
        BOOST_CHECK_GT(std::get<1>(r), 1e-8);
        BOOST_CHECK_EQUAL(loose.last().failures, 0);
    }
    {
        // Errors in the parameters are not hidden.
        auto good = amg_config("smoothed_aggregation", "spai0"), bad = good;
        bad.put("precond.relax.type", "no_such_thing");
        amgcl::online_solver<Solver, test_context> solve(std::vector<Solver::params>{bad, good});
        solve.setup(p.matrix());
        BOOST_CHECK_THROW(solve(p.rhs, x), std::invalid_argument);
    }
}

BOOST_AUTO_TEST_SUITE_END()
