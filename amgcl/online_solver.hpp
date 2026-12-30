#ifndef AMGCL_ONLINE_SOLVER_HPP
#define AMGCL_ONLINE_SOLVER_HPP

/*
The MIT License

Copyright (c) 2012-2022 Denis Demidov <dennis.demidov@gmail.com>

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
*/

/**
 * \file   amgcl/online_solver.hpp
 * \brief  Choice of the solver configuration from the measured solution times.
 */

#include <algorithm>
#include <chrono>
#include <cmath>
#include <exception>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include <amgcl/backend/builtin.hpp>
#include <amgcl/make_solver.hpp>
#include <amgcl/util.hpp>

namespace amgcl {

/// Decides which of several configurations should be used for the next solve.
/**
 * This is the decision making part of amgcl::online_solver. It only deals with
 * the measured times and does not know anything about the solvers. The
 * decisions are deterministic: the same times lead to the same choices.
 *
 * Each configuration is tried once. After that the cheapest one is used, and
 * the others are tried again from time to time, since the problem may change.
 * The next trial of a configuration is made when its expected extra cost gets
 * below the given fraction of the time spent since its previous trial. The
 * better a configuration is, the more often it is tried, and the total cost of
 * the trials stays bounded.
 */
class config_selector {
    public:
        struct params {
            /// Fraction of the total time that may be spent on repeated trials.
            /** The initial trial of each configuration is not included. Zero
             * means the configurations are never tried again, unless the
             * current one fails. */
            double explore;

            params() : explore(0.03) {}

            params(double explore) : explore(explore) {}
        };

        config_selector(size_t n, const params &prm = params())
            : prm(prm), total(0), last_setup(n), last_solve(n), stat(n)
        {
            precondition(n > 0, "At least one configuration is required");
        }

        /// Number of the configurations.
        size_t size() const {
            return stat.size();
        }

        /// Selects the configuration for the next solve.
        /**
         * \param ready      Tells which configurations do not need the setup.
         * \param remaining  Expected number of solves, this one included, that
         *                   may share the setup.
         * \param try_new    Allow to use a configuration for the first time.
         * \param lose_ready The configurations that are ready have to be set up
         *                   again after a trial of another one.
         */
        size_t select(
                const std::vector<bool> &ready, double remaining = 1,
                bool try_new = true, bool lose_ready = false
                ) const
        {
            const size_t n = stat.size();
            const size_t b = best(ready, remaining);

            if (b == n || try_new) {
                for(size_t i = 0; i < n; ++i)
                    if (!stat[i].used) return i;
            }

            // All configurations have failed: take the one that was not used
            // for the longest time.
            if (b == n) {
                size_t k = 0;
                for(size_t i = 1; i < n; ++i)
                    if (stat[i].last < stat[k].last) k = i;
                return k;
            }

            if (n == 1 || !(prm.explore > 0)) return b;

            const double share = prm.explore / (n - 1);
            const double base  = stat[b].solve.get() + (ready[b] ? 0.0 : stat[b].setup.get());
            const double lost  = ready[b] && lose_ready ? stat[b].setup.get() : 0.0;

            size_t next = b;
            double urge = 1;

            for(size_t i = 0; i < n; ++i) {
                const entry &e = stat[i];
                if (i == b || !e.used) continue;

                double extra = e.solve.get() + (ready[i] ? 0.0 : e.setup.get()) + lost - base;
                extra = std::max(extra, 0.05 * base) * std::ldexp(1.0, std::min(e.failures, 20));

                const double u = share * (total - e.last) / extra;
                if (u >= urge) {
                    urge = u;
                    next = i;
                }
            }

            return next;
        }

        /// The cheapest configuration, or size() if there is none.
        /** Failed configurations, those never used, and the one given in skip
         * are not considered. */
        size_t best(
                const std::vector<bool> &ready, double remaining = 1,
                size_t skip = std::numeric_limits<size_t>::max()
                ) const
        {
            size_t b = stat.size();
            double c = std::numeric_limits<double>::max();

            for(size_t i = 0; i < stat.size(); ++i) {
                if (!stat[i].used || stat[i].failures || i == skip) continue;

                const double t = cost(i, ready[i], remaining);
                if (t < c) {
                    c = t;
                    b = i;
                }
            }

            return b;
        }

        /// Expected cost of a solve with the given configuration.
        double cost(size_t i, bool ready, double remaining = 1) const {
            return stat[i].solve.get() + (ready ? 0.0 : stat[i].setup.get() / std::max(1.0, remaining));
        }

        /// Accounts for a setup.
        void add_setup(size_t i, double time) {
            total += time;

            // The old times are not trusted when a configuration is used again.
            if (i != last_setup) stat[i].setup.clear();
            last_setup = i;

            stat[i].setup.add(time);
        }

        /// Accounts for a successful solve.
        void add_solve(size_t i, double time) {
            total += time;

            entry &e = stat[i];
            if (i != last_solve || e.failures) e.solve.clear();
            last_solve = i;

            e.solve.add(time);
            e.used = true;
            e.last = total;
            e.failures = 0;
        }

        /// Accounts for a failure.
        /**
         * \param time    Time spent on the failed attempt and not yet
         *                accounted for.
         * \param penalty Cost of solving the problem in another way.
         */
        void add_failure(size_t i, double time, double penalty) {
            total += time;

            entry &e = stat[i];
            e.solve.clear();
            e.solve.add(time + penalty);
            e.used = true;
            e.last = total;
            ++e.failures;
        }

        /// Expected setup time.
        double setup_time(size_t i) const {
            return stat[i].setup.get();
        }

        /// Expected solution time.
        double solve_time(size_t i) const {
            return stat[i].solve.get();
        }

        /// Whether the configuration was used at least once.
        bool used(size_t i) const {
            return stat[i].used;
        }

        /// Number of failures since the last success.
        int failures(size_t i) const {
            return stat[i].failures;
        }

    private:
        // Lower median of the three latest values. A single outlier does not
        // change it, and a lasting change is seen after two values.
        class recent {
            public:
                recent() : n(0) {}

                void clear() { n = 0; }

                void add(double t) {
                    v[n % 3] = t;
                    if (++n == 6) n = 3;
                }

                double get() const {
                    if (n == 0) return 0;
                    if (n == 1) return v[0];
                    if (n == 2) return std::min(v[0], v[1]);
                    return std::max(std::min(v[0], v[1]), std::min(std::max(v[0], v[1]), v[2]));
                }
            private:
                double v[3];
                int    n;
        };

        struct entry {
            recent setup, solve;
            double last;     // total time at the end of the last use
            int    failures; // failures since the last success
            bool   used;

            entry() : last(0), failures(0), used(false) {}
        };

        params prm;
        double total;
        size_t last_setup, last_solve;
        std::vector<entry> stat;
};

namespace detail {

/// Thrown when the solution takes too long.
struct timeout : std::runtime_error {
    timeout() : std::runtime_error("The solution took too long") {}
};

/// Interrupts the solution as soon as the time is over.
template <class Precond, class Context>
class timed_preconditioner {
    public:
        timed_preconditioner(const Precond &P, const Context &ctx, double limit)
            : P(P), ctx(ctx), limit(limit), start(clock::now()), n(0), next(0) {}

        template <class Vec1, class Vec2>
        void apply(const Vec1 &rhs, Vec2 &&x) const {
            if (limit < std::numeric_limits<double>::max() && n == next) check();

            ++n;
            P.apply(rhs, x);
        }

        /// Time since the creation.
        double seconds() const {
            return std::chrono::duration<double>(clock::now() - start).count();
        }

        /// How many times the preconditioner was applied.
        size_t count() const {
            return n;
        }
    private:
        typedef typename Context::clock clock;

        const Precond &P;
        const Context &ctx;
        double limit;
        typename clock::time_point start;
        mutable size_t n, next;

        // This is a collective operation, so the next check is made about the
        // time when the limit should be reached, but not later than after the
        // number of steps is doubled.
        void check() const {
            const double t = ctx.max(seconds());
            if (t > limit) throw timeout();

            const double left = t > 0 ? n * (limit / t - 1) : 0;
            next = n + std::max<size_t>(1, static_cast<size_t>(std::min<double>(static_cast<double>(n), left)));
        }
};

// Tolerances from the parameters of an iterative solver, which are either a
// structure or a property tree.
template <class P>
auto solver_tol(const P &p, int) -> decltype(static_cast<double>(p.tol)) {
    return static_cast<double>(p.tol);
}

template <class P>
auto solver_abstol(const P &p, int) -> decltype(static_cast<double>(p.abstol)) {
    return static_cast<double>(p.abstol);
}

template <class P>
double solver_tol(const P&, long) {
    return std::numeric_limits<double>::max();
}

template <class P>
double solver_abstol(const P&, long) {
    return 0;
}

#ifndef AMGCL_NO_BOOST
inline double solver_tol(const boost::property_tree::ptree &p, int) {
    return p.get("tol", 1e-8);
}

inline double solver_abstol(const boost::property_tree::ptree &p, int) {
    return p.get("abstol", 0.0);
}
#endif

/// Shared memory context for amgcl::online_solver.
struct online_context {
    /// The clock that measures the setup and solution times.
    typedef std::chrono::steady_clock clock;

    /// Returns the largest value among the processes.
    double max(double v) const {
        return v;
    }

    // The matrix is shared between the solvers when the preconditioner uses the
    // same values, and is converted otherwise (mixed precision).
    template <class Solver>
    std::shared_ptr<Solver> setup(
            std::shared_ptr<typename Solver::build_matrix> A,
            const typename Solver::params &prm,
            const typename Solver::backend_params &bprm
            ) const
    {
        typedef typename std::decay<
            decltype(std::declval<const Solver&>().precond())
            >::type::backend_type precond_backend;

        return create<Solver>(A, prm, bprm, std::is_same<
                typename Solver::build_matrix,
                typename backend::builtin<
                    typename precond_backend::value_type,
                    typename precond_backend::col_type,
                    typename precond_backend::ptr_type
                    >::matrix
                >());
    }

    template <class Solver, class Matrix>
    static std::shared_ptr<Solver> create(
            std::shared_ptr<Matrix> A, const typename Solver::params &prm,
            const typename Solver::backend_params &bprm, std::true_type)
    {
        return std::make_shared<Solver>(A, prm, bprm);
    }

    template <class Solver, class Matrix>
    static std::shared_ptr<Solver> create(
            std::shared_ptr<Matrix> A, const typename Solver::params &prm,
            const typename Solver::backend_params &bprm, std::false_type)
    {
        return std::make_shared<Solver>(*A, prm, bprm);
    }

    template <class Vec>
    double norm(const Vec &x) const {
        using std::sqrt;
        return static_cast<double>(sqrt(math::norm(backend::inner_product(x, x))));
    }
};

} // namespace detail

/// Solves a sequence of systems and learns which configuration is the fastest.
/**
 * \rst
 * The class takes a list of configurations (parameters) of a solver, measures
 * the time each of those takes, and uses the cheapest one. The time of the
 * setup is included. When a configuration fails (diverges, throws an
 * exception, or takes too long), the system is solved again with
 * another one starting from the same initial approximation.
 *
 * The configurations should have the same tolerance, otherwise the least
 * accurate one has an advantage.
 *
 * .. code-block:: cpp
 *
 *   std::vector<Solver::params> configs = ...;
 *   amgcl::online_solver<Solver> solve(configs);
 *
 *   for(...) {                 // time steps
 *     solve.setup(A);          // the matrix has changed
 *     std::tie(iters, error) = solve(rhs, x);
 *   }
 * \endrst
 *
 * \tparam Solver  amgcl::make_solver<> or a class with the same interface.
 * \tparam Context Hides the difference between the shared and the distributed
 *                 memory, and provides the clock. See amgcl::mpi::online_solver.
 */
template <class Solver, class Context = detail::online_context>
class online_solver : public detail::non_copyable {
    public:
        typedef typename Solver::backend_type   backend_type;
        typedef typename Solver::backend_params backend_params;
        typedef typename Solver::build_matrix   build_matrix;
        typedef typename Solver::scalar_type    scalar_type;
        typedef typename Solver::params         config;

        struct params {
            /// Fraction of the total time that may be spent on repeated trials.
            double explore;

            /// Limit for the solution time during a trial.
            /** The trial is stopped when it takes this many times longer than
             * the solution with the best known configuration would take.
             * Zero means no limit. */
            double trial_limit;

            /// Limit for the solution time of the best configuration.
            /** The same as trial_limit, but relative to the second best
             * configuration. Avoids spending all of the iterations when the
             * configuration used so far suddenly diverges. */
            double solve_limit;

            /// Number of configurations that are kept set up at the same time.
            /** Only matters when several systems are solved after a single call
             * to setup(). A smaller number needs less memory, a larger one
             * needs less setups. */
            unsigned keep;

            /// Expected number of solves per call to setup().
            /** Zero means it should be guessed from the previous calls. */
            unsigned solves_per_setup;

            params() : explore(0.03), trial_limit(2), solve_limit(5), keep(2), solves_per_setup(0) {}

#ifndef AMGCL_NO_BOOST
            params(const boost::property_tree::ptree &p)
                : AMGCL_PARAMS_IMPORT_VALUE(p, explore),
                  AMGCL_PARAMS_IMPORT_VALUE(p, trial_limit),
                  AMGCL_PARAMS_IMPORT_VALUE(p, solve_limit),
                  AMGCL_PARAMS_IMPORT_VALUE(p, keep),
                  AMGCL_PARAMS_IMPORT_VALUE(p, solves_per_setup)
            {
                check_params(p, {"explore", "trial_limit", "solve_limit", "keep", "solves_per_setup"});
            }

            void get(boost::property_tree::ptree &p, const std::string &path = "") const {
                AMGCL_PARAMS_EXPORT_VALUE(p, path, explore);
                AMGCL_PARAMS_EXPORT_VALUE(p, path, trial_limit);
                AMGCL_PARAMS_EXPORT_VALUE(p, path, solve_limit);
                AMGCL_PARAMS_EXPORT_VALUE(p, path, keep);
                AMGCL_PARAMS_EXPORT_VALUE(p, path, solves_per_setup);
            }
#endif
        } prm;

        /// What happened during the last solve.
        struct report {
            size_t config;     ///< The configuration that solved the system.
            size_t first;      ///< The configuration that was used first.
            size_t failures;   ///< How many configurations have failed before that.
            double setup;      ///< Total time of the setups in seconds.
            double solve;      ///< Total time of the solutions in seconds.
            std::string error; ///< Reason of the last failure.

            report() : config(0), first(0), failures(0), setup(0), solve(0) {}
        };

        /**
         * \param configs Configurations to choose from. These are tried in the
         *                given order, so the first one should be reliable.
         * \param prm     Parameters of the choice.
         * \param bprm    Backend parameters.
         */
        online_solver(
                const std::vector<config> &configs,
                const params &prm = params(),
                const backend_params &bprm = backend_params(),
                const Context &ctx = Context()
                ) :
            prm(prm), configs(configs), bprm(bprm), ctx(ctx),
            select(configs.size(), config_selector::params(prm.explore)),
            solver(configs.size()), nsolves(0), expected(0)
        {
            precondition(prm.keep > 0, "keep should be positive");
        }

        /// Sets the new system matrix.
        /**
         * The matrix is copied. The setup itself is done by the next solve,
         * after the configuration is selected. The hierarchies built for the
         * previous matrix are destroyed.
         */
        template <class Matrix>
        void setup(const Matrix &M) {
            auto B = std::make_shared<build_matrix>(M);
            sort_rows(*B);
            setup(B);
        }

        /// Sets the new system matrix.
        /** The matrix is not copied and should not change until the next call. */
        void setup(std::shared_ptr<build_matrix> M) {
            for(auto &s : solver) s.reset();
            if (nsolves) expected = nsolves;
            nsolves = 0;
            A = M;
        }

        /// Solves the system with the matrix given to setup().
        template <class Vec1, class Vec2>
        std::tuple<size_t, scalar_type> operator()(const Vec1 &rhs, Vec2 &&x) {
            return run(system_matrix(), rhs, x);
        }

        /// Solves the system with the given matrix.
        /**
         * The matrix given to the last call to setup() is only used for the
         * preconditioner. It is up to the caller to decide when it is too old.
         */
        template <class Matrix, class Vec1, class Vec2>
        std::tuple<size_t, scalar_type> operator()(
                const Matrix &M, const Vec1 &rhs, Vec2 &&x)
        {
            return run(given_matrix<Matrix>(M), rhs, x);
        }

        /// The matrix given to setup().
        std::shared_ptr<build_matrix> system_matrix_ptr() const {
            return A;
        }

        /// What happened during the last solve.
        const report& last() const {
            return rep;
        }

        /// The solver that was used last.
        const Solver& last_solver() const {
            precondition(solver[rep.config], "No solver was set up for the current matrix");
            return *solver[rep.config];
        }

        /// The measured times of the configurations.
        const config_selector& timings() const {
            return select;
        }

        /// The configurations that solved each of the systems so far.
        const std::vector<size_t>& choices() const {
            return history;
        }

        /// Use the given configurations for the next solves.
        /**
         * The choice depends on the measured time and hence may differ between
         * the runs. This allows to repeat a run given the choices() it made.
         * There is no time limit for these solves.
         */
        void replay(const std::vector<size_t> &sequence) {
            for(size_t i : sequence)
                precondition(i < configs.size(), "Wrong configuration in replay()");
            script.assign(sequence.rbegin(), sequence.rend());
        }

    private:
        typedef typename backend_type::vector vector;

        std::vector<config> configs;
        backend_params      bprm;
        Context             ctx;
        config_selector     select;

        std::shared_ptr<build_matrix>        A;
        std::vector<std::shared_ptr<Solver>> solver;
        std::shared_ptr<vector>              x0;

        size_t nsolves;  // solves since the last call to setup()
        size_t expected; // number of solves for the previous matrix

        report rep;
        std::vector<size_t> history, script;

        // The matrix to use in the iterative solver.
        struct system_matrix {
            auto operator()(const Solver &S) const -> decltype(S.system_matrix()) {
                return S.system_matrix();
            }
        };

        template <class Matrix>
        struct given_matrix {
            const Matrix &M;
            given_matrix(const Matrix &M) : M(M) {}
            const Matrix& operator()(const Solver&) const { return M; }
        };

        std::vector<bool> ready() const {
            std::vector<bool> r(solver.size());
            for(size_t i = 0; i < r.size(); ++i) r[i] = static_cast<bool>(solver[i]);
            return r;
        }

        // Runs f() and returns the time it took. Any failure is reported in
        // the same way to all of the processes. Errors in the parameters are
        // not failures.
        template <class F>
        double run_safe(F &&f, bool &ok) {
            typedef typename Context::clock clock;
            const auto start = clock::now();

            ok = true;
            try {
                ok = f();
            } catch(const std::logic_error&) {
                throw;
#ifndef AMGCL_NO_BOOST
            } catch(const boost::property_tree::ptree_error&) {
                throw;
#endif
            } catch(const std::exception &e) {
                rep.error = e.what();
                ok = false;
            }

            const double t = ctx.max(std::chrono::duration<double>(clock::now() - start).count());
            ok = ctx.max(ok ? 0 : 1) == 0;
            return t;
        }

        // Makes sure there is a place for one more solver.
        void make_room(double remaining) {
            for(;;) {
                const auto r = ready();
                if (static_cast<size_t>(std::count(r.begin(), r.end(), true)) < prm.keep) return;

                // Get rid of the one that is the most expensive to use.
                size_t k = r.size();
                double c = -1;
                for(size_t i = 0; i < r.size(); ++i) {
                    if (!r[i]) continue;
                    const double t = select.used(i) ? select.cost(i, true, remaining) : 0;
                    if (t > c) {
                        c = t;
                        k = i;
                    }
                }
                solver[k].reset();
            }
        }

        template <class GetMatrix, class Vec1, class Vec2>
        std::tuple<size_t, scalar_type> run(
                const GetMatrix &matrix, const Vec1 &rhs, Vec2 &&x)
        {
            precondition(A, "setup() should be called first");

            const size_t n     = configs.size();
            const size_t known = prm.solves_per_setup ? prm.solves_per_setup : expected;
            const double remaining = static_cast<double>(
                    nsolves < known ? known - nsolves : std::max<size_t>(nsolves, 1));

            // Save the initial approximation in case we have to start over.
            if (!x0) x0 = backend_type::create_vector(backend::rows(*A), bprm);
            backend::copy(x, *x0);

            rep = report();

            // The time is limited when another configuration is known to work.
            double limit = std::numeric_limits<double>::max();
            size_t next;

            if (script.empty()) {
                const auto r = ready();
                next = select.select(r, remaining, nsolves == 0 || nsolves >= known, prm.keep == 1);

                const size_t other  = select.best(r, remaining, next);
                const double factor = next == select.best(r, remaining) ? prm.solve_limit : prm.trial_limit;
                if (factor > 0 && other < n)
                    limit = factor * select.cost(other, r[other]);
            } else {
                next = script.back();
                script.pop_back();
            }

            rep.first = next;
            ++nsolves;

            std::vector<bool>   tried(n, false);
            std::vector<size_t> failed; // Configurations that have failed,
            std::vector<double> lost;   // time spent on their solution phase,
            std::vector<double> begin;  // and total time when that has started.

            size_t      iters = 0;
            scalar_type error = 0;

            for(;;) {
                const size_t i = next;
                tried[i] = true;

                bool   ok = true;
                double t  = 0;

                if (!solver[i]) {
                    make_room(remaining);

                    t = run_safe([&]() {
                            solver[i] = ctx.template setup<Solver>(A, configs[i], bprm);
                            return true;
                            }, ok);
                    rep.setup += t;

                    if (ok) {
                        select.add_setup(i, t);
                        t = 0;
                    }
                }

                begin.push_back(rep.setup + rep.solve);

                bool threw = true, useful = true;
                if (ok) {
                    const Solver &S = *solver[i];

                    t = run_safe([&]() {
                            detail::timed_preconditioner<
                                typename std::decay<decltype(S.precond())>::type, Context
                                > P(S.precond(), ctx, limit);

                            std::tie(iters, error) = S.solver()(matrix(S), P, rhs, x);
                            useful = P.count() > 0;
                            threw  = false;

                            return converged(configs[i], rhs, error);
                            }, ok);
                    rep.solve += t;
                }

                if (ok) {
                    rep.config = i;
                    // Nothing is learned if the initial approximation was good.
                    if (useful) select.add_solve(i, t);
                    break;
                }

                if (!threw) rep.error = "The solver did not converge";

                ++rep.failures;
                failed.push_back(i);
                lost.push_back(t);
                solver[i].reset();
                limit = std::numeric_limits<double>::max();

                next = fallback(tried, remaining);

                if (next == n) {
                    // Nothing else is left, so this is the best we can do.
                    learn_failures(failed, lost, begin);
                    history.push_back(i);
                    rep.config = i;
                    if (threw) {
                        backend::copy(*x0, x);
                        throw std::runtime_error("All solver configurations have failed. " + rep.error);
                    }
                    return std::make_tuple(iters, error);
                }

                backend::copy(*x0, x);
            }

            learn_failures(failed, lost, begin);
            history.push_back(rep.config);
            return std::make_tuple(iters, error);
        }

        // A failure costs as much as it takes to solve the system after that.
        void learn_failures(
                const std::vector<size_t> &failed, const std::vector<double> &lost,
                const std::vector<double> &begin)
        {
            const double end = rep.setup + rep.solve;
            for(size_t k = 0; k < failed.size(); ++k)
                select.add_failure(failed[k], lost[k], std::max(0.0, end - begin[k] - lost[k]));
        }

        // The best configuration out of those not yet tried for the system.
        size_t fallback(const std::vector<bool> &tried, double remaining) const {
            const size_t n = tried.size();
            const auto   r = ready();

            size_t k = n;
            int    p = 3;
            double c = 0;
            for(size_t i = 0; i < n; ++i) {
                if (tried[i]) continue;
                const int    q = !select.used(i) ? 1 : select.failures(i) ? 2 : 0;
                const double t = q == 1 ? 0 : select.cost(i, r[i], remaining);
                if (q < p || (q == p && t < c)) {
                    k = i;
                    p = q;
                    c = t;
                }
            }
            return k;
        }

        template <class Vec>
        bool converged(const config &c, const Vec &rhs, scalar_type error) const {
            const double e = static_cast<double>(error);
            if (!(std::abs(e) <= std::numeric_limits<double>::max())) return false;
            if (e <= detail::solver_tol(c.solver, 0)) return true;

            const double abstol = detail::solver_abstol(c.solver, 0);
            return abstol > std::numeric_limits<double>::min() && e * ctx.norm(rhs) <= abstol * (1 + 1e-6);
        }
};

} // namespace amgcl

#endif
