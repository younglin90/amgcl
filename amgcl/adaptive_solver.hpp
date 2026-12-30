#ifndef AMGCL_ADAPTIVE_SOLVER_HPP
#define AMGCL_ADAPTIVE_SOLVER_HPP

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
 * \file   amgcl/adaptive_solver.hpp
 * \brief  Solver for a sequence of linear systems that chooses when to set up the preconditioner.
 */

#ifndef AMGCL_NO_BOOST
#  include <boost/property_tree/ptree.hpp>
#endif

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <memory>
#include <ostream>
#include <stdexcept>
#include <tuple>
#include <type_traits>
#include <utility>

#include <amgcl/backend/builtin.hpp>
#include <amgcl/backend/detail/setup.hpp>
#include <amgcl/detail/rebuild.hpp>
#include <amgcl/initial_guess.hpp>
#include <amgcl/setup_schedule.hpp>
#include <amgcl/solver/detail/tolerance.hpp>
#include <amgcl/util.hpp>

namespace amgcl {
namespace detail {

/// Limits of the iterative solver, used to tell if it has converged.
struct solver_limits {
    size_t maxiter;
    double tol;

    // Without the limits any finite result is fine.
    template <class Params>
    explicit solver_limits(const Params &p) : maxiter(0), tol(0) { init(p, 0); }

    bool reached(size_t iters, double error) const {
        return !std::isfinite(error) || (maxiter && iters >= maxiter && error > tol);
    }

    private:
        template <class Params>
        auto init(const Params &p, int) -> decltype(static_cast<void>(p.maxiter), static_cast<void>(p.tol)) {
            maxiter = p.maxiter;
            tol     = static_cast<double>(p.tol);
        }

#ifndef AMGCL_NO_BOOST
        void init(const boost::property_tree::ptree &p, int) {
            maxiter = p.get("maxiter", size_t(100));
            tol     = p.get("tol", 1e-8);
        }
#endif

        template <class Params>
        void init(const Params&, long) {}
};

// Changes the tolerance in the parameters of a solver.
struct tolerance_parameter {
    template <class Params>
    static auto set(Params &p, double tol, int) -> decltype(static_cast<void>(p.tol = tol)) {
        p.tol = static_cast<decltype(p.tol)>(tol);
    }

#ifndef AMGCL_NO_BOOST
    static void set(boost::property_tree::ptree &p, double tol, int) { p.put("tol", tol); }
#endif

    template <class Params>
    static void set(Params&, double, long) {}
};

/// Counts the applications of the preconditioner, and stops the solver when there are too many.
template <class Precond>
struct limited_preconditioner {
    struct limit_reached : std::runtime_error {
        limit_reached() : std::runtime_error("The limit for the preconditioner is reached") {}
    };

    const Precond &P;
    const double limit;
    mutable size_t count;

    limited_preconditioner(const Precond &P, double limit) : P(P), limit(limit), count(0) {}

    template <class Vec1, class Vec2>
    void apply(const Vec1 &rhs, Vec2 &&x) const {
        if (limit > 0 && count >= limit) throw limit_reached();
        ++count;
        P.apply(rhs, x);
    }

    auto system_matrix() const -> decltype(std::declval<const Precond&>().system_matrix()) {
        return P.system_matrix();
    }
};

/// Common part of the adaptive solvers.
/**
 * System knows how to create the solver and how to get the matrix for it. It
 * may keep the matrices in order to use the memory again.
 */
template <class Solver, class System>
class adaptive_solver_base : public non_copyable {
    public:
        typedef typename Solver::backend_type   backend_type;
        typedef typename Solver::backend_params backend_params;
        typedef typename Solver::scalar_type    scalar_type;

        typedef typename std::decay<decltype(std::declval<const Solver&>().precond())>::type Precond;

        typedef initial_guess<backend_type, typename System::inner_product> guess_type;

        /// Parameters of amgcl::initial_guess.
        struct guess_params : guess_type::params {
            // Is not used by default.
            guess_params() { this->M = 0; }

#ifndef AMGCL_NO_BOOST
            guess_params(const boost::property_tree::ptree &p) : guess_type::params(p) {
                this->M = p.get("M", 0u);
            }
#endif
        };

        struct params {
            /// Parameters of the solver.
            typename Solver::params solver;

            /// Parameters of amgcl::setup_schedule.
            setup_schedule::params schedule;

            /// Cost of the complete setup in iterations.
            /**
             * When positive, the costs are counted in iterations, and the
             * decisions are the same in each run of the program. By default,
             * the time is measured.
             */
            double setup_cost;

            /// Cost of the rebuild in iterations. Only used with setup_cost.
            double rebuild_cost;

            /// When to give up on the current preconditioner in the middle of a solution.
            /**
             * That is, when the solution takes more than this number of times
             * the work of a complete setup and a solution after it. The
             * preconditioner is set up then, and the iterations continue. Zero
             * means that only a failure of the solver counts.
             */
            double patience;

            /// Initial approximation from the previous solutions, see amgcl::initial_guess.
            /**
             * guess.M is the number of the solutions to keep. With the default
             * value of zero the solution starts from the given x.
             */
            guess_params guess;

            params() : setup_cost(0), rebuild_cost(0), patience(2) {}

#ifndef AMGCL_NO_BOOST
            params(const boost::property_tree::ptree &p)
                : AMGCL_PARAMS_IMPORT_CHILD(p, solver),
                  AMGCL_PARAMS_IMPORT_CHILD(p, schedule),
                  AMGCL_PARAMS_IMPORT_VALUE(p, setup_cost),
                  AMGCL_PARAMS_IMPORT_VALUE(p, rebuild_cost),
                  AMGCL_PARAMS_IMPORT_VALUE(p, patience),
                  AMGCL_PARAMS_IMPORT_CHILD(p, guess)
            {
                check_params(p, {"solver", "schedule", "setup_cost", "rebuild_cost", "patience", "guess"});
            }

            void get(boost::property_tree::ptree &p, const std::string &path = "") const {
                AMGCL_PARAMS_EXPORT_CHILD(p, path, solver);
                AMGCL_PARAMS_EXPORT_CHILD(p, path, schedule);
                AMGCL_PARAMS_EXPORT_VALUE(p, path, setup_cost);
                AMGCL_PARAMS_EXPORT_VALUE(p, path, rebuild_cost);
                AMGCL_PARAMS_EXPORT_VALUE(p, path, patience);
                AMGCL_PARAMS_EXPORT_CHILD(p, path, guess);
            }
#endif
        } prm;

        /// What has been done for the last solution.
        struct report {
            setup_action::type action; ///< What was done with the preconditioner.
            bool   repeated;           ///< The old preconditioner has failed, and a complete setup was made during the solution.
            double setup;              ///< Time of the setup or of the rebuild (seconds).
            double solve;              ///< Time of the solution (seconds).
            unsigned guess;            ///< Number of the previous solutions the initial approximation is made of.

            report() : action(setup_action::reuse), repeated(false), setup(0), solve(0), guess(0) {}
        };

        /// Solves the system with the matrix A.
        /**
         * The current matrix is always the one being solved for, whatever the
         * preconditioner was built from.
         */
        template <class Matrix, class Vec1, class Vec2>
        std::tuple<size_t, scalar_type> operator()(const Matrix &A, const Vec1 &rhs, Vec2 &&x) {
            source<Matrix> K(sys, A);

            // The preconditioner is of no use for a system of another size.
            if (S && sys.any(sys.rows(A) != n)) {
                S.reset();
                x0.reset();
                r.reset();
                guess.reset();
            }
            n = sys.rows(A);

            if (!S) plan.reset();

            info = report();
            info.action = plan.next();
            const bool may_fail = info.action != setup_action::setup;

            renew(K);

            std::tuple<size_t, scalar_type> result;
            size_t wasted = 0;
            bool done = false;

            // A preconditioner that was not built for this matrix may fail.
            if (may_fail && info.action != setup_action::setup) {
                auto M = sys.backend_matrix(*S, K, info.action == setup_action::reuse, bprm);
                start(*M, rhs, x);

                if (!x0) x0 = backend_type::create_vector(n, bprm);
                backend::copy(x, *x0);

                limited_preconditioner<Precond> P(S->precond(), work_limit());

                timer t;
                try {
                    result = S->solver()(*M, P, rhs, x);
                    done = !solver_limits(prm.solver.solver).reached(
                            std::get<0>(result), static_cast<double>(std::abs(std::get<1>(result))));
                } catch(const std::runtime_error&) {
                    // The limit is reached, or a breakdown of the solver.
                }
                done = !sys.any(!done);

                if (!done) {
                    // Continue from the better one of the approximations.
                    if (!r) r = backend_type::create_vector(n, bprm);
                    backend::residual(rhs, *M, x, *r);
                    const double r1 = sys.norm(*r);
                    backend::residual(rhs, *M, *x0, *r);
                    const double r0 = sys.norm(*r);
                    if (!(r1 < r0)) backend::copy(*x0, x);
                }

                info.solve = sys.max(t.seconds());

                if (done) {
                    solved(result, cost(result, info.solve));
                } else {
                    wasted = iterations(P.count);
                    plan.failed(prm.setup_cost > 0 ? wasted : info.solve);
                    info.repeated = true;
                    info.action   = setup_action::setup;
                }

                M.reset();
                if (!done) renew(K);
            }

            if (!done) {
                auto M = sys.backend_matrix(*S, K, false, bprm);
                if (!info.repeated) start(*M, rhs, x);

                limited_preconditioner<Precond> P(S->precond(), 0);

                timer t;
                result = S->solver()(*M, P, rhs, x);
                const double s = sys.max(t.seconds());
                info.solve += s;

                double c = cost(result, s);
                if (info.repeated) {
                    // The initial approximation was better than usual.
                    c = std::max(c, fresh.solve);
                    std::get<0>(result) += wasted;
                } else {
                    fresh.setup = last_setup_cost;
                    fresh.solve = c;
                    fresh.work  = P.count;
                    fresh.iters = std::get<0>(result);
                    fresh.digits = digits;
                }
                solved(result, c);
            }

            if (guess) guess->update(x);

            return result;
        }

        /// Changes the relative tolerance for the next solutions.
        /**
         * For example, for the inexact Newton method, see amgcl::forcing_term.
         */
        void tolerance(double tol) {
            precondition(tol > 0 && tol < 1, "adaptive_solver: the tolerance should be between zero and one");
            tolerance_parameter::set(prm.solver.solver, tol, 0);
            if (S) set_tolerance(S->solver(), tol);
            digits = -std::log10(tol);
        }

        /// Make a complete setup before the next solution.
        /** For example, when it is known that the problem has changed a lot. */
        void reset() {
            plan.reset();
            guess.reset();
        }

        /// What has been done for the last solution.
        const report& last() const { return info; }

        /// The decisions.
        const setup_schedule& schedule() const { return plan; }

        /// The current solver. Is not available before the first solution.
        const Solver& solver() const {
            precondition(static_cast<bool>(S), "adaptive_solver: there is no solver yet");
            return *S;
        }

        friend std::ostream& operator<<(std::ostream &os, const adaptive_solver_base &p) {
            if (p.S) return os << *p.S;
            return os << "adaptive_solver: there is no solver yet" << std::endl;
        }

        // The matrix is only copied when the preconditioner needs that.
        template <class Matrix>
        struct source {
            typedef decltype(std::declval<System&>().matrix(std::declval<const Matrix&>())) pointer;

            System       &sys;
            const Matrix &A;

            source(System &sys, const Matrix &A) : sys(sys), A(A) {}

            const pointer& get() {
                if (!K) K = sys.matrix(A);
                return K;
            }

            private:
                pointer K;
        };

    protected:
        adaptive_solver_base(const System &sys, const params &prm, const backend_params &bprm)
            : prm(prm), bprm(bprm), sys(sys), n(0), plan(prm.schedule), last_setup_cost(0), digits(0) {}

    private:
        struct timer {
            typedef std::chrono::steady_clock clock;
            clock::time_point start;

            timer() : start(clock::now()) {}
            double seconds() const {
                return std::chrono::duration<double>(clock::now() - start).count();
            }
        };

        backend_params bprm;
        System         sys;
        size_t         n;

        setup_schedule plan;
        report         info;

        std::shared_ptr<Solver> S;
        std::shared_ptr<typename backend_type::vector> x0, r;
        std::shared_ptr<guess_type> guess;

        // The last complete setup and the solution after it.
        struct reference {
            double setup, solve;
            size_t work, iters; // work is the number of applications of the preconditioner
            double digits;
            reference() : setup(0), solve(0), work(0), iters(0), digits(0) {}
        } fresh;

        double last_setup_cost;

        // Accuracy of the solution. Zero means that the tolerance does not change.
        double digits;

        // Replaces x with the combination of the previous solutions.
        template <class Matrix, class Vec1, class Vec2>
        void start(const Matrix &A, const Vec1 &rhs, Vec2 &x) {
            if (!prm.guess.M) return;
            if (!guess) guess = std::make_shared<guess_type>(n, prm.guess, bprm, sys.dot());
            info.guess = (*guess)(A, rhs, x);
        }

        double cost(const std::tuple<size_t, scalar_type> &result, double seconds) const {
            return prm.setup_cost > 0 ? std::get<0>(result) : seconds;
        }

        // A zero right-hand side or an exact initial approximation tells nothing
        // about the preconditioner.
        void solved(const std::tuple<size_t, scalar_type> &result, double cost) {
            if (std::get<0>(result)) plan.solved(cost);
        }

        // Number of iterations that need this number of applications of the
        // preconditioner. The solver does not tell when it is stopped.
        size_t iterations(size_t work) const {
            return fresh.work ? work * fresh.iters / fresh.work : work;
        }

        // How many times the old preconditioner may be applied.
        double work_limit() const {
            return prm.patience > 0 && fresh.work && fresh.solve > 0
                ? prm.patience * fresh.work * (
                        (fresh.digits > 0 && digits > 0 ? std::max(1.0, digits / fresh.digits) : 1)
                        + fresh.setup / fresh.solve)
                : 0;
        }

        // Does what info.action says.
        template <class Source>
        void renew(Source &K) {
            if (info.action == setup_action::reuse) return;

            timer t;
            if (info.action == setup_action::rebuild && !sys.rebuild(*S, K.get(), bprm))
                info.action = setup_action::setup;

            if (info.action == setup_action::setup) {
                S.reset(); // free the memory first
                sys.release();
                S = sys.create(K.get(), prm.solver, bprm);
            }

            const double s = sys.max(t.seconds());
            info.setup += s;

            last_setup_cost = prm.setup_cost <= 0 ? s :
                info.action == setup_action::setup ? prm.setup_cost : prm.rebuild_cost;
            plan.renewed(info.action, last_setup_cost);
        }
};

// The matrix resides in the shared memory.
template <class Solver>
struct adaptive_system {
    typedef typename Solver::backend_type   backend_type;
    typedef typename Solver::backend_params backend_params;
    typedef typename Solver::build_matrix   build_matrix;
    typedef typename Solver::scalar_type    scalar_type;

    typedef typename std::decay<decltype(std::declval<Solver&>().precond())>::type Precond;

    // The solver and the preconditioner may use different precision.
    typedef std::is_same<
        typename backend_type::value_type,
        typename Precond::backend_type::value_type
        > same_values;

    // The matrix stored by the preconditioner is good enough for the solver.
    typedef std::integral_constant<bool,
        std::is_same<
            decltype(std::declval<const Solver&>().system_matrix_ptr()),
            std::shared_ptr<typename backend_type::matrix>
            >::value &&
        !backend::approximate_matrix<typename Precond::backend_type>::value
        > same_matrix;

    typedef solver::detail::default_inner_product inner_product;

    // The copy is made in the same place when it is not used by the solver.
    // With the builtin backend, M may be the same matrix.
    template <class Matrix>
    std::shared_ptr<build_matrix> matrix(const Matrix &A) {
        auto K = host.template get< backend::setup_ops<build_matrix> >(A, M);
        backend::sort_rows(*K);
        return K;
    }

    std::shared_ptr<build_matrix> matrix(std::shared_ptr<build_matrix> A) { return A; }

    template <class Matrix>
    static size_t rows(const Matrix &A) { return backend::rows(A); }

    static size_t rows(const std::shared_ptr<build_matrix> &A) { return backend::rows(*A); }

    static inner_product dot() { return inner_product(); }

    // Free the memory that is not going to be used during a complete setup.
    void release() { M.reset(); }

    static std::shared_ptr<Solver> create(const std::shared_ptr<build_matrix> &K,
            const typename Solver::params &prm, const backend_params &bprm)
    {
        return create(K, prm, bprm, same_values());
    }

    static bool rebuild(Solver &S, const std::shared_ptr<build_matrix> &K, const backend_params &bprm) {
        return rebuild(S, K, bprm, same_values());
    }

    // The matrix to use for the solution. The solver already has it, unless
    // the preconditioner was built from another one.
    template <class Source>
    std::shared_ptr<typename backend_type::matrix> backend_matrix(
            const Solver &S, Source &K, bool another, const backend_params &bprm)
    {
        if (!another) {
            if (auto A = own_matrix(S, same_matrix())) {
                M.reset();
                return A;
            }
        }

        // Try to update the values without making a copy of the matrix. That
        // fails if the rows are not sorted.
        if (M.use_count() != 1 || !update_values(K.A)) backend::update_matrix<backend_type>(M, K.get(), bprm);
        return M;
    }

    template <class Vector>
    static double norm(const Vector &x) {
        return std::sqrt(static_cast<double>(math::norm(backend::inner_product(x, x))));
    }

    static double max(double v) { return v; }
    static bool any(bool v) { return v; }

    private:
        static std::shared_ptr<Solver> create(const std::shared_ptr<build_matrix> &K,
                const typename Solver::params &prm, const backend_params &bprm, std::true_type)
        {
            return std::make_shared<Solver>(K, prm, bprm);
        }

        static std::shared_ptr<Solver> create(const std::shared_ptr<build_matrix> &K,
                const typename Solver::params &prm, const backend_params &bprm, std::false_type)
        {
            return std::make_shared<Solver>(*K, prm, bprm);
        }

        static bool rebuild(Solver &S, const std::shared_ptr<build_matrix> &K,
                const backend_params &bprm, std::true_type)
        {
            return rebuild_in_place<Solver>::apply(S, K, bprm);
        }

        static bool rebuild(Solver &S, const std::shared_ptr<build_matrix> &K,
                const backend_params &bprm, std::false_type)
        {
            return rebuild_in_place<Solver>::apply(S, *K, bprm);
        }

        backend::setup_matrix<build_matrix>            host;
        std::shared_ptr<typename backend_type::matrix> M;

        static std::shared_ptr<typename backend_type::matrix> own_matrix(const Solver &S, std::true_type) {
            return S.system_matrix_ptr();
        }

        static std::shared_ptr<typename backend_type::matrix> own_matrix(const Solver&, std::false_type) {
            return std::shared_ptr<typename backend_type::matrix>();
        }

        template <class Matrix>
        bool update_values(const Matrix &A) { return backend::update_values(*M, A); }

        bool update_values(const std::shared_ptr<build_matrix> &A) { return backend::update_values(*M, *A); }
};

} // namespace detail

/// Solves a sequence of linear systems, and chooses when to set up the preconditioner.
/**
 * The preconditioner is used for several matrices until amgcl::setup_schedule
 * finds that a new one is going to pay off. The preconditioners that support
 * that are rebuilt between the complete setups: AMG with allow_rebuild, CPR,
 * and the Schur pressure correction.
 *
 * Solver is an instance of amgcl::make_solver.
 */
template <class Solver>
class adaptive_solver : public detail::adaptive_solver_base< Solver, detail::adaptive_system<Solver> > {
    typedef detail::adaptive_solver_base< Solver, detail::adaptive_system<Solver> > Base;

    public:
        typedef typename Base::params         params;
        typedef typename Base::backend_params backend_params;

        explicit adaptive_solver(
                const params &prm = params(),
                const backend_params &bprm = backend_params()
                )
            : Base(detail::adaptive_system<Solver>(), prm, bprm) {}
};

} // namespace amgcl

#endif
