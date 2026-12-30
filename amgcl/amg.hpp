#ifndef AMGCL_AMG_HPP
#define AMGCL_AMG_HPP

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
 * \file   amgcl/amg.hpp
 * \author Denis Demidov <dennis.demidov@gmail.com>
 * \brief  An AMG preconditioner.
 */

#include <iostream>
#include <iomanip>
#include <list>
#include <memory>

#include <amgcl/backend/builtin.hpp>
#include <amgcl/backend/detail/setup.hpp>
#include <amgcl/backend/detail/update.hpp>
#include <amgcl/solver/detail/default_inner_product.hpp>
#include <amgcl/solver/detail/uses_initial_guess.hpp>
#include <amgcl/coarsening/detail/galerkin.hpp>
#include <amgcl/detail/cycle.hpp>
#include <amgcl/util.hpp>
#include <amgcl/relaxation/detail/splitting.hpp>
#include <amgcl/relaxation/detail/update.hpp>
#include <amgcl/relaxation/detail/zero_guess.hpp>

/// Primary namespace.
namespace amgcl {

/// Algebraic multigrid method.
/**
 * AMG is one the most effective methods for solution of large sparse
 * unstructured systems of equations, arising, for example, from discretization
 * of PDEs on unstructured grids \cite Trottenberg2001. The method can be used
 * as a black-box solver for various computational problems, since it does not
 * require any information about the underlying geometry.
 *
 * The three template parameters allow the user to select the exact components
 * of the method:
 *  1. *Backend* to transfer the constructed hierarchy to,
 *  2. *Coarsening* strategy for hierarchy construction, and
 *  3. *Relaxation* scheme (smoother to use during the solution phase).
 *
 * Instance of the class builds the AMG hierarchy for the given system matrix
 * and is intended to be used as a preconditioner.
 */
template <
    class Backend,
    template <class> class Coarsening,
    template <class> class Relax
    >
class amg {
    public:
        typedef Backend backend_type;

        typedef typename Backend::value_type value_type;
        typedef typename Backend::col_type   col_type;
        typedef typename Backend::ptr_type   ptr_type;
        typedef typename Backend::matrix     matrix;
        typedef typename Backend::vector     vector;

        typedef backend::setup_traits<Backend>        setup_traits;
        typedef typename setup_traits::solve_backend  solve_backend;

        typedef Coarsening<solve_backend>      coarsening_type;
        typedef Relax<solve_backend>           relax_type;

        /// The matrix the hierarchy is built from.
        /** Resides in the host memory unless overridden by the backend. */
        typedef typename setup_traits::matrix         build_matrix;
        typedef backend::setup_ops<build_matrix>      setup_ops;

        typedef typename math::scalar_of<value_type>::type scalar_type;

        /// Backend parameters.
        typedef typename Backend::params     backend_params;

        /// Parameters of the method.
        /**
         * The amgcl::amg::params struct includes parameters for each
         * component of the method as well as some universal parameters.
         */
        struct params {
            typedef typename coarsening_type::params coarsening_params;
            typedef typename relax_type::params relax_params;

            coarsening_params coarsening;   ///< Coarsening parameters.
            relax_params      relax;        ///< Relaxation parameters.

            /// Specifies when level is coarse enough to be solved directly.
            /**
             * If number of variables at a next level in the hierarchy becomes
             * lower than this threshold, then the hierarchy construction is
             * stopped and the linear system is solved directly at this level.
             */
            unsigned coarse_enough;

            /// Use direct solver at the coarsest level.
            /**
             * When set, the coarsest level is solved with a direct solver.
             * Otherwise a smoother is used as a solver.
             */
            bool direct_coarse;

            /// Maximum number of levels.
            /** If this number is reached while the size of the last level is
             * greater that `coarse_enough`, then the coarsest level will not
             * be solved exactly, but will use a smoother.
             */
            unsigned max_levels;

            /// Number of pre-relaxations.
            /**
             * Either the same for all levels, or a list like {1, 2}, where the
             * last value is used on the rest of the levels, see level_sweeps.
             */
            level_sweeps npre;

            /// Number of post-relaxations.
            level_sweeps npost;

            /// Number of cycles (1 for V-cycle, 2 for W-cycle, etc.).
            /**
             * Each of the cycles includes the relaxation, and the finest level is
             * visited ncycle times as well. So 2 is twice as expensive as a
             * W-cycle, which is available as cycle.type=kappa.
             */
            unsigned ncycle;

            /// Kind of the cycle.
            /** The K-cycle (cycle_kind::krylov) needs a flexible outer solver. */
            cycle_params cycle;

            /// Number of cycles to make as part of preconditioning.
            unsigned pre_cycles;

            /// Keep matrices in internal format to allow for quick rebuild of the hierarchy
            bool allow_rebuild;

            /// Cap OpenMP teams on small levels. Zero preserves the current team.
            unsigned rows_per_thread;

            params() :
                coarse_enough( Backend::direct_solver::coarse_enough() ),
                direct_coarse(true),
                max_levels( std::numeric_limits<unsigned>::max() ),
                npre(1), npost(1), ncycle(1), pre_cycles(1),
                allow_rebuild(setup_traits::shares_matrices), rows_per_thread(0)
            {}

#ifndef AMGCL_NO_BOOST
            params(const boost::property_tree::ptree &p)
                : AMGCL_PARAMS_IMPORT_CHILD(p, coarsening),
                  AMGCL_PARAMS_IMPORT_CHILD(p, relax),
                  AMGCL_PARAMS_IMPORT_VALUE(p, coarse_enough),
                  AMGCL_PARAMS_IMPORT_VALUE(p, direct_coarse),
                  AMGCL_PARAMS_IMPORT_VALUE(p, max_levels),
                  AMGCL_PARAMS_IMPORT_VALUE(p, npre),
                  AMGCL_PARAMS_IMPORT_VALUE(p, npost),
                  AMGCL_PARAMS_IMPORT_VALUE(p, ncycle),
                  AMGCL_PARAMS_IMPORT_CHILD(p, cycle),
                  AMGCL_PARAMS_IMPORT_VALUE(p, pre_cycles),
                  AMGCL_PARAMS_IMPORT_VALUE(p, allow_rebuild),
                  AMGCL_PARAMS_IMPORT_VALUE(p, rows_per_thread)
            {
                check_params(p, {"coarsening", "relax", "coarse_enough",
                        "direct_coarse", "max_levels", "npre", "npost",
                        "ncycle", "cycle", "pre_cycles", "allow_rebuild", "rows_per_thread"});

                precondition(max_levels > 0, "max_levels should be positive");
            }

            void get(
                    boost::property_tree::ptree &p,
                    const std::string &path = ""
                    ) const
            {
                AMGCL_PARAMS_EXPORT_CHILD(p, path, coarsening);
                AMGCL_PARAMS_EXPORT_CHILD(p, path, relax);
                AMGCL_PARAMS_EXPORT_VALUE(p, path, coarse_enough);
                AMGCL_PARAMS_EXPORT_VALUE(p, path, direct_coarse);
                AMGCL_PARAMS_EXPORT_VALUE(p, path, max_levels);
                AMGCL_PARAMS_EXPORT_VALUE(p, path, npre);
                AMGCL_PARAMS_EXPORT_VALUE(p, path, npost);
                AMGCL_PARAMS_EXPORT_VALUE(p, path, ncycle);
                AMGCL_PARAMS_EXPORT_CHILD(p, path, cycle);
                AMGCL_PARAMS_EXPORT_VALUE(p, path, pre_cycles);
                AMGCL_PARAMS_EXPORT_VALUE(p, path, allow_rebuild);
                AMGCL_PARAMS_EXPORT_VALUE(p, path, rows_per_thread);
            }
#endif
        } prm;

        /// Builds the AMG hierarchy for the system matrix.
        /**
         * The input matrix is copied here and is safe to delete afterwards.
         *
         * \param A The system matrix. Should be convertible to
         *          amgcl::backend::crs<>.
         * \param p AMG parameters.
         *
         * \sa amgcl/adapter/crs_tuple.hpp
         */
        template <class Matrix>
        amg(
                const Matrix &M,
                const params &p = params(),
                const backend_params &bprm = backend_params()
           ) : prm(p)
        {
            auto A = setup_ops::create_matrix(M);
            sort_rows(*A);

            do_init(std::move(A), bprm);
        }

        /// Builds the AMG hierarchy for the system matrix.
        /**
         * The shared pointer to the input matrix is passed here. The matrix
         * will not be copied and should out-live the amg instance.
         * The matrix should be either in amgcl::backend::crs<T> format, or
         * inherit from the class and override its ptr(), col(), and val()
         * virtual functions.
         *
         * \param A The system matrix.
         * \param p AMG parameters.
         *
         * \sa amgcl/adapter/crs_tuple.hpp
         */
        amg(
                std::shared_ptr<build_matrix> A,
                const params &p = params(),
                const backend_params &bprm = backend_params()
           ) : prm(p)
        {
            do_init(std::move(A), bprm);
        }

        /// Builds the AMG hierarchy for the system matrix.
        /**
         * Used when the type of the matrix differs from build_matrix, for
         * example when a matrix in the host memory is given to a backend that
         * performs the setup on the device. The matrix is copied.
         */
        template <class Matrix>
        amg(
                std::shared_ptr<Matrix> M,
                const params &p = params(),
                const backend_params &bprm = backend_params()
           ) : prm(p)
        {
            auto A = setup_ops::create_matrix(*M);
            sort_rows(*A);

            do_init(std::move(A), bprm);
        }

        /// Rebuild the hierarchy using the new system matrix.
        /**
         * This requires for prm.allow_rebuild to be set. The transfer
         * operators created during the initial setup are reused.
         */
        template <class Matrix>
        void rebuild(
                const Matrix &M,
                const backend_params &bprm = backend_params()
                )
        {
            precondition(prm.allow_rebuild, "allow_rebuild is not set!");
            rebuild_levels(input_matrix<setup_ops>(M, bprm, 0), bprm);
        }

        /// Rebuild the hierarchy using the new system matrix.
        /**
         * This requires for prm.allow_rebuild to be set. The transfer
         * operators created during the initial setup are reused.
         */
        void rebuild(
                std::shared_ptr<build_matrix> A,
                const backend_params &bprm = backend_params()
                )
        {
            input.reset();
            rebuild_levels(A, bprm);
        }

        /// Rebuild the hierarchy using the new system matrix.
        /** The matrix is copied, since its type differs from build_matrix. */
        template <class Matrix>
        void rebuild(
                std::shared_ptr<Matrix> M,
                const backend_params &bprm = backend_params()
                )
        {
            rebuild(*M, bprm);
        }

        /// Refresh the finest operator and relaxation only.
        /**
         * This intentionally leaves the coarse hierarchy and transfers frozen.
         * Return false without modifying a single-level hierarchy. The caller
         * must supply a compatible matrix and monitor true residuals.
         */
        bool rebuild_fine(std::shared_ptr<build_matrix> A,
                          const backend_params &bprm = backend_params()) {
            precondition(prm.allow_rebuild, "allow_rebuild is not set!");
            precondition(A && backend::rows(*A) == backend::rows(system_matrix()) &&
                    backend::cols(*A) == backend::rows(*A), "Invalid fine matrix");
            if (levels.size() < 2) return false;
            coarsening_type C(prm.coarsening);
            levels.front().rebuild(A, C, prm, bprm, false);
            return true;
        }

        /// Performs single V-cycle for the given right-hand side and solution.
        /**
         * \param rhs Right-hand side vector.
         * \param x   Solution vector.
         */
        template <class Vec1, class Vec2>
        void cycle(const Vec1 &rhs, Vec2 &&x) const {
            cycle(levels.begin(), rhs, x, /*zero_guess*/false, prm.cycle.start());
        }

        /// Performs single V-cycle after clearing x.
        /**
         * This is intended for use as a preconditioning procedure.
         *
         * \param rhs Right-hand side vector.
         * \param x   Solution vector.
         */
        template <class Vec1, class Vec2>
        void apply(const Vec1 &rhs, Vec2 &&x) const {
            if (prm.pre_cycles) {
                for(unsigned i = 0; i < prm.pre_cycles; ++i)
                    cycle(levels.begin(), rhs, x, /*zero_guess*/i == 0, prm.cycle.start());
            } else {
                backend::copy(rhs, x);
            }
        }

        /// Returns the system matrix from the finest level.
        std::shared_ptr<matrix> system_matrix_ptr() const {
            return levels.front().A;
        }

        const matrix& system_matrix() const {
            return *system_matrix_ptr();
        }

        size_t bytes() const {
            size_t b = 0;
            for(const auto &lvl : levels) b += lvl.bytes();
            // The finest level often refers to the same data.
            if (input && input.use_count() == 1) b += backend::bytes(*input);
            if (!levels.empty()) b += host.bytes(levels.front().A);
            return b;
        }
    private:
        // The last matrix given to rebuild().
        backend::setup_matrix<build_matrix> host;

        struct level {
            size_t depth = 0; // Number of the level, zero is the finest one.
            size_t m_rows, m_nonzeros;

            std::shared_ptr<vector> f;
            std::shared_ptr<vector> u;
            std::shared_ptr<vector> t;

            std::shared_ptr<matrix> A;
            std::shared_ptr<matrix> P;
            std::shared_ptr<matrix> R;

            std::shared_ptr<build_matrix> bP;
            std::shared_ptr<build_matrix> bR;

            // Sparsity patterns of the coarse operator. Filled during the
            // first rebuild, so nothing is stored if rebuild() is not used.
            coarsening::detail::galerkin_workspace<build_matrix> rap;

            std::shared_ptr< typename Backend::direct_solver > solve;

            std::shared_ptr<relax_type> relax;

            // Not used by the standard cycle.
            amgcl::detail::cycle_workspace<vector> twice;

            size_t bytes() const {
                size_t b = 0;

                if (f) b += backend::bytes(*f);
                if (u) b += backend::bytes(*u);
                if (t) b += backend::bytes(*t);

                if (A) b += backend::bytes(*A);
                if (P) b += backend::bytes(*P);
                if (R) b += backend::bytes(*R);

                if (solve) b += backend::bytes(*solve);
                if (relax) b += backend::bytes(*relax);

                b += twice.bytes();

                b += rap.bytes();

                return b;
            }

            level() : m_rows(0), m_nonzeros(0) {}

            level(std::shared_ptr<build_matrix> A,
                    params &prm, const backend_params &bprm)
                : m_rows(backend::rows(*A)), m_nonzeros(backend::nonzeros(*A))
            {
                finish(A, prm, bprm);
            }

            // Only step_down() may be called until finish() is.
            explicit level(const build_matrix &A)
                : m_rows(backend::rows(A)), m_nonzeros(backend::nonzeros(A))
            {}

            // This goes after step_down(), so that the memory used by the
            // coarse operator is released before the relaxation and the
            // backend copy of the matrix are created.
            void finish(std::shared_ptr<build_matrix> A,
                    params &prm, const backend_params &bprm)
            {
                AMGCL_TIC("relaxation");
                relax = setup_ops::template create_relaxation<relax_type>(*A, prm.relax, bprm);
                AMGCL_TOC("relaxation");

                AMGCL_TIC("move to backend");
                f = Backend::create_vector(m_rows, bprm);
                u = Backend::create_vector(m_rows, bprm);
                t = Backend::create_vector(m_rows, bprm);
                this->A = Backend::copy_matrix(std::move(A), bprm);
                AMGCL_TOC("move to backend");
            }

            std::shared_ptr<build_matrix> step_down(
                    std::shared_ptr<build_matrix> A,
                    coarsening_type &C, const backend_params &bprm,
                    bool allow_rebuild)
            {
                AMGCL_TIC("transfer operators");
                std::shared_ptr<build_matrix> P, R;

                try {
                    std::tie(P, R) = setup_ops::transfer_operators(C, *A);
                } catch(error::empty_level) {
                    AMGCL_TOC("transfer operators");
                    return std::shared_ptr<build_matrix>();
                }

                sort_rows(*P);
                sort_rows(*R);

                if (allow_rebuild) {
                    bP = P;
                    bR = R;
                }
                AMGCL_TOC("transfer operators");

                AMGCL_TIC("coarse operator");
                A = C.coarse_operator(*A, *P, *R);
                sort_rows(*A);
                AMGCL_TOC("coarse operator");

                // The backend may need its own copies. Keep one at a time.
                AMGCL_TIC("move to backend");
                this->P = Backend::copy_matrix(std::move(P), bprm);
                this->R = Backend::copy_matrix(std::move(R), bprm);
                AMGCL_TOC("move to backend");

                return A;
            }

            void create_coarse(
                    std::shared_ptr<build_matrix> A,
                    const backend_params &bprm, bool single_level)
            {
                m_rows     = backend::rows(*A);
                m_nonzeros = backend::nonzeros(*A);

                u = Backend::create_vector(m_rows, bprm);
                f = Backend::create_vector(m_rows, bprm);

                solve = setup_ops::template create_solver<Backend>(A, bprm);
                if (single_level)
                    this->A = Backend::copy_matrix(A, bprm);
            }

            std::shared_ptr<build_matrix> rebuild(
                    std::shared_ptr<build_matrix> A,
                    const coarsening_type &C,
                    const params &prm,
                    const backend_params &bprm,
                    bool update_coarse = true
                    )
            {
                if (this->A) {
                    AMGCL_TIC("move to backend");
                    backend::detail::assign_matrix<Backend>(this->A, A, bprm);
                    AMGCL_TOC("move to backend");
                }

                if(relax) {
                    AMGCL_TIC("relaxation");
                    if (relax.use_count() > 1 ||
                            !amgcl::relaxation::detail::update(*relax, *A, bprm)) {
                        std::shared_ptr<relax_type> old = relax;
                        relax = setup_ops::template create_relaxation<relax_type>(*A, prm.relax, bprm);
                        amgcl::relaxation::detail::copy_splitting(*relax, *old, bprm);
                    }
                    AMGCL_TOC("relaxation");
                }

                if (solve) {
                    AMGCL_TIC("coarsest level");
                    if (!backend::detail::reuse_pattern(bprm) || solve.use_count() > 1 ||
                            !backend::detail::update_solver(*solve, *A, 0))
                        solve = setup_ops::template create_solver<Backend>(A, bprm);
                    AMGCL_TOC("coarsest level");
                }

                if (update_coarse && bP && bR) {
                    AMGCL_TIC("coarse operator");
                    A = rebuild_coarse(C, *A, *bP, *bR, rap, 0);
                    AMGCL_TOC("coarse operator");
                }

                return A;
            }

            // The coarsening is able to reuse the known sparsity patterns.
            template <class C>
            static auto rebuild_coarse(const C &c,
                    const build_matrix &A, const build_matrix &P, const build_matrix &R,
                    coarsening::detail::galerkin_workspace<build_matrix> &w, int
                    ) -> decltype(c.coarse_operator(A, P, R, w))
            {
                return c.coarse_operator(A, P, R, w);
            }

            // Fallback for the user-defined coarsenings.
            template <class C>
            static std::shared_ptr<build_matrix> rebuild_coarse(const C &c,
                    const build_matrix &A, const build_matrix &P, const build_matrix &R,
                    coarsening::detail::galerkin_workspace<build_matrix>&, long
                    )
            {
                auto Ac = c.coarse_operator(A, P, R);
                sort_rows(*Ac);
                return Ac;
            }

            size_t rows() const {
                return m_rows;
            }

            size_t nonzeros() const {
                return m_nonzeros;
            }
        };

        typedef typename std::list<level>::const_iterator level_iterator;

        std::list<level> levels;

        // The matrix given to rebuild(). Only kept for the setup on the device,
        // and when the backend is told to reuse the memory.
        std::shared_ptr<build_matrix> input;

        // Creates the matrix for the finest level from the user input.
        template <class Ops, class Matrix>
        auto input_matrix(const Matrix &M, const backend_params &bprm, int)
            -> decltype(Ops::refresh_matrix(std::declval<std::shared_ptr<build_matrix>&>(), M, true),
                    std::shared_ptr<build_matrix>())
        {
            if (!backend::detail::reuse_pattern(bprm)) {
                input.reset();
                return input_matrix<Ops>(M, bprm, 0L);
            }

            // The matrix may be used by the finest level, but not by the user or
            // by a copy of this class.
            using backend::shared_views;
            const bool overwrite = input && levels.front().A.use_count() == 1 &&
                input.use_count() + shared_views(*input) <= 2;

            Ops::refresh_matrix(input, M, overwrite);
            return input;
        }

        template <class Ops, class Matrix>
        std::shared_ptr<build_matrix> input_matrix(const Matrix &M, const backend_params&, long) {
            auto A = host.template get<Ops>(M, levels.front().A);
            sort_rows(*A);
            return A;
        }

        void rebuild_levels(std::shared_ptr<build_matrix> A, const backend_params &bprm)
        {
            precondition(prm.allow_rebuild,
                    "allow_rebuild is not set!");
            precondition(
                    backend::rows(*A) == backend::rows(system_matrix()) &&
                    backend::cols(*A) == backend::rows(*A),
                    "Matrix dimensions differ from the original ones!"
                    );

            AMGCL_TIC("rebuild");
            coarsening_type C(prm.coarsening);
            for(auto &level : levels) {
                A = level.rebuild(A, C, prm, bprm);
            }
            AMGCL_TOC("rebuild");
        }

        void do_init(
                std::shared_ptr<build_matrix> A,
                const backend_params &bprm = backend_params()
           )
        {
            precondition(
                    backend::rows(*A) == backend::cols(*A),
                    "Matrix should be square!"
                    );
            precondition(
                    prm.cycle.type == cycle_kind::standard || prm.ncycle == 1,
                    "ncycle should be equal to 1 when cycle.type is set"
                    );

            bool direct_coarse_solve = true;

            coarsening_type C(prm.coarsening);

            while( backend::rows(*A) > prm.coarse_enough) {
                levels.push_back( level(*A) );
                level &lvl = levels.back();

                if (levels.size() >= prm.max_levels) {
                    lvl.finish(A, prm, bprm);
                    break;
                }

                std::shared_ptr<build_matrix> Ac = lvl.step_down(A, C, bprm, prm.allow_rebuild);

                // The matrix is released here unless it is used by the level.
                lvl.finish(std::move(A), prm, bprm);

                if (Ac) {
                    AMGCL_TIC("relaxation");
                    amgcl::relaxation::detail::set_splitting(*lvl.relax, C, bprm);
                    AMGCL_TOC("relaxation");
                }

                A = Ac;
                if (!A) {
                    // Zero-sized coarse level. Probably the system matrix on
                    // this level is diagonal, should be easily solvable with a
                    // couple of smoother iterations.
                    direct_coarse_solve = false;
                    break;
                }
            }

            if (!A || backend::rows(*A) > prm.coarse_enough) {
                // The coarse matrix is still too big to be solved directly.
                direct_coarse_solve = false;
            }

            if (direct_coarse_solve) {
                AMGCL_TIC("coarsest level");
                if (prm.direct_coarse) {
                    level l;
                    l.create_coarse(A, bprm, levels.empty());
                    levels.push_back(l);
                } else {
                    levels.push_back( level(A, prm, bprm) );
                }
                AMGCL_TOC("coarsest level");
            }

            size_t depth = 0;
            for(auto &lvl : levels) lvl.depth = depth++;

            amgcl::detail::init_cycle<Backend>(prm.cycle, levels, bprm,
                    [](const level &l) { return l.rows(); });
        }

        // When zero_guess is set, the input value of x is ignored.
        template <class Vec1, class Vec2>
        void pre_relax(const level &lvl, const Vec1 &rhs, Vec2 &x, bool zero_guess) const
        {
            const unsigned npre = prm.npre[lvl.depth];
            unsigned i = 0;
            if (zero_guess) {
                if (npre) {
                    amgcl::relaxation::detail::apply_pre_zero(*lvl.relax, *lvl.A, rhs, x, *lvl.t);
                    ++i;
                } else {
                    backend::clear(x);
                }
            }
            for(; i < npre; ++i) lvl.relax->apply_pre(*lvl.A, rhs, x, *lvl.t);
        }

        // f = R rhs. The vectors of the coarser levels have the same type.
        static void restrict_rhs(const level &lvl, const vector &rhs, vector &f) {
            backend::spmv(math::identity<scalar_type>(), *lvl.R, rhs, math::zero<scalar_type>(), f);
        }

        template <class Vec>
        static void restrict_rhs(const level &lvl, const Vec &rhs, vector &f) {
            backend::copy(rhs, *lvl.t);
            restrict_rhs(lvl, static_cast<const vector&>(*lvl.t), f);
        }

        // Solves the problem on the level with the right-hand side lvl->f, and puts
        // the solution to lvl->u.
        void coarse_correction(level_iterator lvl, unsigned kappa) const {
            if (kappa == 1 || !lvl->twice.enabled) {
                cycle(lvl, *lvl->f, *lvl->u, /*zero_guess*/true, kappa);
            } else if (prm.cycle.type == cycle_kind::krylov) {
                amgcl::detail::krylov_correction(
                        prm.cycle, *lvl->A, *lvl->f, *lvl->u, lvl->twice,
                        solver::detail::default_inner_product(),
                        [&](const vector &f, vector &u, unsigned step) {
                            cycle(lvl, f, u, /*zero_guess*/true, kappa - step);
                        });
            } else {
                cycle(lvl, *lvl->f, *lvl->u, /*zero_guess*/true,  kappa);
                cycle(lvl, *lvl->f, *lvl->u, /*zero_guess*/false, kappa - 1);
            }
        }

#ifdef _OPENMP
        // omp_set_num_threads changes the calling task's ICV. Restore it
        // on every return, including exceptions and recursive cycles.
        struct level_team {
            int previous;
            level_team(size_t rows, unsigned grain) : previous(0) {
                if (!grain) return;
                const int nt = omp_get_max_threads();
                const size_t wanted = (std::max)(size_t(1), rows / grain);
                if (wanted < static_cast<size_t>(nt)) {
                    previous = nt;
                    omp_set_num_threads(static_cast<int>(wanted));
                }
            }
            ~level_team() { if (previous) omp_set_num_threads(previous); }
        };
#endif

        template <class Vec1, class Vec2>
        void cycle(level_iterator lvl, const Vec1 &rhs, Vec2 &x, bool zero_guess, unsigned kappa) const
        {
#ifdef _OPENMP
            level_team team(lvl->m_rows, prm.rows_per_thread);
#endif
            level_iterator nxt = lvl, end = levels.end();
            ++nxt;

            const unsigned npost = prm.npost[lvl->depth];

            if (nxt == end) {
                if (lvl->solve) {
                    if (zero_guess && solver::detail::uses_initial_guess<typename Backend::direct_solver>::value)
                        backend::clear(x);

                    AMGCL_TIC("coarse");
                    (*lvl->solve)(rhs, x);
                    AMGCL_TOC("coarse");
                } else {
                    AMGCL_TIC("relax");
                    pre_relax(*lvl, rhs, x, zero_guess);
                    for(size_t i = 0; i < npost; ++i) lvl->relax->apply_post(*lvl->A, rhs, x, *lvl->t);
                    AMGCL_TOC("relax");
                }
            } else {
                for (size_t j = 0; j < prm.ncycle; ++j) {
                    // x is still zero, so the residual is equal to rhs.
                    const bool x_is_zero = zero_guess && j == 0 && prm.npre[lvl->depth] == 0;

                    if (x_is_zero) {
                        restrict_rhs(*lvl, rhs, *nxt->f);
                    } else {
                        AMGCL_TIC("relax");
                        pre_relax(*lvl, rhs, x, zero_guess && j == 0);
                        AMGCL_TOC("relax");

                        backend::residual(rhs, *lvl->A, x, *lvl->t);

                        backend::spmv(math::identity<scalar_type>(), *lvl->R, *lvl->t, math::zero<scalar_type>(), *nxt->f);
                    }

                    coarse_correction(nxt, kappa);

                    backend::spmv(math::identity<scalar_type>(), *lvl->P, *nxt->u,
                            x_is_zero ? math::zero<scalar_type>() : math::identity<scalar_type>(), x);

                    AMGCL_TIC("relax");
                    for(size_t i = 0; i < npost; ++i)
                        lvl->relax->apply_post(*lvl->A, rhs, x, *lvl->t);
                    AMGCL_TOC("relax");
                }
            }
        }

    template <class B, template <class> class C, template <class> class R>
    friend std::ostream& operator<<(std::ostream &os, const amg<B, C, R> &a);
};

/// Sends information about the AMG hierarchy to output stream.
template <class B, template <class> class C, template <class> class R>
std::ostream& operator<<(std::ostream &os, const amg<B, C, R> &a)
{
    typedef typename amg<B, C, R>::level level;
    ios_saver ss(os);

    size_t sum_dof = 0;
    size_t sum_nnz = 0;
    size_t sum_mem = 0;

    for(const level &lvl : a.levels) {
        sum_dof += lvl.rows();
        sum_nnz += lvl.nonzeros();
        sum_mem += lvl.bytes();
    }

    os << "Number of levels:    "   << a.levels.size()
        << "\nOperator complexity: " << std::fixed << std::setprecision(2)
        << 1.0 * sum_nnz / a.levels.front().nonzeros()
        << "\nGrid complexity:     " << std::fixed << std::setprecision(2)
        << 1.0 * sum_dof / a.levels.front().rows()
        << "\nMemory footprint:    " << human_readable_memory(sum_mem)
        << "\n\n"
           "level     unknowns       nonzeros      memory\n"
           "---------------------------------------------\n";

    size_t depth = 0;
    for(const level &lvl : a.levels) {
        os << std::setw(5)  << depth++
            << std::setw(13) << lvl.rows()
            << std::setw(15) << lvl.nonzeros()
            << std::setw(12) << human_readable_memory(lvl.bytes())
            << " (" << std::setw(5) << std::fixed << std::setprecision(2)
            << 100.0 * lvl.nonzeros() / sum_nnz
            << "%)" << std::endl;
    }

    return os;
}

} // namespace amgcl

#endif
