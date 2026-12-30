#ifndef AMGCL_MPI_AMG_HPP
#define AMGCL_MPI_AMG_HPP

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
 * \file   amgcl/mpi/amg.hpp
 * \author Denis Demidov <dennis.demidov@gmail.com>
 * \brief  Distributed memory AMG preconditioner.
 */

#include <iostream>
#include <iomanip>
#include <list>
#include <memory>

#include <amgcl/backend/interface.hpp>
#include <amgcl/detail/cycle.hpp>
#include <amgcl/value_type/interface.hpp>
#include <amgcl/mpi/util.hpp>
#ifdef AMGCL_MPI_LEVEL_PROFILE
#  include <amgcl/mpi/level_profile.hpp>
#  define AMGCL_MPI_LEVEL_SCOPE(p) level_profile::scope phase_timer(p)
#else
#  define AMGCL_MPI_LEVEL_SCOPE(p) ((void)0)
#endif
#include <amgcl/mpi/distributed_matrix.hpp>
#include <amgcl/mpi/inner_product.hpp>
#include <amgcl/mpi/coarsening/detail/galerkin.hpp>
#include <amgcl/mpi/direct_solver/skyline_lu.hpp>
#include <amgcl/mpi/partition/merge.hpp>
#include <amgcl/relaxation/detail/splitting.hpp>
#include <amgcl/relaxation/detail/zero_guess.hpp>

namespace amgcl {
namespace mpi {

template <
    class Backend,
    class Coarsening,
    class Relaxation,
    class DirectSolver = direct::skyline_lu<typename Backend::value_type, typename backend::rhs_of<Backend>::type>,
    class Repartition = partition::merge<Backend>
    >
class amg {
    public:
        typedef Backend                                    backend_type;
        typedef typename Backend::params                   backend_params;
        typedef typename Backend::value_type               value_type;
        typedef typename math::scalar_of<value_type>::type scalar_type;
        typedef distributed_matrix<Backend>                matrix;
        typedef typename Backend::vector                   vector;

        struct params {
            typedef typename Coarsening::params   coarsening_params;
            typedef typename Relaxation::params   relax_params;
            typedef typename DirectSolver::params direct_params;
            typedef typename Repartition::params  repart_params;

            coarsening_params coarsening;   ///< Coarsening parameters.
            relax_params      relax;        ///< Relaxation parameters.
            direct_params     direct;       ///< Direct solver parameters.
            repart_params     repart;       ///< Repartition parameters.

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
            /**
             * The K-cycle (cycle_kind::krylov) needs a flexible outer solver. It
             * makes at most two global reductions per visit to a coarse level.
             */
            cycle_params cycle;

            /// Number of cycles to make as part of preconditioning.
            unsigned pre_cycles;

            /// Keep matrices in internal format to allow for quick rebuild of the hierarchy.
            /**
             * The products needed for the coarse matrices are stored as well.
             */
            bool allow_rebuild;

            /// Split out empty ranks below a restriction (standard cycles only).
            bool active_communicators;

            params() :
                coarse_enough(DirectSolver::coarse_enough()), direct_coarse(true),
                max_levels( std::numeric_limits<unsigned>::max() ),
                npre(1), npost(1), ncycle(1), pre_cycles(1),
                allow_rebuild(false), active_communicators(false)
            {}

#ifndef AMGCL_NO_BOOST
            params(const boost::property_tree::ptree &p)
                : AMGCL_PARAMS_IMPORT_CHILD(p, coarsening),
                  AMGCL_PARAMS_IMPORT_CHILD(p, relax),
                  AMGCL_PARAMS_IMPORT_CHILD(p, direct),
                  AMGCL_PARAMS_IMPORT_CHILD(p, repart),
                  AMGCL_PARAMS_IMPORT_VALUE(p, coarse_enough),
                  AMGCL_PARAMS_IMPORT_VALUE(p, direct_coarse),
                  AMGCL_PARAMS_IMPORT_VALUE(p, max_levels),
                  AMGCL_PARAMS_IMPORT_VALUE(p, npre),
                  AMGCL_PARAMS_IMPORT_VALUE(p, npost),
                  AMGCL_PARAMS_IMPORT_VALUE(p, ncycle),
                  AMGCL_PARAMS_IMPORT_CHILD(p, cycle),
                  AMGCL_PARAMS_IMPORT_VALUE(p, pre_cycles),
                  AMGCL_PARAMS_IMPORT_VALUE(p, allow_rebuild),
                  AMGCL_PARAMS_IMPORT_VALUE(p, active_communicators)
            {
                check_params(p, {"coarsening", "relax", "direct", "repart",
                        "coarse_enough",  "direct_coarse", "max_levels",
                        "npre", "npost", "ncycle", "cycle", "pre_cycles",
                        "allow_rebuild", "active_communicators"});

                amgcl::precondition(max_levels > 0, "max_levels should be positive");
            }

            void get(
                    boost::property_tree::ptree &p,
                    const std::string &path = ""
                    ) const
            {
                AMGCL_PARAMS_EXPORT_CHILD(p, path, coarsening);
                AMGCL_PARAMS_EXPORT_CHILD(p, path, relax);
                AMGCL_PARAMS_EXPORT_CHILD(p, path, direct);
                AMGCL_PARAMS_EXPORT_CHILD(p, path, repart);
                AMGCL_PARAMS_EXPORT_VALUE(p, path, coarse_enough);
                AMGCL_PARAMS_EXPORT_VALUE(p, path, direct_coarse);
                AMGCL_PARAMS_EXPORT_VALUE(p, path, max_levels);
                AMGCL_PARAMS_EXPORT_VALUE(p, path, npre);
                AMGCL_PARAMS_EXPORT_VALUE(p, path, npost);
                AMGCL_PARAMS_EXPORT_VALUE(p, path, ncycle);
                AMGCL_PARAMS_EXPORT_CHILD(p, path, cycle);
                AMGCL_PARAMS_EXPORT_VALUE(p, path, pre_cycles);
                AMGCL_PARAMS_EXPORT_VALUE(p, path, allow_rebuild);
                AMGCL_PARAMS_EXPORT_VALUE(p, path, active_communicators);
            }
#endif
        } prm;

        template <class Matrix>
        amg(
                communicator comm,
                const Matrix &A,
                const params &prm = params(),
                const backend_params &bprm = backend_params()
           ) : prm(prm), comm(comm), repart(prm.repart)
        {
            init(std::make_shared<matrix>(comm, A, backend::rows(A)), bprm);
        }

        amg(
                communicator comm,
                std::shared_ptr<matrix> A,
                const params &prm = params(),
                const backend_params &bprm = backend_params()
           ) : prm(prm), comm(comm), repart(prm.repart)
        {
            init(A, bprm);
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
            rebuild(std::make_shared<matrix>(comm, M, backend::rows(M)), bprm);
        }

        template <class OtherBackend>
        typename std::enable_if<!std::is_same<Backend, OtherBackend>::value, void>::type
        rebuild(
                std::shared_ptr<distributed_matrix<OtherBackend>> A,
                const backend_params &bprm = backend_params()
        )
        {
            return rebuild(std::make_shared<matrix>(*A), bprm);
        }

        void rebuild(
                std::shared_ptr<matrix> A,
                const backend_params &bprm = backend_params()
                )
        {
            precondition(prm.allow_rebuild,
                    "allow_rebuild is not set!");
            precondition(
                    A->glob_rows() == system_matrix().glob_rows() &&
                    A->glob_cols() == system_matrix().glob_cols(),
                    "Matrix dimensions differ from the original ones!"
                    );

            AMGCL_TIC("rebuild");
            this->A = A;
            Coarsening C(prm.coarsening);
            for(auto &level : levels) {
                A = level.rebuild(A, C, prm, bprm);
            }
            this->A->move_to_backend(bprm);
            AMGCL_TOC("rebuild");
        }

        template <class Vec1, class Vec2>
        void cycle(const Vec1 &rhs, Vec2 &&x) const {
            cycle(levels.begin(), rhs, x, /*zero_guess*/false, prm.cycle.start());
        }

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
            return A;
        }

        const matrix& system_matrix() const {
            return *system_matrix_ptr();
        }
#ifdef AMGCL_MPI_LEVEL_PROFILE
        /// No collective calls. Inactive ranks may have fewer levels.
        std::vector<level_profile> level_profiles() const {
            std::vector<level_profile> result;
            result.reserve(levels.size());
            for (const auto &l : levels) {
                result.push_back(l.profile);
                auto &p = result.back();
                p.local_rows = l.local_rows;
                p.global_rows = l.nrows;
                p.global_nnz = l.nnz;
                p.active_ranks = l.active_procs;
            }
            return result;
        }

        void clear_level_profiles() const {
            for (const auto &l : levels) l.profile = level_profile();
        }
#endif
    private:
        struct subcomm {
            MPI_Comm handle = MPI_COMM_NULL;
            ~subcomm() {
                int done=0;
                MPI_Finalized(&done);
                if (!done && handle!=MPI_COMM_NULL) MPI_Comm_free(&handle);
            }
        };

        struct level {
            size_t depth = 0; // Number of the level, zero is the finest one.
            ptrdiff_t nrows, nnz;
            int active_procs;
#ifdef AMGCL_MPI_LEVEL_PROFILE
            mutable level_profile profile;
            ptrdiff_t local_rows = 0;
#endif

            std::shared_ptr<matrix>       A, P, R;

            // Sparsity patterns of the coarse operator. Filled during the setup
            // when prm.allow_rebuild is set, and are not stored otherwise.
            coarsening::detail::galerkin_workspace<Backend> rap;

            std::shared_ptr<vector>       f, u, t;
            std::shared_ptr<Relaxation>   relax;
            std::shared_ptr<DirectSolver> solve;

            // Not used by the standard cycle.
            amgcl::detail::cycle_workspace<vector> twice;

            level() {}

            level(
                    std::shared_ptr<matrix> a,
                    params &prm,
                    const backend_params &bprm,
                    bool direct = false
                 )
                : nrows(a->glob_rows()), nnz(a->glob_nonzeros()),
                  f(Backend::create_vector(a->loc_rows(), bprm)),
                  u(Backend::create_vector(a->loc_rows(), bprm))
            {
                AMGCL_MPI_LEVEL_SCOPE(profile.setup);
#ifdef AMGCL_MPI_LEVEL_PROFILE
                local_rows = a->loc_rows();
#endif
                const std::vector<ptrdiff_t> &rows = *a->row_partition();
                active_procs = 0;
                for(size_t i = 1; i < rows.size(); ++i)
                    if (rows[i] > rows[i-1]) ++active_procs;

                sort_rows(*a);

                if (direct) {
                    AMGCL_TIC("direct solver");
                    solve = std::make_shared<DirectSolver>(a->comm(), *a, prm.direct);
                    AMGCL_TOC("direct solver");
                } else {
                    A = a;
                    t = Backend::create_vector(a->loc_rows(), bprm);

                    AMGCL_TIC("relaxation");
                    relax = std::make_shared<Relaxation>(*a, prm.relax, bprm);
                    AMGCL_TOC("relaxation");
                }
            }

            // Some of the coarsenings keep the near null-space vectors that
            // should follow the rows of the coarse matrix.
            template <class C>
            static auto move_nullspace(C &c, const matrix &I, int) -> decltype(near_nullspace(c), void())
            {
                if (auto ns = near_nullspace(c)) partition::move_nullspace(I, *ns);
            }

            template <class C>
            static void move_nullspace(C&, const matrix&, long) {}

            // The other data that a coarsening keeps for each of the rows. The
            // coarsening provides move_rows(c, I) when it has any.
            template <class C>
            static auto move_row_data(C &c, const matrix &I, int) -> decltype(move_rows(c, I), void())
            {
                move_rows(c, I);
            }

            template <class C>
            static void move_row_data(C&, const matrix&, long) {}

            std::shared_ptr<matrix> step_down(Coarsening &C, const Repartition &repart,
                    const params &prm, const backend_params &bprm)
            {
                AMGCL_MPI_LEVEL_SCOPE(profile.coarsen);
                AMGCL_TIC("transfer operators");
                std::tie(P, R) = C.transfer_operators(*A);

                AMGCL_TIC("sort");
                sort_rows(*P);
                sort_rows(*R);
                AMGCL_TOC("sort");

                AMGCL_TOC("transfer operators");

                if (P->glob_cols() == 0) {
                    // Zero-sized coarse level in amgcl (diagonal matrix?)
                    return std::shared_ptr<matrix>();
                }

                AMGCL_TIC("relaxation");
                amgcl::relaxation::detail::set_splitting(*relax, C, bprm);
                AMGCL_TOC("relaxation");

                AMGCL_TIC("coarse operator");
                auto Ac = prm.allow_rebuild
                    ? rebuild_coarse(C, *A, *P, *R, rap, 0)
                    : C.coarse_operator(*A, *P, *R);
                AMGCL_TOC("coarse operator");

                // The direct solver takes care of the data distribution itself.
                const bool coarsest = prm.direct_coarse && Ac->glob_rows() <= prm.coarse_enough;

                if (!coarsest && repart.is_needed(*Ac)) {
                    AMGCL_TIC("partition");
                    auto I = repart(*Ac, block_size(C));
                    auto J = transpose(*I);

                    P  = product(*P, *I);
                    R  = product(*J, *R);
                    Ac = product(*J, *Ac, *I);

                    // The transfer operators have changed. This is usually done on
                    // small levels, so let the first rebuild fill it again.
                    rap = coarsening::detail::galerkin_workspace<Backend>();

                    move_nullspace(C, *I, 0);
                    move_row_data(C, *I, 0);
                    AMGCL_TOC("partition");
                }

                return Ac;
            }

            std::shared_ptr<matrix> rebuild(
                    std::shared_ptr<matrix> A,
                    const Coarsening &C,
                    const params &prm,
                    const backend_params &bprm
                    )
            {
                AMGCL_MPI_LEVEL_SCOPE(profile.rebuild);
#ifdef AMGCL_MPI_LEVEL_PROFILE
                local_rows = A->loc_rows();
#endif
                // The coarse operator is not sorted by the matrix product,
                // and some smoothers (e.g. ILU) rely on the sorted rows.
                sort_rows(*A);

                if (relax) {
                    std::shared_ptr<Relaxation> old = relax;
                    relax = std::make_shared<Relaxation>(*A, prm.relax, bprm);
                    amgcl::relaxation::detail::copy_splitting(*relax, *old, bprm);
                }

                if (solve) {
                    solve = std::make_shared<DirectSolver>(A->comm(), *A, prm.direct);
                }

                if (this->A) {
                    this->A = A;
                }

                if (P && R) {
                    A = rebuild_coarse(C, *A, *P, *R, rap, 0);
                }

                if (this->A) {
                    this->A->move_to_backend(bprm);
                }

                return A;
            }

            template <class C>
            static auto rebuild_coarse(const C &c,
                    const matrix &A, const matrix &P, const matrix &R,
                    coarsening::detail::galerkin_workspace<Backend> &w, int
                    ) -> decltype(c.coarse_operator(A, P, R, w))
            {
                return c.coarse_operator(A, P, R, w);
            }

            // Fallback for the user-defined coarsenings.
            template <class C>
            static std::shared_ptr<matrix> rebuild_coarse(const C &c,
                    const matrix &A, const matrix &P, const matrix &R,
                    coarsening::detail::galerkin_workspace<Backend>&, long
                    )
            {
                return c.coarse_operator(A, P, R);
            }

            void move_to_backend(const backend_params &bprm, bool keep_src = false) {
                AMGCL_TIC("move to backend");
                if (A) A->move_to_backend(bprm);
                if (P) P->move_to_backend(bprm, keep_src);
                if (R) R->move_to_backend(bprm, keep_src);
                AMGCL_TOC("move to backend");
            }

            ptrdiff_t rows() const {
                return nrows;
            }

            ptrdiff_t nonzeros() const {
                return nnz;
            }
        };

        typedef typename std::list<level>::const_iterator level_iterator;

        communicator comm;
        std::shared_ptr<matrix> A;
        Repartition repart;
        // Keep subcommunicators alive until all level operators are destroyed.
        std::list<std::shared_ptr<subcomm>> groups;
        std::list<level> levels;

        bool restrict_comm(std::shared_ptr<matrix> &coarse,const backend_params &bprm) {
            const communicator parent=coarse->comm();
            const auto &domain=*coarse->row_partition();
            int count=0;
            for(int i=0;i<parent.size;++i) count+=domain[i+1]>domain[i];
            if (!count || count==parent.size) return true;
            auto group=std::make_shared<subcomm>();
            const bool active=coarse->loc_rows()!=0;
            MPI_Comm_split(parent,active ? 0 : MPI_UNDEFINED,parent.rank,&group->handle);
            if (!active) {
                // Still participate in the parent's R/P exchange with zero
                // entries. There is no level operator on this rank.
                levels.emplace_back();
                auto &last=levels.back();
                last.active_procs=count;
                last.nrows=coarse->glob_rows();
                last.nnz=coarse->glob_nonzeros();
                last.f=Backend::create_vector(0,bprm);
                last.u=Backend::create_vector(0,bprm);
                coarse.reset();
                return false;
            }
            groups.push_back(group);
            // Removing zero-width domains in rank order preserves all global
            // column numbers. The new pattern is built before backend renumbering.
            coarse=std::make_shared<matrix>(communicator(group->handle),
                    coarse->local(),coarse->remote());
            return true;
        }

        void init(std::shared_ptr<matrix> A, const backend_params &bprm)
        {
            A->comm().check(A->glob_rows() == A->glob_cols(), "Matrix should be square!");
            amgcl::precondition(prm.cycle.type == cycle_kind::standard || prm.ncycle == 1,
                    "ncycle should be equal to 1 when cycle.type is set");

            amgcl::precondition(!prm.active_communicators ||
                    (!prm.allow_rebuild && prm.cycle.type==cycle_kind::standard),
                    "active_communicators requires a standard cycle without rebuild");
            this->A = A;
            Coarsening C(prm.coarsening);
            bool need_coarse = true;

            while(A->glob_rows() > prm.coarse_enough) {
                levels.push_back( level(A, prm, bprm) );

                if (levels.size() >= prm.max_levels) {
                    levels.back().move_to_backend(bprm, prm.allow_rebuild);
                    break;
                }

                A = levels.back().step_down(C, repart, prm, bprm);
                levels.back().move_to_backend(bprm, prm.allow_rebuild);

                if (A && prm.active_communicators && !restrict_comm(A,bprm)) {
                    need_coarse=false;
                    break;
                }
                if (!A) {
                    // Zero-sized coarse level. Probably the system matrix on
                    // this level is diagonal, should be easily solvable with a
                    // couple of smoother iterations.
                    need_coarse = false;
                    break;
                }
            }

            if (!A || A->glob_rows() > prm.coarse_enough) {
                // The coarse matrix is still too big to be solved directly.
                need_coarse = false;
            }

            if (A && need_coarse) {
                levels.push_back(level(A, prm, bprm, prm.direct_coarse));
                levels.back().move_to_backend(bprm, prm.allow_rebuild);
            }

            size_t depth = 0;
            for(auto &lvl : levels) lvl.depth = depth++;

            amgcl::detail::init_cycle<Backend>(prm.cycle, levels, bprm,
                    [](const level &l) { return l.A->loc_rows(); });

            AMGCL_TIC("move to backend");
            this->A->move_to_backend(bprm, prm.allow_rebuild);
            AMGCL_TOC("move to backend");
        }

        // When zero_guess is set, the input value of x is ignored.
        template <class Vec1, class Vec2>
        void pre_relax(const level &lvl, const Vec1 &rhs, Vec2 &x, bool zero_guess) const
        {
            AMGCL_MPI_LEVEL_SCOPE(lvl.profile.pre);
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
                        mpi::inner_product(comm),
                        [&](const vector &f, vector &u, unsigned step) {
                            cycle(lvl, f, u, /*zero_guess*/true, kappa - step);
                        });
            } else {
                cycle(lvl, *lvl->f, *lvl->u, /*zero_guess*/true,  kappa);
                cycle(lvl, *lvl->f, *lvl->u, /*zero_guess*/false, kappa - 1);
            }
        }

        template <class Vec1, class Vec2>
        void cycle(level_iterator lvl, const Vec1 &rhs, Vec2 &x, bool zero_guess, unsigned kappa) const {
            level_iterator nxt = lvl, end = levels.end();
            ++nxt;

            const unsigned npost = prm.npost[lvl->depth];

            if (nxt == end) {
                if (!lvl->A && !lvl->solve) return;
                if (lvl->solve) {
                    if (zero_guess) backend::clear(x);

                    AMGCL_TIC("direct solver");
                    AMGCL_MPI_LEVEL_SCOPE(lvl->profile.direct);
                    (*lvl->solve)(rhs, x);
                    AMGCL_TOC("direct solver");
                } else {
                    AMGCL_TIC("relax");
                    pre_relax(*lvl, rhs, x, zero_guess);
                    AMGCL_MPI_LEVEL_SCOPE(lvl->profile.post);
                    for (size_t i = 0; i < npost; ++i) lvl->relax->apply_post(*lvl->A, rhs, x, *lvl->t);
                    AMGCL_TOC("relax");
                }
            } else {
                for (size_t j = 0; j < prm.ncycle; ++j) {
                    // x is still zero, so the residual is equal to rhs.
                    const bool x_is_zero = zero_guess && j == 0 && prm.npre[lvl->depth] == 0;

                    if (x_is_zero) {
                        AMGCL_MPI_LEVEL_SCOPE(lvl->profile.restriction);
                        restrict_rhs(*lvl, rhs, *nxt->f);
                    } else {
                        AMGCL_TIC("relax");
                        pre_relax(*lvl, rhs, x, zero_guess && j == 0);
                        AMGCL_TOC("relax");

                        {
                            AMGCL_MPI_LEVEL_SCOPE(lvl->profile.residual);
                            backend::residual(rhs, *lvl->A, x, *lvl->t);
                        }
                        AMGCL_MPI_LEVEL_SCOPE(lvl->profile.restriction);

                        backend::spmv(math::identity<scalar_type>(), *lvl->R, *lvl->t, math::zero<scalar_type>(), *nxt->f);
                    }

                    coarse_correction(nxt, kappa);

                    {
                        AMGCL_MPI_LEVEL_SCOPE(lvl->profile.prolongation);
                        backend::spmv(math::identity<scalar_type>(), *lvl->P, *nxt->u,
                                x_is_zero ? math::zero<scalar_type>() : math::identity<scalar_type>(), x);
                    }

                    AMGCL_TIC("relax");
                    AMGCL_MPI_LEVEL_SCOPE(lvl->profile.post);
                    for(size_t i = 0; i < npost; ++i)
                        lvl->relax->apply_post(*lvl->A, rhs, x, *lvl->t);
                    AMGCL_TOC("relax");
                }
            }
        }

    template <class B, class C, class R, class D, class I>
    friend std::ostream& operator<<(std::ostream &os, const amg<B, C, R, D, I> &a);
};

template <class B, class C, class R, class D, class I>
std::ostream& operator<<(std::ostream &os, const amg<B, C, R, D, I> &a)
{
    typedef typename amg<B, C, R, D, I>::level level;
    ios_saver ss(os);

    size_t sum_dof = 0;
    size_t sum_nnz = 0;

    for(const level &lvl : a.levels) {
        sum_dof += lvl.rows();
        sum_nnz += lvl.nonzeros();
    }

    os << "Number of levels:    "   << a.levels.size()
        << "\nOperator complexity: " << std::fixed << std::setprecision(2)
        << 1.0 * sum_nnz / a.levels.front().nonzeros()
        << "\nGrid complexity:     " << std::fixed << std::setprecision(2)
        << 1.0 * sum_dof / a.levels.front().rows()
        << "\n\nlevel     unknowns       nonzeros\n"
        << "---------------------------------\n";

    size_t depth = 0;
    for(const level &lvl : a.levels) {
        os << std::setw(5)  << depth++
           << std::setw(13) << lvl.rows()
           << std::setw(15) << lvl.nonzeros() << " ("
           << std::setw(5) << std::fixed << std::setprecision(2)
           << 100.0 * lvl.nonzeros() / sum_nnz
           << "%) [" << lvl.active_procs << "]" << std::endl;
    }

    return os;
}

} // namespace mpi
} // namespace amgcl

#undef AMGCL_MPI_LEVEL_SCOPE
#endif
