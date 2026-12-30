#ifndef AMGCL_RELAXATION_DETAIL_ILU_SOLVE_HPP
#define AMGCL_RELAXATION_DETAIL_ILU_SOLVE_HPP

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
 * \file   amgcl/relaxation/detail/ilu_solve.hpp
 * \author Denis Demidov <dennis.demidov@gmail.com>
 * \brief  Solver for sparse triangular systems obtained as a result of an
 *         incomplete LU factorization.
 */

#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <limits>
#include <memory>

#include <amgcl/backend/interface.hpp>
#include <amgcl/backend/builtin.hpp>
#include <amgcl/backend/builtin_hybrid.hpp>
#include <amgcl/backend/builtin_multi.hpp>
#include <amgcl/relaxation/detail/ilu0_sweep.hpp>
#include <amgcl/relaxation/detail/level_solver.hpp>
#include <amgcl/relaxation/detail/level_schedule.hpp>
#include <amgcl/relaxation/detail/step_schedule.hpp>
#include <amgcl/util.hpp>

namespace amgcl {
namespace relaxation {
namespace detail {

template <class Backend>
class ilu_solve {
    public:
        typedef typename Backend::params backend_params;
        typedef typename Backend::value_type value_type;
        typedef typename Backend::col_type col_type;
        typedef typename Backend::ptr_type ptr_type;
        typedef typename Backend::matrix matrix;
        typedef typename Backend::vector vector;
        typedef typename Backend::matrix_diagonal matrix_diagonal;
        typedef typename backend::builtin<value_type, col_type, ptr_type>::matrix build_matrix;
        typedef typename math::scalar_of<value_type>::type scalar_type;

        struct params {
            /// Number of Jacobi iterations.
            unsigned    iters;

            /// Damping factor.
            scalar_type damping;

            params() : iters(2), damping(0.72) {}

#ifndef AMGCL_NO_BOOST
            params(const boost::property_tree::ptree &p)
                : AMGCL_PARAMS_IMPORT_VALUE(p, iters)
                , AMGCL_PARAMS_IMPORT_VALUE(p, damping)
            {
                check_params(p, {"iters", "damping"});
            }

            void get(boost::property_tree::ptree &p, const std::string &path) const {
                AMGCL_PARAMS_EXPORT_VALUE(p, path, iters);
                AMGCL_PARAMS_EXPORT_VALUE(p, path, damping);
            }
#endif
        } prm;

    public:
        ilu_solve(
                std::shared_ptr<build_matrix> L,
                std::shared_ptr<build_matrix> U,
                std::shared_ptr<backend::numa_vector<value_type> > D,
                const params &prm = params(),
                const backend_params &bprm = backend_params()
                ) :
            prm(prm),
            L(Backend::copy_matrix(L, bprm)),
            U(Backend::copy_matrix(U, bprm)),
            D(Backend::copy_vector(D, bprm)),
            t1(Backend::create_vector(backend::rows(*L), bprm)),
            t2(Backend::create_vector(backend::rows(*L), bprm))
        {}

        /// For the ILU0 factors of A.
        template <class Matrix>
        ilu_solve(
                const Matrix&,
                std::shared_ptr<build_matrix> L,
                std::shared_ptr<build_matrix> U,
                std::shared_ptr<backend::numa_vector<value_type> > D,
                const params &prm = params(),
                const backend_params &bprm = backend_params()
                ) : ilu_solve(L, U, D, prm, bprm)
        {}

        template <class Vector>
        void solve(Vector &x) {
            vector *y0 = t1.get();
            vector *y1 = t2.get();

            backend::axpby(prm.damping, x, 0.0, *y0);
            for(unsigned i = 0; i < prm.iters; ++i) {
                backend::residual(x, *L, *y0, *y1);
                backend::axpby(prm.damping, *y1, (1-prm.damping), *y0);
            }

            backend::vmul(prm.damping, *D, *y0, 0.0, x);
            for(unsigned i = 0; i < prm.iters; ++i) {
                backend::residual(*y0, *U, x, *y1);
                backend::vmul(prm.damping, *D, *y1, (1-prm.damping), x);
            }
        }

        /// x = x + damping * (LU)^-1 (rhs - A x). Overwrites tmp.
        template <class Matrix, class VectorRHS, class VectorX, class VectorTMP>
        void relax(scalar_type damping, const Matrix &A, const VectorRHS &rhs, VectorX &x, VectorTMP &tmp) {
            backend::residual(rhs, A, x, tmp);
            solve(tmp);
            backend::axpby(damping, tmp, math::identity<scalar_type>(), x);
        }

        size_t bytes() const {
            return
                backend::bytes(*L) +
                backend::bytes(*U) +
                backend::bytes(*D) +
                backend::bytes(*t1) +
                backend::bytes(*t2);
        }

    private:
        std::shared_ptr<matrix> L;
        std::shared_ptr<matrix> U;
        std::shared_ptr<matrix_diagonal> D;
        std::shared_ptr<vector> t1, t2;
};

/// Solver for the backends that keep the matrices in the host memory.
template <class Backend>
class host_ilu_solve {
    public:
        typedef typename Backend::value_type value_type;
        typedef typename Backend::col_type col_type;
        typedef typename Backend::ptr_type ptr_type;
        typedef typename Backend::params backend_params;
        typedef typename Backend::matrix matrix;
        typedef typename Backend::vector vector;
        typedef typename Backend::matrix_diagonal matrix_diagonal;
        typedef typename backend::builtin<value_type, col_type, ptr_type>::matrix build_matrix;
        typedef typename Backend::rhs_type rhs_type;
        typedef typename math::scalar_of<value_type>::type scalar_type;

        struct params {
            /// Use serial version of the algorithm
            /**
             * This is the default for a single thread. The parallel version
             * works there as well: it is faster on structured grids, but takes
             * more time to set up.
             */
            bool serial;

            /// Number of Jacobi iterations.
            unsigned    iters;

            /// Damping factor.
            scalar_type damping;

            /// Use fewer synchronizations between the threads.
            /**
             * Applies to the parallel version when the rows of the matrix do not
             * form blocks, as on the coarse levels of a hierarchy. The solution
             * is faster and has the same bits, but the setup takes longer.
             * Both versions are timed, and the faster one is used. See
             * step_schedule.
             */
            bool balanced;

            params() : serial(num_threads() < 2), iters(0), damping(0.72), balanced(false) {}

#ifndef AMGCL_NO_BOOST
            params(const boost::property_tree::ptree &p)
                : AMGCL_PARAMS_IMPORT_VALUE(p, serial),
                  AMGCL_PARAMS_IMPORT_VALUE(p, iters)
                , AMGCL_PARAMS_IMPORT_VALUE(p, damping)
                , AMGCL_PARAMS_IMPORT_VALUE(p, balanced)
            {
                check_params(p, {"serial", "iters", "damping", "balanced"});
            }

            void get(boost::property_tree::ptree &p, const std::string &path) const {
                AMGCL_PARAMS_EXPORT_VALUE(p, path, serial);
                AMGCL_PARAMS_EXPORT_VALUE(p, path, iters);
                AMGCL_PARAMS_EXPORT_VALUE(p, path, damping);
                AMGCL_PARAMS_EXPORT_VALUE(p, path, balanced);
            }
#endif
        } prm;

        host_ilu_solve(
                std::shared_ptr<build_matrix> L,
                std::shared_ptr<build_matrix> U,
                std::shared_ptr<backend::numa_vector<value_type> > D,
                const params &prm = params(),
                const backend_params& bprm = backend_params()
                ) : prm(prm), sweep_matrix(0)
        {
            init(L, U, D, bprm);
        }

        /// For the ILU0 factors of A.
        /**
         * If the factorization has only changed the diagonal of A, and the
         * parallel version is used, then relax() computes the residual and
         * solves the triangular systems at the same time.
         */
        template <class Matrix>
        host_ilu_solve(
                const Matrix &A,
                std::shared_ptr<build_matrix> L,
                std::shared_ptr<build_matrix> U,
                std::shared_ptr<backend::numa_vector<value_type> > D,
                const params &prm = params(),
                const backend_params& bprm = backend_params()
                ) : prm(prm), sweep_matrix(0)
        {
            if (!init_sweep(A, *L, *U, *D)) init(L, U, D, bprm);
        }

        template <class Vector>
        void solve(Vector &x) {
            if(prm.iters == 0)
            {
                if (small_sweep)
                    small_sweep->solve(x);
                else if (large_sweep)
                    large_sweep->solve(x);
                else if (prm.serial)
                    serial_solve(x);
                else
                    parallel_solve(x);
            }
            else
                solve_jacobi(x);
        }

        /// x = x + damping * (LU)^-1 (rhs - A x). Overwrites tmp.
        template <class Matrix, class VectorRHS, class VectorX, class VectorTMP>
        void relax(scalar_type damping, const Matrix &A, const VectorRHS &rhs, VectorX &x, VectorTMP &tmp) {
            if (has_sweep_for(A)) {
                if (small_sweep)
                    small_sweep->relax(rhs, x, tmp, damping);
                else
                    large_sweep->relax(rhs, x, tmp, damping);
            } else {
                backend::residual(rhs, A, x, tmp);
                solve(tmp);
                backend::axpby(damping, tmp, math::identity<scalar_type>(), x);
            }
        }

        size_t bytes() const {
            size_t b = 0;

            if (L) b += backend::bytes(*L);
            if (U) b += backend::bytes(*U);
            if (D) b += backend::bytes(*D);

            if (lower) b += lower->bytes();
            if (upper) b += upper->bytes();

            if (small_sweep) b += small_sweep->bytes();
            if (large_sweep) b += large_sweep->bytes();

            if(t1) b += backend::bytes(*t1);
            if(t2) b += backend::bytes(*t2);

            return b;
        }

    private:
        static int num_threads() {
#ifdef _OPENMP
            return omp_get_max_threads();
#else
            return 1;
#endif
        }

        // copies of the input matrices for the fallback (serial)
        // implementation:
        std::shared_ptr<matrix>          L;
        std::shared_ptr<matrix>          U;
        std::shared_ptr<matrix_diagonal> D;

        std::shared_ptr<vector> t1, t2;

        // Replaces the triangular solvers for the matrices without fill-in. As
        // there, the row numbers are stored as int whenever possible.
        std::unique_ptr< ilu0_sweep<value_type, int, rhs_type> >       small_sweep;
        std::unique_ptr< ilu0_sweep<value_type, ptrdiff_t, rhs_type> > large_sweep;

        // The matrix these were created for. Only used to check if relax() gets
        // the same one, the matrix may not exist any more.
        const build_matrix *sweep_matrix;

        bool has_sweep_for(const build_matrix &A) const { return sweep_matrix == &A; }

        template <class Matrix>
        bool has_sweep_for(const Matrix&) const { return false; }

        void init(
                std::shared_ptr<build_matrix>    L,
                std::shared_ptr<build_matrix>    U,
                std::shared_ptr<matrix_diagonal> D,
                const backend_params &bprm
                )
        {
            if(prm.iters == 0)
            {
                if (prm.serial)
                    serial_init(L, U, D);
                else
                    parallel_init(L, U, D);
            }
            else
            {
                serial_init(L, U, D);
                t1 = Backend::create_vector(backend::rows(*L), bprm);
                t2 = Backend::create_vector(backend::rows(*L), bprm);
            }
        }

        // Unblocked wavefronts with sleeping OpenMP workers can spend more time
        // waking at each barrier than processing their rows.
        static bool sleeping_threads(double work, ptrdiff_t barriers) {
            const int nt = num_threads();
            if (nt > 1 && work <= 1024.0 * nt * barriers) {
                const char *policy = std::getenv("OMP_WAIT_POLICY");
                if (policy) {
                    policy += std::strspn(policy, " \t");
                    if (*policy=='p' || *policy=='P') return true;
                }
            }
            return false;
        }

        // Levels are only useful when these are wide enough for the threads.
        // A single thread only gains from processing several rows at once. This
        // requires jumping between the rows, which is not worth it unless these
        // come in blocks.
        static bool pays_off(const level_schedule &levels, const build_matrix &A) {
            const double work = 1.0 * backend::nonzeros(A) + 4.0 * backend::rows(A);

            const int nt = num_threads();
            if (!levels.has_blocks() && sleeping_threads(work, levels.size())) return false;
            return nt > 1 ?
                levels.pays_off(work, nt) :
                simd_lanes<rhs_type>::value > 1 && levels.has_blocks();
        }

        // Replaces the values of L if successful.
        template <class Matrix>
        bool init_sweep(const Matrix&,
                build_matrix&, const build_matrix&, const matrix_diagonal&)
        {
            return false;
        }

#ifndef AMGCL_DETERMINISTIC_REDUCTIONS
        // This is only used if it pays off, and that depends on the number of
        // threads. The rounding errors are not the same as without it.
        bool init_sweep(const build_matrix &A,
                build_matrix &L, const build_matrix &U, const matrix_diagonal &D)
        {
            if (prm.iters || prm.serial) return false;

            matrix_diagonal a(D.size(), false);
            if (!only_diagonal_changed(A, L, U, D, a)) return false;

            const level_schedule levels(A, true, num_threads());
            if (!pays_off(levels, L) || !levels.reversible(U)) return false;

            restore(A, L);

            if (D.size() <= static_cast<size_t>((std::numeric_limits<int>::max)()))
                small_sweep.reset(new ilu0_sweep<value_type, int, rhs_type>(levels, L, a, U, D));
            else
                large_sweep.reset(new ilu0_sweep<value_type, ptrdiff_t, rhs_type>(levels, L, a, U, D));

            sweep_matrix = &A;
            return true;
        }
#endif

        // Checks if L_ij = a_ij D_j below the diagonal, and U_ij = a_ij above.
        // Also extracts the diagonal.
        static bool only_diagonal_changed(const build_matrix &A, const build_matrix &L,
                const build_matrix &U, const matrix_diagonal &D, matrix_diagonal &a)
        {
            const ptrdiff_t n = D.size();
            std::atomic<bool> changed(false);

#pragma omp parallel for
            for(ptrdiff_t i = 0; i < n; ++i) {
                if (changed.load(std::memory_order_relaxed)) continue;

                ptrdiff_t l = L.ptr[i], u = U.ptr[i];
                int diagonals = 0;
                bool same = true;

                for(ptrdiff_t j = A.ptr[i], e = A.ptr[i+1]; j < e; ++j) {
                    const ptrdiff_t c = A.col[j];

                    if (c == i) {
                        a[i] = A.val[j];
                        ++diagonals;
                    } else if (c < i) {
                        same = same && found(L, l, L.ptr[i+1], c, A.val[j] * D[c]);
                    } else {
                        same = same && found(U, u, U.ptr[i+1], c, A.val[j]);
                    }
                }

                if (!same || diagonals != 1) changed = true;
            }

            return !changed;
        }

        // Replaces L_ij with a_ij.
        static void restore(const build_matrix &A, build_matrix &L) {
            const ptrdiff_t n = backend::rows(L);

#pragma omp parallel for
            for(ptrdiff_t i = 0; i < n; ++i) {
                ptrdiff_t k = A.ptr[i];
                for(ptrdiff_t j = L.ptr[i], e = L.ptr[i+1]; j < e; ++j, ++k) {
                    while(static_cast<ptrdiff_t>(A.col[k]) != static_cast<ptrdiff_t>(L.col[j])) ++k;
                    L.val[j] = A.val[k];
                }
            }
        }

        // Checks if the next nonzero in the row is v in the given column. Zeros
        // are not stored in the factors.
        static bool found(const build_matrix &M, ptrdiff_t &pos, ptrdiff_t end,
                ptrdiff_t c, const value_type &v)
        {
            if (math::is_zero(v)) return pos == end || M.col[pos] != c;
            if (pos == end || M.col[pos] != c) return false;

            // The value is the same, but the compiler may have rounded it in a
            // different way.
            const scalar_type eps = 4 * std::numeric_limits<scalar_type>::epsilon();
            const value_type d = M.val[pos++] - v;
            return math::norm(d) <= eps * math::norm(v);
        }

        void serial_init(
                std::shared_ptr<build_matrix>    L,
                std::shared_ptr<build_matrix>    U,
                std::shared_ptr<matrix_diagonal> D
                )
        {
            this->L = L;
            this->U = U;
            this->D = D;
        }

        template <class Vector>
        void serial_solve(Vector &x) {
            const size_t n = backend::rows(*L);

            const matrix          &L = *(this->L);
            const matrix          &U = *(this->U);
            const matrix_diagonal &D = *(this->D);

            for(size_t i = 0; i < n; i++) {
                for(ptrdiff_t j = L.ptr[i], e = L.ptr[i+1]; j < e; ++j)
                    x[i] -= L.val[j] * x[L.col[j]];
            }

            for(size_t i = n; i-- > 0;) {
                for(ptrdiff_t j = U.ptr[i], e = U.ptr[i+1]; j < e; ++j)
                    x[i] -= U.val[j] * x[U.col[j]];
                x[i] = D[i] * x[i];
            }
        }

        // OpenMP solver for sparse triangular systems.
        // The solver uses level scheduling approach, unless the levels are too
        // small for that.
        // Each level (a set of matrix rows that can be computed independently)
        // is split into tasks, a task per thread, and the matrix data is
        // distributed across threads to improve cache and NUMA locality.
        template <bool lower>
        struct sptr_solve {
            // The input matrix and the diagonal, if the levels are too small.
            // The rows are then processed in the natural order by a single
            // thread, and the rest of the storage is not used.
            std::shared_ptr<build_matrix>    A;
            std::shared_ptr<matrix_diagonal> dia;

            // The row numbers are stored as int, unless the matrix is too large
            // for that.
            std::unique_ptr< level_solver<value_type, int, lower, rhs_type> >       small;
            std::unique_ptr< level_solver<value_type, ptrdiff_t, lower, rhs_type> > large;

            // Used instead of those when params::balanced is set, and this is
            // faster.
            std::unique_ptr< step_solver<value_type, int, lower, rhs_type> > balanced;

            sptr_solve(
                    std::shared_ptr<build_matrix> matrix,
                    std::shared_ptr<matrix_diagonal> diagonal,
                    const level_schedule &levels, const step_schedule<int> *steps
                    )
            {
                const build_matrix &A = *matrix;
                const ptrdiff_t n = backend::rows(A);

                if (!pays_off(levels, A)) {
                    this->A = matrix;
                    if (!lower) dia = diagonal;
                } else if (n <= (std::numeric_limits<int>::max)()) {
                    small.reset(new level_solver<value_type, int, lower, rhs_type>(levels, A, *diagonal));
                } else {
                    large.reset(new level_solver<value_type, ptrdiff_t, lower, rhs_type>(levels, A, *diagonal));
                }

                if (steps) {
                    // Which one is faster depends on the cost of a barrier, and
                    // on how well the rows of a level are vectorized. The
                    // results are the same, so the choice may be made by timing.
                    std::unique_ptr< step_solver<value_type, int, lower, rhs_type> > other(
                            new step_solver<value_type, int, lower, rhs_type>(*steps, A, *diagonal));

                    backend::numa_vector<rhs_type> x(n);
                    if (seconds(*other, x) < seconds(*this, x)) {
                        balanced.swap(other);

                        this->A.reset();
                        dia.reset();
                        small.reset();
                        large.reset();
                    }
                }
            }

            // The best time of several solutions.
            template <class Solver>
            static double seconds(const Solver &solver, backend::numa_vector<rhs_type> &x) {
                typedef std::chrono::steady_clock clock;

                double best = std::numeric_limits<double>::max();
                for(int i = 0; i < 4; ++i) {
                    const auto start = clock::now();
                    solver.solve(x);
                    best = std::min(best, std::chrono::duration<double>(clock::now() - start).count());
                }
                return best;
            }

            template <class Vector>
            void solve(Vector &x) const {
                if (balanced)
                    balanced->solve(x);
                else if (small)
                    small->solve(x);
                else if (large)
                    large->solve(x);
                else
                    serial_solve(x);
            }

            // Does the same operations as the parallel version, so the results
            // are the same as well.
            template <class Vector>
            void serial_solve(Vector &x) const {
                const ptrdiff_t n = backend::rows(*A);

                for(ptrdiff_t k = 0; k < n; ++k) {
                    const ptrdiff_t i = lower ? k : n - 1 - k;

                    rhs_type X = math::zero<rhs_type>();
                    for(ptrdiff_t j = A->ptr[i], e = A->ptr[i+1]; j < e; ++j)
                        X += A->val[j] * x[A->col[j]];

                    if (lower)
                        x[i] -= X;
                    else
                        x[i] = (*dia)[i] * (x[i] - X);
                }
            }

            size_t bytes() const {
                size_t b = 0;

                if (A)     b += backend::bytes(*A);
                if (dia)   b += backend::bytes(*dia);
                if (small) b += small->bytes();
                if (large) b += large->bytes();

                if (balanced) b += balanced->bytes();

                return b;
            }
        };

        template <class Vector>
        void solve_jacobi(Vector &x) {
            vector *y0 = t1.get();
            vector *y1 = t2.get();

            backend::axpby(prm.damping, x, 0.0, *y0);
            for(unsigned i = 0; i < prm.iters; ++i) {
                backend::residual(x, *L, *y0, *y1);
                backend::axpby(prm.damping, *y1, (1-prm.damping), *y0);
            }

            backend::vmul(prm.damping, *D, *y0, 0.0, x);
            for(unsigned i = 0; i < prm.iters; ++i) {
                backend::residual(*y0, *U, x, *y1);
                backend::vmul(prm.damping, *D, *y1, (1-prm.damping), x);
            }
        }

        std::shared_ptr< sptr_solve<true > > lower;
        std::shared_ptr< sptr_solve<false> > upper;

        // Returns null if there is no reason to expect a gain.
        static std::unique_ptr< step_schedule<int> > balanced_schedule(
                const build_matrix &A, bool lower, const level_schedule &levels)
        {
            typedef step_schedule<int> schedule;

            const int nt = num_threads();
            const double sync = schedule::sync_cost(nt);
            const double work = 1.0 * backend::nonzeros(A) + 4.0 * backend::rows(A);

            std::unique_ptr<schedule> steps;

            if (nt > 1 && !levels.has_blocks() && work > 16 * sync &&
                    backend::rows(A) <= static_cast<size_t>((std::numeric_limits<int>::max)()))
            {
                steps.reset(new schedule(A, lower, nt));

                if (2 * steps->size() > levels.size() || steps->cost() > work ||
                        sleeping_threads(work, steps->size())) steps.reset();
            }

            return steps;
        }

        void parallel_init(
                std::shared_ptr<build_matrix> L,
                std::shared_ptr<build_matrix> U,
                std::shared_ptr<backend::numa_vector<value_type> > D
                )
        {
            std::shared_ptr<level_schedule> llev, ulev;
            std::unique_ptr< step_schedule<int> > lstp, ustp;

#pragma omp parallel sections
            {
#pragma omp section
                {
                    llev = std::make_shared<level_schedule>(*L, true, num_threads());
                    if (prm.balanced) lstp = balanced_schedule(*L, true, *llev);
                }
#pragma omp section
                {
                    ulev = std::make_shared<level_schedule>(*U, false, num_threads());
                    if (prm.balanced) ustp = balanced_schedule(*U, false, *ulev);
                }
            }

            lower = std::make_shared< sptr_solve<true > >(L, D, *llev, lstp.get());
            upper = std::make_shared< sptr_solve<false> >(U, D, *ulev, ustp.get());
        }

        template <class Vector>
        void parallel_solve(Vector &x) {
            lower->solve(x);
            upper->solve(x);
        }
};

template <class value_type, class col_type, class ptr_type>
class ilu_solve< backend::builtin<value_type, col_type, ptr_type> >
    : public host_ilu_solve< backend::builtin<value_type, col_type, ptr_type> >
{
    typedef host_ilu_solve< backend::builtin<value_type, col_type, ptr_type> > Base;

    public:
        using Base::Base;
};

template <class Block, class Col, class Ptr>
class ilu_solve< backend::builtin_hybrid<Block, Col, Ptr> >
    : public ilu_solve< backend::builtin<typename math::scalar_of<Block>::type, Col, Ptr> >
{
    typedef ilu_solve< backend::builtin<typename math::scalar_of<Block>::type, Col, Ptr> > Base;

    public:
        using Base::Base;
};

template <class T, int K, class Col, class Ptr>
class ilu_solve< backend::builtin_multi<T, K, Col, Ptr> >
    : public host_ilu_solve< backend::builtin_multi<T, K, Col, Ptr> >
{
    typedef host_ilu_solve< backend::builtin_multi<T, K, Col, Ptr> > Base;

    public:
        using Base::Base;
};

} // namespace detail
} // namespace relaxation
} // namespace amgcl

#endif
