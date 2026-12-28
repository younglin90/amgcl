#ifndef AMGCL_RELAXATION_ILU0_HPP
#define AMGCL_RELAXATION_ILU0_HPP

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
 * \file   amgcl/relaxation/ilu0.hpp
 * \author Denis Demidov <dennis.demidov@gmail.com>
 * \brief  Incomplete LU with zero fill-in relaxation scheme.
 */

#include <algorithm>
#include <atomic>
#include <cmath>
#include <random>
#include <exception>
#include <memory>
#include <tuple>
#include <type_traits>
#include <vector>

#include <amgcl/backend/builtin.hpp>
#include <amgcl/util.hpp>
#include <amgcl/relaxation/detail/ilu_solve.hpp>
#include <amgcl/relaxation/detail/level_schedule.hpp>

namespace amgcl {
namespace relaxation {

/// ILU(0) smoother.
/**
 * \note The factorization is done on a CPU. With OpenMP, it is parallelized
 * with the level scheduling approach when that is expected to pay off. The
 * factors do not depend on the number of threads.
 *
 * \param Backend Backend for temporary structures allocation.
 * \ingroup relaxation
 */
template <class Backend>
struct ilu0 {
    typedef typename Backend::value_type      value_type;
    typedef typename Backend::col_type        col_type;
    typedef typename Backend::ptr_type        ptr_type;
    typedef typename Backend::vector          vector;
    typedef typename Backend::matrix          matrix;
    typedef typename Backend::matrix_diagonal matrix_diagonal;

    typedef typename math::scalar_of<value_type>::type scalar_type;
    typedef detail::ilu_solve<Backend> ilu_solve;

    /// Relaxation parameters.
    struct params {
        /// Damping factor.
        scalar_type damping;

        /// Power iterations for limiting damping on real SPD systems (0 disables).
        int damping_iters;
        bool adaptive_damping = false;
        bool short_power = false;
        /// Retry an indefinite SPD factorization even with a fixed power count.
        bool retry_spd_shift = false;
#ifdef AMGCL_ENABLE_SPD_PIVOT_FLOOR
        /// Optional minimum SPD pivot as a fraction of the original diagonal.
        scalar_type spd_pivot_floor = 0;
#endif
        bool balance_setup; ///< Weight dependency blocks by elimination work.

        /// Parameters for sparse triangular system solver
        typename ilu_solve::params solve;

        params() : damping(1), damping_iters(0), balance_setup(false) {}

#ifndef AMGCL_NO_BOOST
        params(const boost::property_tree::ptree &p)
            : AMGCL_PARAMS_IMPORT_VALUE(p, damping)
            , AMGCL_PARAMS_IMPORT_VALUE(p, damping_iters)
            , AMGCL_PARAMS_IMPORT_VALUE(p, adaptive_damping)
            , AMGCL_PARAMS_IMPORT_VALUE(p, short_power)
            , AMGCL_PARAMS_IMPORT_VALUE(p, retry_spd_shift)
#ifdef AMGCL_ENABLE_SPD_PIVOT_FLOOR
            , AMGCL_PARAMS_IMPORT_VALUE(p, spd_pivot_floor)
#endif
            , AMGCL_PARAMS_IMPORT_VALUE(p, balance_setup)
            , AMGCL_PARAMS_IMPORT_CHILD(p, solve)
        {
#ifdef AMGCL_ENABLE_SPD_PIVOT_FLOOR
            check_params(p, {"damping", "damping_iters", "adaptive_damping", "short_power", "retry_spd_shift", "spd_pivot_floor", "balance_setup", "solve"}, {"k"});
#else
            check_params(p, {"damping", "damping_iters", "adaptive_damping", "short_power", "retry_spd_shift", "balance_setup", "solve"}, {"k"});
#endif
        }

        void get(boost::property_tree::ptree &p, const std::string &path) const {
            AMGCL_PARAMS_EXPORT_VALUE(p, path, damping);
            AMGCL_PARAMS_EXPORT_VALUE(p, path, damping_iters);
            AMGCL_PARAMS_EXPORT_VALUE(p, path, adaptive_damping);
            AMGCL_PARAMS_EXPORT_VALUE(p, path, short_power);
            AMGCL_PARAMS_EXPORT_VALUE(p, path, retry_spd_shift);
#ifdef AMGCL_ENABLE_SPD_PIVOT_FLOOR
            AMGCL_PARAMS_EXPORT_VALUE(p, path, spd_pivot_floor);
#endif
            AMGCL_PARAMS_EXPORT_VALUE(p, path, balance_setup);
            AMGCL_PARAMS_EXPORT_CHILD(p, path, solve);
        }
#endif
    } prm;

    /// \copydoc amgcl::relaxation::damped_jacobi::damped_jacobi
    template <class Matrix>
    ilu0( const Matrix &A, const params &prm, const typename Backend::params &bprm,
            bool shift_diagonal = false, scalar_type shift_factor = scalar_type(1.05))
      : prm(prm)
    {
        typedef typename backend::builtin<value_type, col_type, ptr_type>::matrix build_matrix;
        const ptrdiff_t n = backend::rows(A);

        precondition(prm.damping_iters >= 0, "ILU0: negative damping_iters");
        auto L = std::make_shared<build_matrix>();
        auto U = std::make_shared<build_matrix>();
        auto D = std::make_shared<backend::numa_vector<value_type> >(n, false);

        L->set_size(n, n); L->ptr[0] = 0;
        U->set_size(n, n); U->ptr[0] = 0;

#pragma omp parallel for
        for(ptrdiff_t i = 0; i < n; ++i) {
            ptr_type l = 0, u = 0;

            for(ptrdiff_t j = A.ptr[i], e = A.ptr[i+1]; j < e; ++j) {
                ptrdiff_t c = A.col[j];
                if (c < i)
                    ++l;
                else if (c > i)
                    ++u;
            }

            L->ptr[i+1] = l;
            U->ptr[i+1] = u;
        }

        L->set_nonzeros(L->scan_row_sizes());
        U->set_nonzeros(U->scan_row_sizes());

        {
            factorization<Matrix, build_matrix> F(A, *L, *U, *D);
            F.shift = shift_diagonal;
            F.shift_factor = shift_factor;
#ifdef AMGCL_ENABLE_SPD_PIVOT_FLOOR
            precondition(prm.spd_pivot_floor == 0 || (
                        std::is_floating_point<value_type>::value &&
                        prm.spd_pivot_floor > 0 && prm.spd_pivot_floor <= 1),
                    "ILU0: spd_pivot_floor requires a real scalar and a fraction in (0,1]");
            F.floor_ratio = prm.spd_pivot_floor;
#endif
#ifdef AMGCL_ENABLE_SPD_ZERO_RETRY
            try {
                F.run(prm.balance_setup);
            } catch (const zero_pivot_error&) {
                if (shift_diagonal || !prm.damping_iters ||
                        !(prm.adaptive_damping || prm.retry_spd_shift) ||
                        !std::is_floating_point<value_type>::value) throw;
                // The first attempt stopped before the inverse-pivot scan.
                // All workers have joined. Rebuild every row from the original A.
                F.bad_row = n;
                F.error = nullptr;
                F.shift = true;
                F.run(prm.balance_setup);
            }
#else
            F.run(prm.balance_setup);
#endif
            // An SPD operator may have indefinite incomplete factors. Retry
            // only the factorization, leaving A and coarse operators intact.
            if (prm.damping_iters) {
                const auto real = std::is_floating_point<value_type>();
                bool invalid = invalid_pivot(*D, real);
#ifdef AMGCL_ENABLE_SPD_ZERO_RETRY
                if (invalid && !F.shift && (prm.adaptive_damping || prm.retry_spd_shift)) {
#else
                if (invalid && !shift_diagonal && (prm.adaptive_damping || prm.retry_spd_shift)) {
#endif
                    F.shift = true;
                    F.run(prm.balance_setup);
                    invalid = invalid_pivot(*D, real);
                }
                precondition(!invalid, "ILU0: damping_iters requires finite positive pivots");
            }
            L = F.compress(L, F.Lend);
            U = F.compress(U, F.Uend);
        }

        ilu = std::make_shared<ilu_solve>(A, L, U, D, prm.solve, bprm);
        if (prm.damping_iters) {
            typedef std::integral_constant<bool,
                std::is_floating_point<value_type>::value &&
                std::is_same<Backend, backend::builtin<value_type, col_type, ptr_type> >::value
                > supported;
            limit_damping(A, supported());
        }
    }

    /// \copydoc amgcl::relaxation::damped_jacobi::apply_pre
    template <class Matrix, class VectorRHS, class VectorX, class VectorTMP>
    void apply_pre(
            const Matrix &A, const VectorRHS &rhs, VectorX &x, VectorTMP &tmp
            ) const
    {
        ilu->relax(prm.damping, A, rhs, x, tmp);
    }

    /// Same as apply_pre() with zero initial guess.
    template <class Matrix, class VectorRHS, class VectorX, class VectorTMP>
    void apply_pre_zero(
            const Matrix &, const VectorRHS &rhs, VectorX &x, VectorTMP &tmp
            ) const
    {
        backend::copy(rhs, tmp);
        ilu->solve(tmp);
        backend::axpby(prm.damping, tmp, math::zero<scalar_type>(), x);
    }

    /// \copydoc amgcl::relaxation::damped_jacobi::apply_post
    template <class Matrix, class VectorRHS, class VectorX, class VectorTMP>
    void apply_post(
            const Matrix &A, const VectorRHS &rhs, VectorX &x, VectorTMP &tmp
            ) const
    {
        ilu->relax(prm.damping, A, rhs, x, tmp);
    }

    /// \copydoc amgcl::relaxation::damped_jacobi::apply_post
    template <class Matrix, class VectorRHS, class VectorX>
    void apply(const Matrix&, const VectorRHS &rhs, VectorX &x) const
    {
        backend::copy(rhs, x);
        ilu->solve(x);
    }

    size_t bytes() const {
        return ilu->bytes();
    }

    private:
#ifdef AMGCL_ENABLE_SPD_ZERO_RETRY
        struct zero_pivot_error : std::runtime_error {
            zero_pivot_error() : std::runtime_error("Zero pivot in ILU") {}
        };
#endif
        std::shared_ptr<ilu_solve> ilu;

        template <class Matrix>
        void limit_damping(const Matrix&, std::false_type) {
            precondition(false, "ILU0: damping_iters requires a real scalar builtin backend");
        }

        static bool invalid_pivot(const backend::numa_vector<value_type> &d, std::true_type) {
            for(size_t i=0; i<d.size(); ++i)
                if (!(d[i]>0 && std::isfinite(d[i]))) return true;
            return false;
        }

        static bool invalid_pivot(const backend::numa_vector<value_type>&, std::false_type) {
            return false;
        }

        // Estimate the dominant eigenvalue of (LU)^-1 A, not D^-1 A.
        // The safety margin below 2 is heuristic. Power iteration gives
        // no certified upper bound, even for SPD inputs.
        template <class Matrix>
        void limit_damping(const Matrix &A, std::true_type) {
            precondition(prm.solve.iters == 0 && prm.damping > 0 && std::isfinite(prm.damping),
                    "ILU0: damping_iters needs exact triangular solves and positive damping");
            const ptrdiff_t n = backend::rows(A);
            if (!n) return;
            backend::numa_vector<scalar_type> x(n), y(n, false);
            std::mt19937 rng(42);
            std::uniform_real_distribution<scalar_type> rnd(-1, 1);
            for(ptrdiff_t i = 0; i < n; ++i) x[i] = rnd(rng);

            scalar_type norm = std::sqrt(backend::inner_product(x, x));
            scalar_type last_change = 0;
            for(int k = 0; k < prm.damping_iters; ++k) {
                precondition(norm > 0 && std::isfinite(norm), "ILU0: invalid power iterate");
                backend::axpby(scalar_type(1) / norm, x, scalar_type(0), y);
                backend::spmv(scalar_type(1), A, y, scalar_type(0), x);
                ilu->solve(x);
                const scalar_type previous = norm;
                norm = std::sqrt(backend::inner_product(x, x));
                // For slowing growth below the damping threshold, require
                // two more increments of headroom before accepting unit damping.
                if (prm.short_power && prm.adaptive_damping) {
                    const scalar_type delta = std::abs(norm - previous);
                    // A growing estimate may still underestimate the dominant mode
                    // when it first crosses the damping threshold.
                    if (k>=4 && norm>=1.8 && norm-previous > 0.15 * norm) {
                        last_change=delta;
                        continue;
                    }
                    if (k>=2 && norm < 1.1 && delta < 0.02 * norm && delta <= last_change) break;
                    if (k>=4 && delta <= last_change && norm < 1.4 &&
                            norm + 2 * delta < 1.5) break;
                    last_change = delta;
                }
                // After five samples stop on a stable low estimate or once
                // damping is substantial. Resolve marginal cases up to the cap.
                if (prm.adaptive_damping && k >= 4 &&
                        ((norm < 1.4 && std::abs(norm-previous) <= 0.025 * norm)
                         || norm >= 1.8)) break;
            }
            precondition(norm > 0 && std::isfinite(norm), "ILU0: invalid spectral estimate");
            prm.damping = (std::min)(prm.damping, scalar_type(1.5) / norm);
        }

        static int num_threads() {
#ifdef _OPENMP
            return omp_in_parallel() ? 1 : omp_get_max_threads();
#else
            return 1;
#endif
        }

        static int team_size() {
#ifdef _OPENMP
            return omp_get_num_threads();
#else
            return 1;
#endif
        }

        static int thread_id() {
#ifdef _OPENMP
            return omp_get_thread_num();
#else
            return 0;
#endif
        }

        // The i-th row of the factors only depends on the rows of U that
        // correspond to the nonzeros of A below the diagonal. The rows are
        // eliminated in the natural order by a single thread, or level by level
        // by several threads. Each of the rows sees the same data and goes
        // through the same operations in both cases, so the factors do not
        // depend on the number of threads.
        template <class Matrix, class build_matrix>
        struct factorization {
#ifdef AMGCL_ENABLE_SPD_PIVOT_FLOOR
            scalar_type floor_ratio = 0;
#endif
            bool shift = false;
            scalar_type shift_factor = scalar_type(1.05);
            const Matrix &A;
            build_matrix &L;
            build_matrix &U;
            backend::numa_vector<value_type> &D;

            const ptrdiff_t n;

            // Ends of the rows of the factors. Zeros are removed from the rows,
            // so these may be less than the space reserved for the rows.
            backend::numa_vector<ptr_type> Lend, Uend;

            // The first of the rows that could not be processed.
            std::atomic<ptrdiff_t> bad_row;
            std::exception_ptr     error;

            factorization(const Matrix &A, build_matrix &L, build_matrix &U,
                    backend::numa_vector<value_type> &D)
                : A(A), L(L), U(U), D(D), n(D.size()),
                  Lend(n, false), Uend(n, false), bad_row(n)
            {}

            void run(bool balance=false) {
                std::unique_ptr<detail::level_schedule> levels;

                if (num_threads() > 1) {
                    levels.reset(new detail::level_schedule(A, true, num_threads()));
                    if (!pays_off(*levels)) levels.reset();
                }

                if (levels) {
                    if (balance) levels->balance(A);
#pragma omp parallel
                    {
#pragma omp for schedule(static)
                        for(ptrdiff_t i = 0; i < n; ++i) split(i);
                        const int tid = thread_id();
                        const int nt  = team_size();

                        workspace work(n);

                        for(ptrdiff_t l = 0; l < levels->size(); ++l) {
                            ptrdiff_t beg, end;
                            std::tie(beg, end) = levels->split(l, tid, nt);

                            for(; beg < end; ++beg) {
                                ptrdiff_t i, rows;
                                std::tie(i, rows) = (*levels)[beg];
                                for(; rows > 0; ++i, --rows) process(i, work);
                            }

#pragma omp barrier
                        }
                    }
                } else {
                    workspace work(n);
                    for(ptrdiff_t i = 0; i < bad_row; ++i) {
                        split(i);
                        process(i, work);
                    }
                }

                if (error) std::rethrow_exception(error);
            }

            bool pays_off(const detail::level_schedule &levels) const {
                const double width = static_cast<double>(backend::nonzeros(A)) / n;

                // Estimated time to eliminate a row. Scattered rows are not in
                // the cache, which matters when there is not much to compute.
                const double serial   = 16 + width * (4 + width / 4);
                const double parallel = serial + (levels.has_blocks() ? 0 : 100);

                return parallel < serial * num_threads() &&
                    levels.pays_off(serial * n, num_threads());
            }

            // Copies a row of A into the factors.
            void split(ptrdiff_t i) {
                ptrdiff_t Lhead = L.ptr[i];
                ptrdiff_t Uhead = U.ptr[i];

                // The elimination stops at the first column that is not below
                // the diagonal, and that should be the diagonal.
                ptrdiff_t stop = -1;
                bool diagonal = false;

                for(ptrdiff_t j = A.ptr[i], e = A.ptr[i+1]; j < e; ++j) {
                    const ptrdiff_t c = A.col[j];

                    if (c >= i && stop < 0) {
                        stop = Lhead;
                        diagonal = (c == i);
                    }

                    if (c < i) {
                        L.col[Lhead] = c;
                        L.val[Lhead] = A.val[j];
                        ++Lhead;
                    } else if (c == i) {
                        D[i] = A.val[j];
                        if (shift) D[i] = shift_factor * D[i];
                    } else {
                        U.col[Uhead] = c;
                        U.val[Uhead] = A.val[j];
                        ++Uhead;
                    }
                }

                Lend[i] = stop;

                if (!diagonal) {
                    try {
                        precondition(false, "No diagonal value in system matrix");
                    } catch(...) {
                        failed(i);
                    }
                }
            }

            // Should be called from a catch block.
            void failed(ptrdiff_t i) {
#pragma omp critical(amgcl_ilu0_error)
                if (i < bad_row) {
                    bad_row = i;
                    error   = std::current_exception();
                }
            }

            // Points to the values of the current row by the column number.
            struct workspace {
                value_type unused;
                std::vector<value_type*> val;

                workspace(ptrdiff_t n) : unused(math::zero<value_type>()), val(n, missing()) {}

                value_type* missing() {
                    return std::is_arithmetic<value_type>::value ? &unused : NULL;
                }
            };

            void process(ptrdiff_t i, workspace &work) {
                // The rows that depend on a bad one are always below it. The
                // rows above are still processed, so that the same error is
                // reported regardless of the number of threads.
                if (i >= bad_row.load(std::memory_order_relaxed)) return;

                try {
                    eliminate(i, work);
                } catch(...) {
                    failed(i);
                }
            }

#ifdef AMGCL_ENABLE_SPD_PIVOT_FLOOR
            scalar_type minimum_pivot(ptrdiff_t i, std::true_type) const {
                if (!floor_ratio) return 0;
                const scalar_type floor = D[i] * floor_ratio;
                precondition(floor > 0 && std::isfinite(floor) && std::isfinite(scalar_type(1)/floor),
                        "ILU0: invalid SPD pivot scale");
                return floor;
            }
            scalar_type minimum_pivot(ptrdiff_t, std::false_type) const { return 0; }

            void repair(ptrdiff_t i, scalar_type floor, std::true_type) {
                if (floor) {
                    precondition(std::isfinite(D[i]), "ILU0: nonfinite SPD pivot");
                    D[i] = (std::max)(D[i], floor);
                }
            }
            void repair(ptrdiff_t, scalar_type, std::false_type) {}

#endif
            void eliminate(ptrdiff_t i, workspace &w) {
#ifdef AMGCL_ENABLE_SPD_PIVOT_FLOOR
                typedef std::is_floating_point<value_type> real;
                const scalar_type floor = minimum_pivot(i, real());
#endif
                value_type **work = w.val.data();

                const ptrdiff_t Lbeg = L.ptr[i], Lnxt = L.ptr[i+1], stop = Lend[i];
                const ptrdiff_t Ubeg = U.ptr[i], Unxt = U.ptr[i+1];

                for(ptrdiff_t j = Lbeg; j < Lnxt; ++j) work[L.col[j]] = L.val + j;
                for(ptrdiff_t j = Ubeg; j < Unxt; ++j) work[U.col[j]] = U.val + j;
                work[i] = &D[i];

                for(ptrdiff_t j = Lbeg; j < stop; ++j) {
                    const ptrdiff_t c = L.col[j];

                    // Compute the multiplier for jrow
                    const value_type tl = L.val[j] * D[c];
                    L.val[j] = tl;

                    // Perform linear combination
                    for(ptrdiff_t k = U.ptr[c], e = Uend[c]; k < e; ++k)
                        update(work[U.col[k]], tl, U.val[k], std::is_arithmetic<value_type>());
                }

                // Refresh work
                value_type *none = w.missing();
                for(ptrdiff_t j = Lbeg; j < Lnxt; ++j) work[L.col[j]] = none;
                for(ptrdiff_t j = Ubeg; j < Unxt; ++j) work[U.col[j]] = none;
                work[i] = none;
                w.unused = math::zero<value_type>();

#ifdef AMGCL_ENABLE_SPD_PIVOT_FLOOR
                repair(i, floor, real());
#endif
#ifdef AMGCL_ENABLE_SPD_ZERO_RETRY
                if (math::is_zero(D[i])) throw zero_pivot_error();
#else
                precondition(!math::is_zero(D[i]), "Zero pivot in ILU");
#endif
                D[i] = math::inverse(D[i]);

                // Get rid of zeros in the factors
                Lend[i] = remove_zeros(L, Lbeg, Lnxt);
                Uend[i] = remove_zeros(U, Ubeg, Unxt);
            }

            // Updates of the values outside of the sparsity pattern are
            // dropped. For scalars it is cheaper to put these into an unused
            // variable, since the branch is hard to predict.
            static void update(value_type *w, const value_type &l, const value_type &u, std::true_type) {
                *w -= l * u;
            }

            static void update(value_type *w, const value_type &l, const value_type &u, std::false_type) {
                if (w) *w -= l * u;
            }

            static ptrdiff_t remove_zeros(build_matrix &M, ptrdiff_t beg, ptrdiff_t end) {
                ptrdiff_t head = beg;

                for(ptrdiff_t j = beg; j < end; ++j) {
                    value_type v = M.val[j];
                    if (!math::is_zero(v)) {
                        M.col[head] = M.col[j];
                        M.val[head] = v;
                        ++head;
                    }
                }

                return head;
            }

            // Closes the gaps between the rows, if there are any.
            std::shared_ptr<build_matrix> compress(
                    std::shared_ptr<build_matrix> M,
                    const backend::numa_vector<ptr_type> &end) const
            {
                ptrdiff_t gaps = 0;

#pragma omp parallel for reduction(+:gaps)
                for(ptrdiff_t i = 0; i < n; ++i)
                    gaps += M->ptr[i+1] - end[i];

                if (!gaps) return M;

                auto C = std::make_shared<build_matrix>();
                C->set_size(n, n); C->ptr[0] = 0;

#pragma omp parallel for
                for(ptrdiff_t i = 0; i < n; ++i)
                    C->ptr[i+1] = end[i] - M->ptr[i];

                C->set_nonzeros(C->scan_row_sizes());

#pragma omp parallel for
                for(ptrdiff_t i = 0; i < n; ++i) {
                    ptrdiff_t head = C->ptr[i];
                    for(ptrdiff_t j = M->ptr[i], e = end[i]; j < e; ++j, ++head) {
                        C->col[head] = M->col[j];
                        C->val[head] = M->val[j];
                    }
                }

                return C;
            }
        };
};

} // namespace relaxation
} // namespace amgcl

#endif
