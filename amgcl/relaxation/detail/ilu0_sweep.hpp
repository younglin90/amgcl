#ifndef AMGCL_RELAXATION_DETAIL_ILU0_SWEEP_HPP
#define AMGCL_RELAXATION_DETAIL_ILU0_SWEEP_HPP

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
 * \file   amgcl/relaxation/detail/ilu0_sweep.hpp
 * \brief  ILU(0) relaxation that computes the residual on the fly.
 */

#include <cstddef>
#include <type_traits>

#include <amgcl/backend/builtin.hpp>
#include <amgcl/relaxation/detail/interleaved_rows.hpp>
#include <amgcl/relaxation/detail/level_schedule.hpp>
#include <amgcl/relaxation/detail/level_solver.hpp>

namespace amgcl {
namespace relaxation {
namespace detail {

/// ILU(0) relaxation for the matrices where it is the same as DILU.
/**
 * Let A = L + a + U, where a is the diagonal. When there is no fill-in outside
 * of the diagonal, as on structured grids with 5- and 7-point stencils, the
 * factorization only changes the diagonal, and the preconditioner is
 *
 *     M = (D^-1 + L) D (D^-1 + U).
 *
 * The triangular solutions then work with the values of A, so the first one is
 * able to compute the residual as well. The correction w = M^-1 (f - A x) is
 *
 *     w_i = D_i (f_i - a_i x_i - sum_{j<i} L_ij (x_j + w_j) - sum_{j>i} U_ij x_j),
 *     w_i = w_i - D_i sum_{j>i} U_ij w_j.
 *
 * In the first sweep x_j + w_j is the updated value of x_j, so this takes a
 * single pass over the matrix and another one over its upper triangle.
 */
template <class Value, class Index, class Rhs = typename math::rhs_of<Value>::type>
class ilu0_sweep {
    public:
        typedef typename math::scalar_of<Value>::type scalar_type;
        /**
         * \param levels Schedule for the lower triangle of the matrix. Should be
         *               reversible.
         * \param L      The matrix below the diagonal.
         * \param a      The diagonal.
         * \param U      The matrix above the diagonal.
         * \param D      The inverted diagonal of the factorization.
         */
        template <class Matrix, class Vector>
        ilu0_sweep(const level_schedule &levels,
                const Matrix &L, const Vector &a, const Matrix &U, const Vector &D)
            : tasks(levels, L, a, U, D) {}

        /// x = x + M^-1 (f - A x). Overwrites w, which may be the same as f.
        template <class VectorF, class VectorX, class VectorW>
        void relax(const VectorF &f, VectorX &x, VectorW &w, scalar_type damping = scalar_type(1)) const {
            if (damping != scalar_type(1)) {
                // Keep x intact in the forward pass. Read x_j+w_j only
                // for the strict lower triangle. Scale the final correction
                // once, after the undamped backward dependency is consumed.
#pragma omp parallel
                {
                    tasks.for_each(false, [&](const task &t, ptrdiff_t lev) { t.template sweep_lower<true,true>(lev, f, x, w); });
                    tasks.for_each(true, [&](const task &t, ptrdiff_t lev) { t.template sweep_upper<true,true>(lev, x, w, damping); });
                }
                return;
            }
#pragma omp parallel
            {
                tasks.for_each(false, [&](const task &t, ptrdiff_t lev) { t.template sweep_lower<true>(lev, f, x, w); });
                tasks.for_each(true,  [&](const task &t, ptrdiff_t lev) { t.template sweep_upper<true>(lev, x, w); });
            }
        }

        /// x = M^-1 x.
        template <class Vector>
        void solve(Vector &x) const {
#pragma omp parallel
            {
                tasks.for_each(false, [&](const task &t, ptrdiff_t lev) { t.template sweep_lower<false>(lev, x, x, x); });
                tasks.for_each(true,  [&](const task &t, ptrdiff_t lev) { t.template sweep_upper<false>(lev, x, x); });
            }
        }

        size_t bytes() const { return tasks.bytes(); }

    private:
        static const int max_lanes = simd_lanes<Rhs>::value;

        typedef interleaved_rows<Index, max_lanes> row_storage;
        typedef typename row_storage::group        group;
        typedef interleaved_values<Value, Index>   value_storage;

        struct task {
            row_storage   rows;
            value_storage L, U;
            backend::numa_vector<Value> a, D;

            // The rows with the same number of nonzeros in L are ordered by the
            // number of nonzeros in U.
            template <class Matrix, class Vector>
            task(const level_schedule &levels, int id, int ntasks,
                    const Matrix &L, const Vector &a, const Matrix &U, const Vector &D)
                : rows(levels, id, ntasks, [&](ptrdiff_t i) {
                        const ptrdiff_t l = L.ptr[i+1] - L.ptr[i];
                        const ptrdiff_t u = U.ptr[i+1] - U.ptr[i];
                        return l * 65536 + u;
                        }),
                  L(rows, L), U(rows, U)
            {
                interleave(rows, a, this->a);
                interleave(rows, D, this->D);
            }

            size_t bytes() const {
                return rows.bytes() + L.bytes() + U.bytes() + backend::bytes(a) + backend::bytes(D);
            }

            // sum += A * x for the rows of a step
            template <int lanes, class Sum, class Vector>
            static void multiply(const value_storage &A, ptrdiff_t step, const Vector &x, Sum *sum) {
                const Index *col = A.col.data();
                const Value *val = A.val.data();

                for(ptrdiff_t j = A.ptr[step], e = A.ptr[step + 1]; j < e; j += lanes) {
                    AMGCL_SIMD_LOOP
                    for(int i = 0; i < lanes; ++i)
                        sum[i] += val[j+i] * x[col[j+i]];
                }
            }

            template <bool relax, bool damped = false, class VectorF, class VectorX, class VectorW>
            void sweep_lower(ptrdiff_t lev, const VectorF &f, VectorX &x, VectorW &w) const {
                rows.for_each(lev, [&](const group &g, const Index *first) {
                    if (g.lanes == 1)
                        this->template sweep_lower<relax, damped, 1>(g, first, f, x, w);
                    else
                        this->template sweep_lower<relax, damped, max_lanes>(g, first, f, x, w);
                });
            }

            template <bool relax, bool damped = false, class VectorX, class VectorW>
            void sweep_upper(ptrdiff_t lev, VectorX &x, VectorW &w, scalar_type damping = scalar_type(1)) const {
                rows.for_each(lev, [&](const group &g, const Index *first) {
                    if (g.lanes == 1)
                        this->template sweep_upper<relax, damped, 1>(g, first, x, w, damping);
                    else
                        this->template sweep_upper<relax, damped, max_lanes>(g, first, x, w, damping);
                });
            }

            // w = (D^-1 + L)^-1 (f - A x), x += w with relax = true,
            // w = (D^-1 + L)^-1 f otherwise.
            template <bool relax, bool damped, int lanes, class VectorF, class VectorX, class VectorW>
            void sweep_lower(const group &g, const Index *first, const VectorF &f, VectorX &x, VectorW &w) const {
                typedef typename std::decay<decltype(x[0])>::type X;

                for(int s = 0; s < g.steps; ++s) {
                    const Value *dia = D.data() + g.slot + s * lanes;
                    const Value *mid = a.data() + g.slot + s * lanes;

                    Index row[lanes];
                    X sum[lanes], old[lanes], res[lanes];

                    AMGCL_SIMD_LOOP
                    for(int i = 0; i < lanes; ++i) {
                        row[i] = first[i] + s;
                        sum[i] = math::zero<X>();
                    }

                    // Some of the lanes may contain the same row, so nothing is
                    // written until everything is read.
                    if (relax) {
                        if (damped) {
                            for (auto j=L.ptr[g.step+s]; j<L.ptr[g.step+s+1]; j+=lanes) {
                                AMGCL_SIMD_LOOP
                                for(int i=0;i<lanes;++i) {
                                    const Index c=L.col[j+i];
                                    sum[i] += L.val[j+i]*(x[c]+w[c]);
                                }
                            }
                        } else multiply<lanes>(L, g.step + s, x, sum);
                        multiply<lanes>(U, g.step + s, x, sum);

                        AMGCL_SIMD_LOOP
                        for(int i = 0; i < lanes; ++i) {
                            old[i] = x[row[i]];
                            sum[i] += mid[i] * old[i];
                        }
                    } else {
                        multiply<lanes>(L, g.step + s, w, sum);
                    }

                    AMGCL_SIMD_LOOP
                    for(int i = 0; i < lanes; ++i)
                        res[i] = dia[i] * (f[row[i]] - sum[i]);

                    for(int i = 0; i < lanes; ++i) w[row[i]] = res[i];
                    if (relax && !damped)
                        for(int i = 0; i < lanes; ++i) x[row[i]] = old[i] + res[i];
                }
            }

            // w -= (D^-1 + U)^-1 U w, and the same change goes to x with
            // relax = true.
            template <bool relax, bool damped, int lanes, class VectorX, class VectorW>
            void sweep_upper(const group &g, const Index *first, VectorX &x, VectorW &w, scalar_type damping) const {
                typedef typename std::decay<decltype(x[0])>::type X;

                for(int s = g.steps; s-- > 0; ) {
                    const Value *dia = D.data() + g.slot + s * lanes;

                    Index row[lanes];
                    X sum[lanes], res[lanes];

                    AMGCL_SIMD_LOOP
                    for(int i = 0; i < lanes; ++i) {
                        row[i] = first[i] + s;
                        sum[i] = math::zero<X>();
                    }

                    multiply<lanes>(U, g.step + s, w, sum);

                    AMGCL_SIMD_LOOP
                    for(int i = 0; i < lanes; ++i) {
                        sum[i] = dia[i] * sum[i];
                        res[i] = w[row[i]] - sum[i];
                    }

                    for(int i = 0; i < lanes; ++i) w[row[i]] = res[i];

                    if (relax) {
                        AMGCL_SIMD_LOOP
                        for(int i = 0; i < lanes; ++i) {
                            // Eigen sum and difference expressions have distinct types.
                            if (damped) res[i] = x[row[i]] + damping*res[i];
                            else res[i] = x[row[i]] - sum[i];
                        }

                        for(int i = 0; i < lanes; ++i) x[row[i]] = res[i];
                    }
                }
            }
        };

        level_tasks<task> tasks;
};

} // namespace detail
} // namespace relaxation
} // namespace amgcl

#endif
