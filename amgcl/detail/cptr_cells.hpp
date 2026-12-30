#ifndef AMGCL_DETAIL_CPTR_CELLS_HPP
#define AMGCL_DETAIL_CPTR_CELLS_HPP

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
 * \file   amgcl/detail/cptr_cells.hpp
 * \brief  Operations with the cells of a coupled system for the CPTR preconditioners.
 */

#include <algorithm>
#include <limits>
#include <memory>
#include <type_traits>
#include <vector>

#include <amgcl/backend/builtin.hpp>
#include <amgcl/detail/inverse.hpp>
#include <amgcl/util.hpp>
#include <amgcl/value_type/interface.hpp>

namespace amgcl {
namespace detail {

/// Cells of a coupled system with the elliptic unknowns first.
/**
 * \tparam V  Value type of the system matrix, either a scalar or a complete cell.
 * \tparam VE Value type of the reduced matrix, sets the number of the elliptic unknowns.
 * \tparam VT Scalar for the transfer operators.
 */
template <class V, class VE, class VT>
class cptr_cells {
    public:
        typedef typename backend::builtin<V>::matrix  build_matrix;
        typedef typename backend::builtin<VE>::matrix build_matrix_e;
        typedef typename backend::builtin<VT>::matrix build_matrix_t;
        typedef typename math::scalar_of<V>::type     scalar_type;

        int       B;    ///< Number of the unknowns in a cell,
        ptrdiff_t n;    ///< rows of the matrix,
        ptrdiff_t nc;   ///< cells.

        cptr_cells() : B(0), n(0), nc(0) {}

        cptr_cells(int block_size, size_t n, size_t active_rows)
            : B(block_size), n(n), nc(0)
        {
            precondition(valid(block_size, n, active_rows),
                    "CPTR: wrong block_size, or the number of active rows is not divisible by it");
            nc = (active_rows ? active_rows : n * b()) / B;
        }

        /// Checks the parameters.
        static bool valid(int B, size_t n, size_t active_rows) {
            const size_t active = active_rows ? active_rows : n * b();
            return B >= m() && B % b() == 0 && (b() == 1 || B == b())
                && active <= n * b() && active % B == 0;
        }

        /// Elliptic unknowns in a cell.
        static constexpr int m() { return math::static_rows<VE>::value; }

        /// Scalar rows in a value of the matrix.
        static constexpr int b() { return math::static_rows<V>::value; }

        /// Cells of the columns that have the same order as the rows.
        struct own_columns {
            ptrdiff_t s, nc;

            explicit own_columns(const cptr_cells &c) : s(c.B / b()), nc(c.nc) {}

            /// The cell, or -1 when the column does not belong to one.
            ptrdiff_t cell(ptrdiff_t col) const { return col / s < nc ? col / s : -1; }

            /// Position of the column in the cell.
            int position(ptrdiff_t col) const { return static_cast<int>(col % s); }
        };

        /// Rows [I, -D_es D_ss^-1] for each of the cells, D is the diagonal block.
        /** Clears the flag when D_ss is singular in some of the cells. */
        std::shared_ptr<build_matrix_t> weights(const build_matrix &K, bool &regular) const {
            const int m = this->m(), s = B - m;
            const own_columns own(*this);

            auto W = std::make_shared<build_matrix_t>();
            W->set_size(nc * m, n * b(), true);
            W->set_nonzeros(nc * m * (s + 1));
            W->ptr[0] = 0;

            ptrdiff_t bad = 0;

#pragma omp parallel reduction(+:bad)
            {
                std::vector<VT> d(B * B), a(s * s), t(s * s);
                std::vector<int> p(s);

#pragma omp for
                for(ptrdiff_t c = 0; c < nc; ++c) {
                    std::fill(d.begin(), d.end(), math::zero<VT>());
                    for_each(K, own, c, [&](int i, ptrdiff_t cc, int j, VT v) {
                            if (cc == c) d[i * B + j] += v; });

                    for(int i = 0; i < s; ++i)
                        for(int j = 0; j < s; ++j)
                            a[i * s + j] = d[(m + i) * B + m + j];

                    if (s) amgcl::detail::inverse(s, a.data(), t.data(), p.data());

                    for(int i = 0; i < m; ++i) {
                        ptrdiff_t head = (c * m + i) * (s + 1);
                        W->col[head] = c * B + i;
                        W->val[head] = math::identity<VT>();
                        ++head;
                        for(int j = 0; j < s; ++j, ++head) {
                            VT w = math::zero<VT>();
                            for(int k = 0; k < s; ++k)
                                w -= d[i * B + m + k] * a[k * s + j];
                            W->col[head] = c * B + m + j;
                            W->val[head] = w;
                            if (!(math::norm(w) < std::numeric_limits<scalar_type>::max())) ++bad;
                        }
                        W->ptr[c * m + i + 1] = head;
                    }
                }
            }

            regular = !bad;

            return W;
        }

        /// The elliptic columns of W K. The matrix may be a part of the system.
        /**
         * The columns object finds the cells of the columns of K, ncols is the
         * number of those cells.
         */
        template <class Columns>
        std::shared_ptr<build_matrix_e> reduced_matrix(
                const build_matrix &K, const build_matrix_t &W,
                const Columns &columns, ptrdiff_t ncols) const
        {
            const int m = this->m(), s = B - m;

            auto A = std::make_shared<build_matrix_e>();
            A->set_size(nc, ncols, true);

#pragma omp parallel
            {
                std::vector<ptrdiff_t> marker(ncols, -1);

#pragma omp for
                for(ptrdiff_t c = 0; c < nc; ++c) {
                    ptrdiff_t w = 0;
                    for_each(K, columns, c, [&](int, ptrdiff_t cc, int j, VT) {
                            if (j < m && marker[cc] != c) { marker[cc] = c; ++w; } });
                    A->ptr[c+1] = w;
                }
            }

            A->set_nonzeros(A->scan_row_sizes());

#pragma omp parallel
            {
                std::vector<ptrdiff_t> marker(ncols, -1);

#pragma omp for
                for(ptrdiff_t c = 0; c < nc; ++c) {
                    const ptrdiff_t beg = A->ptr[c];
                    ptrdiff_t head = beg;
                    const VT *w = W.val + W.ptr[c * m];

                    for_each(K, columns, c, [&](int i, ptrdiff_t cc, int j, VT v) {
                            if (j >= m) return;
                            if (marker[cc] < beg) {
                                marker[cc] = head;
                                A->col[head] = cc;
                                A->val[head] = math::zero<VE>();
                                ++head;
                            }
                            VE &a = A->val[marker[cc]];
                            if (i < m) {
                                ref(a, i, j, is_scalar_e()) += v;
                            } else {
                                for(int k = 0; k < m; ++k)
                                    ref(a, k, j, is_scalar_e()) += w[k * (s + 1) + 1 + i - m] * v;
                            }
                        });
                }
            }

            backend::sort_rows(*A);
            return A;
        }

        /// Copies the elliptic unknowns to the complete vector.
        std::shared_ptr<build_matrix_t> interpolation() const {
            const int m = this->m();
            const ptrdiff_t N = n * b();

            auto P = std::make_shared<build_matrix_t>();
            P->set_size(N, nc * m, true);
            P->set_nonzeros(nc * m);
            P->ptr[0] = 0;

#pragma omp parallel for
            for(ptrdiff_t i = 0; i < N; ++i)
                P->ptr[i+1] = i / B < nc ? i / B * m + std::min<ptrdiff_t>(i % B + 1, m) : nc * m;

#pragma omp parallel for
            for(ptrdiff_t i = 0; i < nc * m; ++i) {
                P->col[i] = i;
                P->val[i] = math::identity<VT>();
            }

            return P;
        }

    private:
        typedef std::integral_constant<bool, math::static_rows<V>::value == 1>  is_scalar;
        typedef std::integral_constant<bool, math::static_rows<VE>::value == 1> is_scalar_e;

        static VT get(const V &v, int, int, std::true_type) { return v; }

        template <class T>
        static VT get(const T &v, int i, int j, std::false_type) { return v(i, j); }

        static VT& ref(VE &v, int, int, std::true_type) { return v; }

        template <class T>
        static VT& ref(T &v, int i, int j, std::false_type) { return v(i, j); }

        // Calls f(i, c, j, v) for the elements of a cell: i is the row and j is
        // the column in the cell c.
        template <class Columns, class F>
        void for_each(const build_matrix &K, const Columns &columns, ptrdiff_t cell, F &&f) const {
            const int b = this->b();
            const int s = B / b;
            for(int r = 0; r < s; ++r) {
                for(ptrdiff_t k = K.ptr[cell * s + r], e = K.ptr[cell * s + r + 1]; k < e; ++k) {
                    const ptrdiff_t c = columns.cell(K.col[k]);
                    if (c < 0) continue;
                    const int j = columns.position(K.col[k]) * b;
                    for(int bi = 0; bi < b; ++bi)
                        for(int bj = 0; bj < b; ++bj)
                            f(r * b + bi, c, j + bj, get(K.val[k], bi, bj, is_scalar()));
                }
            }
        }
};

} // namespace detail
} // namespace amgcl

#endif
