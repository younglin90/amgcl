#ifndef AMGCL_COARSENING_DETAIL_SMALL_ROW_HPP
#define AMGCL_COARSENING_DETAIL_SMALL_ROW_HPP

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
 * \file   amgcl/coarsening/detail/small_row.hpp
 * \brief  Accumulation and sorting of short matrix rows without branches.
 */

#include <algorithm>
#include <cstddef>
#include <memory>
#include <vector>

#ifdef _OPENMP
#  include <omp.h>
#endif

#include <amgcl/value_type/interface.hpp>
#include <amgcl/detail/spgemm.hpp>

namespace amgcl {
namespace coarsening {
namespace detail {

/// An object for each thread, created by its first use.
template <class T>
class per_thread {
    public:
#ifdef _OPENMP
        per_thread() : obj(omp_get_max_threads()) {}
#else
        per_thread() : obj(1) {}
#endif

        template <class... Arg>
        T& get(const Arg&... arg) {
#ifdef _OPENMP
            std::unique_ptr<T> &p = obj[omp_get_thread_num()];
#else
            std::unique_ptr<T> &p = obj[0];
#endif
            if (!p) p.reset(new T(arg...));
            return *p;
        }
    private:
        std::vector< std::unique_ptr<T> > obj;
};

/// Matrix row under construction.
/**
 * The order of the columns is hard to predict, and so is whether a column is
 * already in the row. A mispredicted branch costs more than the rest of the
 * work here, so there are no branches for that.
 */
template <class Val>
class small_row {
    public:
        typedef typename math::scalar_of<Val>::type Scalar;

        /// The columns are in the range [0, ncols).
        explicit small_row(ptrdiff_t ncols) : place(ncols, 0), n(0), known(0) {}

        /// Starts a new row with at most w entries, counting the repeated ones.
        void start(ptrdiff_t w) {
            n = 0;
            known = 0;
            if (static_cast<ptrdiff_t>(col.size()) < w + 2) {
                col.resize(2 * w + 2);
                val.resize(2 * w + 2);
                rank.resize(2 * w + 2);
            }
            val[1] = math::zero<Val>();
        }

        /// The row will have the columns c[0..m) first, in this order.
        /** Follows start(), where w should include these columns. */
        template <class Col>
        void expect(const Col *c, ptrdiff_t m) {
            for(ptrdiff_t k = 0; k < m; ++k) {
                col[k + 1] = static_cast<int>(c[k]);
                val[k + 1] = math::zero<Val>();
                place[c[k]] = static_cast<int>(k + 1);
            }
            val[m + 1] = math::zero<Val>();
            n = known = static_cast<int>(m);
        }

        /// Adds alpha * v[j] to the column map[c[j]], unless that is negative.
        template <class Col, class T>
        void add(const Val &alpha, const Col *c, const T *v, ptrdiff_t m, const int *map) {
            int *const pl = place.data();
            int *const co = col.data();
            Val *const va = val.data();
            int k = n;

            for(ptrdiff_t j = 0; j < m; ++j) {
                const int cj = map[c[j]];
                if (cj < 0) continue;

                // The places start with one, the next one always holds a zero.
                int p = pl[cj];
                k += !p;
                p = p ? p : k;
                pl[cj] = p;
                co[p] = cj;
                va[p] += alpha * v[j];
                va[k + 1] = math::zero<Val>();
            }

            n = k;
        }

        /// Completes the row.
        /**
         * The off-diagonal entries of the row i that are small in comparison
         * with the largest one are lumped to the diagonal, see lump_small().
         * The rest is written to the row of the matrix in the sorted order.
         */
        template <class Row>
        void finish(ptrdiff_t i, float tol, Row &row) {
            for(int k = 1; k <= n; ++k) place[col[k]] = 0;

            if (tol > 0) lump(i, tol);
            write(col.data() + 1, val.data() + 1, n, rank.data(), row);
        }

        /// Completes the row with the expected columns.
        /**
         * The entries in other columns are lumped to the diagonal. Returns false
         * when any of these is larger than tol in comparison with the largest
         * entry of the row, or when there is no diagonal.
         */
        bool finish_expected(ptrdiff_t i, Scalar tol, Val *v) {
            for(int k = 1; k <= n; ++k) place[col[k]] = 0;

            std::copy_n(val.data() + 1, known, v);
            if (n == known) return true;

            int dia = -1;
            Scalar top = 0, extra = 0;
            for(int k = 1; k <= known; ++k) {
                dia = col[k] == i ? k - 1 : dia;
                top = std::max<Scalar>(top, math::norm(val[k]));
            }
            if (dia < 0) return false;

            for(int k = known + 1; k <= n; ++k) {
                extra = std::max<Scalar>(extra, math::norm(val[k]));
                v[dia] += val[k];
            }
            return extra <= tol * std::max(top, extra);
        }

        /// Appends the unsorted entries with distinct columns to the row.
        template <class Row>
        static void write(const int *c, const Val *v, int n, int *rank, Row &row) {
            // Quadratic, but vectorized. The matrices usually have shorter rows.
            for(int k = 0; k < n; ++k) {
                const int ck = c[k];
                int r = 0;
                for(int j = 0; j < n; ++j) r += c[j] < ck;
                rank[r] = k;
            }
            for(int k = 0; k < n; ++k) row.append(c[rank[k]], v[rank[k]]);
        }
    private:
        std::vector<int> place, col, rank;
        std::vector<Val> val;
        int n, known;

        void lump(ptrdiff_t i, float tol) {
            int dia = 0;
            Scalar top = 0;
            for(int k = 1; k <= n; ++k) {
                dia = col[k] == i ? k : dia;
                top = std::max<Scalar>(top, math::norm(val[k]));
            }
            if (!dia) return;

            const Scalar eps = static_cast<Scalar>(tol) * top;

            Val removed = math::zero<Val>();
            int head = 0, target = 0;
            for(int k = 1; k <= n; ++k) {
                const Val v = val[k];
                const bool keep = k == dia || !(math::norm(v) < eps);
                if (!keep) removed += v;
                head  += keep;
                target = k == dia ? head : target;
                // Overwritten by the next entry unless this one is kept.
                if (keep) { col[head] = col[k]; val[head] = v; }
            }
            val[target] += removed;
            n = head;
        }
};

} // namespace detail
} // namespace coarsening
} // namespace amgcl

#endif
