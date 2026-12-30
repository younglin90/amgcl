#ifndef AMGCL_DETAIL_TRIPLE_PRODUCT_HPP
#define AMGCL_DETAIL_TRIPLE_PRODUCT_HPP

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
 * \file   amgcl/detail/triple_product.hpp
 * \brief  Product of three sparse matrices without the intermediate matrix.
 */

#include <algorithm>
#include <memory>
#include <numeric>
#include <vector>

#ifdef _OPENMP
#  include <omp.h>
#endif

#include <amgcl/backend/interface.hpp>
#include <amgcl/value_type/interface.hpp>
#include <amgcl/detail/spgemm.hpp>

namespace amgcl {
namespace backend {

/// Consecutive rows of the product A * B.
/**
 * The rows are computed in order and are saved to a ring buffer. The memory of
 * the rows that are not needed any more is used again.
 *
 * The entries of a row are the same, and go in the same order, as in the result
 * of spgemm_saad().
 */
template <class AMatrix, class BMatrix>
class product_window {
    public:
        typedef typename backend::value_type<BMatrix>::type Val;
        typedef typename backend::col_type<BMatrix>::type   Col;

        struct row {
            const Col *col;
            const Val *val;
            ptrdiff_t  size;
        };

        /// At most max_rows rows are used at the same time, starting with first.
        product_window(const AMatrix &A, const BMatrix &B, ptrdiff_t first, ptrdiff_t max_rows)
            : A(A), B(B), marker(B.ncols, -1), first(first), last(first), head(0), size(0)
        {
            size_t n = 1;
            while(n < static_cast<size_t>(max_rows)) n *= 2;
            rows.resize(n);

            resize(max_rows * (1 + backend::nonzeros(A) / backend::rows(A)));
        }

        /// Forgets the rows before beg, and computes the rows up to end.
        void advance(ptrdiff_t beg, ptrdiff_t end) {
            first = std::max(first, beg);
            if (last < first) last = first;

            for(; last < end; ++last) {
                ptrdiff_t width = 0;
                for(ptrdiff_t j = A.ptr[last], e = A.ptr[last+1]; j < e; ++j) {
                    const ptrdiff_t c = A.col[j];
                    width += B.ptr[c+1] - B.ptr[c];
                }
                reserve(std::min<ptrdiff_t>(width, B.ncols));
                compute(last);
            }
        }

        /// Returns the row with the given number.
        row operator[](ptrdiff_t i) const {
            const extent &r = rows[i & (rows.size() - 1)];
            const ptrdiff_t k = r.beg & (size - 1);
            return row{col.get() + k, val.get() + k, r.end - r.beg};
        }

    private:
        struct extent {
            ptrdiff_t beg, end;
        };

        const AMatrix &A;
        const BMatrix &B;

        std::vector<ptrdiff_t> marker;
        std::vector<extent>    rows;

        ptrdiff_t first, last; // Range of the rows in the window.

        // Positions only grow. An entry is found in the buffer at the position
        // modulo size, which is a power of two.
        ptrdiff_t head, size;

        std::unique_ptr<Col[]> col;
        std::unique_ptr<Val[]> val;

        ptrdiff_t tail() const {
            return first < last ? rows[first & (rows.size() - 1)].beg : head;
        }

        // Makes sure that the next row fits into the buffer and does not cross
        // its end.
        void reserve(ptrdiff_t width) {
            for(;;) {
                ptrdiff_t h = head;
                if (width <= size) {
                    if ((h & (size - 1)) + width > size) h = (h | (size - 1)) + 1;
                    if (h + width - tail() <= size) {
                        head = h;
                        return;
                    }
                }
                resize(2 * std::max(size, width));
            }
        }

        void resize(ptrdiff_t required) {
            ptrdiff_t n = 1024;
            while(n < required) n *= 2;

            std::unique_ptr<Col[]> c(new Col[n]);
            std::unique_ptr<Val[]> v(new Val[n]);

            // The marker holds the old positions, continue after those.
            ptrdiff_t h = ((head + n - 1) / n) * n;

            for(ptrdiff_t i = first; i < last; ++i) {
                extent &r = rows[i & (rows.size() - 1)];
                const row old = (*this)[i];

                std::copy(old.col, old.col + old.size, c.get() + (h & (n - 1)));
                std::copy(old.val, old.val + old.size, v.get() + (h & (n - 1)));

                r.beg = h;
                r.end = h += old.size;
            }

            col.swap(c);
            val.swap(v);
            head = h;
            size = n;
        }

        void compute(ptrdiff_t i) {
            const ptrdiff_t k = head & (size - 1);
            row_accumulator<Col, Val> r(marker.data(), col.get() + k, val.get() + k, head, head);

            for(ptrdiff_t ja = A.ptr[i], ea = A.ptr[i+1]; ja < ea; ++ja) {
                const ptrdiff_t ca = A.col[ja];
                const Val       va = A.val[ja];

                for(ptrdiff_t jb = B.ptr[ca], eb = B.ptr[ca+1]; jb < eb; ++jb)
                    r.add(B.col[jb], va * B.val[jb]);
            }

            const extent e = {head, r.end()};
            rows[i & (rows.size() - 1)] = e;
            head = e.end;
        }
};

/// Computes C = R * A * P without saving the product A * P.
/**
 * Each thread only keeps the rows of A * P that are used by its next rows of C.
 * This needs little memory when the consecutive rows of R refer to the rows of
 * A that are close to each other.
 *
 * The result is the same as with two calls to spgemm_saad(). Returns false when
 * the rows are too far from each other. C is not changed in this case.
 *
 * finish(i, row) is called for each complete row of C, and may change the row.
 * Its entries are sorted after that when sort is set.
 */
template <class Matrix, class Finish>
bool triple_product(const Matrix &R, const Matrix &A, const Matrix &P, Matrix &C,
        const Finish &finish, bool sort)
{
    typedef typename backend::value_type<Matrix>::type Val;
    typedef typename backend::col_type<Matrix>::type   Col;

    typedef product_window<Matrix, Matrix> window;

    const ptrdiff_t n = R.nrows;
    const ptrdiff_t m = A.nrows;

    if (!n || !m) return false;

    // Same partitioning as in assemble_rows().
#ifdef _OPENMP
    const int nt = static_cast<int>(std::min<ptrdiff_t>(n, omp_get_max_threads()));
#else
    const int nt = 1;
#endif

    // The first of the rows of A that are used by the given row of R or by any
    // of the next ones in the same thread.
    std::unique_ptr<ptrdiff_t[]> first(new ptrdiff_t[n]);
    std::vector<ptrdiff_t> max_rows(nt, 0);

#pragma omp parallel for schedule(static,1) num_threads(nt)
    for(int t = 0; t < nt; ++t) {
        const ptrdiff_t beg = n * t / nt;
        const ptrdiff_t end = n * (t + 1) / nt;

        for(ptrdiff_t i = end - 1, f = m; i >= beg; --i) {
            for(ptrdiff_t j = R.ptr[i], e = R.ptr[i+1]; j < e; ++j)
                f = std::min<ptrdiff_t>(f, R.col[j]);
            first[i] = f;
        }

        ptrdiff_t last = first[beg];
        for(ptrdiff_t i = beg; i < end; ++i) {
            for(ptrdiff_t j = R.ptr[i], e = R.ptr[i+1]; j < e; ++j)
                last = std::max<ptrdiff_t>(last, R.col[j] + 1);
            max_rows[t] = std::max(max_rows[t], last - first[i]);
        }
    }

    // The buffers have to be smaller than the matrix they replace.
    if (std::accumulate(max_rows.begin(), max_rows.end(), ptrdiff_t(0)) > m / 2) return false;

    C.set_size(n, P.ncols);

    // The window of the range of rows [n * t / nt, end). A thread gets several
    // ranges when the team is smaller than requested, for example in a nested
    // parallel region.
    struct range {
        std::unique_ptr<window> rows;
        ptrdiff_t end;
        range() : end(0) {}
    };

    std::vector<range> ranges(nt);

    auto current = [&ranges]() -> range& {
#ifdef _OPENMP
        return ranges[omp_get_thread_num()];
#else
        return ranges[0];
#endif
    };

    assemble_rows(C,
            [&](ptrdiff_t i) {
                // This is called right before the row is computed.
                range &r = current();
                if (i >= r.end) {
                    int t = 0;
                    while(n * (t + 1) / nt <= i) ++t;

                    r.end = n * (t + 1) / nt;
                    r.rows.reset();
                    r.rows.reset(new window(A, P, first[i], max_rows[t]));
                }
                window &w = *r.rows;

                ptrdiff_t end = 0;
                for(ptrdiff_t j = R.ptr[i], e = R.ptr[i+1]; j < e; ++j)
                    end = std::max<ptrdiff_t>(end, R.col[j] + 1);

                w.advance(first[i], end);

                ptrdiff_t width = 0;
                for(ptrdiff_t j = R.ptr[i], e = R.ptr[i+1]; j < e; ++j)
                    width += w[R.col[j]].size;
                return width;
            },
            [&](ptrdiff_t i, row_accumulator<Col, Val> &c) {
                const window &w = *current().rows;

                for(ptrdiff_t j = R.ptr[i], e = R.ptr[i+1]; j < e; ++j) {
                    const Val v = R.val[j];
                    const typename window::row r = w[R.col[j]];

                    for(ptrdiff_t k = 0; k < r.size; ++k)
                        c.add(r.col[k], v * r.val[k]);
                }

                finish(i, c);
            }, sort);

    return true;
}

template <class Matrix>
bool triple_product(const Matrix &R, const Matrix &A, const Matrix &P, Matrix &C)
{
    typedef typename backend::value_type<Matrix>::type Val;
    typedef typename backend::col_type<Matrix>::type   Col;

    return triple_product(R, A, P, C, [](ptrdiff_t, row_accumulator<Col, Val>&) {}, false);
}

} // namespace backend
} // namespace amgcl

#endif
