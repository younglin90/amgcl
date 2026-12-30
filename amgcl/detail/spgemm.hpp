#ifndef AMGCL_DETAIL_SPGEMM_HPP
#define AMGCL_DETAIL_SPGEMM_HPP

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
 * \file   amgcl/detail/spgemm.hpp
 * \author Denis Demidov <dennis.demidov@gmail.com>
 * \brief  Sparse matrix-matrix product algorithms.
 *
 * This implements two algorithms.
 *
 * The first is an OpenMP-enabled modification of classic algorithm from Saad
 * [1]. It is used whenever number of OpenMP cores is 16 or less. The product
 * is computed in a single pass, see assemble_rows().
 *
 * The second is Row-merge algorithm from Rupp et al. [2]. The algorithm
 * requires less memory and shows much better scalability than classic one.
 * It is used when number of OpenMP cores is more than 16.
 *
 * [1] Saad, Yousef. Iterative methods for sparse linear systems. Siam, 2003.
 * [2] Rupp K, Rudolf F, Weinbub J, Morhammer A, Grasser T, Jungel A. Optimized
 *     Sparse Matrix-Matrix Multiplication for Multi-Core CPUs, GPUs, and Xeon
 *     Phi. Submitted
 */
#include <vector>
#include <memory>
#include <algorithm>
#ifdef _OPENMP
#include <omp.h>
#endif

#include <amgcl/backend/interface.hpp>
#include <amgcl/value_type/interface.hpp>
#include <amgcl/detail/sort_row.hpp>

namespace amgcl {
namespace backend {

//---------------------------------------------------------------------------
/// Accumulates a row of a sparse matrix.
/**
 * The row starts at the position row_beg, and the marker holds positions of
 * the columns that are already there. Positions only grow from one row to
 * another, so the marker does not have to be cleared between the rows.
 *
 * Whether a column is met for the first time is hard to predict unless the
 * matrix is very regular, so there is no branch for that.
 */
template <class Col, class Val>
class row_accumulator {
    public:
        row_accumulator(ptrdiff_t *marker, Col *col, Val *val, ptrdiff_t base, ptrdiff_t row_beg)
            : marker(marker), col(col), val(val), base(base),
              row_beg(row_beg), row_end(row_beg), zero(math::zero<Val>())
        {}

        template <class T>
        void add(ptrdiff_t c, const T &v) {
            const ptrdiff_t m = marker[c];
            const bool is_new = m < row_beg;
            const ptrdiff_t p = is_new ? row_end : m;
            const ptrdiff_t k = p - base;
            const Val *old = is_new ? &zero : val + k;

            marker[c] = p;
            col[k]    = static_cast<Col>(c);
            val[k]    = *old + v;
            row_end  += is_new;
        }

        ptrdiff_t end() const { return row_end; }

        /// Adds a column that is not in the row yet, and will not be added again.
        /** The marker is not used. Do not mix with the calls to add(). */
        void append(ptrdiff_t c, const Val &v) {
            col[row_end - base] = static_cast<Col>(c);
            val[row_end - base] = v;
            ++row_end;
        }

        ptrdiff_t  size() const { return row_end - row_beg; }
        const Col* cols() const { return col + (row_beg - base); }
        const Val* vals() const { return val + (row_beg - base); }

        /// Removes the entries k with keep(k) == false.
        /**
         * The removed values are added to the entry number `to`, which should
         * be kept. The order of the remaining entries is preserved.
         */
        template <class Keep>
        void lump(ptrdiff_t to, const Keep &keep) {
            Col *c = col + (row_beg - base);
            Val *v = val + (row_beg - base);

            const ptrdiff_t n = size();
            Val removed = zero;
            ptrdiff_t head = 0, target = 0;

            for(ptrdiff_t k = 0; k < n; ++k) {
                if (keep(k)) {
                    if (k == to) target = head;
                    marker[c[k]] = row_beg + head;
                    c[head] = c[k];
                    v[head] = v[k];
                    ++head;
                } else {
                    marker[c[k]] = -1;
                    removed += v[k];
                }
            }

            v[target] += removed;
            row_end = row_beg + head;
        }
    private:
        ptrdiff_t *marker;
        Col *col;
        Val *val;
        const ptrdiff_t base, row_beg;
        ptrdiff_t row_end;
        const Val zero;
};

/// Builds a sparse matrix in a single pass over its rows.
/**
 * width(i) is an upper bound for the number of entries that are added to the
 * i-th row, and fill(i, row) adds those with row.add(column, value). The size
 * of the matrix should already be set.
 *
 * The number of nonzeros is not known until all rows are ready, so each thread
 * keeps its rows in a list of memory blocks, which are released as soon as they
 * are copied to the matrix. allocate() is called in between, when the row
 * pointers are already set, and should provide the memory for the nonzeros.
 *
 * The marker is not created when mark is not set. In that case the entries
 * should be added with row.append(column, value).
 */
template <class Matrix, class RowWidth, class RowFill, class Allocate>
void assemble_rows(Matrix &C, const RowWidth &width, const RowFill &fill, bool sort,
        const Allocate &allocate, bool mark = true)
{
    typedef typename backend::value_type<Matrix>::type Val;
    typedef typename backend::col_type<Matrix>::type   Col;
    typedef typename backend::ptr_type<Matrix>::type   Ptr;

    struct block {
        std::unique_ptr<Col[]> col;
        std::unique_ptr<Val[]> val;
        ptrdiff_t size;
    };

    static const ptrdiff_t max_block = 1 << 16;

    const ptrdiff_t n = C.nrows;
    const ptrdiff_t m = C.ncols;

#ifdef _OPENMP
    const int nt = static_cast<int>(std::max<ptrdiff_t>(1, std::min<ptrdiff_t>(n, omp_get_max_threads())));
#else
    const int nt = 1;
#endif

    std::vector< std::vector<block> > blocks(nt);

    C.ptr[0] = 0;

#pragma omp parallel for schedule(static,1) num_threads(nt)
    for(int t = 0; t < nt; ++t) {
        const ptrdiff_t beg = n * t / nt;
        const ptrdiff_t end = n * (t + 1) / nt;

        std::vector<ptrdiff_t> marker(mark ? m : 0, -1);
        std::vector<block> &b = blocks[t];

        Col *col = 0;
        Val *val = 0;

        // Positions of the first entry of the current block, of the end of the
        // block, and of the first entry of the current row.
        ptrdiff_t base = 0, last = 0, head = 0;

        for(ptrdiff_t i = beg; i < end; ++i) {
            const ptrdiff_t w = std::min<ptrdiff_t>(m, width(i));

            if (head + w > last) {
                if (!b.empty()) b.back().size = head - base;

                // Matrices on the coarse levels do not need a full block.
                const ptrdiff_t size = std::max(w, std::min(max_block, w * (end - i)));

                b.emplace_back();
                b.back().col.reset(col = new Col[size]);
                b.back().val.reset(val = new Val[size]);

                base = head;
                last = head + size;
            }

            row_accumulator<Col, Val> row(marker.data(), col, val, base, head);
            fill(i, row);

            const ptrdiff_t nnz = row.end() - head;
            if (sort) amgcl::detail::sort_row(col + (head - base), val + (head - base), nnz);

            C.ptr[i + 1] = static_cast<Ptr>(nnz);
            head += nnz;
        }

        if (!b.empty()) b.back().size = head - base;
    }

    C.scan_row_sizes();
    allocate();

#pragma omp parallel for schedule(static,1) num_threads(nt)
    for(int t = 0; t < nt; ++t) {
        ptrdiff_t head = C.ptr[n * t / nt];

        for(block &b : blocks[t]) {
            std::copy(b.col.get(), b.col.get() + b.size, C.col + head);
            std::copy(b.val.get(), b.val.get() + b.size, C.val + head);
            head += b.size;

            b.col.reset();
            b.val.reset();
        }
    }
}

template <class Matrix, class RowWidth, class RowFill>
void assemble_rows(Matrix &C, const RowWidth &width, const RowFill &fill, bool sort = false, bool mark = true)
{
    assemble_rows(C, width, fill, sort, [&C]() { C.set_nonzeros(C.ptr[C.nrows]); }, mark);
}

//---------------------------------------------------------------------------
/// Matrix-matrix product.
/**
 * The size of C should already be set, and allocate() should provide the memory
 * for its nonzeros, see assemble_rows().
 */
template <class AMatrix, class BMatrix, class CMatrix, class Allocate>
void spgemm_saad(const AMatrix &A, const BMatrix &B, CMatrix &C, bool sort, const Allocate &allocate)
{
    typedef typename backend::value_type<CMatrix>::type Val;
    typedef ptrdiff_t Idx;

    assemble_rows(C,
            [&](Idx ia) {
                Idx w = 0;
                for(Idx ja = A.ptr[ia], ea = A.ptr[ia+1]; ja < ea; ++ja) {
                    const Idx ca = A.col[ja];
                    w += B.ptr[ca+1] - B.ptr[ca];
                }
                return w;
            },
            [&](Idx ia, row_accumulator<typename backend::col_type<CMatrix>::type, Val> &row) {
                for(Idx ja = A.ptr[ia], ea = A.ptr[ia+1]; ja < ea; ++ja) {
                    const Idx ca = A.col[ja];
                    const Val va = A.val[ja];

                    for(Idx jb = B.ptr[ca], eb = B.ptr[ca+1]; jb < eb; ++jb)
                        row.add(B.col[jb], va * B.val[jb]);
                }
            },
            sort, allocate);
}

template <class AMatrix, class BMatrix, class CMatrix>
void spgemm_saad(const AMatrix &A, const BMatrix &B, CMatrix &C, bool sort = true)
{
    C.set_size(A.nrows, B.ncols);
    spgemm_saad(A, B, C, sort, [&C]() { C.set_nonzeros(C.ptr[C.nrows]); });
}

/// Numeric part of the matrix-matrix product.
/**
 * Computes the values of C = A * B, where C already has the sparsity pattern of
 * the product. The order of the columns in the rows of C is not important.
 *
 * Returns false when the pattern of C differs from the pattern of the product.
 * The values of C are not usable in this case.
 */
template <class AMatrix, class BMatrix, class CMatrix>
bool spgemm_numeric(const AMatrix &A, const BMatrix &B, CMatrix &C)
{
    typedef typename backend::value_type<CMatrix>::type Val;
    typedef ptrdiff_t Idx;

    if (A.ncols != B.nrows || C.nrows != A.nrows || C.ncols != B.ncols) return false;

    int mismatch = 0;

#pragma omp parallel reduction(+:mismatch)
    {
        // Position p in the current row of C is stored as -(p + 2) until the
        // first contribution arrives, and as p after that. Anything else means
        // that the column does not belong to the row.
        std::vector<ptrdiff_t> marker(B.ncols, -1);

#pragma omp for
        for(Idx ia = 0; ia < static_cast<Idx>(A.nrows); ++ia) {
            if (mismatch) continue;

            const Idx row_beg = C.ptr[ia];
            const Idx row_end = C.ptr[ia+1];

            for(Idx j = row_beg; j < row_end; ++j)
                marker[C.col[j]] = -(j + 2);

            Idx row_width = 0;

            for(Idx ja = A.ptr[ia], ea = A.ptr[ia+1]; ja < ea && !mismatch; ++ja) {
                Idx ca = A.col[ja];
                Val va = A.val[ja];

                for(Idx jb = B.ptr[ca], eb = B.ptr[ca+1]; jb < eb; ++jb) {
                    Idx cb = B.col[jb];
                    Idx p  = marker[cb];

                    if (p < -1) {
                        p = -(p + 2);
                        marker[cb] = p;
                        C.val[p] = va * B.val[jb];
                        ++row_width;
                    } else if (p >= row_beg) {
                        C.val[p] += va * B.val[jb];
                    } else {
                        mismatch = 1;
                        break;
                    }
                }
            }

            if (row_width != row_end - row_beg) mismatch = 1;
        }
    }

    return mismatch == 0;
}

//---------------------------------------------------------------------------
template <bool need_out, class Idx>
Idx* merge_rows(
        const Idx *col1, const Idx *col1_end,
        const Idx *col2, const Idx *col2_end,
        Idx *col3
        )
{
    while(col1 != col1_end && col2 != col2_end) {
        Idx c1 = *col1;
        Idx c2 = *col2;

        if (c1 < c2) {
            if (need_out) *col3 = c1;
            ++col1;
        } else if (c1 == c2) {
            if (need_out) *col3 = c1;
            ++col1;
            ++col2;
        } else {
            if (need_out) *col3 = c2;
            ++col2;
        }
        ++col3;
    }

    if (need_out) {
        if (col1 < col1_end) {
            return std::copy(col1, col1_end, col3);
        } else if (col2 < col2_end) {
            return std::copy(col2, col2_end, col3);
        } else {
            return col3;
        }
    } else {
        return col3 + (col1_end - col1) + (col2_end - col2);
    }
}

template <class Idx, class Val>
Idx* merge_rows(
        const Val &alpha1, const Idx *col1, const Idx *col1_end, const Val *val1,
        const Val &alpha2, const Idx *col2, const Idx *col2_end, const Val *val2,
        Idx *col3, Val *val3
        )
{
    while(col1 != col1_end && col2 != col2_end) {
        Idx c1 = *col1;
        Idx c2 = *col2;

        if (c1 < c2) {
            ++col1;

            *col3 = c1;
            *val3 = alpha1 * (*val1++);
        } else if (c1 == c2) {
            ++col1;
            ++col2;

            *col3 = c1;
            *val3 = alpha1 * (*val1++) + alpha2 * (*val2++);
        } else {
            ++col2;

            *col3 = c2;
            *val3 = alpha2 * (*val2++);
        }

        ++col3;
        ++val3;
    }

    while(col1 < col1_end) {
        *col3++ = *col1++;
        *val3++ = alpha1 * (*val1++);
    }

    while(col2 < col2_end) {
        *col3++ = *col2++;
        *val3++ = alpha2 * (*val2++);
    }

    return col3;
}

template <class Col, class Ptr>
Ptr prod_row_width(
        const Col *acol, const Col *acol_end,
        const Ptr *bptr, const Col *bcol,
        Col *tmp_col1, Col *tmp_col2, Col *tmp_col3
        )
{
    const Col nrows = acol_end - acol;

    /* No rows to merge, nothing to do */
    if (nrows == 0) return 0;

    /* Single row, just copy it to output */
    if (nrows == 1) return bptr[*acol + 1] - bptr[*acol];

    /* Two rows, merge them */
    if (nrows == 2) {
        int a1 = acol[0];
        int a2 = acol[1];

        return merge_rows<false>(
                bcol + bptr[a1], bcol + bptr[a1+1],
                bcol + bptr[a2], bcol + bptr[a2+1],
                tmp_col1
                ) - tmp_col1;
    }

    /* Generic case (more than two rows).
     *
     * Merge rows by pairs, then merge the results together.
     * When merging two rows, the result is always wider (or equal).
     * Merging by pairs allows to work with short rows as often as possible.
     */
    // Merge first two.
    Col a1 = *acol++;
    Col a2 = *acol++;
    Col c_col1 = merge_rows<true>(
            bcol + bptr[a1], bcol + bptr[a1+1],
            bcol + bptr[a2], bcol + bptr[a2+1],
            tmp_col1
            ) - tmp_col1;

    // Go by pairs.
    while(acol + 1 < acol_end) {
        a1 = *acol++;
        a2 = *acol++;

        Col c_col2 = merge_rows<true>(
                bcol + bptr[a1], bcol + bptr[a1+1],
                bcol + bptr[a2], bcol + bptr[a2+1],
                tmp_col2
                ) - tmp_col2;

        if (acol == acol_end) {
            return merge_rows<false>(
                    tmp_col1, tmp_col1 + c_col1,
                    tmp_col2, tmp_col2 + c_col2,
                    tmp_col3
                    ) - tmp_col3;
        } else {
            c_col1 = merge_rows<true>(
                    tmp_col1, tmp_col1 + c_col1,
                    tmp_col2, tmp_col2 + c_col2,
                    tmp_col3
                    ) - tmp_col3;

            std::swap(tmp_col1, tmp_col3);
        }
    }

    // Merge the tail.
    a2 = *acol;
    return merge_rows<false>(
            tmp_col1, tmp_col1 + c_col1,
            bcol + bptr[a2], bcol + bptr[a2+1],
            tmp_col2
            ) - tmp_col2;
}

template <class Col, class Ptr, class Val>
void prod_row(
        const Col *acol, const Col *acol_end, const Val *aval,
        const Ptr *bptr, const Col *bcol, const Val *bval,
        Col *out_col, Val *out_val,
        Col *tm2_col, Val *tm2_val,
        Col *tm3_col, Val *tm3_val
        )
{
    const Col nrows = acol_end - acol;

    /* No rows to merge, nothing to do */
    if (nrows == 0) return;

    /* Single row, just copy it to output */
    if (nrows == 1) {
        Col ac = *acol;
        Val av = *aval;

        const Val *bv = bval + bptr[ac];
        const Col *bc = bcol + bptr[ac];
        const Col *be = bcol + bptr[ac+1];

        while(bc != be) {
            *out_col++ = *bc++;
            *out_val++ = av * (*bv++);
        }

        return;
    }

    /* Two rows, merge them */
    if (nrows == 2) {
        Col ac1 = acol[0];
        Col ac2 = acol[1];

        Val av1 = aval[0];
        Val av2 = aval[1];

        merge_rows(
                av1, bcol + bptr[ac1], bcol + bptr[ac1+1], bval + bptr[ac1],
                av2, bcol + bptr[ac2], bcol + bptr[ac2+1], bval + bptr[ac2],
                out_col, out_val
                );

        return;
    }

    /* Generic case (more than two rows).
     *
     * Merge rows by pairs, then merge the results together.
     * When merging two rows, the result is always wider (or equal).
     * Merging by pairs allows to work with short rows as often as possible.
     */
    // Merge first two.
    Col ac1 = *acol++;
    Col ac2 = *acol++;

    Val av1 = *aval++;
    Val av2 = *aval++;

    Col *tm1_col = out_col;
    Val *tm1_val = out_val;

    Col c_col1 = merge_rows(
            av1, bcol + bptr[ac1], bcol + bptr[ac1+1], bval + bptr[ac1],
            av2, bcol + bptr[ac2], bcol + bptr[ac2+1], bval + bptr[ac2],
            tm1_col, tm1_val
            ) - tm1_col;

    // Go by pairs.
    while(acol + 1 < acol_end) {
        ac1 = *acol++;
        ac2 = *acol++;

        av1 = *aval++;
        av2 = *aval++;

        Col c_col2 = merge_rows(
                av1, bcol + bptr[ac1], bcol + bptr[ac1+1], bval + bptr[ac1],
                av2, bcol + bptr[ac2], bcol + bptr[ac2+1], bval + bptr[ac2],
                tm2_col, tm2_val
                ) - tm2_col;

        c_col1 = merge_rows(
                math::identity<Val>(), tm1_col, tm1_col + c_col1, tm1_val,
                math::identity<Val>(), tm2_col, tm2_col + c_col2, tm2_val,
                tm3_col, tm3_val
                ) - tm3_col;

        std::swap(tm3_col, tm1_col);
        std::swap(tm3_val, tm1_val);
    }

    // Merge the tail if there is one.
    if (acol < acol_end) {
        ac2 = *acol++;
        av2 = *aval++;

        c_col1 = merge_rows(
                math::identity<Val>(), tm1_col, tm1_col + c_col1, tm1_val,
                av2, bcol + bptr[ac2], bcol + bptr[ac2+1], bval + bptr[ac2],
                tm3_col, tm3_val
                ) - tm3_col;

        std::swap(tm3_col, tm1_col);
        std::swap(tm3_val, tm1_val);
    }

    // If we are lucky, tm1 now points to out.
    // Otherwise, copy the results.
    if (tm1_col != out_col) {
        std::copy(tm1_col, tm1_col + c_col1, out_col);
        std::copy(tm1_val, tm1_val + c_col1, out_val);
    }
}

template <class AMatrix, class BMatrix, class CMatrix>
void spgemm_rmerge(const AMatrix &A, const BMatrix &B, CMatrix &C) {
    typedef typename backend::value_type<CMatrix>::type Val;
    typedef typename backend::col_type<CMatrix>::type Col;
    typedef ptrdiff_t Idx;

    Idx max_row_width = 0;

#pragma omp parallel
    {
        Idx my_max = 0;

#pragma omp for
        for(int i = 0; i < static_cast<Idx>(A.nrows); ++i) {
            Idx row_beg = A.ptr[i];
            Idx row_end = A.ptr[i+1];
            Idx row_width = 0;
            for(Idx j = row_beg; j < row_end; ++j) {
                Idx a_col = A.col[j];
                row_width += B.ptr[a_col + 1] - B.ptr[a_col];
            }
            my_max = std::max(my_max, row_width);
        }

#pragma omp critical
        max_row_width = std::max(max_row_width, my_max);
    }

#ifdef _OPENMP
    const int nthreads = omp_get_max_threads();
#else
    const int nthreads = 1;
#endif

    std::vector< std::vector<Col> > tmp_col(nthreads);
    std::vector< std::vector<Val> > tmp_val(nthreads);

    for(int i = 0; i < nthreads; ++i) {
        tmp_col[i].resize(3 * max_row_width);
        tmp_val[i].resize(2 * max_row_width);
    }

    C.set_size(A.nrows, B.ncols);
    C.ptr[0] = 0;


#pragma omp parallel
    {
#ifdef _OPENMP
        const int tid = omp_get_thread_num();
#else
        const int tid = 0;
#endif

        Col *t_col = &tmp_col[tid][0];

#pragma omp for
        for(Idx i = 0; i < static_cast<Idx>(A.nrows); ++i) {
            Idx row_beg = A.ptr[i];
            Idx row_end = A.ptr[i+1];

            C.ptr[i+1] = prod_row_width(
                    A.col + row_beg, A.col + row_end, B.ptr, B.col,
                    t_col, t_col + max_row_width, t_col + 2 * max_row_width
                    );
        }
    }

    C.set_nonzeros(C.scan_row_sizes());

#pragma omp parallel
    {
#ifdef _OPENMP
        const int tid = omp_get_thread_num();
#else
        const int tid = 0;
#endif

        Col *t_col = tmp_col[tid].data();
        Val *t_val = tmp_val[tid].data();

#pragma omp for
        for(Idx i = 0; i < static_cast<Idx>(A.nrows); ++i) {
            Idx row_beg = A.ptr[i];
            Idx row_end = A.ptr[i+1];

            prod_row(
                    A.col + row_beg, A.col + row_end, A.val + row_beg,
                    B.ptr, B.col, B.val,
                    C.col + C.ptr[i], C.val + C.ptr[i],
                    t_col, t_val, t_col + max_row_width, t_val + max_row_width
                    );
        }
    }
}

} // namespace backend
} // namespace amgcl

#endif
