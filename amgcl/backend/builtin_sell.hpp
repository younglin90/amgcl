#ifndef AMGCL_BACKEND_BUILTIN_SELL_HPP
#define AMGCL_BACKEND_BUILTIN_SELL_HPP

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
 * \file   amgcl/backend/builtin_sell.hpp
 * \brief  Builtin backend that stores the matrices in the sliced ELLPACK format.
 */

#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>
#include <new>
#include <string>
#include <type_traits>

#ifdef _OPENMP
#  include <omp.h>
#endif

#include <amgcl/util.hpp>
#include <amgcl/backend/builtin.hpp>
#include <amgcl/backend/fused.hpp>
#include <amgcl/backend/detail/mixing.hpp>
#include <amgcl/backend/detail/sell_simd.hpp>
#include <amgcl/value_type/interface.hpp>
#include <amgcl/value_type/static_matrix.hpp>

namespace amgcl {
namespace backend {

namespace detail {

/// How the values of a matrix are stored in the SELL format.
/**
 * The elements of block values are stored separately, so that the same element
 * from several rows goes to a single vector register. The value types that are
 * not known here are stored as is.
 */
template <class V>
struct sell_value {
    static const int dim = 1; // Block size

    typedef V element;

    template <class S>
    static V load(const S *p, ptrdiff_t) { return static_cast<V>(*p); }

    template <class S>
    static void store(const V &v, S *p, ptrdiff_t) { *p = static_cast<S>(v); }
};

template <class T, int N>
struct sell_value< static_matrix<T, N, N> > {
    static const int dim = N;

    typedef T element;

    template <class S>
    static static_matrix<T, N, N> load(const S *p, ptrdiff_t stride) {
        static_matrix<T, N, N> v;
        for(int i = 0; i < N * N; ++i) v(i) = static_cast<T>(p[i * stride]);
        return v;
    }

    template <class S>
    static void store(const static_matrix<T, N, N> &v, S *p, ptrdiff_t stride) {
        for(int i = 0; i < N * N; ++i) p[i * stride] = static_cast<S>(v(i));
    }
};

/// Uninitialized array aligned to the size of a cache line.
template <class T>
class sell_array {
    public:
        sell_array() : raw(0), ptr(0), n(0) {}

        ~sell_array() { release(); }

        sell_array(const sell_array&) = delete;
        sell_array& operator=(const sell_array&) = delete;

        void allocate(size_t size) {
            static_assert(std::is_trivially_destructible<T>::value, "Unsupported value type");

            release();
            n = size;
            if (!n) return;

            raw = ::operator new(n * sizeof(T) + alignment);
            ptr = reinterpret_cast<T*>(
                    (reinterpret_cast<uintptr_t>(raw) + alignment) / alignment * alignment);
        }

        const T* data() const { return ptr; }
              T* data()       { return ptr; }

        size_t bytes() const { return n * sizeof(T); }

    private:
        static const size_t alignment = 64;

        void  *raw;
        T     *ptr;
        size_t n;

        void release() {
            ::operator delete(raw);
            raw = 0; ptr = 0; n = 0;
        }
};

} // namespace detail

/// Sparse matrix in the sliced ELLPACK (SELL-C) format.
/**
 * The rows are split into chunks of C consecutive rows. The nonzeros of a
 * chunk are stored column-wise: first the first nonzero from each of the rows,
 * then the second one, and so on. Shorter rows are padded with zeros. A vector
 * register then holds the values from different rows, and the product with a
 * chunk needs no horizontal operations. The nonzeros of a row are added in the
 * same order as with the CRS format.
 *
 * The columns next to each other in a chunk are usually close, so only the
 * first (smallest) one is stored for each group of C, together with the 16-bit
 * distances to it. Chunks where those do not fit into 16 bits use 32-bit column
 * numbers. Chunks where the padding would take too much are stored by rows.
 *
 * With a regular mesh the columns next to each other in a chunk are often
 * consecutive. The groups are then the diagonals of the chunk, with zeros for the
 * rows that do not have some of them. This needs one column per group, and the
 * elements of the vector are loaded and not gathered. This is used when it takes
 * less memory.
 *
 * \param V Value type. Products with scalars and static matrices are vectorized.
 * \param S Type used to store the values, or the elements of the block values.
 *          May be set to amgcl::backend::bfloat16 when V has the elements of
 *          type float or double.
 */
template <typename V, typename S = typename detail::sell_value<V>::element>
struct sell {
    typedef V       value_type;
    typedef V       val_type;
    typedef int32_t col_type;
    typedef S       storage_type;

    typedef detail::sell_value<V>          storage;
    typedef typename storage::element      element_type;

    /// Block size of the value type.
    static const int dim = storage::dim;

    /// Rows in a chunk: the same number of the vector elements fills a cache line.
    static const int chunk = sizeof(element_type) > 16 ? 4 : 64 / sizeof(element_type);

    /// A chunk is stored by rows when it would take more than fill_limit slots per 100 nonzeros.
    static const int fill_limit = 300;

    size_t nrows, ncols, nnz, nchunks;

    detail::sell_array<detail::sell_chunk> chunks;
    detail::sell_array<int32_t>            len; ///< Number of nonzeros in each row.
    detail::sell_array<uint16_t>           col; ///< Column numbers, see detail::sell_layout.
    detail::sell_array<storage_type>       val;

    /// Copies any matrix that supports row_nonzeros() and iteration over the rows.
    template <class Matrix>
    explicit sell(const Matrix &A)
        : nrows(backend::rows(A)), ncols(backend::cols(A)), nnz(0),
          nchunks((nrows + chunk - 1) / chunk)
    {
        precondition(ncols * dim <= static_cast<size_t>(std::numeric_limits<col_type>::max()),
                "The matrix has too many columns for the SELL format");

        const ptrdiff_t n = static_cast<ptrdiff_t>(nchunks);

        chunks.allocate(nchunks + 1);
        len.allocate(nrows);

        ptrdiff_t total = 0;
#pragma omp parallel reduction(+:total)
        {
            std::vector<col_type> cmin, cmax, diag;

#pragma omp for schedule(static)
            for(ptrdiff_t c = 0; c < n; ++c)
                total += init_chunk(A, c, cmin, cmax, diag);
        }
        nnz = total;

        ptrdiff_t val_size = 0, col_size = 0;
        for(size_t c = 0; c < nchunks; ++c) {
            detail::sell_chunk &h = chunks.data()[c];
            const ptrdiff_t v = h.val, k = h.col;
            h.val = val_size; val_size += v;
            h.col = col_size; col_size += k;
        }
        const detail::sell_chunk end = {val_size, col_size, 0, detail::sell_short};
        chunks.data()[nchunks] = end;

        col.allocate(col_size);
        val.allocate(val_size);

        // The memory is touched here for the first time by the same threads
        // that use it in the matrix-vector products.
#pragma omp parallel
        {
            std::vector<col_type> diag;

#pragma omp for schedule(static)
            for(ptrdiff_t c = 0; c < n; ++c) fill_chunk(A, c, diag);
        }
    }

    /// Replaces the values with those of a matrix with the same sparsity pattern.
    /**
     * The nonzeros should also go in the same order. Returns false when that is
     * not so, and the values are not usable then. This is several times
     * cheaper than a new copy.
     */
    template <class Matrix>
    bool update(const Matrix &A) {
        if (backend::rows(A) != nrows || backend::cols(A) != ncols) return false;

        const ptrdiff_t n = static_cast<ptrdiff_t>(nchunks);
        int mismatch = 0;

#pragma omp parallel for schedule(static) reduction(+:mismatch)
        for(ptrdiff_t c = 0; c < n; ++c)
            if (!mismatch && !update_chunk(A, c)) mismatch = 1;

        return mismatch == 0;
    }

    /// The end of the range of rows in the given chunk.
    ptrdiff_t row_end(ptrdiff_t c) const {
        return std::min<ptrdiff_t>((c + 1) * chunk, nrows);
    }

    class row_iterator {
        public:
            // When base is set, it points to the first column of each group,
            // and col points to the 16-bit distances. Otherwise col points to
            // the 32-bit columns.
            row_iterator(const uint16_t *col, const uint16_t *base, const storage_type *val,
                    int32_t n, bool by_rows)
                : m_col(col), m_base(base), m_mask(0), m_val(val), m_left(n), m_stride(by_rows ? 1 : chunk), m_row(0) {}

            // The row number r of a chunk stored by diagonals.
            row_iterator(const uint16_t *base, const uint16_t *mask, const storage_type *val, int32_t n, int32_t r)
                : m_col(0), m_base(base), m_mask(mask), m_val(val), m_left(n), m_stride(chunk), m_row(r)
            {
                if (m_left) skip();
            }

            operator bool() const { return m_left > 0; }

            row_iterator& operator++() {
                if (m_mask) {
                    if (--m_left) {
                        next();
                        skip();
                    }
                    return *this;
                }

                if (m_base) {
                    m_col  += m_stride;
                    m_base += 2;
                } else {
                    m_col  += 2 * m_stride;
                }
                m_val += m_stride * dim * dim;
                --m_left;
                return *this;
            }

            col_type col() const {
                if (m_mask) return detail::sell_int32(m_base) + m_row;
                return m_base ? detail::sell_int32(m_base) + *m_col : detail::sell_int32(m_col);
            }

            val_type value() const { return storage::load(m_val, m_stride); }

        private:
            const uint16_t     *m_col;
            const uint16_t     *m_base;
            const uint16_t     *m_mask;
            const storage_type *m_val;
            int32_t             m_left;
            ptrdiff_t           m_stride;
            int32_t             m_row;

            void next() {
                ++m_mask;
                m_base += 2;
                m_val  += m_stride * dim * dim;
            }

            // Go to the next diagonal with a nonzero in this row.
            void skip() { while(!(*m_mask >> m_row & 1)) next(); }
    };

    row_iterator row_begin(size_t row) const {
        const size_t c = row / chunk;
        const detail::sell_chunk &h = chunks.data()[c];

        const uint16_t     *pc = col.data() + h.col;
        const storage_type *pv = val.data() + h.val;

        const int32_t w = len.data()[row];

        if (h.layout == detail::sell_by_rows) {
            size_t skip = 0;
            for(size_t k = c * chunk; k < row; ++k) skip += len.data()[k];
            return row_iterator(pc + 2 * skip, 0, pv + skip * dim * dim, w, true);
        }

        const size_t shift = row - c * chunk;

        if (h.layout == detail::sell_diagonal)
            return row_iterator(pc, pc + 2 * static_cast<ptrdiff_t>(h.width), pv + shift, w,
                    static_cast<int32_t>(shift));

        if (h.layout == detail::sell_long)
            return row_iterator(pc + 2 * shift, 0, pv + shift, w, false);

        return row_iterator(pc + 2 * static_cast<ptrdiff_t>(h.width) + shift, pc, pv + shift, w, false);
    }

    size_t rows()     const { return nrows; }
    size_t cols()     const { return ncols; }
    size_t nonzeros() const { return nnz; }

    size_t row_nonzeros(size_t row) const { return len.data()[row]; }

    size_t bytes() const {
        return chunks.bytes() + len.bytes() + col.bytes() + val.bytes();
    }

    private:
        // The smallest column in the group of nonzeros with the number j.
        static int32_t first(const uint16_t *pc, ptrdiff_t j, bool is_long) {
            return detail::sell_int32(pc + 2 * j * (is_long ? chunk : 1));
        }

        static void set_first(uint16_t *pc, ptrdiff_t j, bool is_long, int32_t k) {
            detail::sell_int32(pc + 2 * j * (is_long ? chunk : 1), k);
        }

        // The column of the nonzero number j in the row number r.
        static void set_column(uint16_t *pc, ptrdiff_t width, ptrdiff_t j, ptrdiff_t r, bool is_long, int32_t k) {
            if (is_long)
                detail::sell_int32(pc + 2 * (j * chunk + r), k);
            else
                pc[2 * width + j * chunk + r] = static_cast<uint16_t>(k - first(pc, j, false));
        }

        // Finds the diagonals of a chunk, that is the columns they have in its
        // first row. Returns false when these should not be used, or when there
        // are more than the given number of those.
        template <class Matrix>
        bool find_diagonals(const Matrix &A, ptrdiff_t c, size_t limit, std::vector<col_type> &diag) const {
            diag.clear();

            for(ptrdiff_t i = c * chunk, e = row_end(c), r = 0; i < e; ++i, ++r) {
                size_t j = 0;
                for(auto a = backend::row_begin(A, i); a; ++a, ++j) {
                    const col_type k = static_cast<col_type>(static_cast<ptrdiff_t>(a.col()) - r);

                    // The order of the nonzeros in a row should not change.
                    if (j && k < diag[j-1]) return false;

                    while(j < diag.size() && diag[j] < k) ++j;
                    if (j < diag.size() && diag[j] == k) continue;
                    if (diag.size() == limit) return false;
                    diag.insert(diag.begin() + j, k);
                }
            }

            // The whole diagonal is read from the vector.
            return !diag.empty() && diag.front() >= 0 &&
                static_cast<size_t>(diag.back()) + chunk <= ncols;
        }

        // Chooses the layout, and saves the size of the chunk instead of its
        // position. Returns the number of nonzeros.
        template <class Matrix>
        ptrdiff_t init_chunk(const Matrix &A, ptrdiff_t c,
                std::vector<col_type> &cmin, std::vector<col_type> &cmax, std::vector<col_type> &diag)
        {
            ptrdiff_t sum = 0;
            int32_t   max = 0;

            for(ptrdiff_t i = c * chunk, e = row_end(c); i < e; ++i) {
                const int32_t w = static_cast<int32_t>(backend::row_nonzeros(A, i));
                len.data()[i] = w;
                sum += w;
                max = std::max(max, w);
            }

            const ptrdiff_t slots = static_cast<ptrdiff_t>(max) * chunk;

            detail::sell_chunk &h = chunks.data()[c];
            h.width = max;

            if (slots * 100 > sum * fill_limit) {
                h.layout = detail::sell_by_rows;
                h.val    = sum * dim * dim;
                h.col    = 2 * sum;
                return sum;
            }

            // The most diagonals that do not take more memory than 16-bit distances.
            const size_t values = chunk * dim * dim * sizeof(storage_type);
            const size_t limit  = max * (4 + 2 * chunk + values) / (6 + values);

            if (chunk <= 16 && find_diagonals(A, c, limit, diag)) {
                h.layout = detail::sell_diagonal;
                h.width  = static_cast<int32_t>(diag.size());
                h.val    = static_cast<ptrdiff_t>(diag.size()) * chunk * dim * dim;
                h.col    = 3 * diag.size();
                return sum;
            }

            cmin.assign(max, std::numeric_limits<col_type>::max());
            cmax.assign(max, 0);

            for(ptrdiff_t i = c * chunk, e = row_end(c); i < e; ++i) {
                int32_t j = 0;
                for(auto a = backend::row_begin(A, i); a; ++a, ++j) {
                    const col_type k = static_cast<col_type>(a.col());
                    cmin[j] = std::min(cmin[j], k);
                    cmax[j] = std::max(cmax[j], k);
                }
            }

            h.layout = detail::sell_short;
            for(int32_t j = 0; j < max; ++j) {
                if (cmax[j] - cmin[j] > std::numeric_limits<uint16_t>::max()) {
                    h.layout = detail::sell_long;
                    break;
                }
            }

            h.val = slots * dim * dim;
            h.col = h.layout == detail::sell_long ? 2 * slots : 2 * max + slots;

            return sum;
        }

        // The padding is already there.
        template <class Matrix>
        bool update_chunk(const Matrix &A, ptrdiff_t c) {
            const detail::sell_chunk &h = chunks.data()[c];

            const uint16_t *pc = col.data() + h.col;
            storage_type   *pv = val.data() + h.val;

            const ptrdiff_t step = chunk * dim * dim, width = h.width;

            for(ptrdiff_t i = c * chunk, e = row_end(c), r = 0; i < e; ++i, ++r) {
                const ptrdiff_t w = len.data()[i];
                ptrdiff_t j = 0; // the number of nonzeros
                auto a = backend::row_begin(A, i);

                switch (h.layout) {
                    case detail::sell_by_rows:
                        for(; a && j < w; ++a, ++j, pc += 2, pv += dim * dim) {
                            if (detail::sell_int32(pc) != static_cast<int32_t>(a.col())) return false;
                            storage::store(a.value(), pv, 1);
                        }
                        break;
                    case detail::sell_diagonal:
                        {
                            const uint16_t *mask = pc + 2 * width;
                            for(ptrdiff_t d = 0; a && j < w; ++a, ++j, ++d) {
                                while(!(mask[d] >> r & 1)) ++d;
                                if (detail::sell_int32(pc + 2 * d) + r != static_cast<ptrdiff_t>(a.col())) return false;
                                storage::store(a.value(), pv + d * step + r, chunk);
                            }
                        }
                        break;
                    case detail::sell_long:
                        for(; a && j < w; ++a, ++j) {
                            if (detail::sell_int32(pc + 2 * (j * chunk + r)) != static_cast<int32_t>(a.col())) return false;
                            storage::store(a.value(), pv + j * step + r, chunk);
                        }
                        break;
                    default:
                        for(; a && j < w; ++a, ++j) {
                            if (first(pc, j, false) + static_cast<int32_t>(pc[2 * width + j * chunk + r]) != static_cast<int32_t>(a.col()))
                                return false;
                            storage::store(a.value(), pv + j * step + r, chunk);
                        }
                }

                if (a || j != w) return false;
            }

            return true;
        }

        template <class Matrix>
        void fill_chunk(const Matrix &A, ptrdiff_t c, std::vector<col_type> &diag) {
            const detail::sell_chunk &h = chunks.data()[c];

            uint16_t     *pc = col.data() + h.col;
            storage_type *pv = val.data() + h.val;

            const ptrdiff_t beg = c * chunk, end = row_end(c);

            if (h.layout == detail::sell_by_rows) {
                for(ptrdiff_t i = beg; i < end; ++i) {
                    for(auto a = backend::row_begin(A, i); a; ++a, pc += 2, pv += dim * dim) {
                        detail::sell_int32(pc, static_cast<int32_t>(a.col()));
                        storage::store(a.value(), pv, 1);
                    }
                }
                return;
            }

            if (h.layout == detail::sell_diagonal) {
                find_diagonals(A, c, h.width, diag);

                uint16_t *mask = pc + 2 * diag.size();
                for(size_t j = 0; j < diag.size(); ++j) {
                    detail::sell_int32(pc + 2 * j, diag[j]);
                    mask[j] = 0;
                }

                for(ptrdiff_t r = 0; r < chunk; ++r) {
                    size_t j = 0;
                    if (beg + r < end) {
                        for(auto a = backend::row_begin(A, beg + r); a; ++a, ++j) {
                            for(; diag[j] + r != static_cast<ptrdiff_t>(a.col()); ++j)
                                storage::store(math::zero<V>(), pv + j * chunk * dim * dim + r, chunk);
                            storage::store(a.value(), pv + j * chunk * dim * dim + r, chunk);
                            mask[j] |= static_cast<uint16_t>(1u << r);
                        }
                    }
                    for(; j < diag.size(); ++j)
                        storage::store(math::zero<V>(), pv + j * chunk * dim * dim + r, chunk);
                }
                return;
            }

            // Find the smallest column in each group, the padding refers to it.
            // In the long layout it is kept in place of the column from the
            // first row, which is why that row goes last below.
            const bool is_long = h.layout == detail::sell_long;

            for(int32_t j = 0; j < h.width; ++j)
                set_first(pc, j, is_long, std::numeric_limits<col_type>::max());

            for(ptrdiff_t i = beg; i < end; ++i) {
                int32_t j = 0;
                for(auto a = backend::row_begin(A, i); a; ++a, ++j) {
                    const col_type k = static_cast<col_type>(a.col());
                    if (k < first(pc, j, is_long)) set_first(pc, j, is_long, k);
                }
            }

            for(ptrdiff_t r = chunk - 1; r >= 0; --r) {
                int32_t j = 0;

                if (beg + r < end) {
                    for(auto a = backend::row_begin(A, beg + r); a; ++a, ++j) {
                        set_column(pc, h.width, j, r, is_long, static_cast<col_type>(a.col()));
                        storage::store(a.value(), pv + static_cast<ptrdiff_t>(j) * chunk * dim * dim + r, chunk);
                    }
                }

                for(; j < h.width; ++j) {
                    set_column(pc, h.width, j, r, is_long, first(pc, j, is_long));
                    storage::store(math::zero<V>(),
                            pv + static_cast<ptrdiff_t>(j) * chunk * dim * dim + r, chunk);
                }
            }
        }
};

template <typename V, typename S>
struct update_values_impl< sell<V, S> > {
    template <class Matrix>
    static bool apply(sell<V, S> &A, const Matrix &B) { return A.update(B); }
};

template <typename V, typename S>
struct row_nonzeros_impl< sell<V, S> > {
    static size_t get(const sell<V, S> &A, size_t row) {
        return A.row_nonzeros(row);
    }
};

/// Same as the builtin backend, but the matrices are stored in the SELL format.
/**
 * The hierarchy is constructed with the matrices in the CRS format, which are
 * then copied. The vectors are the same as in the builtin backend, and may be
 * mixed with those.
 *
 * \param StorageType Type used to store the elements of the matrices, see sell.
 */
template <
    typename ValueType,
    typename ColumnType = ptrdiff_t,
    typename PointerType = ColumnType,
    typename StorageType = typename detail::sell_value<ValueType>::element
    >
struct builtin_sell : public builtin<ValueType, ColumnType, PointerType> {
    typedef builtin<ValueType, ColumnType, PointerType> Base;
    typedef sell<ValueType, StorageType>                matrix;
    typedef typename Base::params                       params;

    struct provides_row_iterator : std::true_type {};

    static std::string name() { return "builtin_sell"; }

    static std::shared_ptr<matrix>
    copy_matrix(std::shared_ptr<typename Base::matrix> A, const params&) {
        return std::make_shared<matrix>(*A);
    }
};

/// Backend with the elements of the matrices stored as bfloat16 numbers.
/**
 * Only makes sense for a preconditioner. The matrix of the preconditioner is
 * rounded to 8 significant bits, so the iterative solver needs its own copy.
 */
template <typename ValueType, typename ColumnType = ptrdiff_t, typename PointerType = ColumnType>
using builtin_sell_bf16 = builtin_sell<ValueType, ColumnType, PointerType, bfloat16>;

template <typename V, typename C, typename P>
struct approximate_matrix< builtin_sell<V, C, P, bfloat16> > : std::true_type {};

template <typename V1, typename S1, typename V2, typename S2, typename C, typename P>
struct backends_compatible< builtin_sell<V1, C, P, S1>, builtin_sell<V2, C, P, S2> > : std::true_type {};

template <typename V1, typename V2, typename S2, typename C, typename P>
struct backends_compatible< builtin<V1, C, P>, builtin_sell<V2, C, P, S2> > : std::true_type {};

template <typename V1, typename S1, typename V2, typename C, typename P>
struct backends_compatible< builtin_sell<V1, C, P, S1>, builtin<V2, C, P> > : std::true_type {};

namespace detail {

template <class V1, class S1, class V2, class S2>
struct common_scalar_backend<
    builtin_sell<V1, ptrdiff_t, ptrdiff_t, S1>,
    builtin_sell<V2, ptrdiff_t, ptrdiff_t, S2>,
    typename std::enable_if<
        math::static_rows<V1>::value != 1 ||
        math::static_rows<V2>::value != 1
        >::type>
{
    typedef typename math::scalar_of<V1>::type T1;
    typedef typename math::scalar_of<V2>::type T2;

    typedef builtin_sell<
        typename std::conditional<(sizeof(T1) > sizeof(T2)), T1, T2>::type
        > type;
};

} // namespace detail

//---------------------------------------------------------------------------
// Matrix-vector products
//---------------------------------------------------------------------------
namespace detail {

/// Matrix-vector product with a range of rows.
template <class Matrix, class Vector>
struct sell_product {
    typedef Matrix matrix;
    typedef typename matrix::element_type E;
    typedef typename matrix::storage_type T;

    static const int C = matrix::chunk;
    static const int N = matrix::dim;

    typedef typename value_type<Vector>::type x_type;
    typedef typename math::scalar_of<x_type>::type X;

    // The sums are accumulated with the precision of the vector.
    typedef sell_simd<T, X,
            (std::is_same<E, float>::value || std::is_same<E, double>::value) &&
            (std::is_same<X, E>::value     || std::is_same<X, double>::value)
        > simd;

    /// Number of chunks to process at once.
    static const int batch = 1024 >= C * N * sizeof(X) ? 1024 / (C * N * sizeof(X)) : 1;

    /// Calls f(i, sum) for each row, where sum = (A * x)[i] has the type S.
    template <class S, class F>
    static void apply(const matrix &A, const Vector &x, ptrdiff_t beg, ptrdiff_t end, F f) {
        if (simd::enabled() && A.nnz)
            vectorized<S>(A, x, beg, end, f, std::integral_constant<bool, simd::supported>());
        else
            portable<S>(A, x, beg, end, f);
    }

    template <class S, class F>
    static void vectorized(
            const matrix &A, const Vector &x, ptrdiff_t beg, ptrdiff_t end, F f, std::true_type)
    {
        const sell_view<T> view = {A.chunks.data(), A.len.data(), A.col.data(), A.val.data()};
        static_assert(sizeof(x_type) == N * sizeof(X), "Unsupported vector type");
        const X *px = reinterpret_cast<const X*>(&x[0]);

        X sum[batch * C * N];

        for(ptrdiff_t c = beg / C, e = (end + C - 1) / C; c < e; c += batch) {
            simd::template apply<C, N>(
                    view, A.nrows, px, c, std::min<ptrdiff_t>(c + batch, e), sum);

            const x_type *s = reinterpret_cast<const x_type*>(sum) - c * C;
            for(ptrdiff_t i = std::max<ptrdiff_t>(c * C, beg),
                    m = std::min<ptrdiff_t>((c + batch) * C, end); i < m; ++i)
            {
                S v; v = s[i];
                f(i, v);
            }
        }
    }

    template <class S, class F>
    static void vectorized(
            const matrix&, const Vector&, ptrdiff_t, ptrdiff_t, F, std::false_type) {}

    template <class S, class F>
    static void portable(const matrix &A, const Vector &x, ptrdiff_t beg, ptrdiff_t end, F f) {
        for(ptrdiff_t i = beg; i < end; ++i) {
            S sum = math::zero<S>();
            for(auto a = A.row_begin(i); a; ++a)
                sum += a.value() * x[a.col()];
            f(i, sum);
        }
    }

    /// Same as above for all rows, in parallel.
    template <class S, class F>
    static void apply(const matrix &A, const Vector &x, F f) {
#pragma omp parallel
        {
#ifdef _OPENMP
            const ptrdiff_t tid  = omp_get_thread_num();
            const ptrdiff_t team = omp_get_num_threads();
#else
            const ptrdiff_t tid  = 0;
            const ptrdiff_t team = 1;
#endif
            // Whole chunks, in the same way as with the static schedule.
            const ptrdiff_t size  = A.nchunks / team;
            const ptrdiff_t extra = A.nchunks % team;
            const ptrdiff_t beg   = tid * size + std::min<ptrdiff_t>(tid, extra);
            const ptrdiff_t end   = beg + size + (tid < extra ? 1 : 0);

            if (beg < end) apply<S>(A, x, beg * C, A.row_end(end - 1), f);
        }
    }
};

template <class Alpha, class Beta, class Vector>
struct sell_update {
    Alpha alpha; Beta beta; Vector &y;

    template <class S>
    void operator()(ptrdiff_t i, const S &sum) const { y[i] = alpha * sum + beta * y[i]; }
};

template <class Alpha, class Vector>
struct sell_assign {
    Alpha alpha; Vector &y;

    template <class S>
    void operator()(ptrdiff_t i, const S &sum) const { y[i] = alpha * sum; }
};

template <class Vector1, class Vector2>
struct sell_subtract {
    const Vector1 &f; Vector2 &r;

    template <class S>
    void operator()(ptrdiff_t i, const S &sum) const { r[i] = f[i] - sum; }
};

// The remote part of a distributed matrix may skip the empty rows.
template <class V, class S>
struct provides_rows< sell<V, S> > : std::true_type {};

} // namespace detail

template <class Alpha, class V, class S, class Vector1, class Beta, class Vector2>
struct spmv_impl< Alpha, sell<V, S>, Vector1, Beta, Vector2 > {
    static void apply(Alpha alpha, const sell<V, S> &A, const Vector1 &x, Beta beta, Vector2 &y) {
        apply(alpha, A, x, beta, y, fused::same_rows<sell<V, S>, Vector1, Vector2>());
    }

    static void apply(Alpha alpha, const sell<V, S> &A, const Vector1 &x, Beta beta, Vector2 &y, std::true_type) {
        typedef detail::sell_product<sell<V, S>, Vector1> product;
        typedef typename value_type<Vector2>::type Y;

        if (math::is_zero(beta))
            product::template apply<Y>(A, x, detail::sell_assign<Alpha, Vector2>{alpha, y});
        else
            product::template apply<Y>(A, x, detail::sell_update<Alpha, Beta, Vector2>{alpha, beta, y});
    }

    // Mixed scalar and block types.
    static void apply(Alpha alpha, const sell<V, S> &A, const Vector1 &x, Beta beta, Vector2 &y, std::false_type) {
        auto X = backend::reinterpret_as_rhs<V>(x);
        auto Y = backend::reinterpret_as_rhs<V>(y);
        backend::spmv(alpha, A, X, beta, Y);
    }
};

template <class V, class S, class Vector1, class Vector2, class Vector3>
struct residual_impl< sell<V, S>, Vector1, Vector2, Vector3 > {
    static void apply(const Vector1 &f, const sell<V, S> &A, const Vector2 &x, Vector3 &r) {
        apply(f, A, x, r, fused::same_rows<sell<V, S>, Vector1, Vector2, Vector3>());
    }

    static void apply(const Vector1 &f, const sell<V, S> &A, const Vector2 &x, Vector3 &r, std::true_type) {
        detail::sell_product<sell<V, S>, Vector2>::template apply<typename value_type<Vector3>::type>(
                A, x, detail::sell_subtract<Vector1, Vector3>{f, r});
    }

    // Mixed scalar and block types.
    static void apply(const Vector1 &f, const sell<V, S> &A, const Vector2 &x, Vector3 &r, std::false_type) {
        auto F = backend::reinterpret_as_rhs<V>(f);
        auto X = backend::reinterpret_as_rhs<V>(x);
        auto R = backend::reinterpret_as_rhs<V>(r);
        backend::residual(F, A, X, R);
    }
};

namespace fused {

template <class Alpha, class V, class S, class Vec1, class Beta, class Vec2>
struct spmv_op< Alpha, sell<V, S>, Vec1, Beta, Vec2 > : stateless_op {
    typedef sell<V, S> Matrix;

    static const bool fusable =
        host_vectors<Vec1, Vec2>::value && same_rows<Matrix, Vec1, Vec2>::value;

    Alpha alpha; const Matrix &A; const Vec1 &x; Beta beta; Vec2 &y;

    spmv_op(Alpha alpha, const Matrix &A, const Vec1 &x, Beta beta, Vec2 &y)
        : alpha(alpha), A(A), x(x), beta(beta), y(y) {}

    size_t size() const { return backend::rows(A); }

    void apply() { backend::spmv(alpha, A, x, beta, y); }

    void run(local&, ptrdiff_t beg, ptrdiff_t end) {
        typedef backend::detail::sell_product<Matrix, Vec1> product;
        typedef typename value_type<Vec2>::type Y;

        if (math::is_zero(beta))
            product::template apply<Y>(A, x, beg, end,
                    backend::detail::sell_assign<Alpha, Vec2>{alpha, y});
        else
            product::template apply<Y>(A, x, beg, end,
                    backend::detail::sell_update<Alpha, Beta, Vec2>{alpha, beta, y});
    }
};

template <class Vec1, class V, class S, class Vec2, class Vec3>
struct residual_op< Vec1, sell<V, S>, Vec2, Vec3 > : stateless_op {
    typedef sell<V, S> Matrix;

    static const bool fusable =
        host_vectors<Vec1, Vec2, Vec3>::value && same_rows<Matrix, Vec1, Vec2, Vec3>::value;

    const Vec1 &rhs; const Matrix &A; const Vec2 &x; Vec3 &r;

    residual_op(const Vec1 &rhs, const Matrix &A, const Vec2 &x, Vec3 &r)
        : rhs(rhs), A(A), x(x), r(r) {}

    size_t size() const { return backend::rows(A); }

    void apply() { backend::residual(rhs, A, x, r); }

    void run(local&, ptrdiff_t beg, ptrdiff_t end) {
        backend::detail::sell_product<Matrix, Vec2>::template apply<typename value_type<Vec3>::type>(
                A, x, beg, end, backend::detail::sell_subtract<Vec1, Vec3>{rhs, r});
    }
};

} // namespace fused
} // namespace backend

namespace relaxation {
namespace detail {

template <class Backend> class ilu_solve;

// The triangular solves do not use the backend matrix.
template <class V, class C, class P, class S>
class ilu_solve< backend::builtin_sell<V, C, P, S> >
    : public ilu_solve< backend::builtin<V, C, P> >
{
    typedef ilu_solve< backend::builtin<V, C, P> > Base;

    public:
        using Base::Base;
};

} // namespace detail
} // namespace relaxation
} // namespace amgcl

#endif
