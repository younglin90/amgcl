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

    static V    load(const V *p, ptrdiff_t)         { return *p; }
    static void store(const V &v, V *p, ptrdiff_t)  { *p = v; }
};

template <class T, int N>
struct sell_value< static_matrix<T, N, N> > {
    static const int dim = N;

    typedef T element;

    static static_matrix<T, N, N> load(const T *p, ptrdiff_t stride) {
        static_matrix<T, N, N> v;
        for(int i = 0; i < N * N; ++i) v(i) = p[i * stride];
        return v;
    }

    static void store(const static_matrix<T, N, N> &v, T *p, ptrdiff_t stride) {
        for(int i = 0; i < N * N; ++i) p[i * stride] = v(i);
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
 * Chunks where the padding would take too much are stored by rows.
 *
 * \param V Value type. Products with scalars and static matrices are vectorized.
 */
template <typename V>
struct sell {
    typedef V         value_type;
    typedef V         val_type;
    typedef int32_t   col_type;
    typedef ptrdiff_t ptr_type;

    typedef detail::sell_value<V>          storage;
    typedef typename storage::element      element_type;

    /// Block size of the value type.
    static const int dim = storage::dim;

    /// Rows in a chunk: these fill a cache line with elements.
    static const int chunk = sizeof(element_type) > 16 ? 4 : 64 / sizeof(element_type);

    /// A chunk is stored by rows when it would take more than fill_limit slots per 100 nonzeros.
    static const int fill_limit = 300;

    size_t nrows, ncols, nnz, nchunks;

    detail::sell_array<ptr_type>     ptr;   ///< Start of each chunk.
    detail::sell_array<int32_t>      width; ///< Width of each chunk, -1 if it is stored by rows.
    detail::sell_array<int32_t>      len;   ///< Number of nonzeros in each row.
    detail::sell_array<col_type>     col;
    detail::sell_array<element_type> val;

    /// Copies any matrix that supports iteration over the rows.
    template <class Matrix>
    explicit sell(const Matrix &A)
        : nrows(backend::rows(A)), ncols(backend::cols(A)), nnz(0),
          nchunks((nrows + chunk - 1) / chunk)
    {
        precondition(ncols * dim <= static_cast<size_t>(std::numeric_limits<col_type>::max()),
                "The matrix has too many columns for the SELL format");

        const ptrdiff_t n = static_cast<ptrdiff_t>(nchunks);

        ptr.allocate(nchunks + 1);
        width.allocate(nchunks);
        len.allocate(nrows);

        ptr_type *p = ptr.data();
        p[0] = 0;

        ptrdiff_t total = 0;
#pragma omp parallel for schedule(static) reduction(+:total)
        for(ptrdiff_t c = 0; c < n; ++c) {
            ptrdiff_t sum = 0;
            int32_t   max = 0;
            for(ptrdiff_t i = c * chunk, e = row_end(c); i < e; ++i) {
                int32_t w = 0;
                for(auto a = backend::row_begin(A, i); a; ++a) ++w;
                len.data()[i] = w;
                max  = std::max(max, w);
                sum += w;
            }

            const ptrdiff_t slots = static_cast<ptrdiff_t>(max) * chunk;
            const bool by_rows = slots * 100 > sum * fill_limit;

            width.data()[c] = by_rows ? -1 : max;
            p[c + 1] = static_cast<ptr_type>(by_rows ? sum : slots);
            total += sum;
        }
        nnz = total;

        for(size_t c = 0; c < nchunks; ++c) p[c + 1] += p[c];

        col.allocate(p[nchunks]);
        val.allocate(static_cast<size_t>(p[nchunks]) * dim * dim);

        // The memory is touched here for the first time by the same threads
        // that use it in the matrix-vector products.
#pragma omp parallel for schedule(static)
        for(ptrdiff_t c = 0; c < n; ++c) {
            col_type      last = 0; // Padding should refer to an existing column.
            const int32_t w    = width.data()[c];
            const ptrdiff_t beg = c * chunk, end = row_end(c);

            for(ptrdiff_t i = beg; i < end; ++i) {
                col_type     *pc = col.data() + p[c];
                element_type *pv = val.data() + p[c] * dim * dim;

                if (w < 0) {
                    for(ptrdiff_t k = beg; k < i; ++k) {
                        pc += len.data()[k];
                        pv += static_cast<ptrdiff_t>(len.data()[k]) * dim * dim;
                    }
                    for(auto a = backend::row_begin(A, i); a; ++a, ++pc, pv += dim * dim) {
                        *pc = static_cast<col_type>(a.col());
                        storage::store(a.value(), pv, 1);
                    }
                } else {
                    pc += i - beg;
                    pv += i - beg;
                    for(auto a = backend::row_begin(A, i); a; ++a, pc += chunk, pv += chunk * dim * dim) {
                        *pc = last = static_cast<col_type>(a.col());
                        storage::store(a.value(), pv, chunk);
                    }
                }
            }

            for(ptrdiff_t i = beg; i < beg + chunk && w > 0; ++i) {
                ptrdiff_t j = i < end ? len.data()[i] : 0;
                if (j) last = col.data()[p[c] + (j - 1) * chunk + i - beg];
                for(; j < w; ++j) {
                    const ptrdiff_t k = p[c] + j * chunk;
                    col.data()[k + i - beg] = last;
                    storage::store(math::zero<V>(),
                            val.data() + k * dim * dim + i - beg, chunk);
                }
            }
        }
    }

    /// The end of the range of rows in the given chunk.
    ptrdiff_t row_end(ptrdiff_t c) const {
        return std::min<ptrdiff_t>((c + 1) * chunk, nrows);
    }

    class row_iterator {
        public:
            row_iterator(const col_type *col, const element_type *val, int32_t n, ptrdiff_t stride)
                : m_col(col), m_val(val), m_left(n), m_stride(stride) {}

            operator bool() const { return m_left > 0; }

            row_iterator& operator++() {
                m_col += m_stride;
                m_val += m_stride * dim * dim;
                --m_left;
                return *this;
            }

            col_type col()   const { return *m_col; }
            val_type value() const { return storage::load(m_val, m_stride); }

        private:
            const col_type     *m_col;
            const element_type *m_val;
            int32_t             m_left;
            ptrdiff_t           m_stride;
    };

    row_iterator row_begin(size_t row) const {
        const size_t c = row / chunk;
        size_t start = ptr.data()[c], shift, stride;

        if (width.data()[c] < 0) {
            for(size_t k = c * chunk; k < row; ++k) start += len.data()[k];
            shift  = 0;
            stride = 1;
        } else {
            shift  = row - c * chunk;
            stride = chunk;
        }

        return row_iterator(
                col.data() + start + shift,
                val.data() + start * dim * dim + shift,
                len.data()[row], stride);
    }

    size_t rows()     const { return nrows; }
    size_t cols()     const { return ncols; }
    size_t nonzeros() const { return nnz; }

    size_t row_nonzeros(size_t row) const { return len.data()[row]; }

    size_t bytes() const {
        return ptr.bytes() + width.bytes() + len.bytes() + col.bytes() + val.bytes();
    }
};

template <typename V>
struct row_nonzeros_impl< sell<V> > {
    static size_t get(const sell<V> &A, size_t row) {
        return A.row_nonzeros(row);
    }
};

/// Same as the builtin backend, but the matrices are stored in the SELL format.
/**
 * The hierarchy is constructed with the matrices in the CRS format, which are
 * then copied. The vectors are the same as in the builtin backend, and may be
 * mixed with those.
 */
template <typename ValueType, typename ColumnType = ptrdiff_t, typename PointerType = ColumnType>
struct builtin_sell : public builtin<ValueType, ColumnType, PointerType> {
    typedef builtin<ValueType, ColumnType, PointerType> Base;
    typedef sell<ValueType>                             matrix;
    typedef typename Base::params                       params;

    struct provides_row_iterator : std::true_type {};

    static std::string name() { return "builtin_sell"; }

    static std::shared_ptr<matrix>
    copy_matrix(std::shared_ptr<typename Base::matrix> A, const params&) {
        return std::make_shared<matrix>(*A);
    }
};

template <typename V1, typename V2, typename C, typename P>
struct backends_compatible< builtin_sell<V1, C, P>, builtin_sell<V2, C, P> > : std::true_type {};

template <typename V1, typename V2, typename C, typename P>
struct backends_compatible< builtin<V1, C, P>, builtin_sell<V2, C, P> > : std::true_type {};

template <typename V1, typename V2, typename C, typename P>
struct backends_compatible< builtin_sell<V1, C, P>, builtin<V2, C, P> > : std::true_type {};

namespace detail {

template <class V1, class V2>
struct common_scalar_backend< builtin_sell<V1>, builtin_sell<V2>,
    typename std::enable_if<
        math::static_rows<V1>::value != 1 ||
        math::static_rows<V2>::value != 1
        >::type>
{
    typedef typename math::scalar_of<V1>::type S1;
    typedef typename math::scalar_of<V2>::type S2;

    typedef builtin_sell<
        typename std::conditional<(sizeof(S1) > sizeof(S2)), S1, S2>::type
        > type;
};

} // namespace detail

//---------------------------------------------------------------------------
// Matrix-vector products
//---------------------------------------------------------------------------
namespace detail {

/// Matrix-vector product with a range of rows.
template <class V, class Vector>
struct sell_product {
    typedef sell<V> matrix;
    typedef typename matrix::element_type T;

    static const int C = matrix::chunk;
    static const int N = matrix::dim;

    typedef typename value_type<Vector>::type x_type;
    typedef typename math::scalar_of<x_type>::type X;

    // The sums are accumulated with the precision of the vector.
    typedef sell_simd<T, X,
            (std::is_same<T, float>::value || std::is_same<T, double>::value) &&
            (std::is_same<X, T>::value     || std::is_same<X, double>::value)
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
        const sell_view<T> view = {
            A.ptr.data(), A.width.data(), A.len.data(), A.col.data(), A.val.data()
        };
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
template <class V>
struct provides_rows< sell<V> > : std::true_type {};

} // namespace detail

template <class Alpha, class V, class Vector1, class Beta, class Vector2>
struct spmv_impl< Alpha, sell<V>, Vector1, Beta, Vector2 > {
    static void apply(Alpha alpha, const sell<V> &A, const Vector1 &x, Beta beta, Vector2 &y) {
        apply(alpha, A, x, beta, y, fused::same_rows<sell<V>, Vector1, Vector2>());
    }

    static void apply(Alpha alpha, const sell<V> &A, const Vector1 &x, Beta beta, Vector2 &y, std::true_type) {
        typedef detail::sell_product<V, Vector1> product;
        typedef typename value_type<Vector2>::type S;

        if (math::is_zero(beta))
            product::template apply<S>(A, x, detail::sell_assign<Alpha, Vector2>{alpha, y});
        else
            product::template apply<S>(A, x, detail::sell_update<Alpha, Beta, Vector2>{alpha, beta, y});
    }

    // Mixed scalar and block types.
    static void apply(Alpha alpha, const sell<V> &A, const Vector1 &x, Beta beta, Vector2 &y, std::false_type) {
        auto X = backend::reinterpret_as_rhs<V>(x);
        auto Y = backend::reinterpret_as_rhs<V>(y);
        backend::spmv(alpha, A, X, beta, Y);
    }
};

template <class V, class Vector1, class Vector2, class Vector3>
struct residual_impl< sell<V>, Vector1, Vector2, Vector3 > {
    static void apply(const Vector1 &f, const sell<V> &A, const Vector2 &x, Vector3 &r) {
        apply(f, A, x, r, fused::same_rows<sell<V>, Vector1, Vector2, Vector3>());
    }

    static void apply(const Vector1 &f, const sell<V> &A, const Vector2 &x, Vector3 &r, std::true_type) {
        detail::sell_product<V, Vector2>::template apply<typename value_type<Vector3>::type>(
                A, x, detail::sell_subtract<Vector1, Vector3>{f, r});
    }

    // Mixed scalar and block types.
    static void apply(const Vector1 &f, const sell<V> &A, const Vector2 &x, Vector3 &r, std::false_type) {
        auto F = backend::reinterpret_as_rhs<V>(f);
        auto X = backend::reinterpret_as_rhs<V>(x);
        auto R = backend::reinterpret_as_rhs<V>(r);
        backend::residual(F, A, X, R);
    }
};

namespace fused {

template <class Alpha, class V, class Vec1, class Beta, class Vec2>
struct spmv_op< Alpha, sell<V>, Vec1, Beta, Vec2 > : stateless_op {
    typedef sell<V> Matrix;

    static const bool fusable =
        host_vectors<Vec1, Vec2>::value && same_rows<Matrix, Vec1, Vec2>::value;

    Alpha alpha; const Matrix &A; const Vec1 &x; Beta beta; Vec2 &y;

    spmv_op(Alpha alpha, const Matrix &A, const Vec1 &x, Beta beta, Vec2 &y)
        : alpha(alpha), A(A), x(x), beta(beta), y(y) {}

    size_t size() const { return backend::rows(A); }

    void apply() { backend::spmv(alpha, A, x, beta, y); }

    void run(local&, ptrdiff_t beg, ptrdiff_t end) {
        typedef backend::detail::sell_product<V, Vec1> product;
        typedef typename value_type<Vec2>::type S;

        if (math::is_zero(beta))
            product::template apply<S>(A, x, beg, end,
                    backend::detail::sell_assign<Alpha, Vec2>{alpha, y});
        else
            product::template apply<S>(A, x, beg, end,
                    backend::detail::sell_update<Alpha, Beta, Vec2>{alpha, beta, y});
    }
};

template <class Vec1, class V, class Vec2, class Vec3>
struct residual_op< Vec1, sell<V>, Vec2, Vec3 > : stateless_op {
    typedef sell<V> Matrix;

    static const bool fusable =
        host_vectors<Vec1, Vec2, Vec3>::value && same_rows<Matrix, Vec1, Vec2, Vec3>::value;

    const Vec1 &rhs; const Matrix &A; const Vec2 &x; Vec3 &r;

    residual_op(const Vec1 &rhs, const Matrix &A, const Vec2 &x, Vec3 &r)
        : rhs(rhs), A(A), x(x), r(r) {}

    size_t size() const { return backend::rows(A); }

    void apply() { backend::residual(rhs, A, x, r); }

    void run(local&, ptrdiff_t beg, ptrdiff_t end) {
        backend::detail::sell_product<V, Vec2>::template apply<typename value_type<Vec3>::type>(
                A, x, beg, end, backend::detail::sell_subtract<Vec1, Vec3>{rhs, r});
    }
};

} // namespace fused
} // namespace backend

namespace relaxation {
namespace detail {

template <class Backend> class ilu_solve;

// The triangular solves do not use the backend matrix.
template <class V, class C, class P>
class ilu_solve< backend::builtin_sell<V, C, P> >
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
