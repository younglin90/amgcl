#ifndef AMGCL_BACKEND_DETAIL_THRUST_OPS_HPP
#define AMGCL_BACKEND_DETAIL_THRUST_OPS_HPP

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
 * \file   amgcl/backend/detail/thrust_ops.hpp
 * \brief  Matrix kernels shared by the Thrust-based (CUDA and HIP) backends.
 *
 * The kernels here cover what the vendor SpMV routines do not: block-valued
 * matrices, and matrices and vectors of different precision.
 *
 * Block vectors are stored as plain vectors of scalars, so that the vector
 * operations do not depend on the block size.
 */

#include <limits>
#include <memory>
#include <type_traits>
#include <vector>

#include <amgcl/backend/builtin.hpp>
#include <amgcl/value_type/static_matrix.hpp>
#include <amgcl/util.hpp>

#include <thrust/copy.h>
#include <thrust/device_vector.h>
#include <thrust/execution_policy.h>
#include <thrust/for_each.h>
#include <thrust/iterator/counting_iterator.h>

namespace amgcl {
namespace backend {
namespace detail {

template <typename T>
const T* raw_data(const thrust::device_vector<T> &x) {
    return thrust::raw_pointer_cast(x.data());
}

template <typename T>
T* raw_data(thrust::device_vector<T> &x) {
    return thrust::raw_pointer_cast(x.data());
}

// Make sure the matrix may be addressed with the index types of the backend.
template <typename Col, typename Ptr>
void check_index_range(size_t ncols, size_t nnz) {
    precondition(
            ncols <= static_cast<size_t>((std::numeric_limits<Col>::max)()) &&
            nnz   <= static_cast<size_t>((std::numeric_limits<Ptr>::max)()),
            "The matrix is too big for the index type of the backend, "
            "use the backend with 64bit indices"
            );
}

// z = alpha * A * x + beta * w, with N x N blocks in A.
template <int N, typename V, typename C, typename P, typename X, typename W, typename Z, typename S>
struct csr_kernel {
    const P *ptr;
    const C *col;
    const V *val;
    const X *x;
    const W *w;
    Z       *z;
    S alpha, beta;

    __host__ __device__ void operator()(ptrdiff_t i) const {
        S sum[N];
        for(int k = 0; k < N; ++k) sum[k] = S();

        for(P j = ptr[i], e = ptr[i+1]; j < e; ++j) {
            const V *a = val + static_cast<ptrdiff_t>(j) * N * N;
            const X *b = x   + static_cast<ptrdiff_t>(col[j]) * N;

            for(int k = 0; k < N; ++k)
                for(int l = 0; l < N; ++l)
                    sum[k] += static_cast<S>(a[k * N + l]) * static_cast<S>(b[l]);
        }

        for(int k = 0; k < N; ++k) {
            const ptrdiff_t ik = i * N + k;
            // Do not touch the (possibly uninitialized) vector when beta is zero.
            if (beta != S())
                z[ik] = static_cast<Z>(alpha * sum[k] + beta * static_cast<S>(w[ik]));
            else
                z[ik] = static_cast<Z>(alpha * sum[k]);
        }
    }
};

template <int N, typename V, typename C, typename P, typename X, typename W, typename Z>
void csr_apply(
        size_t nrows,
        const thrust::device_vector<P> &ptr,
        const thrust::device_vector<C> &col,
        const thrust::device_vector<V> &val,
        double alpha, const thrust::device_vector<X> &x,
        double beta,  const thrust::device_vector<W> &w,
        thrust::device_vector<Z> &z
        )
{
    typedef typename std::common_type<V, X, W>::type S;

    csr_kernel<N, V, C, P, X, W, Z, S> k = {
        raw_data(ptr), raw_data(col), raw_data(val),
        raw_data(x), raw_data(w), raw_data(z),
        static_cast<S>(alpha), static_cast<S>(beta)
    };

    thrust::for_each(thrust::device,
            thrust::counting_iterator<ptrdiff_t>(0),
            thrust::counting_iterator<ptrdiff_t>(nrows),
            k);
}

// z = a * D * y + b * z, where D is block-diagonal.
template <int N, typename V, typename Y, typename Z, typename S>
struct block_diagonal_kernel {
    const V *d;
    const Y *y;
    Z       *z;
    S a, b;

    __host__ __device__ void operator()(ptrdiff_t i) const {
        // y and z may be the same vector.
        S sum[N];
        for(int k = 0; k < N; ++k) {
            sum[k] = S();
            for(int l = 0; l < N; ++l)
                sum[k] += static_cast<S>(d[(i * N + k) * N + l]) * static_cast<S>(y[i * N + l]);
        }

        for(int k = 0; k < N; ++k) {
            if (b != S())
                z[i * N + k] = static_cast<Z>(a * sum[k] + b * static_cast<S>(z[i * N + k]));
            else
                z[i * N + k] = static_cast<Z>(a * sum[k]);
        }
    }
};

} // namespace detail

/// Block-valued CSR matrix in the device memory.
template <typename Block, typename Col, typename Ptr>
class device_block_matrix {
    static_assert(
            math::static_rows<Block>::value == math::static_cols<Block>::value,
            "Only square blocks are supported"
            );
    public:
        typedef Block value_type;
        typedef typename math::scalar_of<Block>::type scalar_type;
        static const int block_size = math::static_rows<Block>::value;

        template <class Matrix>
        device_block_matrix(const Matrix &A)
            : nrows(backend::rows(A)), ncols(backend::cols(A)), nnz(backend::nonzeros(A))
        {
            detail::check_index_range<Col, Ptr>(ncols, nnz);

            const scalar_type *v = reinterpret_cast<const scalar_type*>(A.val);

            ptr.assign(A.ptr, A.ptr + nrows + 1);
            col.assign(A.col, A.col + nnz);
            val.assign(v, v + nnz * block_size * block_size);
        }

        /// z = alpha * A * x + beta * w
        template <typename X, typename W, typename Z>
        void apply(
                double alpha, const thrust::device_vector<X> &x,
                double beta,  const thrust::device_vector<W> &w,
                thrust::device_vector<Z> &z
                ) const
        {
            detail::csr_apply<block_size>(nrows, ptr, col, val, alpha, x, beta, w, z);
        }

        size_t rows()     const { return nrows; }
        size_t cols()     const { return ncols; }
        size_t nonzeros() const { return nnz;   }
        size_t bytes()    const {
            return sizeof(Ptr) * ptr.size()
                 + sizeof(Col) * col.size()
                 + sizeof(scalar_type) * val.size();
        }

    private:
        size_t nrows, ncols, nnz;

        thrust::device_vector<Ptr> ptr;
        thrust::device_vector<Col> col;
        thrust::device_vector<scalar_type> val;
};

/// Block-diagonal matrix in the device memory.
template <typename Block>
struct device_block_diagonal {
    typedef Block value_type;
    typedef typename math::scalar_of<Block>::type scalar_type;
    static const int block_size = math::static_rows<Block>::value;

    thrust::device_vector<scalar_type> val;

    device_block_diagonal(const Block *d, size_t n)
        : val(
                reinterpret_cast<const scalar_type*>(d),
                reinterpret_cast<const scalar_type*>(d) + n * block_size * block_size
                )
    {}

    size_t size()  const { return val.size() / (block_size * block_size); }
    size_t bytes() const { return val.size() * sizeof(scalar_type); }
};

namespace detail {

// Transfers host vectors of scalars, of N x 1 blocks (stored as scalars), and
// of N x N blocks (stored as block-diagonal matrices) to the device.
template <typename T, class Enable = void>
struct host_to_device {
    typedef typename math::scalar_of<T>::type scalar_type;
    typedef thrust::device_vector<scalar_type> type;

    static std::shared_ptr<type> get(const T *x, size_t n) {
        const scalar_type *p = reinterpret_cast<const scalar_type*>(x);
        return std::make_shared<type>(p, p + n * math::static_rows<T>::value);
    }
};

template <typename T>
struct host_to_device<T,
    typename std::enable_if<(math::static_cols<T>::value > 1)>::type
    >
{
    typedef device_block_diagonal<T> type;

    static std::shared_ptr<type> get(const T *x, size_t n) {
        return std::make_shared<type>(x, n);
    }
};

// Indices of the scalar unknowns that correspond to the indices of the blocks.
inline std::vector<ptrdiff_t> expand_index(const std::vector<ptrdiff_t> &I, int block_size) {
    if (block_size == 1) return I;

    std::vector<ptrdiff_t> J;
    J.reserve(I.size() * block_size);
    for(ptrdiff_t i : I)
        for(int k = 0; k < block_size; ++k)
            J.push_back(i * block_size + k);
    return J;
}

} // namespace detail

//---------------------------------------------------------------------------
// Backend interface implementation
//---------------------------------------------------------------------------
template <typename Alpha, typename B, typename C, typename P, typename X, typename Beta, typename Y>
struct spmv_impl<
    Alpha, device_block_matrix<B, C, P>, thrust::device_vector<X>,
    Beta,  thrust::device_vector<Y>
    >
{
    static void apply(
            Alpha alpha, const device_block_matrix<B, C, P> &A, const thrust::device_vector<X> &x,
            Beta beta, thrust::device_vector<Y> &y)
    {
        A.apply(alpha, x, beta, y, y);
    }
};

template <typename B, typename C, typename P, typename F, typename X, typename R>
struct residual_impl<
    device_block_matrix<B, C, P>,
    thrust::device_vector<F>,
    thrust::device_vector<X>,
    thrust::device_vector<R>
    >
{
    static void apply(
            const thrust::device_vector<F> &rhs, const device_block_matrix<B, C, P> &A,
            const thrust::device_vector<X> &x, thrust::device_vector<R> &r)
    {
        A.apply(-1, x, 1, rhs, r);
    }
};

template <typename Alpha, typename B, typename Y, typename Beta, typename Z>
struct vmul_impl<
    Alpha, device_block_diagonal<B>, thrust::device_vector<Y>,
    Beta, thrust::device_vector<Z>
    >
{
    static void apply(
            Alpha a, const device_block_diagonal<B> &d, const thrust::device_vector<Y> &y,
            Beta b, thrust::device_vector<Z> &z)
    {
        typedef typename device_block_diagonal<B>::scalar_type V;
        typedef typename std::common_type<V, Y, Z>::type S;

        detail::block_diagonal_kernel<device_block_diagonal<B>::block_size, V, Y, Z, S> k = {
            detail::raw_data(d.val), detail::raw_data(y), detail::raw_data(z),
            static_cast<S>(a), static_cast<S>(b)
        };

        thrust::for_each(thrust::device,
                thrust::counting_iterator<ptrdiff_t>(0),
                thrust::counting_iterator<ptrdiff_t>(d.size()),
                k);
    }
};

template <typename T>
struct device_pointer< thrust::device_vector<T> > : std::true_type {
    static T* get(thrust::device_vector<T> &x) { return detail::raw_data(x); }
};

// Host vectors of blocks.
template <typename T, int N, typename V>
struct copy_impl< std::vector< static_matrix<T, N, 1> >, thrust::device_vector<V> > {
    static void apply(const std::vector< static_matrix<T, N, 1> > &x, thrust::device_vector<V> &y) {
        const T *p = reinterpret_cast<const T*>(x.data());
        thrust::copy(p, p + x.size() * N, y.begin());
    }
};

template <typename V, typename T, int N>
struct copy_impl< thrust::device_vector<V>, std::vector< static_matrix<T, N, 1> > > {
    static void apply(const thrust::device_vector<V> &x, std::vector< static_matrix<T, N, 1> > &y) {
        thrust::copy(x.begin(), x.end(), reinterpret_cast<T*>(y.data()));
    }
};

// Block vectors are already stored as scalars.
template <class MatrixValue, class T, bool IsConst>
struct reinterpret_as_rhs_impl<MatrixValue, thrust::device_vector<T>, IsConst> {
    typedef typename std::conditional<IsConst,
            const thrust::device_vector<T>&, thrust::device_vector<T>&
            >::type return_type;

    template <class V>
    static return_type get(V &&x) { return x; }
};

} // namespace backend
} // namespace amgcl

#endif
