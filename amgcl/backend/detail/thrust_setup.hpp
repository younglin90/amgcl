#ifndef AMGCL_BACKEND_DETAIL_THRUST_SETUP_HPP
#define AMGCL_BACKEND_DETAIL_THRUST_SETUP_HPP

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
 * \file   amgcl/backend/detail/thrust_setup.hpp
 * \brief  Sparse matrix algorithms used to build the AMG hierarchy on the device.
 *
 * Everything is expressed in terms of Thrust algorithms, so the code is shared
 * by the CUDA and HIP backends. The rows of a matrix are processed
 * independently of each other, one row per device thread.
 *
 * The functions have the same names and semantics as their counterparts from
 * amgcl/backend/builtin.hpp, and are found by the argument-dependent lookup.
 * All matrices are expected to have sorted rows, and so do the results.
 */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <type_traits>
#include <vector>

#include <amgcl/backend/builtin.hpp>
#include <amgcl/backend/detail/thrust_ops.hpp>
#include <amgcl/util.hpp>

#include <thrust/binary_search.h>
#include <thrust/copy.h>
#include <thrust/count.h>
#include <thrust/device_vector.h>
#include <thrust/execution_policy.h>
#include <thrust/fill.h>
#include <thrust/for_each.h>
#include <thrust/functional.h>
#include <thrust/gather.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/reduce.h>
#include <thrust/scan.h>
#include <thrust/sequence.h>
#include <thrust/sort.h>
#include <thrust/transform.h>
#include <thrust/transform_reduce.h>

namespace amgcl {
namespace backend {
namespace detail {

//---------------------------------------------------------------------------
// Matrix values
//---------------------------------------------------------------------------

/// N x N block (or a scalar when N = 1) that may be used in the device code.
/** Has the same layout as static_matrix<T, N, N>. */
template <typename T, int N>
struct device_value {
    T v[N * N];

    __host__ __device__ static device_value constant_diagonal(T d) {
        device_value a;
        for(int i = 0; i < N; ++i)
            for(int j = 0; j < N; ++j)
                a.v[i * N + j] = (i == j) ? d : T();
        return a;
    }

    __host__ __device__ static device_value zero() { return constant_diagonal(T()); }

    __host__ __device__ device_value& operator+=(const device_value &b) {
        for(int i = 0; i < N * N; ++i) v[i] += b.v[i];
        return *this;
    }

    __host__ __device__ bool is_zero() const {
        for(int i = 0; i < N * N; ++i)
            if (v[i] != T()) return false;
        return true;
    }

    __host__ __device__ T trace() const {
        T s = T();
        for(int i = 0; i < N; ++i) s += v[i * N + i];
        return s;
    }

    /// Absolute value of a scalar, Frobenius norm of a block.
    __host__ __device__ T norm() const {
        using std::sqrt;
        if (N == 1) return v[0] < T() ? -v[0] : v[0];

        T s = T();
        for(int i = 0; i < N * N; ++i) s += v[i] * v[i];
        return sqrt(s);
    }

    __host__ __device__ device_value transposed() const {
        device_value a;
        for(int i = 0; i < N; ++i)
            for(int j = 0; j < N; ++j)
                a.v[j * N + i] = v[i * N + j];
        return a;
    }

    /// Inverse computed with the partially pivoted Gauss-Jordan elimination.
    __host__ __device__ device_value inverse() const {
        if (N == 1) return constant_diagonal(1 / v[0]);

        device_value a = *this;
        device_value b = constant_diagonal(1);

        for(int k = 0; k < N; ++k) {
            int p = k;
            T   m = T();
            for(int i = k; i < N; ++i) {
                T c = a.v[i * N + k];
                if (c < T()) c = -c;
                if (c > m) { m = c; p = i; }
            }

            const T d = 1 / a.v[p * N + k];
            for(int j = 0; j < N; ++j) {
                T x = a.v[p * N + j]; a.v[p * N + j] = a.v[k * N + j]; a.v[k * N + j] = x * d;
                T y = b.v[p * N + j]; b.v[p * N + j] = b.v[k * N + j]; b.v[k * N + j] = y * d;
            }

            for(int i = 0; i < N; ++i) {
                if (i == k) continue;
                const T f = a.v[i * N + k];
                for(int j = 0; j < N; ++j) {
                    a.v[i * N + j] -= f * a.v[k * N + j];
                    b.v[i * N + j] -= f * b.v[k * N + j];
                }
            }
        }

        return b;
    }
};

template <typename T, int N>
__host__ __device__ device_value<T, N> operator*(
        const device_value<T, N> &a, const device_value<T, N> &b)
{
    device_value<T, N> c;
    for(int i = 0; i < N; ++i) {
        for(int j = 0; j < N; ++j) {
            T s = T();
            for(int k = 0; k < N; ++k) s += a.v[i * N + k] * b.v[k * N + j];
            c.v[i * N + j] = s;
        }
    }
    return c;
}

template <typename T, int N>
__host__ __device__ device_value<T, N> operator*(T a, device_value<T, N> b) {
    for(int i = 0; i < N * N; ++i) b.v[i] *= a;
    return b;
}

//---------------------------------------------------------------------------
// Helpers
//---------------------------------------------------------------------------

/// Raw pointers to the matrix data, may be passed to the device code.
template <typename real, typename C, typename P>
struct csr_view {
    typedef typename math::scalar_of<real>::type scalar;
    typedef device_value<scalar, math::static_rows<real>::value> value;

    const P     *ptr;
    const C     *col;
    const value *val;

    csr_view(const device_csr<real, C, P> &A)
        : ptr(raw_data(A.ptr)), col(raw_data(A.col)),
          val(reinterpret_cast<const value*>(raw_data(A.val)))
    {}
};

template <typename real, typename C, typename P>
typename csr_view<real, C, P>::value* mutable_values(device_csr<real, C, P> &A) {
    return reinterpret_cast<typename csr_view<real, C, P>::value*>(raw_data(A.val));
}

template <class Kernel>
void for_each_index(size_t n, const Kernel &k) {
    thrust::for_each(thrust::device,
            thrust::counting_iterator<ptrdiff_t>(0),
            thrust::counting_iterator<ptrdiff_t>(n),
            k);
}

// Turns the row sizes stored in the first n elements into the row pointers.
template <typename P>
size_t sizes_to_pointers(thrust::device_vector<size_t> &size, thrust::device_vector<P> &ptr) {
    thrust::exclusive_scan(size.begin(), size.end(), size.begin(), size_t(0));
    const size_t nnz = size.back();
    check_index_range<P, P>(0, nnz);
    ptr.assign(size.begin(), size.end());
    return nnz;
}

/// Shell sort, does not need any additional memory.
template <typename C, typename V>
__host__ __device__ void sort_device_row(C *col, V *val, ptrdiff_t n) {
    ptrdiff_t gap = 1;
    while(gap < n / 3) gap = 3 * gap + 1;
    for(; gap > 0; gap /= 3) {
        for(ptrdiff_t i = gap; i < n; ++i) {
            const C c = col[i];
            const V v = val[i];
            ptrdiff_t j = i;
            for(; j >= gap && col[j - gap] > c; j -= gap) {
                col[j] = col[j - gap];
                val[j] = val[j - gap];
            }
            col[j] = c;
            val[j] = v;
        }
    }
}

template <typename C>
__host__ __device__ void sort_device_row(C *col, ptrdiff_t n) {
    ptrdiff_t gap = 1;
    while(gap < n / 3) gap = 3 * gap + 1;
    for(; gap > 0; gap /= 3) {
        for(ptrdiff_t i = gap; i < n; ++i) {
            const C c = col[i];
            ptrdiff_t j = i;
            for(; j >= gap && col[j - gap] > c; j -= gap)
                col[j] = col[j - gap];
            col[j] = c;
        }
    }
}

template <typename C, typename P, typename V>
struct sort_rows_kernel {
    const P *ptr;
    C       *col;
    V       *val;

    __host__ __device__ void operator()(ptrdiff_t i) const {
        const P beg = ptr[i], end = ptr[i+1];
        for(P j = beg; j + 1 < end; ++j) {
            if (col[j] > col[j+1]) {
                sort_device_row(col + beg, val + beg, end - beg);
                return;
            }
        }
    }
};

template <typename T>
struct scale_kernel {
    T *x;
    T  s;
    __host__ __device__ void operator()(ptrdiff_t i) const { x[i] *= s; }
};

//---------------------------------------------------------------------------
// Transpose
//---------------------------------------------------------------------------
template <typename C, typename P>
struct expand_rows_kernel {
    const P *ptr;
    C       *row;

    __host__ __device__ void operator()(ptrdiff_t i) const {
        for(P j = ptr[i]; j < ptr[i+1]; ++j) row[j] = static_cast<C>(i);
    }
};

template <typename C, typename P, typename V>
struct transpose_kernel {
    const P *order;
    const C *row;
    const V *val;
    C       *t_col;
    V       *t_val;

    __host__ __device__ void operator()(ptrdiff_t j) const {
        t_col[j] = row[order[j]];
        t_val[j] = val[order[j]].transposed();
    }
};

//---------------------------------------------------------------------------
// Matrix-matrix product
//---------------------------------------------------------------------------

// Number of slots in the hash table for a row of the product.
/* The number is a power of two, and at least one third of the slots is free.
 * It is zero for empty rows. */
template <typename C, typename P>
struct hash_size_kernel {
    const P *a_ptr;
    const C *a_col;
    const P *b_ptr;
    size_t  ncols;
    size_t  *size;

    __host__ __device__ void operator()(ptrdiff_t i) const {
        size_t n = 0;
        for(P j = a_ptr[i]; j < a_ptr[i+1]; ++j)
            n += static_cast<size_t>(b_ptr[a_col[j] + 1] - b_ptr[a_col[j]]);
        if (n > ncols) n = ncols;

        size_t s = 0;
        if (n) for(s = 2; s < n + (n + 1) / 2; s *= 2);
        size[i] = s;
    }
};

// Finds unique columns in a row of the product.
/* The sorted columns are left in the beginning of the hash table. */
template <typename C, typename P>
struct symbolic_product_kernel {
    const P *a_ptr;
    const C *a_col;
    const P *b_ptr;
    const C *b_col;

    const size_t *offset;
    size_t  base;
    C       *table;
    size_t  *width;

    __host__ __device__ void operator()(ptrdiff_t i) const {
        const size_t size = offset[i+1] - offset[i];
        if (!size) { width[i] = 0; return; }

        C *t = table + (offset[i] - base);
        for(size_t k = 0; k < size; ++k) t[k] = -1;

        for(P ja = a_ptr[i]; ja < a_ptr[i+1]; ++ja) {
            const C ca = a_col[ja];
            for(P jb = b_ptr[ca]; jb < b_ptr[ca+1]; ++jb) {
                const C c = b_col[jb];
                size_t h = (static_cast<uint64_t>(c) * UINT64_C(0x9E3779B97F4A7C15) >> 32) & (size - 1);
                while(t[h] != c) {
                    if (t[h] == -1) { t[h] = c; break; }
                    h = (h + 1) & (size - 1);
                }
            }
        }

        size_t n = 0;
        for(size_t k = 0; k < size; ++k)
            if (t[k] != -1) t[n++] = t[k];

        sort_device_row(t, static_cast<ptrdiff_t>(n));
        width[i] = n;
    }
};

// Moves the columns found by the above kernel to their final position.
template <typename C>
struct compress_product_kernel {
    const size_t *offset;
    const size_t *width;
    const size_t *start;
    size_t  first;
    size_t  base;
    const C *table;
    C       *col;

    __host__ __device__ void operator()(ptrdiff_t k) const {
        const size_t i = first + k;
        const C *t = table + (offset[i] - base);
        C *c = col + start[k];
        for(size_t j = 0; j < width[i]; ++j) c[j] = t[j];
    }
};

// Values of the product with the known sparsity pattern.
/* The products are accumulated in the same order as in the host version. The
 * flag is set if the pattern does not contain some of the nonzeros. */
template <typename C, typename P, typename V>
struct numeric_product_kernel {
    const P *a_ptr;
    const C *a_col;
    const V *a_val;
    const P *b_ptr;
    const C *b_col;
    const V *b_val;
    const P *c_ptr;
    const C *c_col;
    V       *c_val;
    int     *mismatch;

    __host__ __device__ void operator()(ptrdiff_t i) const {
        const P beg = c_ptr[i], end = c_ptr[i+1];
        for(P j = beg; j < end; ++j) c_val[j] = V::zero();

        for(P ja = a_ptr[i]; ja < a_ptr[i+1]; ++ja) {
            const C ca = a_col[ja];
            const V va = a_val[ja];

            // Both the row of B and the row of C are sorted, so there is no
            // need to look at the columns that were already passed.
            P lo = beg;
            for(P jb = b_ptr[ca]; jb < b_ptr[ca+1]; ++jb) {
                const C c = b_col[jb];
                P hi = end;
                while(lo < hi) {
                    const P m = lo + (hi - lo) / 2;
                    if (c_col[m] < c) lo = m + 1; else hi = m;
                }
                if (lo == end || c_col[lo] != c) { *mismatch = 1; return; }
                c_val[lo] += va * b_val[jb];
            }
        }
    }
};

// Copies the values if the patterns are the same. The flag is set otherwise.
template <typename CA, typename PA, typename VA, typename CB, typename PB, typename VB>
struct same_pattern_kernel {
    int n; // Number of scalars in a value
    const PA *a_ptr;
    const CA *a_col;
    const VA *a_val;
    const PB *b_ptr;
    const CB *b_col;
    VB       *b_val;
    int      *mismatch;

    __host__ __device__ void operator()(ptrdiff_t i) const {
        const ptrdiff_t beg = b_ptr[i], end = b_ptr[i+1];
        if (static_cast<ptrdiff_t>(a_ptr[i]) != beg || static_cast<ptrdiff_t>(a_ptr[i+1]) != end) {
            *mismatch = 1;
            return;
        }
        for(ptrdiff_t j = beg; j < end; ++j) {
            if (static_cast<ptrdiff_t>(a_col[j]) != static_cast<ptrdiff_t>(b_col[j])) { *mismatch = 1; return; }
            for(ptrdiff_t k = j * n; k < (j + 1) * n; ++k) b_val[k] = static_cast<VB>(a_val[k]);
        }
    }
};

//---------------------------------------------------------------------------
// Diagonals and spectral radius
//---------------------------------------------------------------------------

// Position of the element in the row i, column c, or end of the row if there is none.
template <typename C, typename P>
__host__ __device__ P find_element(const P *ptr, const C *col, ptrdiff_t i, ptrdiff_t c) {
    P lo = ptr[i], hi = ptr[i+1];
    const P end = hi;
    while(lo < hi) {
        const P m = lo + (hi - lo) / 2;
        if (col[m] < c) lo = m + 1; else hi = m;
    }
    return (lo < end && col[lo] == c) ? lo : end;
}

// Position of the diagonal element, or end of the row if there is none.
template <typename C, typename P>
__host__ __device__ P find_diagonal(const P *ptr, const C *col, ptrdiff_t i) {
    return find_element(ptr, col, i, i);
}

template <typename C, typename P, typename V>
struct diagonal_kernel {
    const P *ptr;
    const C *col;
    const V *val;
    V       *dia;
    bool    invert;

    __host__ __device__ void operator()(ptrdiff_t i) const {
        const P j = find_diagonal(ptr, col, i);
        V d = (j < ptr[i+1]) ? val[j] : V::zero();
        if (invert) d = d.is_zero() ? V::constant_diagonal(1) : d.inverse();
        dia[i] = d;
    }
};

template <typename C, typename P, typename V, typename T>
struct spai0_kernel {
    const P *ptr;
    const C *col;
    const V *val;
    V       *dia;
    T        l1_limit;

    __host__ __device__ void operator()(ptrdiff_t i) const {
        V num = V::zero();
        T den = T();
        T sum = T();
        for(P j = ptr[i]; j < ptr[i+1]; ++j) {
            const T norm = val[j].norm();
            den += norm * norm;
            sum += norm;
            if (col[j] == i) num += val[j];
        }
        if (l1_limit > 0) {
            const T lim = num.norm() * sum / l1_limit;
            if (den < lim) den = lim;
        }
        dia[i] = (1 / den) * num;
    }
};

template <typename C, typename P, typename V, typename T>
struct l1_diagonal_kernel {
    const P *ptr;
    const C *col;
    const V *val;
    V       *dia;

    __host__ __device__ void operator()(ptrdiff_t i) const {
        V d = V::zero();
        T s = T();
        for(P j = ptr[i]; j < ptr[i+1]; ++j) {
            if (col[j] == i) d += val[j]; else s += val[j].norm();
        }
        if (d.is_zero() && s == T())
            d = V::constant_diagonal(1);
        else
            d += V::constant_diagonal(d.trace() < T() ? -s : s);
        dia[i] = d.inverse();
    }
};

template <bool scale, typename C, typename P, typename V, typename T>
struct gershgorin_kernel {
    const P *ptr;
    const C *col;
    const V *val;

    __host__ __device__ T operator()(ptrdiff_t i) const {
        T s = T();
        for(P j = ptr[i]; j < ptr[i+1]; ++j) s += val[j].norm();
        if (scale) {
            const P j = find_diagonal(ptr, col, i);
            if (j < ptr[i+1]) s *= val[j].inverse().norm();
        }
        return s;
    }
};

// Pseudorandom number that only depends on the argument (splitmix64).
__host__ __device__ inline uint64_t hash_index(uint64_t i) {
    i += UINT64_C(0x9E3779B97F4A7C15);
    i = (i ^ (i >> 30)) * UINT64_C(0xBF58476D1CE4E5B9);
    i = (i ^ (i >> 27)) * UINT64_C(0x94D049BB133111EB);
    return i ^ (i >> 31);
}

template <typename T, int N>
struct random_vector_kernel {
    T *x;
    __host__ __device__ void operator()(ptrdiff_t i) const {
        // All unknowns of a block have the same value, as in the host version.
        x[i] = static_cast<T>(static_cast<double>(hash_index(i / N) >> 11) / 4503599627370496.0 - 1);
    }
};

// y = A * x or y = D^-1 * A * x
template <bool scale, typename C, typename P, typename V, typename T, int N>
struct power_iteration_kernel {
    const P *ptr;
    const C *col;
    const V *val;
    const T *x;
    T       *y;

    __host__ __device__ void operator()(ptrdiff_t i) const {
        T s[N];
        for(int k = 0; k < N; ++k) s[k] = T();
        for(P j = ptr[i]; j < ptr[i+1]; ++j) {
            const T *b = x + static_cast<ptrdiff_t>(col[j]) * N;
            for(int k = 0; k < N; ++k)
                for(int l = 0; l < N; ++l)
                    s[k] += val[j].v[k * N + l] * b[l];
        }

        const P d = scale ? find_diagonal(ptr, col, i) : ptr[i+1];
        if (d < ptr[i+1]) {
            const V D = val[d].inverse();
            for(int k = 0; k < N; ++k) {
                T r = T();
                for(int l = 0; l < N; ++l) r += D.v[k * N + l] * s[l];
                y[i * N + k] = r;
            }
        } else {
            for(int k = 0; k < N; ++k) y[i * N + k] = s[k];
        }
    }
};

// Sum over the blocks of |<x_i, y_i>|, see backend::spectral_radius().
template <typename T, int N>
struct abs_dot_kernel {
    const T *x;
    const T *y;
    __host__ __device__ T operator()(ptrdiff_t i) const {
        T s = T();
        for(int k = 0; k < N; ++k) s += x[i * N + k] * y[i * N + k];
        return s < T() ? -s : s;
    }
};

template <class Kernel, typename T, class Op>
T reduce_index(size_t n, const Kernel &k, T init, Op op) {
    return thrust::transform_reduce(thrust::device,
            thrust::counting_iterator<ptrdiff_t>(0),
            thrust::counting_iterator<ptrdiff_t>(n),
            k, init, op);
}

//---------------------------------------------------------------------------
// Aggregation
//---------------------------------------------------------------------------

template <typename C, typename P, typename V, typename T>
struct strong_connection_kernel {
    const P *ptr;
    const C *col;
    const V *val;
    const V *dia;
    T       eps_squared;
    bool    symmetrize;
    char    *strong;
    ptrdiff_t *id;

    __host__ __device__ void operator()(ptrdiff_t i) const {
        const V eps_dia = eps_squared * dia[i];
        ptrdiff_t state = -2;
        for(P j = ptr[i]; j < ptr[i+1]; ++j) {
            const C c = col[j];
            bool s = false;
            if (c != i) {
                const T eps = (eps_dia * dia[c]).trace();
                const T sij = (val[j] * val[j]).trace();
                s = symmetrize ? symmetrized(eps, sij, i, c) : eps < sij;
            }
            strong[j] = s;
            if (s) state = -1;
        }
        id[i] = state;
    }

    // Same as coarsening::detail::symmetrized_strong.
    __host__ __device__ bool symmetrized(T eps, T sij, ptrdiff_t i, C c) const {
        using std::sqrt;

        if (T() < sij && 4 * eps < sij) return true;

        const P k = find_element(ptr, col, c, i);
        const T sji = (k < ptr[c+1]) ? (val[k] * val[k]).trace() : sij;
        if (sij == sji) return eps < sij;

        const T b = (sqrt(sij > T() ? sij : T()) + sqrt(sji > T() ? sji : T())) / 2;
        return eps < b * b;
    }
};

// Signed definition of the strong connections, for the rows of the matrix only.
// See coarsening::detail::signed_strength.
template <typename C, typename P, typename V, typename T>
struct signed_strength_kernel {
    const P *ptr;
    const C *col;
    const V *val;
    const V *dia;
    T       eps;
    char    *strong;

    __host__ __device__ void operator()(ptrdiff_t i) const {
        const T sign = dia[i].trace() < T() ? T(1) : T(-1);

        T max = T();
        for(P j = ptr[i]; j < ptr[i+1]; ++j) {
            const T v = sign * val[j].trace();
            if (col[j] != i && max < v) max = v;
        }

        for(P j = ptr[i]; j < ptr[i+1]; ++j) {
            const T v = sign * val[j].trace();
            strong[j] = col[j] != i && T() < v && eps * max <= v;
        }
    }
};

// Union of the strong connections and their transpose.
template <typename C, typename P>
struct symmetrize_connections_kernel {
    const P *ptr;
    const C *col;
    const char *src;
    char    *strong;
    ptrdiff_t *id;

    __host__ __device__ void operator()(ptrdiff_t i) const {
        ptrdiff_t state = -2;
        for(P j = ptr[i]; j < ptr[i+1]; ++j) {
            const C c = col[j];
            bool s = src[j];
            if (!s && c != i) {
                const P k = find_element(ptr, col, c, i);
                s = k < ptr[c+1] && src[k];
            }
            strong[j] = s;
            if (s) state = -1;
        }
        id[i] = state;
    }
};

// Priority of a node: its state, a pseudorandom number, and the node index.
/* The index makes the priorities unique. Nodes that are out of the game have
 * zero priority. */
struct mis2_key {
    static const int index_bits = 40;
    static const uint64_t undecided = UINT64_C(1) << 62;
    static const uint64_t selected  = UINT64_C(2) << 62;

    __host__ __device__ static uint64_t get(ptrdiff_t i) {
        return undecided
            | (hash_index(i) >> (64 - 62 + index_bits) << index_bits)
            | static_cast<uint64_t>(i);
    }
};

struct mis2_init_kernel {
    const ptrdiff_t *id;
    uint64_t *key;
    __host__ __device__ void operator()(ptrdiff_t i) const {
        key[i] = id[i] == -1 ? mis2_key::get(i) : 0;
    }
};

// Maximum of the priorities among the strong neighbors and the node itself.
template <typename C, typename P>
struct mis2_max_kernel {
    const P *ptr;
    const C *col;
    const char *strong;
    const ptrdiff_t *id;
    const uint64_t *src;
    uint64_t *dst;

    __host__ __device__ void operator()(ptrdiff_t i) const {
        uint64_t m = 0;
        if (id[i] == -1) {
            m = src[i];
            for(P j = ptr[i]; j < ptr[i+1]; ++j)
                if (strong[j] && src[col[j]] > m) m = src[col[j]];
        }
        dst[i] = m;
    }
};

struct mis2_update_kernel {
    const uint64_t *max;
    uint64_t *key;
    __host__ __device__ void operator()(ptrdiff_t i) const {
        if (!(key[i] & mis2_key::undecided)) return;
        if (max[i] == key[i])
            key[i] ^= mis2_key::undecided | mis2_key::selected;
        else if (max[i] & mis2_key::selected)
            key[i] = 0;
    }
};

struct mis2_undecided {
    __host__ __device__ bool operator()(uint64_t key) const {
        return key & mis2_key::undecided;
    }
};

struct mis2_selected {
    __host__ __device__ ptrdiff_t operator()(uint64_t key) const {
        return (key & mis2_key::selected) ? 1 : 0;
    }
};

struct aggregate_roots_kernel {
    const uint64_t  *key;
    const ptrdiff_t *number;
    ptrdiff_t *id;
    __host__ __device__ void operator()(ptrdiff_t i) const {
        if (key[i] & mis2_key::selected) id[i] = number[i];
    }
};

// Joins the undefined nodes to the aggregates of their strong neighbors.
/* The aggregate with the largest number of connections to the node is
 * preferred. */
template <typename C, typename P>
struct join_aggregates_kernel {
    const P *ptr;
    const C *col;
    const char *strong;
    const ptrdiff_t *src;
    ptrdiff_t *dst;

    __host__ __device__ void operator()(ptrdiff_t i) const {
        ptrdiff_t best = src[i];
        if (best == -1) {
            int best_count = 0;
            for(P j = ptr[i]; j < ptr[i+1]; ++j) {
                if (!strong[j]) continue;
                const ptrdiff_t a = src[col[j]];
                if (a < 0 || a == best) continue;

                int count = 0;
                for(P k = j; k < ptr[i+1]; ++k)
                    if (strong[k] && src[col[k]] == a) ++count;

                if (count > best_count) {
                    best_count = count;
                    best = a;
                }
            }
        }
        dst[i] = best;
    }
};

struct is_aggregated_kernel {
    const ptrdiff_t *id;
    size_t *size;
    __host__ __device__ void operator()(ptrdiff_t i) const { size[i] = id[i] >= 0 ? 1 : 0; }
};

template <typename C, typename P, typename V>
struct tentative_prolongation_kernel {
    const ptrdiff_t *id;
    const P *ptr;
    C       *col;
    V       *val;
    __host__ __device__ void operator()(ptrdiff_t i) const {
        if (id[i] >= 0) {
            col[ptr[i]] = static_cast<C>(id[i]);
            val[ptr[i]] = V::constant_diagonal(1);
        }
    }
};

//---------------------------------------------------------------------------
// Removal of the small entries, see amgcl/coarsening/detail/drop.hpp
//---------------------------------------------------------------------------

// The entries smaller than this are lumped to the diagonal of the row.
template <typename P, typename V, typename T>
__host__ __device__ T lump_threshold(const P *ptr, const V *val, ptrdiff_t i, T tol) {
    T m = T();
    for(P j = ptr[i], e = ptr[i+1]; j < e; ++j) {
        const T v = val[j].norm();
        if (v > m) m = v;
    }
    return tol * m;
}

// Rows without the diagonal are copied as is.
template <typename C, typename P, typename V, typename T>
struct lump_size_kernel {
    const P *ptr;
    const C *col;
    const V *val;
    size_t  *size;
    T       tol;

    __host__ __device__ void operator()(ptrdiff_t i) const {
        const P beg = ptr[i], end = ptr[i+1];
        if (find_diagonal(ptr, col, i) == end) { size[i] = end - beg; return; }

        const T eps = lump_threshold(ptr, val, i, tol);
        size_t w = 0;
        for(P j = beg; j < end; ++j)
            if (col[j] == i || !(val[j].norm() < eps)) ++w;
        size[i] = w;
    }
};

template <typename C, typename P, typename V, typename T>
struct lump_fill_kernel {
    const P *ptr;
    const C *col;
    const V *val;
    const P *b_ptr;
    C       *b_col;
    V       *b_val;
    T       tol;

    __host__ __device__ void operator()(ptrdiff_t i) const {
        const P beg = ptr[i], end = ptr[i+1];
        const bool lump = find_diagonal(ptr, col, i) != end;
        const T eps = lump ? lump_threshold(ptr, val, i, tol) : T();

        P head = b_ptr[i], dia = head;
        V removed = V::zero();
        for(P j = beg; j < end; ++j) {
            if (col[j] == i || !(val[j].norm() < eps)) {
                if (col[j] == i) dia = head;
                b_col[head] = col[j];
                b_val[head] = val[j];
                ++head;
            } else {
                removed += val[j];
            }
        }
        if (lump) b_val[dia] += removed;
    }
};

// Keeps the pattern of the matrix B. The flag is set if this is not possible.
template <typename C, typename P, typename V, typename T>
struct lump_to_pattern_kernel {
    const P *ptr;
    const C *col;
    const V *val;
    const P *b_ptr;
    const C *b_col;
    V       *b_val;
    int     *mismatch;
    T       tol;

    __host__ __device__ void operator()(ptrdiff_t i) const {
        const P beg = ptr[i], end = ptr[i+1], b_end = b_ptr[i+1];
        const T eps = lump_threshold(ptr, val, i, tol);

        P head = b_ptr[i], dia = b_end;
        V removed = V::zero();
        bool bad = false;
        for(P j = beg; j < end; ++j) {
            if (head < b_end && b_col[head] == col[j]) {
                if (col[j] == i) dia = head;
                b_val[head++] = val[j];
            } else {
                if (!(val[j].norm() <= eps)) bad = true;
                removed += val[j];
            }
        }

        if (head != b_end) bad = true;

        if (dia != b_end)
            b_val[dia] += removed;
        else if (end - beg != b_end - b_ptr[i])
            bad = true;

        if (bad) *mismatch = 1;
    }
};

//---------------------------------------------------------------------------
// Prolongation smoother
//---------------------------------------------------------------------------
template <typename C, typename P>
struct filtered_size_kernel {
    const P *ptr;
    const C *col;
    const char *strong;
    size_t *size;

    __host__ __device__ void operator()(ptrdiff_t i) const {
        size_t n = 0;
        for(P j = ptr[i]; j < ptr[i+1]; ++j)
            if (strong[j] || col[j] == i) ++n;
        size[i] = n;
    }
};

// S = I - omega * D^-1 * A^F, see coarsening::smoothed_aggregation.
template <typename C, typename P, typename V, typename T>
struct prolongation_smoother_kernel {
    const P *ptr;
    const C *col;
    const V *val;
    const char *strong;
    T omega;
    bool distributed_lumping;

    const P *s_ptr;
    C       *s_col;
    V       *s_val;

    __host__ __device__ void operator()(ptrdiff_t i) const {
        // Diagonal of the filtered matrix is the original matrix diagonal
        // minus its weak connections.
        V dia = V::zero();
        for(P j = ptr[i]; j < ptr[i+1]; ++j)
            if (!strong[j]) dia += val[j];

        // See coarsening::detail::distributed_lumping.
        V dropped = V::zero();
        T total = T();
        bool distribute = false;
        if (distributed_lumping) {
            V d = V::zero();
            for(P j = ptr[i]; j < ptr[i+1]; ++j) {
                if (col[j] == i) d = val[j];
                if (col[j] == i || strong[j]) total += val[j].norm(); else dropped += val[j];
            }
            const T sd = dropped.trace(), dd = d.trace();
            distribute = ((sd < T() && T() < dd) || (T() < sd && dd < T())) && T() < total;
            if (distribute) {
                dia = d;
                dia += (d.norm() / total) * dropped;
            }
        }

        if (!dia.is_zero()) dia = (-omega) * dia.inverse();

        P head = s_ptr[i];
        for(P j = ptr[i]; j < ptr[i+1]; ++j) {
            if (col[j] == i)
                s_val[head] = V::constant_diagonal(1 - omega);
            else if (strong[j]) {
                V v = val[j];
                if (distribute) v += (val[j].norm() / total) * dropped;
                s_val[head] = dia * v;
            }
            else
                continue;
            s_col[head++] = col[j];
        }
    }
};

} // namespace detail

//---------------------------------------------------------------------------
// Matrix operations
//---------------------------------------------------------------------------

/// Number of references to the data of the matrix from the backend matrices.
template <typename V, typename C, typename P>
long shared_views(const device_csr<V, C, P> &A) {
    // One of the users is accounted for by the pointer to the matrix.
    const long n = A.view.use_count();
    return n > 1 ? n - 1 : 0;
}

/// Sort rows of the matrix column-wise.
template <typename V, typename C, typename P>
void sort_rows(device_csr<V, C, P> &A) {
    typedef typename detail::csr_view<V, C, P>::value value;
    detail::sort_rows_kernel<C, P, value> k = {
        detail::raw_data(A.ptr), detail::raw_data(A.col), detail::mutable_values(A)
    };
    detail::for_each_index(A.nrows, k);
}

/// Scale matrix values.
template <typename V, typename C, typename P, typename T>
void scale(device_csr<V, C, P> &A, T s) {
    typedef typename device_csr<V, C, P>::scalar_type scalar;
    detail::scale_kernel<scalar> k = { detail::raw_data(A.val), static_cast<scalar>(s) };
    detail::for_each_index(A.val.size(), k);
}

/// Transpose of a sparse matrix.
template <typename V, typename C, typename P>
std::shared_ptr< device_csr<V, C, P> > transpose(const device_csr<V, C, P> &A) {
    typedef typename detail::csr_view<V, C, P>::value value;
    detail::csr_view<V, C, P> a(A);

    detail::check_index_range<C, P>(A.nrows, A.nnz);

    thrust::device_vector<C> row(A.nnz);
    {
        detail::expand_rows_kernel<C, P> k = { a.ptr, detail::raw_data(row) };
        detail::for_each_index(A.nrows, k);
    }

    // The sort is stable, so the rows of the result are sorted.
    thrust::device_vector<C> key(A.col);
    thrust::device_vector<P> order(A.nnz);
    thrust::sequence(order.begin(), order.end());
    thrust::stable_sort_by_key(key.begin(), key.end(), order.begin());

    auto T = std::make_shared< device_csr<V, C, P> >();
    T->nrows = A.ncols;
    T->ncols = A.nrows;
    T->nnz   = A.nnz;
    T->ptr.resize(T->nrows + 1);
    T->col.resize(T->nnz);
    T->val.resize(A.val.size());

    thrust::lower_bound(key.begin(), key.end(),
            thrust::counting_iterator<C>(0),
            thrust::counting_iterator<C>(static_cast<C>(T->nrows)),
            T->ptr.begin());
    T->ptr[T->nrows] = static_cast<P>(T->nnz);

    detail::transpose_kernel<C, P, value> k = {
        detail::raw_data(order), detail::raw_data(row), a.val,
        detail::raw_data(T->col), detail::mutable_values(*T)
    };
    detail::for_each_index(T->nnz, k);

    return T;
}

/// Compute values of the product C = A * B using the known sparsity pattern of C.
/** Returns false if the pattern does not contain all of the nonzeros. */
template <typename V, typename C, typename P>
bool spgemm_numeric(
        const device_csr<V, C, P> &A, const device_csr<V, C, P> &B, device_csr<V, C, P> &M)
{
    typedef typename detail::csr_view<V, C, P>::value value;

    if (A.ncols != B.nrows || M.nrows != A.nrows || M.ncols != B.ncols) return false;

    detail::csr_view<V, C, P> a(A), b(B), m(M);

    detail::numeric_product_kernel<C, P, value> k = {
        a.ptr, a.col, a.val, b.ptr, b.col, b.val, m.ptr, m.col,
        detail::mutable_values(M), M.mismatch_flag()
    };
    detail::for_each_index(A.nrows, k);

    return !M.take_mismatch();
}

/// Copy the values of A to B if the matrices have the same sparsity pattern.
/** Returns false otherwise, the values of B are not usable then. */
template <typename VA, typename CA, typename PA, typename VB, typename CB, typename PB>
bool copy_values(const device_csr<VA, CA, PA> &A, device_csr<VB, CB, PB> &B) {
    static const int N = device_csr<VB, CB, PB>::block_size;
    static_assert(device_csr<VA, CA, PA>::block_size == N, "The matrices should have the same block size");

    if (A.nrows != B.nrows || A.ncols != B.ncols || A.nnz != B.nnz) return false;

    detail::same_pattern_kernel<
        CA, PA, typename device_csr<VA, CA, PA>::scalar_type,
        CB, PB, typename device_csr<VB, CB, PB>::scalar_type
        > k = {
        N * N, detail::raw_data(A.ptr), detail::raw_data(A.col), detail::raw_data(A.val),
        detail::raw_data(B.ptr), detail::raw_data(B.col), detail::raw_data(B.val),
        B.mismatch_flag()
    };
    detail::for_each_index(B.nrows, k);

    return !B.take_mismatch();
}

/// Matrix-matrix product.
/**
 * The pattern of the product is found with the help of hash tables. The tables
 * for all of the rows may take a lot of memory, so the rows are processed in
 * batches with at most max_slots table elements (unless a single row needs
 * more than that).
 */
template <typename V, typename C, typename P>
std::shared_ptr< device_csr<V, C, P> > product(
        const device_csr<V, C, P> &A, const device_csr<V, C, P> &B,
        bool /*sort*/ = true, size_t max_slots = size_t(1) << 26)
{
    precondition(A.ncols == B.nrows, "Matrix dimensions do not agree in the product");

    const size_t n = A.nrows;
    detail::csr_view<V, C, P> a(A), b(B);

    thrust::device_vector<size_t> offset(n + 1, 0);
    {
        detail::hash_size_kernel<C, P> k = {
            a.ptr, a.col, b.ptr, B.ncols, detail::raw_data(offset)
        };
        detail::for_each_index(n, k);
    }
    thrust::exclusive_scan(offset.begin(), offset.end(), offset.begin(), size_t(0));

    // Split the rows into batches.
    std::vector<size_t> batch(1, 0);
    size_t table_size = 0;
    for(size_t beg = 0, base = 0; beg < n; ) {
        size_t end = thrust::upper_bound(
                offset.begin() + beg, offset.end(), base + max_slots) - offset.begin() - 1;
        if (end == beg) ++end;

        const size_t next = offset[end];
        table_size = std::max(table_size, next - base);
        batch.push_back(end);

        beg  = end;
        base = next;
    }

    thrust::device_vector<size_t> width(n + 1, 0);
    std::vector< thrust::device_vector<C> > part(batch.size() - 1);
    {
        thrust::device_vector<C> table(table_size);

        for(size_t p = 0; p < part.size(); ++p) {
            const size_t first = batch[p];
            const size_t rows  = batch[p+1] - first;
            const size_t base  = offset[first];

            detail::symbolic_product_kernel<C, P> s = {
                a.ptr, a.col, b.ptr, b.col,
                detail::raw_data(offset), base, detail::raw_data(table), detail::raw_data(width)
            };
            thrust::for_each(thrust::device,
                    thrust::counting_iterator<ptrdiff_t>(first),
                    thrust::counting_iterator<ptrdiff_t>(first + rows),
                    s);

            thrust::device_vector<size_t> start(rows + 1, 0);
            thrust::copy(width.begin() + first, width.begin() + first + rows, start.begin());
            thrust::exclusive_scan(start.begin(), start.end(), start.begin(), size_t(0));

            part[p].resize(start.back());

            detail::compress_product_kernel<C> c = {
                detail::raw_data(offset), detail::raw_data(width), detail::raw_data(start),
                first, base, detail::raw_data(table), detail::raw_data(part[p])
            };
            detail::for_each_index(rows, c);
        }
    }

    auto M = std::make_shared< device_csr<V, C, P> >();
    M->nrows = n;
    M->ncols = B.ncols;
    M->nnz   = detail::sizes_to_pointers(width, M->ptr);

    if (part.size() == 1) {
        M->col.swap(part[0]);
    } else {
        M->col.resize(M->nnz);
        size_t head = 0;
        for(auto &p : part) {
            thrust::copy(p.begin(), p.end(), M->col.begin() + head);
            head += p.size();
            thrust::device_vector<C>().swap(p);
        }
    }

    M->val.resize(M->nnz * device_csr<V, C, P>::block_size * device_csr<V, C, P>::block_size);
    precondition(spgemm_numeric(A, B, *M), "Unexpected sparsity pattern of the matrix product");

    return M;
}

namespace detail {

// Allocates the diagonal in the format of the backend and returns the pointer to its data.
template <typename real, class Enable = void>
struct device_diagonal {
    typedef typename math::scalar_of<real>::type scalar;
    typedef thrust::device_vector<scalar> type;
    static std::shared_ptr<type> create(size_t n) { return std::make_shared<type>(n); }
    static scalar* data(type &d) { return raw_data(d); }
};

template <typename real>
struct device_diagonal<real,
    typename std::enable_if<(math::static_rows<real>::value > 1)>::type
    >
{
    typedef typename math::scalar_of<real>::type scalar;
    typedef device_block_diagonal<real> type;
    static std::shared_ptr<type> create(size_t n) { return std::make_shared<type>(n); }
    static scalar* data(type &d) { return raw_data(d.val); }
};

} // namespace detail

/// Matrix diagonal (possibly inverted).
template <typename V, typename C, typename P>
std::shared_ptr<typename detail::device_diagonal<V>::type>
diagonal(const device_csr<V, C, P> &A, bool invert = false) {
    typedef typename detail::csr_view<V, C, P>::value value;
    typedef detail::device_diagonal<V> diag;

    detail::csr_view<V, C, P> a(A);
    auto dia = diag::create(A.nrows);

    detail::diagonal_kernel<C, P, value> k = {
        a.ptr, a.col, a.val, reinterpret_cast<value*>(diag::data(*dia)), invert
    };
    detail::for_each_index(A.nrows, k);

    return dia;
}

/// Diagonal approximation to the matrix inverse, see relaxation::spai0.
/** This version overwrites the existing diagonal. */
template <typename V, typename C, typename P>
void spai0_diagonal(const device_csr<V, C, P> &A, typename detail::device_diagonal<V>::type &dia,
        typename math::scalar_of<V>::type l1_limit)
{
    typedef typename detail::csr_view<V, C, P>::value  value;
    typedef typename detail::csr_view<V, C, P>::scalar scalar;
    typedef detail::device_diagonal<V> diag;

    detail::csr_view<V, C, P> a(A);

    detail::spai0_kernel<C, P, value, scalar> k = {
        a.ptr, a.col, a.val, reinterpret_cast<value*>(diag::data(dia)), scalar(l1_limit)
    };
    detail::for_each_index(A.nrows, k);
}

/// Diagonal approximation to the matrix inverse, see relaxation::spai0.
template <typename V, typename C, typename P>
std::shared_ptr<typename detail::device_diagonal<V>::type>
spai0_diagonal(const device_csr<V, C, P> &A, typename math::scalar_of<V>::type l1_limit = 0) {
    auto dia = detail::device_diagonal<V>::create(A.nrows);
    spai0_diagonal(A, *dia, l1_limit);
    return dia;
}

/// Inverted diagonal of the l1-Jacobi method, see relaxation::l1_diagonal.
template <typename V, typename C, typename P>
std::shared_ptr<typename detail::device_diagonal<V>::type>
l1_diagonal(const device_csr<V, C, P> &A) {
    typedef typename detail::csr_view<V, C, P>::value  value;
    typedef typename detail::csr_view<V, C, P>::scalar scalar;
    typedef detail::device_diagonal<V> diag;

    detail::csr_view<V, C, P> a(A);
    auto dia = diag::create(A.nrows);

    detail::l1_diagonal_kernel<C, P, value, scalar> k = {
        a.ptr, a.col, a.val, reinterpret_cast<value*>(diag::data(*dia))
    };
    detail::for_each_index(A.nrows, k);

    return dia;
}

/// Estimate spectral radius of the matrix, see the version for the builtin backend.
template <bool scale, typename V, typename C, typename P>
typename math::scalar_of<V>::type
spectral_radius(const device_csr<V, C, P> &A, int power_iters = 0) {
    typedef typename detail::csr_view<V, C, P>::value  value;
    typedef typename detail::csr_view<V, C, P>::scalar scalar;
    static const int N = device_csr<V, C, P>::block_size;

    const size_t n = A.nrows;
    detail::csr_view<V, C, P> a(A);

    if (power_iters <= 0) {
        detail::gershgorin_kernel<scale, C, P, value, scalar> k = { a.ptr, a.col, a.val };
        return detail::reduce_index(n, k, scalar(), thrust::maximum<scalar>());
    }

    thrust::device_vector<scalar> b0(n * N), b1(n * N);
    {
        detail::random_vector_kernel<scalar, N> k = { detail::raw_data(b0) };
        detail::for_each_index(b0.size(), k);
    }

    auto dot = [n](const thrust::device_vector<scalar> &x, const thrust::device_vector<scalar> &y) {
        detail::abs_dot_kernel<scalar, N> k = { detail::raw_data(x), detail::raw_data(y) };
        return detail::reduce_index(n, k, scalar(), thrust::plus<scalar>());
    };

    auto normalize = [](thrust::device_vector<scalar> &x, scalar norm) {
        detail::scale_kernel<scalar> k = { detail::raw_data(x), 1 / std::sqrt(norm) };
        detail::for_each_index(x.size(), k);
    };

    normalize(b0, dot(b0, b0));

    scalar radius = 0;
    for(int iter = 0; iter < power_iters; ++iter) {
        if (iter) {
            normalize(b1, dot(b1, b1));
            b0.swap(b1);
        }

        detail::power_iteration_kernel<scale, C, P, value, scalar, N> k = {
            a.ptr, a.col, a.val, detail::raw_data(b0), detail::raw_data(b1)
        };
        detail::for_each_index(n, k);

        radius = dot(b1, b0);
    }

    return radius;
}

//---------------------------------------------------------------------------
// Aggregation-based coarsening
//---------------------------------------------------------------------------

/// Parallel version of coarsening::plain_aggregates.
/**
 * The strong connections are defined in the same way as in the host version.
 * The greedy algorithm used there is sequential, so here the aggregates are
 * built around the nodes from a maximal independent set of distance two:
 * N. Bell, S. Dalton, L. Olson, Exposing fine-grained parallelism in algebraic
 * multigrid methods, SIAM J. Sci. Comput. 34 (2012) C123-C152.
 *
 * The result does not depend on the device or on the number of its threads.
 */
struct device_aggregates {
    size_t count;
    thrust::device_vector<char>      strong_connection;
    thrust::device_vector<ptrdiff_t> id;

    device_aggregates() : count(0) {}

    template <typename V, typename C, typename P>
    device_aggregates(const device_csr<V, C, P> &A, float eps_strong,
            bool symmetrize = true, float eps_signed = 0)
        : count(0), strong_connection(A.nnz), id(A.nrows)
    {
        typedef typename detail::csr_view<V, C, P>::value  value;
        typedef typename detail::csr_view<V, C, P>::scalar scalar;

        const size_t n = A.nrows;
        precondition(n < (size_t(1) << detail::mis2_key::index_bits), "The matrix is too big");

        detail::csr_view<V, C, P> a(A);
        const char *strong = detail::raw_data(strong_connection);

        {
            auto dia = diagonal(A);
            const value *d = reinterpret_cast<const value*>(detail::device_diagonal<V>::data(*dia));

            if (eps_signed > 0) {
                thrust::device_vector<char> tmp(A.nnz);

                detail::signed_strength_kernel<C, P, value, scalar> k = {
                    a.ptr, a.col, a.val, d, eps_signed, detail::raw_data(tmp)
                };
                detail::for_each_index(n, k);

                detail::symmetrize_connections_kernel<C, P> s = {
                    a.ptr, a.col, detail::raw_data(tmp),
                    detail::raw_data(strong_connection), detail::raw_data(id)
                };
                detail::for_each_index(n, s);
            } else {
                detail::strong_connection_kernel<C, P, value, scalar> k = {
                    a.ptr, a.col, a.val, d, eps_strong * eps_strong, symmetrize,
                    detail::raw_data(strong_connection), detail::raw_data(id)
                };
                detail::for_each_index(n, k);
            }
        }

        thrust::device_vector<uint64_t> key(n);
        {
            thrust::device_vector<uint64_t> m1(n), m2(n);

            detail::mis2_init_kernel init = { detail::raw_data(id), detail::raw_data(key) };
            detail::for_each_index(n, init);

            // At least the undecided node with the highest priority is decided
            // on each iteration, so the loop always ends.
            while(thrust::count_if(key.begin(), key.end(), detail::mis2_undecided())) {
                detail::mis2_max_kernel<C, P> k1 = {
                    a.ptr, a.col, strong, detail::raw_data(id),
                    detail::raw_data(key), detail::raw_data(m1)
                };
                detail::for_each_index(n, k1);

                detail::mis2_max_kernel<C, P> k2 = {
                    a.ptr, a.col, strong, detail::raw_data(id),
                    detail::raw_data(m1), detail::raw_data(m2)
                };
                detail::for_each_index(n, k2);

                detail::mis2_update_kernel update = { detail::raw_data(m2), detail::raw_data(key) };
                detail::for_each_index(n, update);
            }
        }

        // Number the selected nodes.
        thrust::device_vector<ptrdiff_t> tmp(n + 1, 0);
        thrust::transform(key.begin(), key.end(), tmp.begin(), detail::mis2_selected());
        thrust::exclusive_scan(tmp.begin(), tmp.end(), tmp.begin(), ptrdiff_t(0));
        count = tmp.back();

        if (!count) throw error::empty_level();

        detail::aggregate_roots_kernel roots = {
            detail::raw_data(key), detail::raw_data(tmp), detail::raw_data(id)
        };
        detail::for_each_index(n, roots);

        // The rest of the nodes are at most two steps away from the selected ones.
        for(int step = 0; step < 2; ++step) {
            thrust::copy(id.begin(), id.end(), tmp.begin());
            detail::join_aggregates_kernel<C, P> join = {
                a.ptr, a.col, strong, detail::raw_data(tmp), detail::raw_data(id)
            };
            detail::for_each_index(n, join);
        }
    }

    /// Piecewise constant prolongation operator.
    template <class Matrix>
    std::shared_ptr<Matrix> tentative_prolongation() const {
        typedef typename Matrix::value_type V;
        typedef typename Matrix::col_type   C;
        typedef typename Matrix::ptr_type   P;
        typedef typename detail::csr_view<V, C, P>::value value;

        const size_t n = id.size();

        thrust::device_vector<size_t> size(n + 1, 0);
        detail::is_aggregated_kernel s = { detail::raw_data(id), detail::raw_data(size) };
        detail::for_each_index(n, s);

        auto T = std::make_shared<Matrix>();
        T->nrows = n;
        T->ncols = count;
        T->nnz   = detail::sizes_to_pointers(size, T->ptr);
        T->col.resize(T->nnz);
        T->val.resize(T->nnz * Matrix::block_size * Matrix::block_size);

        detail::tentative_prolongation_kernel<C, P, value> k = {
            detail::raw_data(id), detail::raw_data(T->ptr),
            detail::raw_data(T->col), detail::mutable_values(*T)
        };
        detail::for_each_index(n, k);

        return T;
    }
};

/// Lumps the small entries of the square matrix to its diagonal.
/** See coarsening::detail::lump_small() for the version that works on the host. */
template <typename V, typename C, typename P>
std::shared_ptr< device_csr<V, C, P> > lump_small(const device_csr<V, C, P> &A, float tol) {
    typedef typename detail::csr_view<V, C, P>::value  value;
    typedef typename detail::csr_view<V, C, P>::scalar scalar;
    static const int N = device_csr<V, C, P>::block_size;

    detail::csr_view<V, C, P> a(A);

    thrust::device_vector<size_t> size(A.nrows + 1, 0);
    {
        detail::lump_size_kernel<C, P, value, scalar> k = {
            a.ptr, a.col, a.val, detail::raw_data(size), static_cast<scalar>(tol)
        };
        detail::for_each_index(A.nrows, k);
    }

    auto B = std::make_shared< device_csr<V, C, P> >();
    B->nrows = A.nrows;
    B->ncols = A.ncols;
    B->nnz   = detail::sizes_to_pointers(size, B->ptr);
    B->col.resize(B->nnz);
    B->val.resize(B->nnz * N * N);

    detail::lump_fill_kernel<C, P, value, scalar> k = {
        a.ptr, a.col, a.val,
        detail::raw_data(B->ptr), detail::raw_data(B->col), detail::mutable_values(*B),
        static_cast<scalar>(tol)
    };
    detail::for_each_index(A.nrows, k);

    return B;
}

/// Lumps the entries of A missing in B to the diagonal of B.
/** See coarsening::detail::lump_to_pattern() for the version that works on the host. */
template <typename V, typename C, typename P>
bool lump_to_pattern(const device_csr<V, C, P> &A, float tol, device_csr<V, C, P> &B) {
    typedef typename detail::csr_view<V, C, P>::value  value;
    typedef typename detail::csr_view<V, C, P>::scalar scalar;

    if (A.nrows != B.nrows || A.ncols != B.ncols) return false;

    detail::csr_view<V, C, P> a(A), b(B);

    detail::lump_to_pattern_kernel<C, P, value, scalar> k = {
        a.ptr, a.col, a.val, b.ptr, b.col, detail::mutable_values(B),
        B.mismatch_flag(), static_cast<scalar>(tol)
    };
    detail::for_each_index(A.nrows, k);

    return !B.take_mismatch();
}

/// Matrix S = I - omega * D^-1 * A^F, see coarsening::smoothed_aggregation.
template <typename V, typename C, typename P>
std::shared_ptr< device_csr<V, C, P> > prolongation_smoother(
        const device_csr<V, C, P> &A,
        const thrust::device_vector<char> &strong_connection,
        typename math::scalar_of<V>::type omega,
        bool distributed_lumping = false)
{
    typedef typename detail::csr_view<V, C, P>::value  value;
    typedef typename detail::csr_view<V, C, P>::scalar scalar;

    detail::csr_view<V, C, P> a(A);
    const char *strong = detail::raw_data(strong_connection);

    thrust::device_vector<size_t> size(A.nrows + 1, 0);
    detail::filtered_size_kernel<C, P> s = { a.ptr, a.col, strong, detail::raw_data(size) };
    detail::for_each_index(A.nrows, s);

    auto S = std::make_shared< device_csr<V, C, P> >();
    S->nrows = A.nrows;
    S->ncols = A.ncols;
    S->nnz   = detail::sizes_to_pointers(size, S->ptr);
    S->col.resize(S->nnz);
    S->val.resize(S->nnz * device_csr<V, C, P>::block_size * device_csr<V, C, P>::block_size);

    detail::prolongation_smoother_kernel<C, P, value, scalar> k = {
        a.ptr, a.col, a.val, strong, omega, distributed_lumping,
        detail::raw_data(S->ptr), detail::raw_data(S->col), detail::mutable_values(*S)
    };
    detail::for_each_index(A.nrows, k);

    return S;
}

} // namespace backend
} // namespace amgcl

#endif
