#ifndef AMGCL_BACKEND_DETAIL_SELL_SIMD_HPP
#define AMGCL_BACKEND_DETAIL_SELL_SIMD_HPP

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
 * \file   amgcl/backend/detail/sell_simd.hpp
 * \brief  Vectorized matrix-vector products for the SELL format.
 */

#include <cstddef>
#include <cstdint>

// The vector instructions are selected at run time with GCC and Clang, and at
// compile time (/arch:AVX2, /arch:AVX512) with MSVC. The portable version is
// used in all other cases, or when AMGCL_NO_SELL_SIMD is defined.
// MinGW does not align the stack for the vector registers.
#if !defined(AMGCL_NO_SELL_SIMD) && !defined(__CUDACC__) && !defined(__HIPCC__) && !defined(__MINGW32__)
#  if defined(__GNUC__) && defined(__x86_64__)
#    define AMGCL_SELL_AVX2
#    define AMGCL_SELL_AVX512
#    define AMGCL_SELL_TARGET_AVX2   __attribute__((target("avx2,fma")))
#    define AMGCL_SELL_TARGET_AVX512 __attribute__((target("avx512f")))
#    define AMGCL_SELL_INLINE        __attribute__((always_inline)) inline
#  elif defined(_MSC_VER) && defined(_M_X64)
#    ifdef __AVX2__
#      define AMGCL_SELL_AVX2
#      define AMGCL_SELL_TARGET_AVX2
#    endif
#    ifdef __AVX512F__
#      define AMGCL_SELL_AVX512
#      define AMGCL_SELL_TARGET_AVX512
#    endif
#    define AMGCL_SELL_INLINE __forceinline
#  endif
#  ifdef AMGCL_SELL_AVX2
#    include <immintrin.h>
#  endif
#endif

namespace amgcl {
namespace backend {
namespace detail {

enum sell_isa_type { sell_portable, sell_avx2, sell_avx512 };

/// The instruction set in use.
/** May be lowered for testing, but should not be raised. */
inline sell_isa_type& sell_isa() {
    static sell_isa_type isa =
#if defined(AMGCL_SELL_AVX512) && defined(__GNUC__)
        __builtin_cpu_supports("avx512f") ? sell_avx512 :
        __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma") ? sell_avx2 :
        sell_portable;
#elif defined(AMGCL_SELL_AVX512)
        sell_avx512;
#elif defined(AMGCL_SELL_AVX2)
        sell_avx2;
#else
        sell_portable;
#endif
    return isa;
}

// Vector operations on `lanes` rows.
//   T -- type of the matrix elements;
//   X -- type of the vector elements, the sum is accumulated in this type.
template <class T, class X> struct sell_ops_avx2   { static const int lanes = 0; };
template <class T, class X> struct sell_ops_avx512 { static const int lanes = 0; };

#ifdef AMGCL_SELL_AVX2
#define AMGCL_SELL_OP static AMGCL_SELL_TARGET_AVX2 AMGCL_SELL_INLINE

struct sell_index_avx2_8 {
    typedef __m256i index;
    AMGCL_SELL_OP index columns(const int32_t *p) { return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)); }
    AMGCL_SELL_OP index scale(index i, int n)     { return _mm256_mullo_epi32(i, _mm256_set1_epi32(n)); }
};

struct sell_index_avx2_4 {
    typedef __m128i index;
    AMGCL_SELL_OP index columns(const int32_t *p) { return _mm_loadu_si128(reinterpret_cast<const __m128i*>(p)); }
    AMGCL_SELL_OP index scale(index i, int n)     { return _mm_mullo_epi32(i, _mm_set1_epi32(n)); }
};

template <> struct sell_ops_avx2<float, float> : sell_index_avx2_8 {
    static const int lanes = 8;
    typedef __m256 reg;
    AMGCL_SELL_OP reg  zero()                       { return _mm256_setzero_ps(); }
    AMGCL_SELL_OP reg  values(const float *p)       { return _mm256_loadu_ps(p); }
    AMGCL_SELL_OP reg  gather(const float *x, index i) { return _mm256_i32gather_ps(x, i, 4); }
    AMGCL_SELL_OP reg  fmadd(reg a, reg b, reg c)   { return _mm256_fmadd_ps(a, b, c); }
    AMGCL_SELL_OP void store(float *p, reg a)       { _mm256_storeu_ps(p, a); }
};

struct sell_ops_avx2_double : sell_index_avx2_4 {
    static const int lanes = 4;
    typedef __m256d reg;
    AMGCL_SELL_OP reg  zero()                        { return _mm256_setzero_pd(); }
    AMGCL_SELL_OP reg  gather(const double *x, index i) { return _mm256_i32gather_pd(x, i, 8); }
    AMGCL_SELL_OP reg  fmadd(reg a, reg b, reg c)    { return _mm256_fmadd_pd(a, b, c); }
    AMGCL_SELL_OP void store(double *p, reg a)       { _mm256_storeu_pd(p, a); }
};

template <> struct sell_ops_avx2<double, double> : sell_ops_avx2_double {
    AMGCL_SELL_OP reg values(const double *p) { return _mm256_loadu_pd(p); }
};

template <> struct sell_ops_avx2<float, double> : sell_ops_avx2_double {
    AMGCL_SELL_OP reg values(const float *p) { return _mm256_cvtps_pd(_mm_loadu_ps(p)); }
};

#undef AMGCL_SELL_OP
#endif

#ifdef AMGCL_SELL_AVX512
#define AMGCL_SELL_OP static AMGCL_SELL_TARGET_AVX512 AMGCL_SELL_INLINE

template <> struct sell_ops_avx512<float, float> {
    static const int lanes = 16;
    typedef __m512  reg;
    typedef __m512i index;
    AMGCL_SELL_OP index columns(const int32_t *p)     { return _mm512_loadu_si512(p); }
    AMGCL_SELL_OP index scale(index i, int n)         { return _mm512_mullo_epi32(i, _mm512_set1_epi32(n)); }
    AMGCL_SELL_OP reg   zero()                        { return _mm512_setzero_ps(); }
    AMGCL_SELL_OP reg   values(const float *p)        { return _mm512_loadu_ps(p); }
    AMGCL_SELL_OP reg   gather(const float *x, index i) { return _mm512_i32gather_ps(i, x, 4); }
    AMGCL_SELL_OP reg   fmadd(reg a, reg b, reg c)    { return _mm512_fmadd_ps(a, b, c); }
    AMGCL_SELL_OP void  store(float *p, reg a)        { _mm512_storeu_ps(p, a); }
};

struct sell_ops_avx512_double {
    static const int lanes = 8;
    typedef __m512d reg;
    typedef __m256i index;
    AMGCL_SELL_OP index columns(const int32_t *p)     { return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)); }
    AMGCL_SELL_OP index scale(index i, int n)         { return _mm256_mullo_epi32(i, _mm256_set1_epi32(n)); }
    AMGCL_SELL_OP reg   zero()                        { return _mm512_setzero_pd(); }
    AMGCL_SELL_OP reg   gather(const double *x, index i) { return _mm512_i32gather_pd(i, x, 8); }
    AMGCL_SELL_OP reg   fmadd(reg a, reg b, reg c)    { return _mm512_fmadd_pd(a, b, c); }
    AMGCL_SELL_OP void  store(double *p, reg a)       { _mm512_storeu_pd(p, a); }
};

template <> struct sell_ops_avx512<double, double> : sell_ops_avx512_double {
    AMGCL_SELL_OP reg values(const double *p) { return _mm512_loadu_pd(p); }
};

template <> struct sell_ops_avx512<float, double> : sell_ops_avx512_double {
    AMGCL_SELL_OP reg values(const float *p) { return _mm512_cvtps_pd(_mm256_loadu_ps(p)); }
};

#undef AMGCL_SELL_OP
#endif

/// The storage of a matrix in the SELL format.
template <class T>
struct sell_view {
    const ptrdiff_t *ptr;
    const int32_t   *width;
    const int32_t   *len;
    const int32_t   *col;
    const T         *val;
};

// Computes the sums of the rows for a chunk that is stored by rows.
#define AMGCL_SELL_CHUNK_BY_ROWS()                                             \
    const int32_t *col = A.col + A.ptr[c];                                     \
    const T       *val = A.val + A.ptr[c] * N * N;                             \
    const ptrdiff_t beg = c * C, end = beg + C < nrows ? beg + C : nrows;      \
    for(ptrdiff_t i = beg; i < end; ++i, sum += N) {                           \
        X s[N] = {};                                                           \
        for(int32_t j = 0; j < A.len[i]; ++j, ++col) {                         \
            const X *y = x + static_cast<ptrdiff_t>(*col) * N;                 \
            for(int k = 0; k < N; ++k)                                         \
                for(int l = 0; l < N; ++l, ++val)                              \
                    s[k] += static_cast<X>(*val) * y[l];                       \
        }                                                                      \
        for(int k = 0; k < N; ++k) sum[k] = s[k];                              \
    }

// Computes the sums of the rows for the chunks [c, end). There are N values
// per row, those of a single row are contiguous. C is the number of rows in a
// chunk. The sums are written for all rows of the padded chunks, even for
// those after the end of the matrix.
#define AMGCL_SELL_KERNEL(name, target, ops)                                   \
template <int C, int N, class T, class X>                             \
target void name(const sell_view<T> &A, ptrdiff_t nrows, const X *x,           \
        ptrdiff_t c, ptrdiff_t c_end, X *out)                                  \
{                                                                              \
    typedef ops<T, X> op;                                                      \
    const int L = op::lanes;                                                   \
                                                                               \
    for(; c < c_end; ++c, out += C * N) {                                      \
        const int32_t w = A.width[c];                                          \
                                                                               \
        if (w < 0) {                                                           \
            X *sum = out;                                                      \
            AMGCL_SELL_CHUNK_BY_ROWS();                                        \
            continue;                                                          \
        }                                                                      \
                                                                               \
        for(int r = 0; r < C; r += L) {                                        \
            const int32_t *col = A.col + A.ptr[c] + r;                         \
            const T       *val = A.val + A.ptr[c] * N * N + r;                 \
                                                                               \
            typename op::reg sum[N];                                           \
            for(int k = 0; k < N; ++k) sum[k] = op::zero();                    \
                                                                               \
            for(int32_t j = 0; j < w; ++j, col += C, val += C * N * N) {       \
                typename op::index i = op::columns(col);                       \
                if (N > 1) i = op::scale(i, N);                                \
                                                                               \
                for(int l = 0; l < N; ++l) {                                   \
                    const typename op::reg y = op::gather(x + l, i);           \
                    for(int k = 0; k < N; ++k)                                 \
                        sum[k] = op::fmadd(                                    \
                                op::values(val + (k * N + l) * C), y, sum[k]); \
                }                                                              \
            }                                                                  \
                                                                               \
            if (N == 1) {                                                      \
                op::store(out + r, sum[0]);                                    \
            } else {                                                           \
                X s[N * L];                                                    \
                for(int k = 0; k < N; ++k) op::store(s + k * L, sum[k]);       \
                for(int q = 0; q < L; ++q)                                     \
                    for(int k = 0; k < N; ++k)                                 \
                        out[(r + q) * N + k] = s[k * L + q];                   \
            }                                                                  \
        }                                                                      \
    }                                                                          \
}

#ifdef AMGCL_SELL_AVX2
AMGCL_SELL_KERNEL(sell_kernel_avx2, AMGCL_SELL_TARGET_AVX2, sell_ops_avx2)
#endif

#ifdef AMGCL_SELL_AVX512
AMGCL_SELL_KERNEL(sell_kernel_avx512, AMGCL_SELL_TARGET_AVX512, sell_ops_avx512)
#endif

#undef AMGCL_SELL_KERNEL
#undef AMGCL_SELL_CHUNK_BY_ROWS

/// Calls the vectorized version for the instruction set in use.
template <class T, class X, bool Supported>
struct sell_simd {
    static const bool supported = false;

    static bool enabled() { return false; }

    template <int C, int N>
    static void apply(const sell_view<T>&, ptrdiff_t, const X*, ptrdiff_t, ptrdiff_t, X*) {}
};

#ifdef AMGCL_SELL_AVX2
template <class T, class X>
struct sell_simd<T, X, true> {
    static const bool supported = true;

    static bool enabled() { return sell_isa() != sell_portable; }

    template <int C, int N>
    static void apply(const sell_view<T> &A, ptrdiff_t nrows, const X *x,
            ptrdiff_t beg, ptrdiff_t end, X *sum)
    {
#ifdef AMGCL_SELL_AVX512
        if (sell_isa() == sell_avx512)
            sell_kernel_avx512<C, N>(A, nrows, x, beg, end, sum);
        else
#endif
            sell_kernel_avx2<C, N>(A, nrows, x, beg, end, sum);
    }
};
#endif

} // namespace detail
} // namespace backend
} // namespace amgcl

#endif
