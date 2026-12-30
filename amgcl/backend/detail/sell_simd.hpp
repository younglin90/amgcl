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
#include <cstring>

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

/// 16-bit number with the range of the single precision and 8 significant bits.
/**
 * These are the higher bits of a single precision number, rounded to nearest.
 * Only used for storage.
 */
struct bfloat16 {
    uint16_t bits;

    bfloat16() = default;

    explicit bfloat16(float v) {
        uint32_t u;
        std::memcpy(&u, &v, sizeof(u));
        // Adding to a NaN could turn it into a zero.
        bits = static_cast<uint16_t>(v == v ? (u + 0x7fff + (u >> 16 & 1)) >> 16 : 0x7fc0);
    }

    explicit bfloat16(double v) : bfloat16(static_cast<float>(v)) {}

    operator float() const {
        const uint32_t u = static_cast<uint32_t>(bits) << 16;
        float v;
        std::memcpy(&v, &u, sizeof(v));
        return v;
    }
};

namespace detail {

/// How a chunk of a matrix in the SELL format is stored.
/**
 * There are C rows in a chunk, and w is the length of the longest one.
 */
enum sell_layout {
    sell_short,  ///< w first (smallest) 32-bit columns, then C * w 16-bit distances to those.
    sell_long,   ///< C * w 32-bit columns.
    sell_diagonal, ///< The columns grow by one with the row in each of w groups: w 32-bit columns
                   ///< of the first row, then w masks with the bits set for the nonzeros.
    sell_by_rows ///< 32-bit columns of the first row, then those of the second one, and so on.
};

struct sell_chunk {
    ptrdiff_t   val;    ///< Position of the first value.
    ptrdiff_t   col;    ///< Position of the first column.
    int32_t     width;  ///< The length of the longest row, or the number of diagonals.
    sell_layout layout;
};

/// The storage of a matrix in the SELL format.
template <class T>
struct sell_view {
    const sell_chunk *chunks;
    const int32_t    *len;
    const uint16_t   *col;
    const T          *val;
};

// 32-bit numbers are saved in the array of 16-bit ones.
inline int32_t sell_int32(const uint16_t *p) {
    int32_t v;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline void sell_int32(uint16_t *p, int32_t v) { std::memcpy(p, &v, sizeof(v)); }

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
//   T -- type used to store the matrix elements;
//   X -- type of the vector elements, the sum is accumulated in this type.
template <class T, class X> struct sell_ops_avx2   { static const int lanes = 0; };
template <class T, class X> struct sell_ops_avx512 { static const int lanes = 0; };

#ifdef AMGCL_SELL_AVX2
#define AMGCL_SELL_OP static AMGCL_SELL_TARGET_AVX2 AMGCL_SELL_INLINE

struct sell_index_avx2_8 {
    typedef __m256i index;
    AMGCL_SELL_OP index columns(const uint16_t *p) { return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)); }
    AMGCL_SELL_OP index columns(int32_t base, const uint16_t *p) {
        return _mm256_add_epi32(_mm256_set1_epi32(base),
                _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p))));
    }
    AMGCL_SELL_OP index scale(index i, int n) { return _mm256_mullo_epi32(i, _mm256_set1_epi32(n)); }
    AMGCL_SELL_OP index sequence(int32_t base) {
        return _mm256_add_epi32(_mm256_set1_epi32(base), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
    }
};

struct sell_index_avx2_4 {
    typedef __m128i index;
    AMGCL_SELL_OP index columns(const uint16_t *p) { return _mm_loadu_si128(reinterpret_cast<const __m128i*>(p)); }
    AMGCL_SELL_OP index columns(int32_t base, const uint16_t *p) {
        return _mm_add_epi32(_mm_set1_epi32(base),
                _mm_cvtepu16_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(p))));
    }
    AMGCL_SELL_OP index scale(index i, int n) { return _mm_mullo_epi32(i, _mm_set1_epi32(n)); }
    AMGCL_SELL_OP index sequence(int32_t base) {
        return _mm_add_epi32(_mm_set1_epi32(base), _mm_setr_epi32(0, 1, 2, 3));
    }
};

struct sell_ops_avx2_float : sell_index_avx2_8 {
    static const int lanes = 8;
    typedef __m256 reg;
    AMGCL_SELL_OP reg  zero()                       { return _mm256_setzero_ps(); }
    AMGCL_SELL_OP reg  load(const float *x)         { return _mm256_loadu_ps(x); }
    AMGCL_SELL_OP reg  gather(const float *x, index i) { return _mm256_i32gather_ps(x, i, 4); }
    AMGCL_SELL_OP reg  fmadd(reg a, reg b, reg c)   { return _mm256_fmadd_ps(a, b, c); }
    AMGCL_SELL_OP void store(float *p, reg a)       { _mm256_storeu_ps(p, a); }
};

template <> struct sell_ops_avx2<float, float> : sell_ops_avx2_float {
    AMGCL_SELL_OP reg values(const float *p) { return _mm256_loadu_ps(p); }
};

template <> struct sell_ops_avx2<bfloat16, float> : sell_ops_avx2_float {
    AMGCL_SELL_OP reg values(const bfloat16 *p) {
        return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(
                        _mm_loadu_si128(reinterpret_cast<const __m128i*>(p))), 16));
    }
};

struct sell_ops_avx2_double : sell_index_avx2_4 {
    static const int lanes = 4;
    typedef __m256d reg;
    AMGCL_SELL_OP reg  zero()                        { return _mm256_setzero_pd(); }
    AMGCL_SELL_OP reg  load(const double *x)         { return _mm256_loadu_pd(x); }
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

template <> struct sell_ops_avx2<bfloat16, double> : sell_ops_avx2_double {
    AMGCL_SELL_OP reg values(const bfloat16 *p) {
        return _mm256_cvtps_pd(_mm_castsi128_ps(_mm_slli_epi32(_mm_cvtepu16_epi32(
                            _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p))), 16)));
    }
};

#undef AMGCL_SELL_OP
#endif

#ifdef AMGCL_SELL_AVX512
#define AMGCL_SELL_OP static AMGCL_SELL_TARGET_AVX512 AMGCL_SELL_INLINE

struct sell_ops_avx512_float {
    static const int lanes = 16;
    typedef __m512  reg;
    typedef __m512i index;
    AMGCL_SELL_OP index columns(const uint16_t *p)    { return _mm512_loadu_si512(p); }
    AMGCL_SELL_OP index columns(int32_t base, const uint16_t *p) {
        return _mm512_add_epi32(_mm512_set1_epi32(base),
                _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(p))));
    }
    AMGCL_SELL_OP index scale(index i, int n)         { return _mm512_mullo_epi32(i, _mm512_set1_epi32(n)); }
    AMGCL_SELL_OP index sequence(int32_t base) {
        return _mm512_add_epi32(_mm512_set1_epi32(base),
                _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15));
    }
    AMGCL_SELL_OP reg   load(const float *x)          { return _mm512_loadu_ps(x); }
    AMGCL_SELL_OP reg   zero()                        { return _mm512_setzero_ps(); }
    AMGCL_SELL_OP reg   gather(const float *x, index i) { return _mm512_i32gather_ps(i, x, 4); }
    AMGCL_SELL_OP reg   fmadd(reg a, reg b, reg c)    { return _mm512_fmadd_ps(a, b, c); }
    AMGCL_SELL_OP void  store(float *p, reg a)        { _mm512_storeu_ps(p, a); }
};

template <> struct sell_ops_avx512<float, float> : sell_ops_avx512_float {
    AMGCL_SELL_OP reg values(const float *p) { return _mm512_loadu_ps(p); }
};

template <> struct sell_ops_avx512<bfloat16, float> : sell_ops_avx512_float {
    AMGCL_SELL_OP reg values(const bfloat16 *p) {
        return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(
                        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p))), 16));
    }
};

struct sell_ops_avx512_double {
    static const int lanes = 8;
    typedef __m512d reg;
    typedef __m256i index;
    AMGCL_SELL_OP index columns(const uint16_t *p)    { return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)); }
    AMGCL_SELL_OP index columns(int32_t base, const uint16_t *p) {
        return _mm256_add_epi32(_mm256_set1_epi32(base),
                _mm256_cvtepu16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p))));
    }
    AMGCL_SELL_OP index scale(index i, int n)         { return _mm256_mullo_epi32(i, _mm256_set1_epi32(n)); }
    AMGCL_SELL_OP index sequence(int32_t base) {
        return _mm256_add_epi32(_mm256_set1_epi32(base), _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
    }
    AMGCL_SELL_OP reg   load(const double *x)         { return _mm512_loadu_pd(x); }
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

template <> struct sell_ops_avx512<bfloat16, double> : sell_ops_avx512_double {
    AMGCL_SELL_OP reg values(const bfloat16 *p) {
        return _mm512_cvtps_pd(_mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(
                            _mm_loadu_si128(reinterpret_cast<const __m128i*>(p))), 16)));
    }
};

#undef AMGCL_SELL_OP
#endif

// Computes the sums of the rows for a chunk that is stored by rows.
#define AMGCL_SELL_CHUNK_BY_ROWS()                                             \
    const uint16_t *col = A.col + h.col;                                       \
    const T        *val = A.val + h.val;                                       \
    const ptrdiff_t beg = c * C, end = beg + C < nrows ? beg + C : nrows;      \
    for(ptrdiff_t i = beg; i < end; ++i, sum += N) {                           \
        X s[N] = {};                                                           \
        for(int32_t j = 0; j < A.len[i]; ++j, col += 2) {                      \
            const X *y = x + static_cast<ptrdiff_t>(sell_int32(col)) * N;      \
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
        const sell_chunk h = A.chunks[c];                                      \
        const ptrdiff_t  w = h.width;                                          \
                                                                               \
        if (h.layout == sell_by_rows) {                                        \
            X *sum = out;                                                      \
            AMGCL_SELL_CHUNK_BY_ROWS();                                        \
            continue;                                                          \
        }                                                                      \
                                                                               \
        for(int r = 0; r < C; r += L) {                                        \
            const bool      is_long = h.layout == sell_long;                   \
            const uint16_t *base = A.col + h.col;                              \
            const uint16_t *col  = is_long ? base + 2 * r : base + 2 * w + r;  \
            const T        *val  = A.val + h.val + r;                          \
                                                                               \
            typename op::reg sum[N];                                           \
            for(int k = 0; k < N; ++k) sum[k] = op::zero();                    \
                                                                               \
            if (h.layout == sell_diagonal) {                                   \
                for(ptrdiff_t j = 0; j < w; ++j, val += C * N * N) {           \
                    const ptrdiff_t first = sell_int32(base + 2 * j) + r;      \
                    typename op::index i;                                      \
                    if (N > 1) i = op::scale(op::sequence(first), N);          \
                    for(int l = 0; l < N; ++l) {                               \
                        const typename op::reg y = N == 1 ?                    \
                            op::load(x + first) : op::gather(x + l, i);        \
                        for(int k = 0; k < N; ++k)                             \
                            sum[k] = op::fmadd(                                \
                                    op::values(val + (k * N + l) * C), y, sum[k]);\
                    }                                                          \
                }                                                              \
            } else {                                                           \
                for(ptrdiff_t j = 0; j < w; ++j, val += C * N * N) {           \
                    typename op::index i;                                      \
                    if (is_long) {                                             \
                        i = op::columns(col);                                  \
                        col += 2 * C;                                          \
                    } else {                                                   \
                        i = op::columns(sell_int32(base + 2 * j), col);        \
                        col += C;                                              \
                    }                                                          \
                    if (N > 1) i = op::scale(i, N);                            \
                                                                               \
                    for(int l = 0; l < N; ++l) {                               \
                        const typename op::reg y = op::gather(x + l, i);       \
                        for(int k = 0; k < N; ++k)                             \
                            sum[k] = op::fmadd(                                \
                                    op::values(val + (k * N + l) * C), y, sum[k]);\
                    }                                                          \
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
