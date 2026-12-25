#ifndef AMGCL_SOLVER_DETAIL_INNER_PRODUCTS_HPP
#define AMGCL_SOLVER_DETAIL_INNER_PRODUCTS_HPP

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
 * \file   amgcl/solver/detail/inner_products.hpp
 * \brief  Several inner products with a single global reduction.
 */

#ifdef _OPENMP
#  include <omp.h>
#endif

#include <algorithm>
#include <cmath>
#include <type_traits>
#include <utility>
#include <vector>

#include <amgcl/backend/interface.hpp>
#include <amgcl/backend/builtin.hpp>
#include <amgcl/value_type/interface.hpp>

namespace amgcl {
namespace solver {
namespace detail {

// Inner product functors may provide
//     template <class T> void sum(T *v, int n) const;
// that replaces n local inner products with the global ones.
// The functors that do not are called once per inner product.
template <class InnerProduct, class T>
struct has_batched_sum {
    template <class I>
    static auto test(int) -> decltype(
            std::declval<const I&>().sum(std::declval<T*>(), 0), std::true_type());

    template <class>
    static std::false_type test(...);

    typedef decltype(test<InnerProduct>(0)) type;
};

template <class InnerProduct, class T>
void local_products(const InnerProduct&, T*) {}

template <class InnerProduct, class T, class V1, class V2, class... Tail>
void local_products(const InnerProduct &ip, T *v, const V1 &x, const V2 &y, const Tail&... tail) {
    *v = backend::inner_product(x, y);
    local_products(ip, v + 1, tail...);
}

template <class InnerProduct, class T>
void separate_products(const InnerProduct&, T*) {}

template <class InnerProduct, class T, class V1, class V2, class... Tail>
void separate_products(const InnerProduct &ip, T *v, const V1 &x, const V2 &y, const Tail&... tail) {
    *v = ip(x, y);
    separate_products(ip, v + 1, tail...);
}

template <class InnerProduct, class T, class... Vecs>
void inner_products(std::true_type, const InnerProduct &ip, T *v, const Vecs&... x) {
    local_products(ip, v, x...);
    ip.sum(v, static_cast<int>(sizeof...(Vecs) / 2));
}

template <class InnerProduct, class T, class... Vecs>
void inner_products(std::false_type, const InnerProduct &ip, T *v, const Vecs&... x) {
    separate_products(ip, v, x...);
}

/// Tells if the global reductions are worth saving.
/**
 * True for the distributed inner products. Used as the default value for the
 * parameters that enable the algorithms with fewer global reductions.
 */
template <class InnerProduct>
struct prefer_fewer_reductions : has_batched_sum<InnerProduct, double>::type {};

/// v[0] = (x0, y0), v[1] = (x1, y1), ...
template <class InnerProduct, class T, class... Vecs>
void inner_products(const InnerProduct &ip, T *v, const Vecs&... x) {
    static_assert(sizeof...(Vecs) % 2 == 0, "Vectors should come in pairs");
    inner_products(typename has_batched_sum<InnerProduct, T>::type(), ip, v, x...);
}

template <class InnerProduct, class T, class Vec, class Basis>
void project(std::true_type, const InnerProduct &ip, const Vec &x, unsigned n, const Basis &v, T *c, bool norm) {
    for(unsigned k = 0; k < n; ++k) c[k] = backend::inner_product(x, *v[k]);
    if (norm) c[n] = backend::inner_product(x, x);
    ip.sum(c, static_cast<int>(n + norm));
}

template <class InnerProduct, class T, class Vec, class Basis>
void project(std::false_type, const InnerProduct &ip, const Vec &x, unsigned n, const Basis &v, T *c, bool norm) {
    for(unsigned k = 0; k < n; ++k) c[k] = ip(x, *v[k]);
    if (norm) c[n] = ip(x, x);
}

/// c[k] = (x, *v[k]), 0 <= k < n
template <class InnerProduct, class T, class Vec, class Basis>
void inner_products(const InnerProduct &ip, const Vec &x, unsigned n, const Basis &v, T *c) {
    project(typename has_batched_sum<InnerProduct, T>::type(), ip, x, n, v, c, false);
}

// An arbitrary set of inner products may be computed with a single reduction as
//     for(int i = 0; i < n; ++i) v[i] = local_product(ip, x[i], y[i]);
//     sum_products(ip, v, n);
template <class T, class InnerProduct, class V1, class V2>
T local_product(std::true_type, const InnerProduct&, const V1 &x, const V2 &y) {
    return backend::inner_product(x, y);
}

template <class T, class InnerProduct, class V1, class V2>
T local_product(std::false_type, const InnerProduct &ip, const V1 &x, const V2 &y) {
    return ip(x, y);
}

template <class T, class InnerProduct, class V1, class V2>
T local_product(const InnerProduct &ip, const V1 &x, const V2 &y) {
    return local_product<T>(typename has_batched_sum<InnerProduct, T>::type(), ip, x, y);
}

template <class InnerProduct, class T>
void sum_products(std::true_type, const InnerProduct &ip, T *v, int n) { ip.sum(v, n); }

template <class InnerProduct, class T>
void sum_products(std::false_type, const InnerProduct&, T*, int) {}

template <class InnerProduct, class T>
void sum_products(const InnerProduct &ip, T *v, int n) {
    sum_products(typename has_batched_sum<InnerProduct, T>::type(), ip, v, n);
}

// The vectors of the builtin backend are processed in blocks that fit into the
// L1 cache, so that several operations share a single pass over the memory.
template <class T, class V1, class V2>
struct use_blocks : std::integral_constant<bool,
#if defined(AMGCL_DETERMINISTIC_REDUCTIONS) || defined(AMGCL_COMPENSATED_REDUCTIONS)
    false
#else
    backend::is_builtin_vector<V1>::value && backend::is_builtin_vector<V2>::value &&
    (std::is_same<T, float>::value || std::is_same<T, double>::value) &&
    std::is_same<T, typename backend::value_type<V1>::type>::value &&
    std::is_same<T, typename backend::value_type<V2>::type>::value
#endif
    > {};

template <class T>
inline void block_dot(ptrdiff_t m, const T *x, unsigned n, const T * const *v, double *c) {
    unsigned k = 0;
    for(; k + 3 < n; k += 4) {
        const T *a0 = v[k], *a1 = v[k+1], *a2 = v[k+2], *a3 = v[k+3];
        double s0 = 0, s1 = 0, s2 = 0, s3 = 0;
#if defined(_OPENMP) && (_OPENMP >= 201307)
#pragma omp simd reduction(+:s0,s1,s2,s3)
#endif
        for(ptrdiff_t i = 0; i < m; ++i) {
            const double xi = x[i];
            s0 += xi * a0[i];
            s1 += xi * a1[i];
            s2 += xi * a2[i];
            s3 += xi * a3[i];
        }
        c[k] += s0; c[k+1] += s1; c[k+2] += s2; c[k+3] += s3;
    }
    for(; k < n; ++k) {
        const T *a = v[k];
        double s = 0;
#if defined(_OPENMP) && (_OPENMP >= 201307)
#pragma omp simd reduction(+:s)
#endif
        for(ptrdiff_t i = 0; i < m; ++i) s += static_cast<double>(x[i]) * a[i];
        c[k] += s;
    }
}

template <class T>
inline void block_sub(ptrdiff_t m, T *x, unsigned n, const T * const *v, const T *c) {
    unsigned k = 0;
    for(; k + 3 < n; k += 4) {
        const T *a0 = v[k], *a1 = v[k+1], *a2 = v[k+2], *a3 = v[k+3];
        const T  c0 = c[k],  c1 = c[k+1],  c2 = c[k+2],  c3 = c[k+3];
#if defined(_OPENMP) && (_OPENMP >= 201307)
#pragma omp simd
#endif
        for(ptrdiff_t i = 0; i < m; ++i)
            x[i] -= c0 * a0[i] + c1 * a1[i] + c2 * a2[i] + c3 * a3[i];
    }
    for(; k < n; ++k) {
        const T *a = v[k], ck = c[k];
#if defined(_OPENMP) && (_OPENMP >= 201307)
#pragma omp simd
#endif
        for(ptrdiff_t i = 0; i < m; ++i) x[i] -= ck * a[i];
    }
}

// w -= sum(h[k] * v[k]) when h is given; then, when c is given,
// c[k] = (w, v[k]), c[n] = (w, w), where the products are local.
template <class T, class Vec, class Basis>
void block_step(std::true_type, Vec &w, unsigned n, const Basis &v, const T *h, T *c) {
    const ptrdiff_t size  = static_cast<ptrdiff_t>(w.size());
    const ptrdiff_t block = 1024;
    const ptrdiff_t nb    = (size + block - 1) / block;

    int nt = 1;
#ifdef _OPENMP
    nt = omp_get_max_threads();
#endif

    // Combined in the thread order to keep the result reproducible.
    std::vector< std::vector<double> > sum(nt);

#pragma omp parallel
    {
        int tid = 0;
#ifdef _OPENMP
        tid = omp_get_thread_num();
#endif
        std::vector<double> s(n + 1, 0.0);
        std::vector<const T*> p(n + 1);

#pragma omp for schedule(static)
        for(ptrdiff_t b = 0; b < nb; ++b) {
            const ptrdiff_t beg = b * block;
            const ptrdiff_t m   = (std::min)(block, size - beg);

            T *x = &w[beg];
            for(unsigned k = 0; k < n; ++k) p[k] = &(*v[k])[beg];
            p[n] = x;

            if (h) block_sub(m, x, n, p.data(), h);
            if (c) block_dot(m, x, n + 1, p.data(), s.data());
        }

        sum[tid].swap(s);
    }

    if (c) {
        for(unsigned k = 0; k <= n; ++k) {
            double s = 0;
            for(const auto &t : sum) if (!t.empty()) s += t[k];
            c[k] = static_cast<T>(s);
        }
    }
}

template <class T, class Vec, class Basis>
void block_step(std::false_type, Vec &w, unsigned n, const Basis &v, const T *h, T *c) {
    const T one = math::identity<T>();

    if (h) {
        std::vector<T> a(h, h + n);
        for(unsigned k = 0; k < n; ++k) a[k] = -a[k];
        backend::lin_comb(n, a, v, one, w);
    }

    if (c) {
        for(unsigned k = 0; k < n; ++k) c[k] = backend::inner_product(w, *v[k]);
        c[n] = backend::inner_product(w, w);
    }
}

// Same as above, but the products are global.
template <class InnerProduct, class T, class Vec, class Basis>
void ortho_step(std::true_type, const InnerProduct &ip, Vec &w, unsigned n, const Basis &v, const T *h, T *c) {
    typedef typename std::decay<decltype(*v[0])>::type Column;
    block_step(std::integral_constant<bool, use_blocks<T, Vec, Column>::value>(), w, n, v, h, c);
    if (c) ip.sum(c, static_cast<int>(n + 1));
}

template <class InnerProduct, class T, class Vec, class Basis>
void ortho_step(std::false_type, const InnerProduct &ip, Vec &w, unsigned n, const Basis &v, const T *h, T *c) {
    if (h) block_step(std::false_type(), w, n, v, h, static_cast<T*>(0));
    if (c) project(std::false_type(), ip, w, n, v, c, true);
}

/// Classical Gram-Schmidt process with reorthogonalization (CGS2).
/**
 * Makes w orthogonal to v[0], ..., v[n-1], and returns the norm of the result.
 * The projection coefficients are stored in h[0], ..., h[n-1].
 *
 * Needs at most two global reductions for any n, where the modified
 * Gram-Schmidt process needs n + 1. The price is up to twice the number of
 * vector operations. h and c should have room for n+1 elements.
 */
template <class InnerProduct, class T, class Vec, class Basis>
typename math::scalar_of<T>::type
cgs2(const InnerProduct &ip, Vec &w, unsigned n, const Basis &v, std::vector<T> &h, std::vector<T> &c)
{
    typedef typename math::scalar_of<T>::type S;
    typename has_batched_sum<InnerProduct, T>::type batched;

    const T *no_update   = 0;
    T       *no_products = 0;

    // (w, w) minus the squared projections
    auto remains = [n](const std::vector<T> &p) -> S {
        S r = std::abs(p[n]);
        for(unsigned k = 0; k < n; ++k) {
            const S a = std::abs(p[k]);
            r -= a * a;
        }
        return r;
    };

    ortho_step(batched, ip, w, n, v, no_update, c.data());
    std::copy_n(c.begin(), n, h.begin());

    // Pythagorean theorem gives the norm for free, unless there is a
    // cancellation. The latter also means the loss of orthogonality, so the
    // second pass may be skipped otherwise.
    S before = std::abs(c[n]);
    S after  = remains(c);

    if (after > S(0.5) * before) {
        ortho_step(batched, ip, w, n, v, static_cast<const T*>(h.data()), no_products);
        return std::sqrt(after);
    }

    ortho_step(batched, ip, w, n, v, static_cast<const T*>(h.data()), c.data());
    ortho_step(batched, ip, w, n, v, static_cast<const T*>(c.data()), no_products);

    for(unsigned k = 0; k < n; ++k) h[k] += c[k];

    before = std::abs(c[n]);
    after  = remains(c);

    // Otherwise w is almost a combination of v.
    if (after > S(0.5) * before)
        return std::sqrt(after);

    return std::sqrt(std::abs(ip(w, w)));
}

} // namespace detail
} // namespace solver
} // namespace amgcl

#endif
