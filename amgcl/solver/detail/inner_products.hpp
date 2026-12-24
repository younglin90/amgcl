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

#include <cmath>
#include <type_traits>
#include <utility>
#include <vector>

#include <amgcl/backend/interface.hpp>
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

/// Classical Gram-Schmidt process with reorthogonalization (CGS2).
/**
 * Makes w orthogonal to v[0], ..., v[n-1], and returns the norm of the result.
 * The projection coefficients are stored in h[0], ..., h[n-1].
 *
 * Needs two global reductions for any n, where the modified Gram-Schmidt
 * process needs n + 1. The price is twice the number of vector operations.
 * h and c should have room for n+1 elements.
 */
template <class InnerProduct, class T, class Vec, class Basis>
typename math::scalar_of<T>::type
cgs2(const InnerProduct &ip, Vec &w, unsigned n, const Basis &v, std::vector<T> &h, std::vector<T> &c)
{
    typedef typename math::scalar_of<T>::type S;
    typename has_batched_sum<InnerProduct, T>::type batched;

    const T one = math::identity<T>();

    project(batched, ip, w, n, v, h.data(), false);
    for(unsigned k = 0; k < n; ++k) c[k] = -h[k];
    backend::lin_comb(n, c, v, one, w);

    project(batched, ip, w, n, v, c.data(), true);

    const S before = std::abs(c[n]);
    S after = before;
    for(unsigned k = 0; k < n; ++k) {
        const S a = std::abs(c[k]);
        after -= a * a;
        h[k] += c[k];
        c[k] = -c[k];
    }
    backend::lin_comb(n, c, v, one, w);

    // Pythagorean theorem gives the norm for free, unless there is a
    // cancellation, in which case w is almost a combination of v.
    if (after > S(0.5) * before)
        return std::sqrt(after);

    return std::sqrt(std::abs(ip(w, w)));
}

} // namespace detail
} // namespace solver
} // namespace amgcl

#endif
