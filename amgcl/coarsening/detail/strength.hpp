#ifndef AMGCL_COARSENING_DETAIL_STRENGTH_HPP
#define AMGCL_COARSENING_DETAIL_STRENGTH_HPP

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
 * \file   amgcl/coarsening/detail/strength.hpp
 * \brief  Strength of connection for nonsymmetric matrices.
 */

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <type_traits>

#include <amgcl/backend/interface.hpp>
#include <amgcl/value_type/interface.hpp>

namespace amgcl {
namespace coarsening {
namespace detail {

// Real number that stands for the value when the strengths of the connections
// are compared. This is the one used by operator< of the value type: the number
// itself, the absolute value of a complex number, or the trace of a block.
template <class V>
typename std::enable_if<
    std::is_same<typename math::scalar_of<V>::type, V>::value, V
    >::type
magnitude(const V &v) { return v; }

template <class T>
T magnitude(const std::complex<T> &v) { return std::abs(v); }

template <class V>
typename std::enable_if<
    !std::is_same<typename math::scalar_of<V>::type, V>::value,
    typename math::scalar_of<V>::type
    >::type
magnitude(const V &v) {
    typename std::decay<decltype(v(0,0))>::type s = v(0,0);
    for(int i = 1; i < math::static_rows<V>::value; ++i) s += v(i,i);
    return magnitude(s);
}

// Position of an element in the matrix, or -1 when it is not stored. The row has
// to be sorted.
template <class Matrix>
ptrdiff_t find_element(const Matrix &A, ptrdiff_t row, ptrdiff_t col) {
    ptrdiff_t beg = A.ptr[row], end = A.ptr[row + 1];

    while(beg < end) {
        const ptrdiff_t mid = beg + (end - beg) / 2;
        const ptrdiff_t c = A.col[mid];

        if (c == col) return mid;
        if (c < col) beg = mid + 1; else end = mid;
    }

    return -1;
}

// Squared magnitude of an element of the matrix.
template <class Matrix>
typename math::scalar_of<typename backend::value_type<Matrix>::type>::type
squared_magnitude(const Matrix &A, ptrdiff_t row, ptrdiff_t col) {
    typedef typename backend::value_type<Matrix>::type value_type;

    const ptrdiff_t j = find_element(A, row, col);
    if (j < 0) return 0;

    return magnitude(static_cast<value_type>(A.val[j] * A.val[j]));
}

// Whether the connection is strong in the matrix B = (|A| + |A^T|) / 2, that is,
// eps^2 a_ii a_jj < b_ij^2.
/*
 * M. Brezina, T. Manteuffel, S. McCormick, J. Ruge, G. Sanders, Towards
 * Adaptive Smoothed Aggregation (aSA) for Nonsymmetric Problems, SIAM J. Sci.
 * Comput. 32 (2010) 14-39.
 *
 * eps_dia   is eps^2 a_ii a_jj,
 * aij       is a_ij^2,
 * get_aji() returns the squared magnitude of a_ji. It is only called when the
 *           value matters.
 *
 * This is exactly the same as eps_dia < aij when a_ij and a_ji have the same
 * magnitude.
 */
template <class value_type, class Transposed>
bool symmetrized_strong(const value_type &eps_dia, const value_type &aij, const Transposed &get_aji) {
    typedef typename math::scalar_of<value_type>::type scalar_type;

    const scalar_type zero = 0;
    const scalar_type eps  = magnitude(eps_dia);
    const scalar_type sij  = magnitude(aij);

    // b_ij^2 can not be less than a_ij^2 / 4.
    if (zero < sij && 4 * eps < sij) return true;

    const scalar_type sji = get_aji();
    if (sij == sji) return eps < sij;

    using std::sqrt;
    const scalar_type b = (sqrt(std::max(sij, zero)) + sqrt(std::max(sji, zero))) / 2;
    return eps < b * b;
}

} // namespace detail
} // namespace coarsening
} // namespace amgcl

#endif
