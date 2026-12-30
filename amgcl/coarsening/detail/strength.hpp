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
 * \brief  Strength of connection and lumping of the weak connections.
 */

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <type_traits>
#include <vector>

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

// Looks for the elements a_ji of a matrix with sorted rows while its rows i are
// visited in the ascending order.
/*
 * The position in each of the rows j only moves forward, so the search takes a
 * constant time per element on average. Each thread should have its own instance.
 */
template <class Matrix>
class transposed_elements {
    public:
        transposed_elements(const Matrix &A, size_t rows) : A(A), pos(rows, -1) {}

        // Position of the element in the row, or -1 when it is not stored. The
        // values of col should not decrease between the calls.
        ptrdiff_t find(ptrdiff_t row, ptrdiff_t col) {
            const ptrdiff_t end = A.ptr[row + 1];

            ptrdiff_t k = pos[row];
            if (k < 0)
                k = std::lower_bound(A.col + A.ptr[row], A.col + end, col) - A.col;
            else
                while(k < end && static_cast<ptrdiff_t>(A.col[k]) < col) ++k;
            pos[row] = k;

            return k < end && static_cast<ptrdiff_t>(A.col[k]) == col ? k : -1;
        }
    private:
        const Matrix &A;
        std::vector<ptrdiff_t> pos;
};

// Squared magnitude of an element of the matrix, or the given value when it is
// not stored.
template <class Matrix>
typename math::scalar_of<typename backend::value_type<Matrix>::type>::type
squared_magnitude(const Matrix &A, ptrdiff_t row, ptrdiff_t col,
        typename math::scalar_of<typename backend::value_type<Matrix>::type>::type missing)
{
    typedef typename backend::value_type<Matrix>::type value_type;

    const ptrdiff_t j = find_element(A, row, col);
    if (j < 0) return missing;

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
 * When a_ji is not stored, get_aji() should return the squared magnitude of
 * a_ij, so that the definition is the same as without the symmetrization. The
 * variable j can not be connected to i in this case, and with a_ji = 0 the
 * connection of i to j would only get weaker.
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

// Real number that gives the sign of the value: the number itself, the real part
// of a complex number, or the trace of a block.
template <class V>
typename std::enable_if<
    std::is_same<typename math::scalar_of<V>::type, V>::value, V
    >::type
signed_value(const V &v) { return v; }

template <class T>
T signed_value(const std::complex<T> &v) { return v.real(); }

template <class V>
typename std::enable_if<
    !std::is_same<typename math::scalar_of<V>::type, V>::value,
    typename math::scalar_of<V>::type
    >::type
signed_value(const V &v) {
    typename std::decay<decltype(v(0,0))>::type s = v(0,0);
    for(int i = 1; i < math::static_rows<V>::value; ++i) s += v(i,i);
    return signed_value(s);
}

// Signed criterion for the strength of the connections in a row of the matrix.
/*
 * The connection is strong when -a_ij >= eps max_k(-a_ik), assuming that the
 * diagonal is positive. All values from the row have to be added first.
 */
template <typename T>
struct signed_strength {
    T sign, eps, largest;

    signed_strength(T dia, T eps) : sign(dia < 0 ? 1 : -1), eps(eps), largest(0) {}

    void add(T aij) { largest = std::max<T>(largest, sign * aij); }

    bool operator()(T aij) const {
        return 0 < sign * aij && eps * largest <= sign * aij;
    }
};

// Replaces the values of the pointwise matrix Ap (see backend::pointwise_matrix)
// with the traces of the blocks of A. Those have a sign.
template <class Matrix, class PointwiseMatrix>
void pointwise_traces(const Matrix &A, unsigned block_size, PointwiseMatrix &Ap) {
    typedef typename math::scalar_of<typename backend::value_type<Matrix>::type>::type scalar_type;

    const ptrdiff_t B = block_size;

#pragma omp parallel for
    for(ptrdiff_t ip = 0; ip < static_cast<ptrdiff_t>(Ap.nrows); ++ip) {
        for(ptrdiff_t j = Ap.ptr[ip], e = Ap.ptr[ip + 1]; j < e; ++j) {
            scalar_type s = 0;
            for(ptrdiff_t k = 0; k < B; ++k) {
                const ptrdiff_t a = find_element(A, B * ip + k, B * static_cast<ptrdiff_t>(Ap.col[j]) + k);
                if (a >= 0) s += signed_value(A.val[a]);
            }
            Ap.val[j] = s;
        }
    }
}

// Distributed lumping of the weak connections.
/*
 * C. M. Siefert, R. S. Tuminaro, D. J. Sunderland, Improving Smoothed
 * Aggregation AMG Robustness on Stretched Mesh Applications, arXiv:2601.20119.
 *
 * The usual lumping adds the dropped values to the diagonal, which may become
 * small, or even change the sign. This happens when the sum of the dropped
 * values has the sign opposite to that of the diagonal. The sum is distributed
 * between all of the remaining values in this case, in proportion to their
 * magnitudes. The sum over the row is the same.
 */
template <class value_type>
struct distributed_lumping {
    typedef typename math::scalar_of<value_type>::type scalar_type;

    value_type  dropped, dia;
    scalar_type total;

    distributed_lumping()
        : dropped(math::zero<value_type>()), dia(math::zero<value_type>()), total(0) {}

    void drop(const value_type &v) { dropped += v; }
    void keep(const value_type &v) { total += math::norm(v); }
    void keep_diagonal(const value_type &v) { dia = v; keep(v); }

    // Otherwise the values should be lumped to the diagonal.
    bool required() const {
        const scalar_type s = signed_value(dropped), d = signed_value(dia);
        return ((s < 0 && 0 < d) || (0 < s && d < 0)) && 0 < total;
    }

    value_type operator()(const value_type &v) const {
        return v + static_cast<scalar_type>(math::norm(v) / total) * dropped;
    }
};

} // namespace detail
} // namespace coarsening
} // namespace amgcl

#endif
