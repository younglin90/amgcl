#ifndef AMGCL_RELAXATION_DETAIL_L1_DIAGONAL_HPP
#define AMGCL_RELAXATION_DETAIL_L1_DIAGONAL_HPP

/*
The MIT License

Copyright (c) 2012-2022 Denis Demidov <dennis.demidov@gmail.com>
Copyright (c) 2019 Peter Gamnitzer, UIBK (University of Innsbruck)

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
 * \file   amgcl/relaxation/detail/l1_diagonal.hpp
 * \brief  Diagonal of the l1-Jacobi method.
 */

#include <complex>
#include <memory>
#include <type_traits>

#include <amgcl/backend/builtin.hpp>
#include <amgcl/value_type/interface.hpp>

namespace amgcl {
namespace relaxation {

namespace detail {

/// The diagonal value with the sum of the off-diagonal norms added to it.
template <class V, class S>
typename std::enable_if<math::static_rows<V>::value == 1, V>::type
l1_value(V dia, S sum) {
    const S d = math::norm(dia);
    if (math::is_zero(d)) return math::constant<V>(math::is_zero(sum) ? math::identity<S>() : sum);
    return ((d + sum) / d) * dia;
}

template <class V, class S>
typename std::enable_if<(math::static_rows<V>::value > 1), V>::type
l1_value(V dia, S sum) {
    static const int N = math::static_rows<V>::value;
    S trace = math::zero<S>();
    for(int k = 0; k < N; ++k) trace += std::real(dia(k, k));
    if (math::is_zero(math::norm(dia)) && math::is_zero(sum)) return math::identity<V>();
    return dia + (trace < 0 ? -sum : sum) * math::identity<V>();
}

} // namespace detail

/// Inverted diagonal of the l1-Jacobi method, D + diag(sum_{j != i} |a_ij|).
/**
 * For a symmetric positive definite matrix A the result M satisfies
 * rho(M A) <= 1. The norms are used for the block values, and the sum is added
 * to the diagonal of the diagonal block. A negative diagonal value (or trace
 * of the block) is moved away from zero.
 */
template <class Matrix>
std::shared_ptr< backend::numa_vector<typename backend::value_type<Matrix>::type> >
l1_diagonal(const Matrix &A) {
    typedef typename backend::value_type<Matrix>::type value_type;
    typedef typename math::scalar_of<value_type>::type scalar_type;

    const ptrdiff_t n = backend::rows(A);
    auto m = std::make_shared< backend::numa_vector<value_type> >(n, false);

#pragma omp parallel for
    for(ptrdiff_t i = 0; i < n; ++i) {
        value_type  dia = math::zero<value_type>();
        scalar_type sum = math::zero<scalar_type>();

        for(auto a = backend::row_begin(A, i); a; ++a) {
            if (static_cast<ptrdiff_t>(a.col()) == i)
                dia += a.value();
            else
                sum += math::norm(a.value());
        }

        (*m)[i] = math::inverse(detail::l1_value(dia, sum));
    }

    return m;
}

} // namespace relaxation
} // namespace amgcl

#endif
