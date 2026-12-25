#ifndef AMGCL_RELAXATION_DETAIL_ZERO_GUESS_HPP
#define AMGCL_RELAXATION_DETAIL_ZERO_GUESS_HPP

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
 * \file   amgcl/relaxation/detail/zero_guess.hpp
 * \brief  Pre-relaxation with zero initial guess.
 */

#include <amgcl/backend/interface.hpp>

namespace amgcl {
namespace relaxation {
namespace detail {

template <class Relaxation, class Matrix, class VectorRHS, class VectorX, class VectorTMP>
auto apply_pre_zero(
        const Relaxation &relax, const Matrix &A, const VectorRHS &rhs, VectorX &x, VectorTMP &tmp, int
        ) -> decltype(relax.apply_pre_zero(A, rhs, x, tmp), void())
{
    relax.apply_pre_zero(A, rhs, x, tmp);
}

template <class Relaxation, class Matrix, class VectorRHS, class VectorX, class VectorTMP>
void apply_pre_zero(
        const Relaxation &relax, const Matrix &A, const VectorRHS &rhs, VectorX &x, VectorTMP &tmp, long)
{
    backend::clear(x);
    relax.apply_pre(A, rhs, x, tmp);
}

/// Same as backend::clear(x); relax.apply_pre(A, rhs, x, tmp);
/**
 * The residual for the zero initial guess is equal to the right-hand side.
 * A relaxation may use this to avoid the matrix-vector product by providing
 * apply_pre_zero(A, rhs, x, tmp), which should ignore the input value of x.
 */
template <class Relaxation, class Matrix, class VectorRHS, class VectorX, class VectorTMP>
void apply_pre_zero(
        const Relaxation &relax, const Matrix &A, const VectorRHS &rhs, VectorX &x, VectorTMP &tmp)
{
    apply_pre_zero(relax, A, rhs, x, tmp, 0);
}

} // namespace detail
} // namespace relaxation
} // namespace amgcl

#endif
