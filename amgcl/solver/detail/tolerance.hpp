#ifndef AMGCL_SOLVER_DETAIL_TOLERANCE_HPP
#define AMGCL_SOLVER_DETAIL_TOLERANCE_HPP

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
 * \file   amgcl/solver/detail/tolerance.hpp
 * \brief  Changes the tolerance of an iterative solver.
 */

namespace amgcl {
namespace detail {

/// Changes the relative tolerance of an iterative solver.
/**
 * Any class may support this by providing a member function
 * \code
 * bool tolerance(double tol);
 * \endcode
 * or a public member prm.tol. Returns false when there is no tolerance to change.
 */
struct set_tolerance_impl {
    template <class Solver>
    static auto call(Solver &S, double tol, int) -> decltype(static_cast<bool>(S.tolerance(tol))) {
        return S.tolerance(tol);
    }

    template <class Solver>
    static auto call(Solver &S, double tol, long) -> decltype(static_cast<void>(S.prm.tol = tol), true) {
        S.prm.tol = static_cast<decltype(S.prm.tol)>(tol);
        return true;
    }

    template <class Solver>
    static bool call(Solver&, double, ...) { return false; }
};

template <class Solver>
bool set_tolerance(Solver &S, double tol) { return set_tolerance_impl::call(S, tol, 0); }

} // namespace detail
} // namespace amgcl

#endif
