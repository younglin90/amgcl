#ifndef AMGCL_SOLVER_VERIFIED_SOLVER_HPP
#define AMGCL_SOLVER_VERIFIED_SOLVER_HPP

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
 * \file   amgcl/solver/verified_solver.hpp
 * \brief  Checks the true residual after an iterative solver has converged.
 */

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <tuple>

#include <amgcl/backend/interface.hpp>
#include <amgcl/solver/detail/default_inner_product.hpp>
#include <amgcl/util.hpp>

namespace amgcl {
namespace solver {
namespace detail {

/// Calls solve(rhs, x) until the true residual is small enough.
/**
 * solve(rhs, x) returns the number of iterations and the relative residual, as
 * the iterative solvers do. It is called again, starting from the current
 * approximation, when the true residual is larger than it should be. This stops
 * when the residual was not even halved by the last call, or when solve() itself
 * reports that it has not converged. An exception thrown by solve() is only
 * passed on if there was no progress since the previous call.
 *
 * Returns the total number of iterations, and the true relative residual.
 */
template <class Backend, class InnerProduct>
class residual_check {
    public:
        typedef typename Backend::vector vector;
        typedef typename Backend::params backend_params;
        typedef typename math::scalar_of<typename Backend::value_type>::type scalar_type;

        residual_check(size_t n, const backend_params &bprm, const InnerProduct &inner_product)
            : r(Backend::create_vector(n, bprm)), n(n), bprm(bprm), inner_product(inner_product) {}

        template <class Solve, class Matrix, class Vec1, class Vec2>
        std::tuple<size_t, scalar_type> operator()(
                const Solve &solve, const Matrix &A, const Vec1 &rhs, Vec2 &x,
                scalar_type tol, scalar_type abstol) const
        {
            size_t iters = 0, it = 0;
            scalar_type error = 0;

            // Either a trivial solution, or a search for a null-space vector.
            const scalar_type norm_rhs = norm(rhs);
            if (norm_rhs < amgcl::detail::eps<scalar_type>(1)) return solve(rhs, x);

            const scalar_type eps = std::max(tol * norm_rhs, abstol);

            scalar_type res = std::numeric_limits<scalar_type>::max();

            for(bool first = true; ; first = false) {
                const scalar_type old = res;

                // The next call may spoil the solution.
                if (!first) {
                    if (!best) best = Backend::create_vector(n, bprm);
                    backend::copy(x, *best);
                }

                bool failed = false;
                try {
                    std::tie(it, error) = solve(rhs, x);
                    iters += it;
                } catch(const std::runtime_error&) {
                    failed = true;
                    if (first) {
                        // Nothing to compare with.
                        res = residual(A, rhs, x);
                        if (!(res < norm_rhs)) throw;
                        continue;
                    }
                }

                res = residual(A, rhs, x);
                if (res <= eps) break;

                if (!first && !(res < old)) {
                    backend::copy(*best, x);
                    res = old;
                    break;
                }

                if (!failed && (it == 0 || !(error * norm_rhs <= eps))) break;
                if (!first && !(2 * res < old)) break;
            }

            return std::make_tuple(iters, res / norm_rhs);
        }

        size_t bytes() const {
            return backend::bytes(*r) + (best ? backend::bytes(*best) : 0);
        }

    private:
        std::shared_ptr<vector> r;
        mutable std::shared_ptr<vector> best;

        size_t         n;
        backend_params bprm;
        InnerProduct   inner_product;

        template <class Vec>
        scalar_type norm(const Vec &x) const {
            return std::sqrt(math::norm(inner_product(x, x)));
        }

        template <class Matrix, class Vec1, class Vec2>
        scalar_type residual(const Matrix &A, const Vec1 &rhs, const Vec2 &x) const {
            backend::residual(rhs, A, x, *r);
            return norm(*r);
        }
};

} // namespace detail

/// Iterative solver that returns the true residual.
/**
 * Most of the iterative solvers find the residual by recurrence. It drifts away
 * from the true one when the convergence is irregular or the tolerance is close
 * to the precision, and has nothing to do with the true one when the
 * preconditioner is not a fixed linear operator (as with the K-cycle), but the
 * solver relies on that. The solver then reports convergence, while the solution
 * is wrong.
 *
 * This one computes the residual after Solver has converged, starts it again from
 * the current approximation if necessary, and returns the true relative
 * residual. So the error above the tolerance does mean that the solution is not
 * accurate enough. Costs a matrix-vector product and a vector.
 *
 * The parameters are those of Solver, which has to provide tol and abstol. For
 * the runtime interface use the parameter solver.verify instead.
 */
template <class Solver>
class verified_solver;

template <
    template <class, class> class Solver,
    class Backend, class InnerProduct
    >
class verified_solver< Solver<Backend, InnerProduct> > {
    public:
        typedef Solver<Backend, InnerProduct>   Base;
        typedef Backend                         backend_type;
        typedef typename Base::params           params;
        typedef typename Backend::params        backend_params;
        typedef typename Backend::value_type    value_type;
        typedef typename math::scalar_of<value_type>::type scalar_type;

        verified_solver(
                size_t n,
                const params &prm = params(),
                const backend_params &bprm = backend_params(),
                const InnerProduct &inner_product = InnerProduct()
                )
            : prm(prm), S(n, prm, bprm, inner_product), check(n, bprm, inner_product)
        {}

        template <class Matrix, class Precond, class Vec1, class Vec2>
        std::tuple<size_t, scalar_type> operator()(
                const Matrix &A, const Precond &P, const Vec1 &rhs, Vec2 &&x) const
        {
            return check(
                    [&](const Vec1 &f, typename std::decay<Vec2>::type &u) { return S(A, P, f, u); },
                    A, rhs, x, prm.tol, prm.abstol);
        }

        template <class Precond, class Vec1, class Vec2>
        std::tuple<size_t, scalar_type> operator()(
                const Precond &P, const Vec1 &rhs, Vec2 &&x) const
        {
            return (*this)(P.system_matrix(), P, rhs, x);
        }

        const Base& base() const { return S; }

        size_t bytes() const {
            return backend::bytes(S) + check.bytes();
        }

        friend std::ostream& operator<<(std::ostream &os, const verified_solver &s) {
            return os << s.S << "True residual is checked" << std::endl;
        }

        const params prm;

    private:
        Base S;
        detail::residual_check<Backend, InnerProduct> check;
};

} // namespace solver
} // namespace amgcl

#endif
