#ifndef AMGCL_SOLVER_MULTI_CG_HPP
#define AMGCL_SOLVER_MULTI_CG_HPP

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
 * \file   amgcl/solver/multi_cg.hpp
 * \brief  Conjugate gradients for several right-hand sides.
 */

#include <algorithm>
#include <iostream>
#include <limits>
#include <memory>
#include <tuple>

#include <amgcl/backend/interface.hpp>
#include <amgcl/backend/builtin_multi.hpp>
#include <amgcl/solver/detail/default_inner_product.hpp>
#include <amgcl/solver/detail/multi_ops.hpp>
#include <amgcl/util.hpp>

namespace amgcl {
namespace solver {

/// Conjugate gradients for several right-hand sides.
/**
 * Solves the systems with the same symmetric positive definite matrix and
 * several right-hand sides at once. Each of these is solved by the usual method
 * with its own coefficients, so the iterates are the same (up to the rounding
 * errors) as in amgcl::solver::cg. The gain comes from reading the matrices of
 * the hierarchy once for all of the right-hand sides, and from a single global
 * reduction for the inner products of all of the systems.
 *
 * Needs backend::builtin_multi. The vectors contain
 * static_matrix<scalar_type, 1, K>, that is, K values for each of the unknowns.
 */
template <
    class Backend,
    class InnerProduct = detail::default_inner_product
    >
class multi_cg {
    public:
        typedef Backend backend_type;

        typedef typename Backend::vector     vector;
        typedef typename Backend::value_type value_type;
        typedef typename Backend::params     backend_params;

        typedef typename math::scalar_of<value_type>::type scalar_type;

        /// Number of the right-hand sides.
        static const int width = Backend::width;

        /// A value for each of the right-hand sides.
        typedef static_matrix<scalar_type, 1, width> coef_type;

        /// Solver parameters.
        struct params {
            /// Maximum number of iterations.
            size_t maxiter;

            /// Target relative residual error for each of the systems.
            scalar_type tol;

            /// Target absolute residual error.
            scalar_type abstol;

            /// Verbose output (show iterations and the largest error)
            bool verbose;

            params()
                : maxiter(100), tol(1e-8),
                  abstol(std::numeric_limits<scalar_type>::min()), verbose(false)
            {}

#ifndef AMGCL_NO_BOOST
            params(const boost::property_tree::ptree &p)
                : AMGCL_PARAMS_IMPORT_VALUE(p, maxiter),
                  AMGCL_PARAMS_IMPORT_VALUE(p, tol),
                  AMGCL_PARAMS_IMPORT_VALUE(p, abstol),
                  AMGCL_PARAMS_IMPORT_VALUE(p, verbose)
            {
                check_params(p, {"maxiter", "tol", "abstol", "verbose"});
            }

            void get(boost::property_tree::ptree &p, const std::string &path) const {
                AMGCL_PARAMS_EXPORT_VALUE(p, path, maxiter);
                AMGCL_PARAMS_EXPORT_VALUE(p, path, tol);
                AMGCL_PARAMS_EXPORT_VALUE(p, path, abstol);
                AMGCL_PARAMS_EXPORT_VALUE(p, path, verbose);
            }
#endif
        } prm;

        /// Preallocates necessary data structures for the systems of size \p n.
        multi_cg(
                size_t n,
                const params &prm = params(),
                const backend_params &bprm = backend_params(),
                const InnerProduct &inner_product = InnerProduct()
                )
            : prm(prm), n(n),
              r(Backend::create_vector(n, bprm)),
              s(Backend::create_vector(n, bprm)),
              p(Backend::create_vector(n, bprm)),
              q(Backend::create_vector(n, bprm)),
              inner_product(inner_product), error(math::zero<coef_type>())
        {}

        /**
         * Solves A x_k = rhs_k for each of the right-hand sides. Returns the
         * number of iterations made and the largest of the relative residuals.
         * The vector \p x provides the initial approximations in input and holds
         * the computed solutions on output. A system that has converged before
         * the others is not changed any more.
         */
        template <class Matrix, class Precond, class Vec1, class Vec2>
        std::tuple<size_t, scalar_type> operator()(
                const Matrix &A, const Precond &P, const Vec1 &rhs, Vec2 &&x) const
        {
            namespace fused = backend::fused;

            static const scalar_type one  = 1;
            static const scalar_type zero = 0;

            ios_saver ss(std::cout);

            const coef_type ones = math::constant<coef_type>(1);

            coef_type dot[4];

            backend::fuse(detail::multi_dot(dot[0], rhs, rhs));
            detail::multi_sum(inner_product, dot, 1);

            detail::multi_convergence<scalar_type, width> state(dot[0], prm.tol, prm.abstol);

            // The solution is zero when the right-hand side is.
            coef_type keep = ones;
            for(int k = 0; k < width; ++k) if (state.trivial(k)) keep(k) = 0;
            backend::fuse(detail::multi_axpby(math::zero<coef_type>(), x, keep, x));

            backend::residual(rhs, A, x, *r);
            backend::fuse(detail::multi_dot(dot[0], *r, *r));
            detail::multi_sum(inner_product, dot, 1);
            state.update(dot[0]);

            coef_type rho = math::zero<coef_type>();
            coef_type alpha, beta;

            size_t iter = 0;
            for(; iter < prm.maxiter && state.any(); ++iter) {
                P.apply(*r, *s);

                backend::fuse(detail::multi_dot(dot[0], *r, *s));
                detail::multi_sum(inner_product, dot, 1);

                for(int k = 0; k < width; ++k)
                    beta(k) = iter && state.active[k] ? dot[0](k) / rho(k) : zero;
                rho = dot[0];

                backend::fuse(detail::multi_axpby(ones, *s, beta, *p));

                backend::fuse(
                        fused::spmv(one, A, *p, zero, *q),
                        detail::multi_dot(dot[0], *q, *p));
                detail::multi_sum(inner_product, dot, 1);

                for(int k = 0; k < width; ++k)
                    alpha(k) = state.active[k] ? rho(k) / dot[0](k) : zero;

                backend::fuse(
                        detail::multi_axpby( alpha, *p, ones,  x),
                        detail::multi_axpby(-alpha, *q, ones, *r),
                        detail::multi_dot(dot[0], *r, *r));
                detail::multi_sum(inner_product, dot, 1);

                state.update(dot[0]);

                if (prm.verbose && iter % 5 == 0)
                    std::cout << iter << "\t" << std::scientific << state.error() << std::endl;
            }

            for(int k = 0; k < width; ++k) error(k) = state.error(k);

            return std::make_tuple(iter, state.error());
        }

        /// Same as above, with the matrix the preconditioner was created for.
        template <class Precond, class Vec1, class Vec2>
        std::tuple<size_t, scalar_type> operator()(
                const Precond &P, const Vec1 &rhs, Vec2 &&x) const
        {
            return (*this)(P.system_matrix(), P, rhs, x);
        }

        /// Relative residuals of each of the systems after the last solution.
        const coef_type& errors() const {
            return error;
        }

        size_t bytes() const {
            return
                backend::bytes(*r) +
                backend::bytes(*s) +
                backend::bytes(*p) +
                backend::bytes(*q);
        }

        friend std::ostream& operator<<(std::ostream &os, const multi_cg &s) {
            return os
                << "Type:             CG (" << width << " right-hand sides)"
                << "\nUnknowns:         " << s.n
                << "\nMemory footprint: " << human_readable_memory(s.bytes())
                << std::endl;
        }

    private:
        size_t n;

        std::shared_ptr<vector> r, s, p, q;

        InnerProduct inner_product;

        mutable coef_type error;
};

} // namespace solver
} // namespace amgcl

#endif
