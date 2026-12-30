#ifndef AMGCL_SOLVERS_CG_HPP
#define AMGCL_SOLVERS_CG_HPP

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
 * \file   amgcl/solver/cg.hpp
 * \author Denis Demidov <dennis.demidov@gmail.com>
 * \brief  Conjugate Gradient method.
 */

#include <tuple>
#include <iostream>

#include <amgcl/backend/interface.hpp>
#include <amgcl/solver/detail/default_inner_product.hpp>
#include <amgcl/solver/detail/energy_error.hpp>
#include <amgcl/solver/detail/inner_products.hpp>
#include <amgcl/util.hpp>

namespace amgcl {

/// Iterative solvers
namespace solver {

/**
 * \defgroup solvers
 * \brief Iterative solvers
 *
 * AMGCL provides several iterative solvers, but it should be easy to use it as
 * a preconditioner with a user-provided solver.  Each solver in AMGCL is a
 * class template. Its single template parameter specifies the backend to use.
 * This allows to preallocate necessary resources at class construction.
 * Obviously, the solver backend has to coincide with the AMG backend.
 */


/** Conjugate Gradients method.
 * \rst
 * An effective method for symmetric positive definite systems [Barr94]_.
 * \endrst
 */
template <
    class Backend,
    class InnerProduct = detail::default_inner_product
    >
class cg {
    public:
        typedef Backend backend_type;

        typedef typename Backend::vector     vector;
        typedef typename Backend::value_type value_type;
        typedef typename Backend::params     backend_params;

        typedef typename math::scalar_of<value_type>::type scalar_type;

        typedef typename math::inner_product_impl<
            typename math::rhs_of<value_type>::type
            >::return_type coef_type;

        /// Solver parameters.
        struct params {
            /// Maximum number of iterations.
            size_t maxiter;

            /// Target relative residual error.
            scalar_type tol;

            /// Target absolute residual error.
            scalar_type abstol;

            /// Ignore the trivial solution x=0 when rhs is zero.
            //** Useful for searching for the null-space vectors of the system */
            bool ns_search;

            /// Use the single-reduction version of the method.
            /** Computes all inner products of an iteration with one global
             * reduction (Chronopoulos and Gear), instead of three. Needs one
             * extra vector, so this is only enabled by default for the
             * distributed solvers.
             */
            bool single_reduction;

            /// Make the new search direction conjugate to the last one explicitly.
            /** The usual formula relies on the preconditioner being a fixed
             * symmetric operator. This one (known as the Polak-Ribiere formula
             * when it is written in terms of the residuals) does not, so that it
             * may be used with the K-cycle, with relaxation that is not
             * symmetric, or with inexact inner solvers. Costs one more inner
             * product, which does not need a separate global reduction. The
             * single_reduction option has no effect with this one.
             */
            bool flexible;

            /// Stop by the energy norm of the error instead of the residual.
            /** tol is then the target for the estimate of ||x - x*||_A / ||x*||_A,
             * and the estimate is returned as the error. abstol still refers to
             * the residual norm. The estimate is found from the coefficients of
             * the method, and becomes available with a delay of a few
             * iterations. The single_reduction option has no effect with this
             * one. The matrix and the preconditioner should be symmetric and
             * positive definite.
             */
            bool energy_norm;

            /// Verbose output (show iterations and error)
            bool verbose;

            params()
                : maxiter(100), tol(1e-8),
                  abstol(std::numeric_limits<scalar_type>::min()),
                  ns_search(false), single_reduction(detail::prefer_fewer_reductions<InnerProduct>::value),
                  flexible(false), energy_norm(false), verbose(false)
            {}

#ifndef AMGCL_NO_BOOST
            params(const boost::property_tree::ptree &p)
                : AMGCL_PARAMS_IMPORT_VALUE(p, maxiter),
                  AMGCL_PARAMS_IMPORT_VALUE(p, tol),
                  AMGCL_PARAMS_IMPORT_VALUE(p, abstol),
                  AMGCL_PARAMS_IMPORT_VALUE(p, ns_search),
                  AMGCL_PARAMS_IMPORT_VALUE(p, single_reduction),
                  AMGCL_PARAMS_IMPORT_VALUE(p, flexible),
                  AMGCL_PARAMS_IMPORT_VALUE(p, energy_norm),
                  AMGCL_PARAMS_IMPORT_VALUE(p, verbose)
            {
                check_params(p, {"maxiter", "tol", "abstol", "ns_search",
                        "single_reduction", "flexible", "energy_norm", "verbose"});
            }

            void get(boost::property_tree::ptree &p, const std::string &path) const {
                AMGCL_PARAMS_EXPORT_VALUE(p, path, maxiter);
                AMGCL_PARAMS_EXPORT_VALUE(p, path, tol);
                AMGCL_PARAMS_EXPORT_VALUE(p, path, abstol);
                AMGCL_PARAMS_EXPORT_VALUE(p, path, ns_search);
                AMGCL_PARAMS_EXPORT_VALUE(p, path, single_reduction);
                AMGCL_PARAMS_EXPORT_VALUE(p, path, flexible);
                AMGCL_PARAMS_EXPORT_VALUE(p, path, energy_norm);
                AMGCL_PARAMS_EXPORT_VALUE(p, path, verbose);
            }
#endif
        };

        /// Preallocates necessary data structures for the system of size \p n.
        cg(
                size_t n,
                const params &prm = params(),
                const backend_params &backend_prm = backend_params(),
                const InnerProduct &inner_product = InnerProduct()
          ) : prm(prm), n(n),
              r(Backend::create_vector(n, backend_prm)),
              s(Backend::create_vector(n, backend_prm)),
              p(Backend::create_vector(n, backend_prm)),
              q(Backend::create_vector(n, backend_prm)),
              inner_product(inner_product)
        {
            if (use_single_reduction())
                w = Backend::create_vector(n, backend_prm);
        }

        /* Computes the solution for the given system matrix \p A and the
         * right-hand side \p rhs.  Returns the number of iterations made and
         * the achieved residual as a ``std::tuple``. The solution vector
         * \p x provides initial approximation in input and holds the computed
         * solution on output.
         *
         * The system matrix may differ from the matrix used during
         * initialization. This may be used for the solution of non-stationary
         * problems with slowly changing coefficients. There is a strong chance
         * that a preconditioner built for a time step will act as a reasonably
         * good preconditioner for several subsequent time steps [DeSh12]_.
         */
        template <class Matrix, class Precond, class Vec1, class Vec2>
        std::tuple<size_t, scalar_type> operator()(
                const Matrix &A, const Precond &P, const Vec1 &rhs, Vec2 &&x) const
        {
            namespace fused = backend::fused;

            static const coef_type one  = math::identity<coef_type>();
            static const coef_type zero = math::zero<coef_type>();

            ios_saver ss(std::cout);

            scalar_type norm_rhs = norm(rhs);
            if (norm_rhs < amgcl::detail::eps<scalar_type>(1)) {
                if (prm.ns_search) {
                    norm_rhs = math::identity<scalar_type>();
                } else {
                    backend::clear(x);
                    return std::make_tuple(0, norm_rhs);
                }
            }

            scalar_type eps = std::max(prm.tol * norm_rhs, prm.abstol);

            if (use_single_reduction())
                return solve_single_reduction(A, P, rhs, x, norm_rhs, eps);

            coef_type rho1 = 2 * eps * one;
            coef_type rho2 = zero;
            coef_type qp   = one;

            backend::residual(rhs, A, x, *r);
            scalar_type res_norm = norm(*r);

            // Squared energy norm of the solution without the part that comes
            // from the iterations: (x*, A x*) = |x* - x|_A^2 + (x, f) + (x, r).
            detail::energy_error<scalar_type> energy;
            scalar_type x_norm = 0, error = std::numeric_limits<scalar_type>::max();
            if (prm.energy_norm) {
                // rhs and x may have another precision.
                backend::copy(rhs, *s);
                backend::copy(x,   *p);
                coef_type dot[2];
                detail::inner_products(inner_product, dot, *s, *p, *r, *p);
                x_norm = std::real(dot[0]) + std::real(dot[1]);
                eps = prm.abstol;
            }

            size_t iter = 0;
            for(; iter < prm.maxiter && math::norm(res_norm) > eps; ++iter) {
                P.apply(*r, *s);

                rho2 = rho1;

                if (prm.flexible && iter) {
                    // (s + beta p, A p) = 0
                    coef_type dot[2];
                    detail::inner_products(inner_product, dot, *r, *s, *s, *q);
                    rho1 = dot[0];
                    backend::axpby(one, *s, -dot[1] / qp, *p);
                } else {
                    rho1 = inner_product(*r, *s);

                    if (iter)
                        backend::axpby(one, *s, rho1 / rho2, *p);
                    else
                        backend::copy(*s, *p);
                }

                coef_type rr;

                detail::fuse<coef_type>(inner_product,
                        fused::spmv(one, A, *p, zero, *q),
                        fused::dot(qp, *q, *p));

                coef_type alpha = rho1 / qp;

                detail::fuse<coef_type>(inner_product,
                        fused::axpby( alpha, *p, one,  x),
                        fused::axpby(-alpha, *q, one, *r),
                        fused::dot(rr, *r, *r));

                res_norm = sqrt(math::norm(rr));

                if (prm.energy_norm) {
                    // The decrease of the squared energy norm of the error.
                    energy.add(std::real(alpha * math::adjoint(rho1)));
                    error = energy.relative(x_norm);
                }

                if (prm.verbose && iter % 5 == 0)
                    std::cout << iter << "\t" << std::scientific
                        << (prm.energy_norm ? error : res_norm / norm_rhs) << std::endl;

                if (prm.energy_norm && error <= prm.tol) {
                    ++iter;
                    break;
                }
            }

            // The estimate is not available when the solution was found at once.
            if (prm.energy_norm && res_norm > eps) return std::make_tuple(iter, error);

            return std::make_tuple(iter, res_norm / norm_rhs);
        }

        /* Computes the solution for the given right-hand side \p rhs. The
         * system matrix is the same that was used for the setup of the
         * preconditioner \p P.  Returns the number of iterations made and the
         * achieved residual as a ``std::tuple``. The solution vector \p x
         * provides initial approximation in input and holds the computed
         * solution on output.
         */
        template <class Precond, class Vec1, class Vec2>
        std::tuple<size_t, scalar_type> operator()(
                const Precond &P, const Vec1 &rhs, Vec2 &&x) const
        {
            return (*this)(P.system_matrix(), P, rhs, x);
        }

        size_t bytes() const {
            return
                backend::bytes(*r) +
                backend::bytes(*s) +
                backend::bytes(*p) +
                backend::bytes(*q) +
                (w ? backend::bytes(*w) : 0);
        }

        friend std::ostream& operator<<(std::ostream &os, const cg &s) {
            return os
                << "Type:             CG"
                << "\nUnknowns:         " << s.n
                << "\nMemory footprint: " << human_readable_memory(s.bytes())
                << std::endl;
        }
    public:
        params prm;

    private:
        size_t n;

        std::shared_ptr<vector> r;
        std::shared_ptr<vector> s;
        std::shared_ptr<vector> p;
        std::shared_ptr<vector> q;
        std::shared_ptr<vector> w;

        InnerProduct inner_product;

        bool use_single_reduction() const {
            return prm.single_reduction && !prm.flexible && !prm.energy_norm;
        }

        // A. Chronopoulos, C. W. Gear. s-step iterative methods for symmetric
        // linear systems. J. Comput. Appl. Math. 25 (1989), 153-168.
        template <class Matrix, class Precond, class Vec1, class Vec2>
        std::tuple<size_t, scalar_type> solve_single_reduction(
                const Matrix &A, const Precond &P, const Vec1 &rhs, Vec2 &x,
                scalar_type norm_rhs, scalar_type eps) const
        {
            namespace fused = backend::fused;

            static const coef_type one  = math::identity<coef_type>();
            static const coef_type zero = math::zero<coef_type>();

            // (r, s), (A s, s), (r, r) for the preconditioned residual s
            coef_type dot[3];
            coef_type rho = zero, alpha = zero;

            backend::residual(rhs, A, x, *r);

            scalar_type res_norm = 0, prev_norm = 0;
            for(size_t iter = 0; ; ++iter) {
                // The norm of the residual is only known after the
                // preconditioner is applied. When the next check is expected to
                // succeed, a separate reduction is cheaper than that.
                if (iter > 1 && res_norm * res_norm < 4 * eps * prev_norm) {
                    const scalar_type next_norm = norm(*r);
                    if (!(next_norm > eps))
                        return std::make_tuple(iter, next_norm / norm_rhs);
                }
                prev_norm = res_norm;

                P.apply(*r, *s);

                detail::fuse<coef_type>(inner_product,
                        fused::spmv(one, A, *s, zero, *w),
                        fused::dot(dot[0], *r, *s),
                        fused::dot(dot[1], *w, *s),
                        fused::dot(dot[2], *r, *r));

                res_norm = sqrt(math::norm(dot[2]));

                if (prm.verbose && iter && (iter - 1) % 5 == 0)
                    std::cout << iter - 1 << "\t" << std::scientific << res_norm / norm_rhs << std::endl;

                if (iter >= prm.maxiter || !(res_norm > eps))
                    return std::make_tuple(iter, res_norm / norm_rhs);

                if (iter) {
                    coef_type beta = dot[0] / rho;
                    alpha = dot[0] / (dot[1] - beta * dot[0] / alpha);

                    // q = A p
                    backend::fuse(
                            fused::axpby(one, *s, beta, *p),
                            fused::axpby(one, *w, beta, *q),
                            fused::axpby( alpha, *p, one,  x),
                            fused::axpby(-alpha, *q, one, *r));
                } else {
                    alpha = dot[0] / dot[1];

                    backend::copy(*s, *p);
                    backend::copy(*w, *q);

                    backend::fuse(
                            fused::axpby( alpha, *p, one,  x),
                            fused::axpby(-alpha, *q, one, *r));
                }
                rho = dot[0];
            }
        }

        template <class Vec>
        scalar_type norm(const Vec &x) const {
            return sqrt(math::norm(inner_product(x, x)));
        }
};

} // namespace solver
} // namespace amgcl


#endif
