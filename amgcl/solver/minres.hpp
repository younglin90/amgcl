#ifndef AMGCL_SOLVER_MINRES_HPP
#define AMGCL_SOLVER_MINRES_HPP

/*
The MIT License

Copyright (c) 2012-2019 Denis Demidov <dennis.demidov@gmail.com>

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
 * \file   amgcl/solver/minres.hpp
 * \author Denis Demidov <dennis.demidov@gmail.com>
 * \brief  Minimum Residual iterative solver.
 *
 * The Lanczos and QR recurrences follow scipy minres. The original code came
 * with the following license:
 * \verbatim
Copyright (c) 2001-2002 Enthought, Inc.  2003-2019, SciPy Developers.
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions
are met:

1. Redistributions of source code must retain the above copyright
   notice, this list of conditions and the following disclaimer.

2. Redistributions in binary form must reproduce the above
   copyright notice, this list of conditions and the following
   disclaimer in the documentation and/or other materials provided
   with the distribution.

3. Neither the name of the copyright holder nor the names of its
   contributors may be used to endorse or promote products derived
   from this software without specific prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
"AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR
A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT
OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL,
SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE,
DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY
THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE
OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
 * \endverbatim
 */

#include <algorithm>
#include <cmath>
#include <complex>
#include <iostream>
#include <limits>
#include <memory>
#include <tuple>

#include <amgcl/backend/interface.hpp>
#include <amgcl/solver/detail/default_inner_product.hpp>
#include <amgcl/solver/detail/inner_products.hpp>
#include <amgcl/util.hpp>

namespace amgcl {
namespace solver {

/// Preconditioned MINRES method.
/**
 * \rst
 * Short-recurrence minimal residual method for symmetric (Hermitian), possibly
 * indefinite systems [PaSa75]_. The preconditioner has to be a fixed symmetric
 * (Hermitian) positive definite operator.
 * \endrst
 */
template <
    class Backend,
    class InnerProduct = detail::default_inner_product
    >
class minres {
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

            /// Verbose output (show iterations and error)
            bool verbose;

            params()
                : maxiter(100), tol(1e-8),
                  abstol(std::numeric_limits<scalar_type>::min()),
                  ns_search(false), verbose(false)
            {}

#ifndef AMGCL_NO_BOOST
            params(const boost::property_tree::ptree &p)
                : AMGCL_PARAMS_IMPORT_VALUE(p, maxiter),
                  AMGCL_PARAMS_IMPORT_VALUE(p, tol),
                  AMGCL_PARAMS_IMPORT_VALUE(p, abstol),
                  AMGCL_PARAMS_IMPORT_VALUE(p, ns_search),
                  AMGCL_PARAMS_IMPORT_VALUE(p, verbose)
            {
                check_params(p, {"maxiter", "tol", "abstol", "ns_search", "verbose"});
            }

            void get(boost::property_tree::ptree &p, const std::string &path) const {
                AMGCL_PARAMS_EXPORT_VALUE(p, path, maxiter);
                AMGCL_PARAMS_EXPORT_VALUE(p, path, tol);
                AMGCL_PARAMS_EXPORT_VALUE(p, path, abstol);
                AMGCL_PARAMS_EXPORT_VALUE(p, path, ns_search);
                AMGCL_PARAMS_EXPORT_VALUE(p, path, verbose);
            }
#endif
        };

        /// Preallocates necessary data structures for the system of size \p n.
        minres(
                size_t n,
                const params &prm = params(),
                const backend_params &backend_prm = backend_params(),
                const InnerProduct &inner_product = InnerProduct()
          ) : prm(prm), n(n),
              r(Backend::create_vector(n, backend_prm)),
              z1(Backend::create_vector(n, backend_prm)),
              z2(Backend::create_vector(n, backend_prm)),
              y(Backend::create_vector(n, backend_prm)),
              v(Backend::create_vector(n, backend_prm)),
              w1(Backend::create_vector(n, backend_prm)),
              w2(Backend::create_vector(n, backend_prm)),
              inner_product(inner_product)
        { }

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
            static const coef_type   one  = math::identity<coef_type>();
            static const coef_type   zero = math::zero<coef_type>();
            static const scalar_type null = math::zero<scalar_type>();

            // The number of correct digits in a difference is halved when the
            // result is that much smaller than the terms.
            static const scalar_type small = std::sqrt(std::numeric_limits<scalar_type>::epsilon());
            static const bool fewer_reductions = detail::prefer_fewer_reductions<InnerProduct>::value;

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

            backend::residual(rhs, A, x, *r);
            scalar_type res_norm = norm(*r);
            if (!(res_norm > eps))
                return std::make_tuple(0, res_norm / norm_rhs);

            // The vectors below are rotated between the iterations.
            auto z_old = z1, z = z2; // unnormalized Lanczos vectors
            auto w_old = w1, w = w2; // search directions

            backend::copy(*r, *z);
            P.apply(*z, *y);

            scalar_type beta     = pnorm(inner_product(*z, *y), *z, *y);
            scalar_type beta_old = null;

            precondition(beta > 0, "Zero preconditioned residual in MINRES");

            // QR factorization of the Lanczos tridiagonal matrix
            // with the reflections [cs sn; sn -cs].
            scalar_type cs     = -math::identity<scalar_type>();
            scalar_type sn     = null;
            scalar_type dbar   = null;
            scalar_type epsln  = null;
            scalar_type phibar = beta;
            scalar_type tnorm  = null; // running estimate of the matrix norm

            backend::clear(*z_old);
            backend::clear(*w_old);
            backend::clear(*w);

            size_t iter = 0;
            while(iter < prm.maxiter && res_norm > eps) {
                // Lanczos step.
                backend::axpby(one / beta, *y, zero, *v);

                coef_type zv;
                detail::fuse<coef_type>(inner_product,
                        backend::fused::spmv(one, A, *v,
                            iter ? coef_type(-(beta / beta_old) * one) : zero, *z_old),
                        backend::fused::dot(zv, *z_old, *v));

                // This is real for a Hermitian matrix.
                scalar_type alpha = std::real(zv);

                backend::axpby(-(alpha / beta) * one, *z, one, *z_old);
                std::swap(z_old, z);

                P.apply(*z, *y);

                beta_old = beta;

                // (z, y), and the products for the residual norm below, so that
                // those do not need a separate global reduction.
                coef_type dot[4];
                if (fewer_reductions) {
                    detail::inner_products(inner_product, dot, *z, *y, *r, *r, *r, *z, *z, *z);
                } else {
                    dot[0] = inner_product(*z, *y);
                }
                beta = pnorm(dot[0], *z, *y);

                // Apply the previous reflection, compute the next one.
                scalar_type epsln_old = epsln;
                scalar_type delta     = cs * dbar + sn * alpha;
                scalar_type gbar      = sn * dbar - cs * alpha;

                epsln =  sn * beta;
                dbar  = -cs * beta;

                scalar_type gamma = std::sqrt(gbar * gbar + beta * beta);

                // The Krylov subspace is exhausted, and the projected system
                // is singular. The solution may not be improved any further.
                tnorm = std::max(tnorm, std::abs(alpha) + beta + (iter ? beta_old : null));
                if (gamma <= 10 * amgcl::detail::eps<scalar_type>(1) * tnorm) break;

                cs = gbar / gamma;
                sn = beta / gamma;

                scalar_type phi = cs * phibar;
                phibar = sn * phibar;

                // Update the solution.
                backend::fuse(
                        backend::fused::axpbypcz(
                            one / gamma, *v,
                            -(delta / gamma) * one, *w,
                            -(epsln_old / gamma) * one, *w_old),
                        backend::fused::axpby(phi * one, *w_old, one, x));
                std::swap(w_old, w);

                ++iter;

                // phibar is the residual norm induced by the preconditioner.
                // Update the residual itself, so that the same convergence
                // criterion is used here as in the rest of the solvers.
                if (beta > 0) {
                    const scalar_type a = phibar * cs / beta;
                    const scalar_type b = sn * sn;

                    if (fewer_reductions) {
                        backend::axpby(-a * one, *z, b * one, *r);

                        const scalar_type rr = b * b * math::norm(dot[1]);
                        const scalar_type zz = a * a * math::norm(dot[3]);
                        const scalar_type s  = rr + zz - 2 * a * b * std::real(dot[2]);

                        // Compute explicitly in case of cancellation, or when
                        // the solution seems to be found.
                        res_norm = s > small * (rr + zz) && std::sqrt(s) > eps
                            ? std::sqrt(s) : norm(*r);
                    } else {
                        coef_type rr;
                        detail::fuse<coef_type>(inner_product,
                                backend::fused::axpby(-a * one, *z, b * one, *r),
                                backend::fused::dot(rr, *r, *r));
                        res_norm = std::sqrt(math::norm(rr));
                    }
                } else {
                    res_norm = null;
                }

                if (prm.verbose && iter % 5 == 0)
                    std::cout << iter << "\t" << std::scientific << res_norm / norm_rhs << std::endl;

                if (math::is_zero(beta)) break;
            }

            // The recursive residual may drift from the true one.
            backend::residual(rhs, A, x, *r);
            return std::make_tuple(iter, norm(*r) / norm_rhs);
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
                backend::bytes(*z1) +
                backend::bytes(*z2) +
                backend::bytes(*y) +
                backend::bytes(*v) +
                backend::bytes(*w1) +
                backend::bytes(*w2);
        }

        friend std::ostream& operator<<(std::ostream &os, const minres &s) {
            return os
                << "Type:             MINRES"
                << "\nUnknowns:         " << s.n
                << "\nMemory footprint: " << human_readable_memory(s.bytes())
                << std::endl;
        }
    public:
        params prm;

    private:
        size_t n;

        std::shared_ptr<vector> r;
        std::shared_ptr<vector> z1;
        std::shared_ptr<vector> z2;
        std::shared_ptr<vector> y;
        std::shared_ptr<vector> v;
        std::shared_ptr<vector> w1;
        std::shared_ptr<vector> w2;

        InnerProduct inner_product;

        template <class Vec>
        scalar_type norm(const Vec &x) const {
            return std::sqrt(math::norm(inner_product(x, x)));
        }

        // Norm of z induced by the preconditioner P, where y = P z.
        template <class Vec>
        scalar_type pnorm(coef_type zy, const Vec &z, const Vec &y) const {
            scalar_type s = std::real(zy);

            if (s < 0) {
                // Tell the roundoff at the end of the Lanczos process from the
                // preconditioner that is not positive definite.
                precondition(-s <= 100 * amgcl::detail::eps<scalar_type>(1) * norm(z) * norm(y),
                        "MINRES requires a positive definite preconditioner");
                return math::zero<scalar_type>();
            }

            return std::sqrt(s);
        }
};

} // namespace solver
} // namespace amgcl


#endif
