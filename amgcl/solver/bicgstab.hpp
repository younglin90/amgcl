#ifndef AMGCL_SOLVERS_BICGSTAB_HPP
#define AMGCL_SOLVERS_BICGSTAB_HPP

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
 * \file   amgcl/solver/bicgstab.hpp
 * \author Denis Demidov <dennis.demidov@gmail.com>
 * \brief  BiCGStab iterative method.
 */

#include <tuple>
#include <cmath>
#include <complex>
#include <limits>
#include <iostream>

#include <amgcl/backend/interface.hpp>
#include <amgcl/solver/detail/default_inner_product.hpp>
#include <amgcl/solver/detail/inner_products.hpp>
#include <amgcl/solver/precond_side.hpp>
#include <amgcl/util.hpp>

namespace amgcl {
namespace solver {

/** BiConjugate Gradient Stabilized (BiCGSTAB) method.
 * \rst
 * The BiConjugate Gradient Stabilized method (Bi-CGSTAB) was developed to
 * solve nonsymmetric linear systems while avoiding the often irregular
 * convergence patterns of the Conjugate Gradient [Barr94]_.
 * \endrst
 */
template <
    class Backend,
    class InnerProduct = detail::default_inner_product
    >
class bicgstab {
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
            /// Preconditioning kind (left/right).
            preconditioner::side::type pside;

            /// Maximum number of iterations.
            size_t maxiter;

            /// Target relative residual error.
            scalar_type tol;

            /// Target absolute residual error.
            scalar_type abstol;

            /// Always do at least one iteration.
            bool check_after;

            /// Ignore the trivial solution x=0 when rhs is zero.
            //** Useful for searching for the null-space vectors of the system */
            bool ns_search;

            /// Use the version of the method with fewer global reductions.
            /** Needs two global reductions per iteration instead of four, at
             * the price of two extra local inner products. The residual norms
             * are found by recurrences, and are only computed explicitly in
             * case of cancellation or when the solution has converged. Enabled
             * by default for the distributed solvers.
             */
            bool fewer_reductions;

            /// Verbose output (show iterations and error)
            bool verbose;

            params()
                : pside(preconditioner::side::right), maxiter(100), tol(1e-8),
                  abstol(std::numeric_limits<scalar_type>::min()),
                  check_after(false), ns_search(false),
                  fewer_reductions(detail::prefer_fewer_reductions<InnerProduct>::value),
                  verbose(false)
            {}

#ifndef AMGCL_NO_BOOST
            params(const boost::property_tree::ptree &p)
                : AMGCL_PARAMS_IMPORT_VALUE(p, pside),
                  AMGCL_PARAMS_IMPORT_VALUE(p, maxiter),
                  AMGCL_PARAMS_IMPORT_VALUE(p, tol),
                  AMGCL_PARAMS_IMPORT_VALUE(p, abstol),
                  AMGCL_PARAMS_IMPORT_VALUE(p, check_after),
                  AMGCL_PARAMS_IMPORT_VALUE(p, ns_search),
                  AMGCL_PARAMS_IMPORT_VALUE(p, fewer_reductions),
                  AMGCL_PARAMS_IMPORT_VALUE(p, verbose)
            {
                check_params(p, {"pside", "maxiter", "tol", "abstol",
                        "check_after", "ns_search", "fewer_reductions", "verbose"});
            }

            void get(boost::property_tree::ptree &p, const std::string &path) const {
                AMGCL_PARAMS_EXPORT_VALUE(p, path, pside);
                AMGCL_PARAMS_EXPORT_VALUE(p, path, maxiter);
                AMGCL_PARAMS_EXPORT_VALUE(p, path, tol);
                AMGCL_PARAMS_EXPORT_VALUE(p, path, abstol);
                AMGCL_PARAMS_EXPORT_VALUE(p, path, check_after);
                AMGCL_PARAMS_EXPORT_VALUE(p, path, ns_search);
                AMGCL_PARAMS_EXPORT_VALUE(p, path, fewer_reductions);
                AMGCL_PARAMS_EXPORT_VALUE(p, path, verbose);
            }
#endif
        };

        /// Preallocates necessary data structures for the system of size \p n.
        bicgstab(
                size_t n,
                const params &prm = params(),
                const backend_params &backend_prm = backend_params(),
                const InnerProduct &inner_product = InnerProduct()
                )
            : prm(prm), n(n),
              r ( Backend::create_vector(n, backend_prm) ),
              p ( Backend::create_vector(n, backend_prm) ),
              v ( Backend::create_vector(n, backend_prm) ),
              s ( Backend::create_vector(n, backend_prm) ),
              t ( Backend::create_vector(n, backend_prm) ),
              rh( Backend::create_vector(n, backend_prm) ),
              T ( Backend::create_vector(n, backend_prm) ),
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
            namespace side = preconditioner::side;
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

            if (prm.pside == side::left) {
                backend::residual(rhs, A, x, *rh);
                P.apply(*rh, *r);
            } else {
                backend::residual(rhs, A, x, *r);
            }
            backend::copy(*r, *rh);

            scalar_type eps = std::max(norm_rhs * prm.tol, prm.abstol);

            if (prm.fewer_reductions)
                return solve_fewer_reductions(A, P, x, norm_rhs, eps);

            scalar_type res = prm.check_after ? 2 * eps : norm(*r);

            // Products that belong to the same iteration are computed together
            // in order to reduce the number of global reductions.
            coef_type dot[2] = {zero, zero};

            coef_type rho1  = zero;
            coef_type rho2  = zero;
            coef_type alpha = zero;
            coef_type omega = zero;

            size_t iter = 0;
            for(bool first = true; res > eps && iter < prm.maxiter; ++iter) {

                rho2 = rho1;
                // On all other iterations comes along with the residual norm.
                if (first) dot[1] = inner_product(*r, *rh);
                rho1 = dot[1];

                if (first) {
                    backend::copy(*r, *p);
                    first = false;
                } else {
                    precondition(!math::is_zero(rho2), "Zero rho in BiCGStab");
                    coef_type beta = (rho1 * alpha) / (rho2 * omega);
                    backend::axpbypcz(one, *r, -beta * omega, *v, beta, *p);
                }

                preconditioner::fused_spmv<coef_type>(inner_product,
                        prm.pside, P, A, *p, *v, *T,
                        fused::dot(dot[0], *v, *rh));

                alpha = rho1 / dot[0];

                detail::fuse<coef_type>(inner_product,
                        fused::axpby(alpha, prm.pside == side::left ? *p : *T, one, x),
                        fused::axpbypcz(one, *r, -alpha, *v, zero, *s),
                        fused::dot(dot[0], *s, *s));

                if ((res = sqrt(math::norm(dot[0]))) > eps) {
                    preconditioner::fused_spmv<coef_type>(inner_product,
                            prm.pside, P, A, *s, *t, *T,
                            fused::dot(dot[0], *s, *t),
                            fused::dot(dot[1], *t, *t));
                    omega = dot[0] / dot[1];

                    precondition(!math::is_zero(omega), "Zero omega in BiCGStab");

                    detail::fuse<coef_type>(inner_product,
                            fused::axpby(omega, prm.pside == side::left ? *s : *T, one, x),
                            fused::axpbypcz(one, *s, -omega, *t, zero, *r),
                            fused::dot(dot[0], *r, *r),
                            fused::dot(dot[1], *r, *rh));
                    res = sqrt(math::norm(dot[0]));
                }

                if (prm.verbose && iter % 5 == 0)
                    std::cout << iter << "\t" << std::scientific << res / norm_rhs << std::endl;
            }

            return std::make_tuple(iter, res / norm_rhs);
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
                backend::bytes(*p) +
                backend::bytes(*v) +
                backend::bytes(*s) +
                backend::bytes(*t) +
                backend::bytes(*rh) +
                backend::bytes(*T);
        }

        friend std::ostream& operator<<(std::ostream &os, const bicgstab &s) {
            return os
                << "Type:             BiCGStab"
                << "\nUnknowns:         " << s.n
                << "\nMemory footprint: " << human_readable_memory(s.bytes())
                << std::endl;
        }
    public:
        params prm;

    private:
        size_t n;

        std::shared_ptr<vector> r;
        std::shared_ptr<vector> p;
        std::shared_ptr<vector> v;
        std::shared_ptr<vector> s;
        std::shared_ptr<vector> t;
        std::shared_ptr<vector> rh;
        std::shared_ptr<vector> T;

        InnerProduct inner_product;

        // On input: r is the initial residual, rh is a copy of r.
        template <class Matrix, class Precond, class Vec>
        std::tuple<size_t, scalar_type> solve_fewer_reductions(
                const Matrix &A, const Precond &P, Vec &x,
                scalar_type norm_rhs, scalar_type eps) const
        {
            namespace side = preconditioner::side;
            namespace fused = backend::fused;

            static const coef_type one  = math::identity<coef_type>();
            static const coef_type zero = math::zero<coef_type>();

            // The recurrences lose about half of the significant digits when
            // the result is that much smaller than the terms.
            static const scalar_type small = std::sqrt(std::numeric_limits<scalar_type>::epsilon());

            coef_type dot[5];

            coef_type rho1  = inner_product(*r, *rh);
            coef_type rho2  = zero;
            coef_type alpha = zero;
            coef_type omega = zero;

            scalar_type rr  = math::norm(rho1);
            scalar_type res = prm.check_after ? 2 * eps : sqrt(rr);

            size_t iter = 0;
            for(; res > eps && iter < prm.maxiter; ++iter) {
                if (iter == 0) {
                    backend::copy(*r, *p);
                } else {
                    precondition(!math::is_zero(rho2), "Zero rho in BiCGStab");
                    coef_type beta = (rho1 * alpha) / (rho2 * omega);
                    backend::axpbypcz(one, *r, -beta * omega, *v, beta, *p);
                }

                preconditioner::fused_spmv<coef_type>(inner_product,
                        prm.pside, P, A, *p, *v, *T,
                        fused::dot(dot[0], *v, *rh),
                        fused::dot(dot[1], *r, *v),
                        fused::dot(dot[2], *v, *v));
                alpha = rho1 / dot[0];

                backend::fuse(
                        fused::axpby(alpha, prm.pside == side::left ? *p : *T, one, x),
                        fused::axpbypcz(one, *r, -alpha, *v, zero, *s));

                // |s|^2 = |r - alpha v|^2
                scalar_type ss = rr
                    - 2 * (std::real(alpha) * std::real(dot[1]) + std::imag(alpha) * std::imag(dot[1]))
                    + math::norm(alpha) * math::norm(alpha) * math::norm(dot[2]);

                if (!(ss > sqrt(small) * rr && sqrt(ss) > eps))
                    ss = math::norm(inner_product(*s, *s));

                if ((res = sqrt(ss)) > eps) {
                    preconditioner::fused_spmv<coef_type>(inner_product,
                            prm.pside, P, A, *s, *t, *T,
                            fused::dot(dot[0], *s, *t),
                            fused::dot(dot[1], *t, *t),
                            fused::dot(dot[2], *s, *s),
                            fused::dot(dot[3], *s, *rh),
                            fused::dot(dot[4], *t, *rh));

                    omega = dot[0] / dot[1];

                    precondition(!math::is_zero(omega), "Zero omega in BiCGStab");

                    backend::fuse(
                            fused::axpby(omega, prm.pside == side::left ? *s : *T, one, x),
                            fused::axpbypcz(one, *s, -omega, *t, zero, *r));

                    // |r|^2 = |s - omega t|^2, where omega minimizes the norm,
                    // and (r, rh) = (s - omega t, rh).
                    ss   = math::norm(dot[2]);
                    rr   = ss - math::norm(omega) * math::norm(dot[0]);
                    rho2 = rho1;
                    rho1 = dot[3] - omega * dot[4];

                    if (!(rr > small * ss && sqrt(rr) > eps && math::norm(rho1) > small * math::norm(dot[3]))) {
                        detail::inner_products(inner_product, dot, *r, *r, *r, *rh);
                        rr   = math::norm(dot[0]);
                        rho1 = dot[1];
                    }

                    res = sqrt(rr);
                }

                if (prm.verbose && iter % 5 == 0)
                    std::cout << iter << "\t" << std::scientific << res / norm_rhs << std::endl;
            }

            return std::make_tuple(iter, res / norm_rhs);
        }

        template <class Vec>
        scalar_type norm(const Vec &x) const {
            return sqrt(math::norm(inner_product(x, x)));
        }
};

} // namespace solver
} // namespace amgcl


#endif
