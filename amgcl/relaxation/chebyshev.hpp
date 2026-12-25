#ifndef AMGCL_RELAXATION_CHEBYSHEV_HPP
#define AMGCL_RELAXATION_CHEBYSHEV_HPP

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
 * \file   amgcl/relaxation/chebyshev.hpp
 * \author Denis Demidov <dennis.demidov@gmail.com>
 * \brief  Chebyshev polynomial smoother.
 *
 * Implements Algorithm 1 from
 * P. Ghysels, P. Kłosiewicz, and W. Vanroose.
 * "Improving the arithmetic intensity of multigrid with the help of polynomial smoothers".
 * Numer. Linear Algebra Appl. 2012;19:253-267. DOI: 10.1002/nla.1808
 */

#include <vector>
#include <cmath>

#include <amgcl/backend/fused.hpp>
#include <amgcl/detail/inverse.hpp>
#include <amgcl/util.hpp>

namespace amgcl {
namespace relaxation {

/// Chebyshev polynomial smoother.
/**
 * \param Backend Backend for temporary structures allocation.
 * \ingroup relaxation
 */
template <class Backend>
class chebyshev {
    public:
        typedef typename Backend::value_type value_type;
        typedef typename Backend::vector     vector;

        typedef typename math::scalar_of<value_type>::type scalar_type;

        /// Relaxation parameters.
        struct params {
            /// Chebyshev polynomial degree.
            unsigned degree;

            /// highest eigen value safety upscaling.
            // use boosting factor for a more conservative upper bound estimate
            // See: Adams, Brezina, Hu, Tuminaro,
            //      PARALLEL MULTIGRID SMOOTHING: POLYNOMIAL VERSUS
            //      GAUSS-SEIDEL, J. Comp. Phys. 188 (2003) 593-610.
            //
            float higher;

            /// Lowest-to-highest eigen value ratio.
            float lower;

            // Number of power iterations to apply for the spectral radius
            // estimation. When 0, use Gershgorin disk theorem to estimate
            // spectral radius.
            int power_iters;

            // Scale the system matrix
            bool scale;

            // Kind of the Chebyshev polynomials to use (1 or 4).
            // The fourth-kind polynomials only need the upper bound for the
            // spectrum, so that `lower` is ignored. See
            //      J. Lottes, Optimal polynomial smoothers for multigrid
            //      V-cycles, https://arxiv.org/abs/2202.08830.
            int kind;

            params()
                : degree(5), higher(1.0f), lower(1.0f / 30), power_iters(0),
                  scale(false), kind(1)
            {}

#ifndef AMGCL_NO_BOOST
            params(const boost::property_tree::ptree &p)
                : AMGCL_PARAMS_IMPORT_VALUE(p, degree),
                  AMGCL_PARAMS_IMPORT_VALUE(p, higher),
                  AMGCL_PARAMS_IMPORT_VALUE(p, lower),
                  AMGCL_PARAMS_IMPORT_VALUE(p, power_iters),
                  AMGCL_PARAMS_IMPORT_VALUE(p, scale),
                  AMGCL_PARAMS_IMPORT_VALUE(p, kind)
            {
                check_params(p, {"degree", "higher", "lower", "power_iters", "scale", "kind"});
            }

            void get(boost::property_tree::ptree &p, const std::string &path) const {
                AMGCL_PARAMS_EXPORT_VALUE(p, path, degree);
                AMGCL_PARAMS_EXPORT_VALUE(p, path, higher);
                AMGCL_PARAMS_EXPORT_VALUE(p, path, lower);
                AMGCL_PARAMS_EXPORT_VALUE(p, path, power_iters);
                AMGCL_PARAMS_EXPORT_VALUE(p, path, scale);
                AMGCL_PARAMS_EXPORT_VALUE(p, path, kind);
            }
#endif
        } prm;

        /// \copydoc amgcl::relaxation::damped_jacobi::damped_jacobi
        template <class Matrix>
        chebyshev(
                const Matrix &A, const params &prm,
                const typename Backend::params &backend_prm
            ) : prm(prm),
                p( Backend::create_vector(rows(A), backend_prm) ),
                r( Backend::create_vector(rows(A), backend_prm) )
        {
            precondition(prm.kind == 1 || prm.kind == 4,
                    "Chebyshev polynomials should be of the first or the fourth kind");

            scalar_type hi, lo;

            using backend::spectral_radius;

            if (prm.scale) {
                M  = Backend::copy_vector( diagonal(A, /*invert*/true), backend_prm );
                hi = spectral_radius<true>(A, prm.power_iters);
            } else {
                hi = spectral_radius<false>(A, prm.power_iters);
            }

            lo = hi * prm.lower;
            hi *= prm.higher;

            // Centre of ellipse containing the eigenvalues of A:
            d = 0.5 * (hi + lo);

            // Semi-major axis of ellipse containing the eigenvalues of A:
            c = 0.5 * (hi - lo);

            // Upper bound for the eigenvalues of A:
            rho = hi;
        }

        template <class Matrix, class VectorRHS, class VectorX, class VectorTMP>
        void apply_pre(
                const Matrix &A, const VectorRHS &rhs, VectorX &x, VectorTMP&
                ) const
        {
            solve(A, rhs, x, false);
        }

        /// Same as apply_pre() with zero initial guess.
        template <class Matrix, class VectorRHS, class VectorX, class VectorTMP>
        void apply_pre_zero(
                const Matrix &A, const VectorRHS &rhs, VectorX &x, VectorTMP&
                ) const
        {
            solve(A, rhs, x, true);
        }

        template <class Matrix, class VectorRHS, class VectorX, class VectorTMP>
        void apply_post(
                const Matrix &A, const VectorRHS &rhs, VectorX &x, VectorTMP&
                ) const
        {
            solve(A, rhs, x, false);
        }

        template <class Matrix, class VectorRHS, class VectorX>
        void apply(const Matrix &A, const VectorRHS &rhs, VectorX &x) const
        {
            solve(A, rhs, x, true);
        }

        size_t bytes() const {
            size_t b = backend::bytes(*p) + backend::bytes(*r);
            if (prm.scale) b += backend::bytes(*M);
            return b;
        }

    private:
        std::shared_ptr<typename Backend::matrix_diagonal> M;
        mutable std::shared_ptr<vector> p, r;

        scalar_type c, d, rho;

        template <class Matrix, class VectorB, class VectorX>
        void solve(const Matrix &A, const VectorB &b, VectorX &x, bool zero_guess) const
        {
            namespace fused = backend::fused;

            static const scalar_type one  = math::identity<scalar_type>();
            static const scalar_type zero = math::zero<scalar_type>();

            scalar_type alpha = zero, beta = zero;

            for (unsigned k = 0; k < prm.degree; ++k) {
                if (prm.kind == 4) {
                    alpha = static_cast<scalar_type>(8 * k + 4) / (static_cast<scalar_type>(2 * k + 3) * rho);
                    beta  = k ? static_cast<scalar_type>(2 * k - 1) / static_cast<scalar_type>(2 * k + 3) : zero;
                } else if (k == 0) {
                    alpha = math::inverse(d);
                    beta  = zero;
                } else if (k == 1) {
                    alpha = 2 * d * math::inverse(2 * d * d - c * c);
                    beta  = alpha * d - one;
                } else {
                    alpha = math::inverse(d - 0.25 * alpha * c * c);
                    beta  = alpha * d - one;
                }

                if (k == 0 && zero_guess) {
                    // The residual is equal to b.
                    if (prm.scale) {
                        backend::fuse(
                                fused::vmul(one, *M, b, zero, *r),
                                fused::axpby(alpha, *r, zero, *p),
                                fused::axpby(one, *p, zero, x));
                    } else {
                        backend::fuse(
                                fused::axpby(alpha, b, zero, *p),
                                fused::axpby(one, *p, zero, x));
                    }
                    continue;
                }

                if (prm.scale) {
                    backend::fuse(
                            fused::residual(b, A, x, *r),
                            fused::vmul(one, *M, *r, zero, *r),
                            fused::axpby(alpha, *r, beta, *p));
                } else {
                    backend::fuse(
                            fused::residual(b, A, x, *r),
                            fused::axpby(alpha, *r, beta, *p));
                }

                backend::axpby(one, *p, one, x);
            }
        }
};

} // namespace relaxation
} // namespace amgcl

#endif
