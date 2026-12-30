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

#include <algorithm>
#include <cmath>
#include <memory>
#include <vector>

#include <amgcl/backend/fused.hpp>
#include <amgcl/detail/inverse.hpp>
#include <amgcl/relaxation/detail/l1_diagonal.hpp>
#include <amgcl/relaxation/detail/temporal_blocking.hpp>
#include <amgcl/util.hpp>

namespace amgcl {
namespace relaxation {

namespace detail {

/// Coefficients of the polynomials that are optimal for the smoother of a V-cycle.
/**
 * The convergence rate of the cycle is bounded by a function of the maximum of
 * t p(t)^2 / (1 - p(t)^2) over the scaled spectrum 0 < t <= 1, where p is the
 * error propagation polynomial of the smoother:
 *
 *  J. Lottes, Optimal polynomial smoothers for multigrid V-cycles, Numer.
 *  Linear Algebra Appl. 30 (2023) e2518, https://arxiv.org/abs/2202.08830;
 *  P. D'Ambra, F. Durastante, S. Filippone, S. Massei, S. Thomas, Optimal
 *  polynomial smoothers for parallel AMG, Numer. Algorithms (2025),
 *  https://arxiv.org/abs/2407.09848.
 */
struct optimal_chebyshev {
    /// Lowest-to-highest eigenvalue ratio for the first kind polynomials.
    /** The square of the only root in (0, 1) of the equation given by D'Ambra et al. */
    static double lower(unsigned degree) {
        precondition(degree > 0, "Chebyshev polynomial degree should be positive");

        const double k = degree;
        double lo = 0, hi = 1;
        for(int i = 0; i < 60; ++i) {
            const double x = 0.5 * (lo + hi);
            const double f = 8 * k * std::pow(1 - x * x, 2 * k)
                + x * (std::pow(1 - x, 4 * k) - std::pow(1 + x, 4 * k));
            (f > 0 ? lo : hi) = x;
        }
        return lo * lo;
    }

    /// Weights of the corrections for the fourth kind polynomials.
    /** Computed here by making all of the maxima of the function above equal. */
    static std::vector<double> weights(unsigned degree) {
        static const double w[8][8] = {
            {1.125000000000},
            {1.023872875699, 1.264089053703},
            {1.008425447818, 1.088678392066, 1.337531259079},
            {1.003913104268, 1.040358111843, 1.148634985388, 1.382688692385},
            {1.002129301461, 1.021737115494, 1.078724331955, 1.198100652995,
             1.413225427954},
            {1.001285172555, 1.013042930319, 1.046782151160, 1.116164894066,
             1.238290202062, 1.435242971045},
            {1.000834643967, 1.008439494232, 1.030087077513, 1.074083840647,
             1.150361866782, 1.271164740272, 1.451866586515},
            {1.000572466307, 1.005774276589, 1.020501879149, 1.050198034257,
             1.101155729556, 1.180860427681, 1.298385853567, 1.464860731577}
        };
        precondition(degree > 0 && degree <= 8,
                "Optimized fourth kind Chebyshev polynomials are available for degrees from 1 to 8");
        return std::vector<double>(w[degree-1], w[degree-1] + degree);
    }
};

} // namespace detail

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

            // Use the coefficients that are optimal for the smoother of a
            // V-cycle, see detail::optimal_chebyshev. `lower` is ignored.
            bool optimal;

            // Scale the system matrix with the sums of the absolute values in
            // its rows (l1-Jacobi). For a symmetric positive definite matrix
            // the spectrum is then bounded by one, so there is nothing to
            // estimate, and `power_iters` is ignored. Overrides `scale`.
            //      A. Baker, R. Falgout, T. Kolev, U. M. Yang, Multigrid
            //      smoothers for ultraparallel computing, SIAM J. Sci. Comput.
            //      33 (2011) 2864-2887.
            bool l1;

            // Compute the whole polynomial in a single pass over the matrix,
            // so that it is only read from the memory once. This is the number
            // of rows to process at once, for example 1024. Only makes sense
            // for the matrices with a small bandwidth that do not fit into the
            // cache. Is not used with MPI, on a GPU, and with `optimal` for
            // kind = 4. The result has the same bits. Zero disables this.
            // See detail::temporal_blocking.
            int block_rows;

            params()
                : degree(5), higher(1.0f), lower(1.0f / 30), power_iters(0),
                  scale(false), kind(1), optimal(false), l1(false), block_rows(0)
            {}

#ifndef AMGCL_NO_BOOST
            params(const boost::property_tree::ptree &p)
                : AMGCL_PARAMS_IMPORT_VALUE(p, degree),
                  AMGCL_PARAMS_IMPORT_VALUE(p, higher),
                  AMGCL_PARAMS_IMPORT_VALUE(p, lower),
                  AMGCL_PARAMS_IMPORT_VALUE(p, power_iters),
                  AMGCL_PARAMS_IMPORT_VALUE(p, scale),
                  AMGCL_PARAMS_IMPORT_VALUE(p, kind),
                  AMGCL_PARAMS_IMPORT_VALUE(p, optimal),
                  AMGCL_PARAMS_IMPORT_VALUE(p, l1),
                  AMGCL_PARAMS_IMPORT_VALUE(p, block_rows)
            {
                check_params(p, {"degree", "higher", "lower", "power_iters",
                        "scale", "kind", "optimal", "l1", "block_rows"});
            }

            void get(boost::property_tree::ptree &p, const std::string &path) const {
                AMGCL_PARAMS_EXPORT_VALUE(p, path, degree);
                AMGCL_PARAMS_EXPORT_VALUE(p, path, higher);
                AMGCL_PARAMS_EXPORT_VALUE(p, path, lower);
                AMGCL_PARAMS_EXPORT_VALUE(p, path, power_iters);
                AMGCL_PARAMS_EXPORT_VALUE(p, path, scale);
                AMGCL_PARAMS_EXPORT_VALUE(p, path, kind);
                AMGCL_PARAMS_EXPORT_VALUE(p, path, optimal);
                AMGCL_PARAMS_EXPORT_VALUE(p, path, l1);
                AMGCL_PARAMS_EXPORT_VALUE(p, path, block_rows);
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

            if (prm.l1) {
                M  = Backend::copy_vector( l1_diagonal(A), backend_prm );
                hi = math::identity<scalar_type>();
            } else if (prm.scale) {
                M  = Backend::copy_vector( diagonal(A, /*invert*/true), backend_prm );
                hi = spectral_radius<true>(A, prm.power_iters);
            } else {
                hi = spectral_radius<false>(A, prm.power_iters);
            }

            if (prm.optimal) {
                if (prm.kind == 4)
                    weight = detail::optimal_chebyshev::weights(prm.degree);
                else
                    this->prm.lower = detail::optimal_chebyshev::lower(prm.degree);
            }

            lo = hi * this->prm.lower;
            hi *= prm.higher;

            // Centre of ellipse containing the eigenvalues of A:
            d = 0.5 * (hi + lo);

            // Semi-major axis of ellipse containing the eigenvalues of A:
            c = 0.5 * (hi - lo);

            // Upper bound for the eigenvalues of A:
            rho = hi;

            if (prm.block_rows > 0 && weight.empty())
                init_blocking(A, backend_prm, std::integral_constant<bool,
                        // Not for the distributed matrices.
                        backend::detail::use_builtin_matrix_ops<Matrix>::value &&
                        use_blocks<typename Backend::matrix, vector, vector>::value>());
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
            if (M) b += backend::bytes(*M);
            if (y) b += backend::bytes(*y);
            b += blocks[0].bytes() + blocks[1].bytes();
            return b;
        }

    private:
        std::shared_ptr<typename Backend::matrix_diagonal> M;
        mutable std::shared_ptr<vector> p, r;

        scalar_type c, d, rho;

        // Weights of the corrections for the optimized fourth kind polynomials.
        std::vector<double> weight;

        // The order of operations for nonzero and zero initial guess, and a
        // copy of the solution.
        detail::temporal_blocking blocks[2];
        mutable std::shared_ptr<vector> y;

        // Checks that the residual may be computed for a range of rows.
        template <class Matrix, class VectorB, class VectorX>
        struct use_blocks : std::integral_constant<bool,
            backend::fused::residual_op<VectorB, Matrix, VectorX, vector>::fusable &&
            backend::fused::residual_op<VectorB, Matrix, vector, vector>::fusable &&
            backend::fused::same_rows<vector, VectorX>::value>
        {};

        template <class Matrix>
        void init_blocking(const Matrix &A, const typename Backend::params &bprm, std::true_type) {
            // The solution goes from one vector to another at each step. With
            // nonzero initial guess and an odd number of steps it has to be
            // copied back.
            blocks[0] = detail::temporal_blocking(A, prm.degree + prm.degree % 2, prm.block_rows);
            blocks[1] = detail::temporal_blocking(A, prm.degree, prm.block_rows);

            if (blocks[0].valid() || blocks[1].valid())
                y = Backend::create_vector(backend::rows(A), bprm);
        }

        template <class Matrix>
        void init_blocking(const Matrix&, const typename Backend::params&, std::false_type) {}

        // Coefficients of the step: p = alpha * r + beta * p.
        void next(unsigned k, scalar_type &alpha, scalar_type &beta) const {
            static const scalar_type one  = math::identity<scalar_type>();
            static const scalar_type zero = math::zero<scalar_type>();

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
        }

        template <class Matrix, class VectorB, class VectorX>
        void solve(const Matrix &A, const VectorB &b, VectorX &x, bool zero_guess) const
        {
            namespace fused = backend::fused;

            if (!weight.empty()) return solve_weighted(A, b, x, zero_guess);

            if (blocks[zero_guess].valid() && solve_blocked(A, b, x, zero_guess,
                        use_blocks<Matrix, VectorB, VectorX>()))
                return;

            static const scalar_type one  = math::identity<scalar_type>();
            static const scalar_type zero = math::zero<scalar_type>();

            scalar_type alpha = zero, beta = zero;

            for (unsigned k = 0; k < prm.degree; ++k) {
                next(k, alpha, beta);

                if (k == 0 && zero_guess) {
                    // The residual is equal to b.
                    if (M) {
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

                if (M) {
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

        template <class Op>
        static void run(Op op, ptrdiff_t beg, ptrdiff_t end) {
            typename Op::local data;
            op.run(data, beg, end);
        }

        // y = x + (next correction) for a range of rows
        template <class Matrix, class VectorB, class VectorX, class VectorY>
        void step(const Matrix &A, const VectorB &b, const VectorX &x, VectorY &y,
                scalar_type alpha, scalar_type beta, ptrdiff_t beg, ptrdiff_t end) const
        {
            namespace fused = backend::fused;
            static const scalar_type one  = math::identity<scalar_type>();
            static const scalar_type zero = math::zero<scalar_type>();

            run(fused::residual(b, A, x, *r), beg, end);
            if (M) run(fused::vmul(one, *M, *r, zero, *r), beg, end);
            run(fused::axpby(alpha, *r, beta, *p), beg, end);
            run(fused::axpbypcz(one, *p, one, x, zero, y), beg, end);
        }

        // Same operations as in solve(), but in a different order.
        template <class Matrix, class VectorB, class VectorX>
        bool solve_blocked(const Matrix &A, const VectorB &b, VectorX &x, bool zero_guess, std::true_type) const {
            namespace fused = backend::fused;
            static const scalar_type one  = math::identity<scalar_type>();
            static const scalar_type zero = math::zero<scalar_type>();

            if (backend::rows(A) != blocks[zero_guess].rows()) return false;

            const int degree = prm.degree;

            std::vector<scalar_type> alpha(degree, zero), beta(degree, zero);
            for(int k = 0; k < degree; ++k) {
                if (k) alpha[k] = alpha[k-1];
                next(k, alpha[k], beta[k]);
            }

            // The result of the last step should be in x, unless there is
            // another one for the copy.
            const int parity = zero_guess ? degree % 2 : 0;

            blocks[zero_guess].run([&](int k, ptrdiff_t beg, ptrdiff_t end) {
                if (k == degree) {
                    run(fused::axpby(one, *y, zero, x), beg, end);
                } else if (k == 0 && zero_guess) {
                    if (M) {
                        run(fused::vmul(one, *M, b, zero, *r), beg, end);
                        run(fused::axpby(alpha[0], *r, zero, *p), beg, end);
                    } else {
                        run(fused::axpby(alpha[0], b, zero, *p), beg, end);
                    }
                    if (parity)
                        run(fused::axpby(one, *p, zero, x), beg, end);
                    else
                        run(fused::axpby(one, *p, zero, *y), beg, end);
                } else if ((k + parity) % 2) {
                    this->step(A, b, *y, x, alpha[k], beta[k], beg, end);
                } else {
                    this->step(A, b, x, *y, alpha[k], beta[k], beg, end);
                }
            });

            return true;
        }

        template <class Matrix, class VectorB, class VectorX>
        bool solve_blocked(const Matrix&, const VectorB&, VectorX&, bool, std::false_type) const {
            return false;
        }

        // The fourth kind polynomials with the weighted corrections:
        //   z_k = (2k-3)/(2k+1) z_{k-1} + (8k-4)/(2k+1)/rho M r_{k-1},
        //   x_k = x_{k-1} + w_k z_k,
        //   r_k = r_{k-1} - A z_k.
        // The residual does not include the weights, so it is not equal to
        // b - A x_k and has to be updated instead of being computed.
        template <class Matrix, class VectorB, class VectorX>
        void solve_weighted(const Matrix &A, const VectorB &b, VectorX &x, bool zero_guess) const
        {
            namespace fused = backend::fused;

            static const scalar_type one  = math::identity<scalar_type>();
            static const scalar_type zero = math::zero<scalar_type>();

            if (!zero_guess)
                backend::residual(b, A, x, *r);
            else if (prm.degree > 1)
                backend::copy(b, *r);

            for(unsigned k = 1; k <= prm.degree; ++k) {
                const scalar_type alpha = static_cast<scalar_type>(8 * k - 4) / (static_cast<scalar_type>(2 * k + 1) * rho);
                const scalar_type beta  = k > 1 ? static_cast<scalar_type>(2 * k - 3) / static_cast<scalar_type>(2 * k + 1) : zero;
                const scalar_type w     = static_cast<scalar_type>(weight[k-1]);
                const bool from_zero = zero_guess && k == 1;

                if (from_zero && prm.degree == 1)
                    correction(b, alpha, beta, w, zero, x);
                else
                    correction(*r, alpha, beta, w, from_zero ? zero : one, x);

                if (k < prm.degree) backend::spmv(-one, A, *p, one, *r);
            }
        }

        // p = alpha * M * r + beta * p; x = w * p + gamma * x.
        template <class VectorR, class VectorX>
        void correction(const VectorR &r, scalar_type alpha, scalar_type beta,
                scalar_type w, scalar_type gamma, VectorX &x) const
        {
            namespace fused = backend::fused;
            if (M)
                backend::fuse(fused::vmul(alpha, *M, r, beta, *p), fused::axpby(w, *p, gamma, x));
            else
                backend::fuse(fused::axpby(alpha, r, beta, *p), fused::axpby(w, *p, gamma, x));
        }
};

} // namespace relaxation
} // namespace amgcl

#endif
