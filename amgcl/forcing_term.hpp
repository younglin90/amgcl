#ifndef AMGCL_FORCING_TERM_HPP
#define AMGCL_FORCING_TERM_HPP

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
 * \file   amgcl/forcing_term.hpp
 * \brief  Tolerance of the linear solver in the inexact Newton method.
 */

#ifndef AMGCL_NO_BOOST
#  include <boost/property_tree/ptree.hpp>
#endif

#include <algorithm>
#include <cmath>
#include <limits>

#include <amgcl/util.hpp>

namespace amgcl {

/// Tolerance of the linear solver in the inexact Newton method.
/**
 * The first Newton iterations are far from the solution, and there is no use in
 * solving the linear systems accurately there. The tolerance follows the
 * convergence of the nonlinear residual F, choice 2 in [EiWa96]_:
 *
 *     eta_k = gamma (|F_k| / |F_{k-1}|)^alpha,
 *
 * and does not decrease faster than gamma eta_{k-1}^alpha as long as that is
 * above 0.1. The last iterations are not solved better than the target of the
 * nonlinear solver needs.
 *
 * \code
 * amgcl::forcing_term eta;
 * for(;;) {
 *     // Find the residual F and the Jacobian J
 *     if (norm(F) <= target) break;
 *     solve.tolerance(eta(norm(F), target)); // amgcl::adaptive_solver
 *     solve(J, F, dx);
 *     // ...
 * }
 * \endcode
 *
 * Use a new object, or call reset(), for each of the nonlinear problems.
 */
class forcing_term {
    public:
        struct params {
            double max;   ///< The largest tolerance, also used for the first system.
            double min;   ///< The smallest tolerance.
            double gamma; ///< Factor, not greater than one.
            double alpha; ///< Exponent, between one and two.

            params() : max(0.1), min(1e-10), gamma(0.9), alpha(2) {}

#ifndef AMGCL_NO_BOOST
            params(const boost::property_tree::ptree &p)
                : AMGCL_PARAMS_IMPORT_VALUE(p, max),
                  AMGCL_PARAMS_IMPORT_VALUE(p, min),
                  AMGCL_PARAMS_IMPORT_VALUE(p, gamma),
                  AMGCL_PARAMS_IMPORT_VALUE(p, alpha)
            {
                check_params(p, {"max", "min", "gamma", "alpha"});
            }

            void get(boost::property_tree::ptree &p, const std::string &path) const {
                AMGCL_PARAMS_EXPORT_VALUE(p, path, max);
                AMGCL_PARAMS_EXPORT_VALUE(p, path, min);
                AMGCL_PARAMS_EXPORT_VALUE(p, path, gamma);
                AMGCL_PARAMS_EXPORT_VALUE(p, path, alpha);
            }
#endif
        } prm;

        explicit forcing_term(const params &prm = params()) : prm(prm) {
            precondition(prm.min > 0 && prm.min <= prm.max && prm.max < 1,
                    "forcing_term requires 0 < min <= max < 1");
            reset();
        }

        /// Starts a new nonlinear problem.
        void reset() { last = eta = 0; }

        /// Returns the relative tolerance for the next linear system.
        /**
         * \param norm   The norm of the nonlinear residual.
         * \param target The nonlinear iterations stop when the norm is below
         *               that. The default value of zero means that this is not known.
         */
        double operator()(double norm, double target = 0) {
            double e = prm.max;

            if (last > 0 && std::isfinite(norm)) {
                e = prm.gamma * std::pow(norm / last, prm.alpha);
                const double slow = prm.gamma * std::pow(eta, prm.alpha);
                if (slow > 0.1) e = std::max(e, slow);
            }

            if (norm > 0 && target > 0) e = std::max(e, 0.5 * target / norm);

            // Also gets rid of a NaN.
            eta  = std::max(prm.min, std::min(prm.max, e));
            last = norm;
            return eta;
        }

    private:
        double last, eta;
};

} // namespace amgcl

#endif
