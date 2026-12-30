#ifndef AMGCL_SOLVER_DETAIL_ENERGY_ERROR_HPP
#define AMGCL_SOLVER_DETAIL_ENERGY_ERROR_HPP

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
 * \file   amgcl/solver/detail/energy_error.hpp
 * \brief  Estimates the energy norm of the error in the conjugate gradients.
 */

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <vector>

namespace amgcl {
namespace solver {
namespace detail {

/// Estimates the energy norm of the error in the conjugate gradients.
/**
 * The square of the energy norm of the error e_k decreases by
 * d_k = alpha_k (r_k, s_k) in the iteration k, so the errors of the previous
 * iterates become known in the course of the iterations as the sums of the values
 * of d that follow. The ratio e_l / d_l changes slowly, and its largest value S
 * for the recent iterates gives e_k <= S d_k for the current one. The last
 * iterate then has e_{k+1} = e_k - d_k <= (S - 1) d_k.
 *
 * The iterates with known errors, and the ones considered recent, are chosen as
 * in: G. Meurant, J. Papez, P. Tichy, Accurate error estimation in CG, Numer.
 * Algorithms 88 (2021), 1337-1359. The iterate l is used once the part of its
 * error that is still not known is expected to be below a quarter of the total.
 */
template <class T>
class energy_error {
    public:
        energy_error() : first(0), last(std::numeric_limits<double>::max()) {}

        /// Adds the decrease of the squared norm made by the next iteration.
        void add(T d) {
            const double v = static_cast<double>(d);

            for(double &s : tail) s += v;
            delta.push_back(v);
            tail.push_back(v);

            const size_t k = delta.size() - 1;
            if (k == 0) return;

            double s = safety(0);
            while(first < k && s * v <= threshold() * (tail[first] - v)) ++first;

            if (first) {
                last = (std::max)(s - 1, 1.0) * v;

                // The errors of the previous iterates include this one.
                s = safety(last);
                last = (std::max)(s - 1, 1.0) * v;
            }
        }

        /// The estimate of |x* - x|_A / |x*|_A for the last iterate.
        /**
         * x_norm is the squared norm of the solution minus the squared norm of
         * the initial error. Returns the largest number while there is not enough
         * information.
         */
        T relative(T x_norm) const {
            if (!first) return std::numeric_limits<T>::max();
            const double x2 = static_cast<double>(x_norm) + tail[0];
            return static_cast<T>(std::sqrt(last / x2));
        }

    private:
        std::vector<double> delta; // d_k
        std::vector<double> tail;  // Sum of d_j for j >= k.
        size_t first;              // The first iterate with unknown error.
        double last;               // Estimate for the last iterate.

        static double threshold() { return 0.25; }

        // The largest ratio e_l / d_l over the recent iterations. These are the
        // ones since the squared error was four orders of magnitude larger. rest
        // is the squared error of the last iterate.
        double safety(double rest) const {
            const size_t k = delta.size() - 1;

            size_t m = 0;
            for(size_t l = first; l-- > 0; ) {
                if (tail[first] <= 1e-4 * tail[l]) { m = l; break; }
            }

            double s = 0;
            for(size_t l = m; l < k; ++l)
                if (delta[l] > 0) s = (std::max)(s, (tail[l] + rest) / delta[l]);
            return s;
        }
};

} // namespace detail
} // namespace solver
} // namespace amgcl

#endif
