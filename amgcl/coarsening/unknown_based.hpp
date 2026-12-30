#ifndef AMGCL_COARSENING_UNKNOWN_BASED_HPP
#define AMGCL_COARSENING_UNKNOWN_BASED_HPP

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
 * \file   amgcl/coarsening/unknown_based.hpp
 * \brief  Coarsens the unknowns of a coupled system separately from each other.
 */

#include <cstdlib>
#include <memory>
#include <string>
#include <tuple>
#include <vector>

#include <amgcl/backend/builtin.hpp>
#include <amgcl/coarsening/detail/galerkin.hpp>
#include <amgcl/util.hpp>

namespace amgcl {
namespace coarsening {

/// Unknown-based coarsening for systems of equations.
/**
 * The base coarsening gets the part of the matrix that couples the unknowns of
 * the same kind (such as the pressure, or a velocity component), so that these
 * are never mixed in the transfer operators. The coarse matrix is computed with
 * the complete matrix, and keeps all of the couplings.
 *
 * As opposed to the pointwise aggregation (aggr.block_size), the unknowns may be
 * stored in any order, and may be located at different points of the grid.
 *
 * \code
 * typedef amgcl::amg<
 *     Backend,
 *     amgcl::coarsening::unknown_based<amgcl::coarsening::smoothed_aggregation>::type,
 *     amgcl::relaxation::ilu0
 *     > Precond;
 * \endcode
 *
 * The kinds of the unknowns are set with params::kind.
 */
template <template <class> class Coarsening>
struct unknown_based {
    template <class Backend>
    struct type {
        typedef Coarsening<Backend> Base;

        struct params : Base::params {
            /// The kind of each unknown on the finest level.
            /**
             * All of the unknowns have the same kind when this is empty. The
             * runtime interface accepts either `kind` (a pointer to int) with
             * `kind_size`, or `kind_size` with `kind_pattern`:
             *  - "%m": the unknown i has the kind (i % m);
             *  - "<n1,n2,...": kind 0 for i < n1, 1 for n1 <= i < n2, etc.
             */
            std::vector<int> kind;

            params() {}

#ifndef AMGCL_NO_BOOST
            params(const boost::property_tree::ptree &p) : Base::params(base_params(p)) {
                const size_t n = p.get("kind_size", static_cast<size_t>(0));
                if (!n) return;

                if (p.count("kind_pattern")) {
                    const std::string s = p.get("kind_pattern", std::string());
                    kind.resize(n);
                    if (s[0] == '%') {
                        const int m = std::atoi(s.c_str() + 1);
                        precondition(m > 0, "Wrong value of kind_pattern");
                        for(size_t i = 0; i < n; ++i) kind[i] = static_cast<int>(i % m);
                    } else if (s[0] == '<') {
                        const char *c = s.c_str();
                        int k = 0;
                        size_t i = 0;
                        do {
                            const size_t end = std::strtoull(c + 1, const_cast<char**>(&c), 10);
                            for(; i < end && i < n; ++i) kind[i] = k;
                            ++k;
                        } while(*c == ',');
                        for(; i < n; ++i) kind[i] = k;
                    } else {
                        precondition(false, "Unknown pattern in kind_pattern");
                    }
                } else {
                    void *k = 0;
                    k = p.get("kind", k);
                    precondition(k, "Neither kind_pattern, nor kind is set");
                    kind.assign(static_cast<int*>(k), static_cast<int*>(k) + n);
                }
            }

            void get(boost::property_tree::ptree &p, const std::string &path) const {
                Base::params::get(p, path);
            }

            private:
                // Without the parameters that are not known to the base class.
                static boost::property_tree::ptree base_params(boost::property_tree::ptree p) {
                    p.erase("kind");
                    p.erase("kind_size");
                    p.erase("kind_pattern");
                    return p;
                }
#endif
        };

        Base base;
        std::vector<int> kind;

        type(const params &prm = params()) : base(prm), kind(prm.kind) {}

        template <class Matrix>
        std::tuple< std::shared_ptr<Matrix>, std::shared_ptr<Matrix> >
        transfer_operators(const Matrix &A) {
            if (kind.empty()) return base.transfer_operators(A);

            const ptrdiff_t n = backend::rows(A);
            precondition(static_cast<size_t>(n) == kind.size(),
                    "Unknown-based coarsening: the number of kinds should be equal to the matrix size");

            Matrix D;
            D.set_size(n, n, true);

#pragma omp parallel for
            for(ptrdiff_t i = 0; i < n; ++i) {
                ptrdiff_t w = 0;
                for(ptrdiff_t j = A.ptr[i], e = A.ptr[i+1]; j < e; ++j)
                    if (kind[A.col[j]] == kind[i]) ++w;
                D.ptr[i+1] = w;
            }

            D.set_nonzeros(D.scan_row_sizes());

#pragma omp parallel for
            for(ptrdiff_t i = 0; i < n; ++i) {
                ptrdiff_t head = D.ptr[i];
                for(ptrdiff_t j = A.ptr[i], e = A.ptr[i+1]; j < e; ++j) {
                    if (kind[A.col[j]] == kind[i]) {
                        D.col[head] = A.col[j];
                        D.val[head] = A.val[j];
                        ++head;
                    }
                }
            }

            auto T = base.transfer_operators(D);

            // The unknowns in a row of the prolongation have the same kind.
            const Matrix &P = *std::get<0>(T);
            std::vector<int> coarse(backend::cols(P), 0);
            for(ptrdiff_t i = 0; i < n; ++i)
                for(ptrdiff_t j = P.ptr[i], e = P.ptr[i+1]; j < e; ++j)
                    coarse[P.col[j]] = kind[i];
            kind.swap(coarse);

            return T;
        }

        template <class Matrix>
        std::shared_ptr<Matrix>
        coarse_operator(const Matrix &A, const Matrix &P, const Matrix &R) const {
            return base.coarse_operator(A, P, R);
        }

        template <class Matrix>
        std::shared_ptr<Matrix>
        coarse_operator(const Matrix &A, const Matrix &P, const Matrix &R,
                detail::galerkin_workspace<Matrix> &w) const
        {
            return base.coarse_operator(A, P, R, w);
        }
    };
};

} // namespace coarsening
} // namespace amgcl

#endif
