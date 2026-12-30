#ifndef AMGCL_BACKEND_DETAIL_TWO_SETS_HPP
#define AMGCL_BACKEND_DETAIL_TWO_SETS_HPP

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
 * \file   amgcl/backend/detail/two_sets.hpp
 * \brief  Splits a vector into two parts, and puts the parts together.
 */

#include <cstddef>
#include <memory>
#include <type_traits>
#include <vector>

#include <amgcl/backend/builtin.hpp>
#include <amgcl/value_type/interface.hpp>

namespace amgcl {
namespace backend {
namespace detail {

/// Splits the unknowns into the sets U and P according to the mask.
/**
 * The unknown belongs to P when its mask is not zero. This version works with
 * any backend, and uses the products with four sparse matrices. The backends
 * may provide something better.
 */
template <class Backend, class Enable = void>
class two_sets {
    public:
        typedef typename Backend::value_type value_type;
        typedef typename math::scalar_of<value_type>::type scalar_type;
        typedef typename Backend::matrix matrix;
        typedef typename builtin<
            value_type, typename Backend::col_type, typename Backend::ptr_type
            >::matrix build_matrix;

        two_sets(const std::vector<char> &mask, size_t n, const typename Backend::params &bprm) {
            size_t np = 0;
            for(size_t i = 0; i < n; ++i) if (mask[i]) ++np;

            init(mask, n, np,     true,  x2p, p2x, bprm);
            init(mask, n, n - np, false, x2u, u2x, bprm);
        }

        /// u = x(U), p = x(P)
        template <class Vec, class Part>
        void split(const Vec &x, Part &u, Part &p) const {
            const auto one  = math::identity<scalar_type>();
            const auto zero = math::zero<scalar_type>();

            backend::spmv(one, *x2u, x, zero, u);
            backend::spmv(one, *x2p, x, zero, p);
        }

        /// x(U) = u, x(P) = alpha * p
        template <class Part, class Vec>
        void merge(const Part &u, scalar_type alpha, const Part &p, Vec &x) const {
            const auto one  = math::identity<scalar_type>();
            const auto zero = math::zero<scalar_type>();

            backend::spmv(one,   *u2x, u, zero, x);
            backend::spmv(alpha, *p2x, p, one,  x);
        }

        size_t bytes() const {
            return backend::bytes(*x2u) + backend::bytes(*x2p) +
                   backend::bytes(*u2x) + backend::bytes(*p2x);
        }

    private:
        std::shared_ptr<matrix> x2u, x2p, u2x, p2x;

        static void init(
                const std::vector<char> &mask, size_t n, size_t m, bool in_set,
                std::shared_ptr<matrix> &gather, std::shared_ptr<matrix> &scatter,
                const typename Backend::params &bprm
                )
        {
            auto G = std::make_shared<build_matrix>();
            auto S = std::make_shared<build_matrix>();

            G->set_size(m, n, true);
            S->set_size(n, m, true);
            G->set_nonzeros(m);
            S->set_nonzeros(m);

            ptrdiff_t j = 0;
            for(size_t i = 0; i < n; ++i) {
                if ((mask[i] != 0) == in_set) {
                    G->col[j] = i;
                    G->val[j] = math::identity<value_type>();
                    S->col[j] = j;
                    S->val[j] = math::identity<value_type>();
                    G->ptr[++j] = j;
                }
                S->ptr[i+1] = j;
            }

            gather  = Backend::copy_matrix(G, bprm);
            scatter = Backend::copy_matrix(S, bprm);
        }
};

// Position of each unknown in its set. The bits are inverted for the set P.
template <class Index>
std::vector<Index> two_sets_index(const std::vector<char> &mask, size_t n) {
    std::vector<Index> idx(n);
    Index u = 0, p = 0;
    for(size_t i = 0; i < n; ++i)
        idx[i] = mask[i] ? static_cast<Index>(~p++) : u++;
    return idx;
}

/// Specialization for the vectors in the host memory.
template <class Backend>
class two_sets<Backend,
    typename std::enable_if<
        math::static_rows<typename Backend::value_type>::value == 1 &&
        std::is_same<
            typename Backend::vector,
            typename builtin<typename Backend::value_type>::vector
            >::value
        >::type>
{
    public:
        typedef typename math::scalar_of<typename Backend::value_type>::type scalar_type;

        two_sets(const std::vector<char> &mask, size_t n, const typename Backend::params&)
            : idx(two_sets_index<ptrdiff_t>(mask, n)) {}

        template <class Vec, class Part>
        void split(const Vec &x, Part &u, Part &p) const {
            const ptrdiff_t n = idx.size();
#pragma omp parallel for
            for(ptrdiff_t i = 0; i < n; ++i) {
                const ptrdiff_t k = idx[i];
                if (k >= 0) u[k] = x[i]; else p[~k] = x[i];
            }
        }

        template <class Part, class Vec>
        void merge(const Part &u, scalar_type alpha, const Part &p, Vec &x) const {
            const ptrdiff_t n = idx.size();
#pragma omp parallel for
            for(ptrdiff_t i = 0; i < n; ++i) {
                const ptrdiff_t k = idx[i];
                if (k >= 0) x[i] = u[k]; else x[i] = alpha * p[~k];
            }
        }

        size_t bytes() const { return backend::bytes(idx); }

    private:
        std::vector<ptrdiff_t> idx;
};

} // namespace detail
} // namespace backend
} // namespace amgcl

#endif
