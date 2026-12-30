#ifndef AMGCL_DETAIL_SPLIT_UNKNOWNS_HPP
#define AMGCL_DETAIL_SPLIT_UNKNOWNS_HPP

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
 * \file   amgcl/detail/split_unknowns.hpp
 * \brief  Splits the vectors of a coupled system into the flow and the pressure parts.
 */

#include <memory>
#include <type_traits>
#include <vector>

#include <amgcl/backend/builtin.hpp>
#include <amgcl/value_type/interface.hpp>

namespace amgcl {
namespace detail {

/// Splits a vector into the flow and the pressure unknowns, and puts it back together.
/** Works with any backend, and stores four sparse matrices. */
template <class Backend>
class split_with_matrices {
    public:
        typedef typename Backend::value_type value_type;
        typedef typename Backend::matrix     matrix;
        typedef typename Backend::vector     vector;
        typedef typename Backend::params     backend_params;
        typedef typename math::scalar_of<value_type>::type scalar_type;

        split_with_matrices(const std::vector<char> &pmask, ptrdiff_t n, const backend_params &bprm)
        {
            ptrdiff_t np = 0;
            for(ptrdiff_t i = 0; i < n; ++i) if (pmask[i]) ++np;

            x2u = Backend::copy_matrix(select(pmask, n, n - np, false), bprm);
            x2p = Backend::copy_matrix(select(pmask, n, np,     true),  bprm);
            u2x = Backend::copy_matrix(insert(pmask, n, n - np, false), bprm);
            p2x = Backend::copy_matrix(insert(pmask, n, np,     true),  bprm);
        }

        template <class Vec>
        void split(const Vec &x, vector &u, vector &p) const {
            const auto one  = math::identity<scalar_type>();
            const auto zero = math::zero<scalar_type>();

            backend::spmv(one, *x2u, x, zero, u);
            backend::spmv(one, *x2p, x, zero, p);
        }

        /// x = [u, alpha p]
        template <class Vec>
        void merge(const vector &u, scalar_type alpha, const vector &p, Vec &x) const {
            backend::spmv(math::identity<scalar_type>(), *u2x, u, math::zero<scalar_type>(), x);
            backend::spmv(alpha, *p2x, p, math::identity<scalar_type>(), x);
        }

        size_t bytes() const {
            return backend::bytes(*x2u) + backend::bytes(*x2p)
                 + backend::bytes(*u2x) + backend::bytes(*p2x);
        }

    private:
        typedef typename backend::builtin<value_type, typename Backend::col_type, typename Backend::ptr_type>::matrix build_matrix;

        std::shared_ptr<matrix> x2u, x2p, u2x, p2x;

        // The rows of the identity matrix that belong to the block.
        static std::shared_ptr<build_matrix> select(
                const std::vector<char> &pmask, ptrdiff_t n, ptrdiff_t m, bool pressure)
        {
            auto A = std::make_shared<build_matrix>();
            A->set_size(m, n, true);
            A->set_nonzeros(m);
            A->ptr[0] = 0;
            for(ptrdiff_t i = 0, j = 0; i < n; ++i) {
                if (static_cast<bool>(pmask[i]) != pressure) continue;
                A->col[j] = i;
                A->val[j] = math::identity<value_type>();
                ++j;
                A->ptr[j] = j;
            }
            return A;
        }

        // Transpose of the above.
        static std::shared_ptr<build_matrix> insert(
                const std::vector<char> &pmask, ptrdiff_t n, ptrdiff_t m, bool pressure)
        {
            auto A = std::make_shared<build_matrix>();
            A->set_size(n, m, true);
            A->set_nonzeros(m);
            A->ptr[0] = 0;
            for(ptrdiff_t i = 0, j = 0; i < n; ++i) {
                if (static_cast<bool>(pmask[i]) == pressure) {
                    A->col[j] = j;
                    A->val[j] = math::identity<value_type>();
                    ++j;
                }
                A->ptr[i+1] = j;
            }
            return A;
        }
};

/// Same, but only stores the numbers of the unknowns.
/** For the backends that keep the vectors in the main memory. */
template <class Backend>
class split_with_indices {
    public:
        typedef typename Backend::value_type value_type;
        typedef typename Backend::vector     vector;
        typedef typename Backend::params     backend_params;
        typedef typename math::scalar_of<value_type>::type scalar_type;

        split_with_indices(const std::vector<char> &pmask, ptrdiff_t n, const backend_params&)
        {
            for(ptrdiff_t i = 0; i < n; ++i) (pmask[i] ? np : nu) += 1;

            iu.reserve(nu);
            ip.reserve(np);
            for(ptrdiff_t i = 0; i < n; ++i) (pmask[i] ? ip : iu).push_back(i);
        }

        template <class Vec>
        void split(const Vec &x, vector &u, vector &p) const {
            auto X = backend::reinterpret_as_rhs<value_type>(x);

#pragma omp parallel
            {
#pragma omp for nowait
                for(ptrdiff_t i = 0; i < nu; ++i) u[i] = X[iu[i]];
#pragma omp for
                for(ptrdiff_t i = 0; i < np; ++i) p[i] = X[ip[i]];
            }
        }

        /// x = [u, alpha p]
        template <class Vec>
        void merge(const vector &u, scalar_type alpha, const vector &p, Vec &x) const {
            auto X = backend::reinterpret_as_rhs<value_type>(x);

#pragma omp parallel
            {
#pragma omp for nowait
                for(ptrdiff_t i = 0; i < nu; ++i) X[iu[i]] = u[i];
#pragma omp for
                for(ptrdiff_t i = 0; i < np; ++i) X[ip[i]] = alpha * p[i];
            }
        }

        size_t bytes() const {
            return backend::bytes(iu) + backend::bytes(ip);
        }

    private:
        ptrdiff_t nu = 0, np = 0;
        std::vector<ptrdiff_t> iu, ip; // Numbers of the unknowns in the complete vector.
};

/// The best way to split the vectors of the backend.
/** Specialized by the GPU backends. */
template <class Backend, class Enable = void>
struct split_unknowns : std::conditional<
    backend::is_builtin_vector<typename Backend::vector>::value,
    split_with_indices<Backend>, split_with_matrices<Backend>
    >
{};

} // namespace detail
} // namespace amgcl

#endif
