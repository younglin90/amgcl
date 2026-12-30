#ifndef AMGCL_RELAXATION_SPAI0_HPP
#define AMGCL_RELAXATION_SPAI0_HPP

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
 * \file   amgcl/relaxation/spai0.hpp
 * \author Denis Demidov <dennis.demidov@gmail.com>
 * \brief  Sparse approximate inverse relaxation scheme.
 */

#include <memory>
#include <utility>
#include <amgcl/backend/detail/update.hpp>
#include <amgcl/backend/interface.hpp>
#include <amgcl/util.hpp>

namespace amgcl {
namespace relaxation {

/// Computes the diagonal approximation to the inverse of the matrix.
template <class Matrix>
std::shared_ptr< backend::numa_vector<typename backend::value_type<Matrix>::type> >
spai0_diagonal(const Matrix &A)
{
    typedef typename backend::value_type<Matrix>::type value_type;
    typedef typename math::scalar_of<value_type>::type scalar_type;

    const size_t n = backend::rows(A);
    auto m = std::make_shared< backend::numa_vector<value_type> >(n, false);

#pragma omp parallel for
    for(ptrdiff_t i = 0; i < static_cast<ptrdiff_t>(n); ++i) {
        value_type  num = math::zero<value_type>();
        scalar_type den = math::zero<scalar_type>();

        for(auto a = backend::row_begin(A, i); a; ++a) {
            value_type v = a.value();
            scalar_type norm_v = math::norm(v);
            den += norm_v * norm_v;
            if (a.col() == i) num += v;
        }

        (*m)[i] = math::inverse(den) * num;
    }

    return m;
}

/// Sparse approximate interface smoother.
/**
 * The inverse matrix is approximated with diagonal matrix.
 *
 * \tparam Backend Backend for temporary structures allocation.
 * \ingroup relaxation
 * \sa \cite Broker2002
 */
template <class Backend>
struct spai0 {
    typedef typename Backend::value_type      value_type;
    typedef typename Backend::matrix_diagonal matrix_diagonal;

    typedef typename math::scalar_of<value_type>::type scalar_type;
    /// Relaxation parameters.
    typedef amgcl::detail::empty_params params;

    /// \copydoc amgcl::relaxation::damped_jacobi::damped_jacobi
    template <class Matrix>
    spai0( const Matrix &A, const params &, const typename Backend::params &backend_prm)
        : n(backend::rows(A))
    {
        M = Backend::copy_vector(spai0_diagonal(A), backend_prm);
    }

    /// Computes the diagonal for a matrix of the same size in place.
    /**
     * Returns false if this was not asked for (see reuse_pattern in the
     * parameters of the backend), or if that is not possible.
     */
    template <class Matrix>
    bool update(const Matrix &A, const typename Backend::params &backend_prm) {
        return backend::detail::reuse_pattern(backend_prm)
            && M.use_count() == 1 && backend::rows(A) == n
            && refresh(A, backend_prm, 0);
    }

    /// \copydoc amgcl::relaxation::damped_jacobi::apply_pre
    template <class Matrix, class VectorRHS, class VectorX, class VectorTMP>
    void apply_pre(
            const Matrix &A, const VectorRHS &rhs, VectorX &x, VectorTMP &tmp
            ) const
    {
        static const scalar_type one = math::identity<scalar_type>();
        backend::residual(rhs, A, x, tmp);
        backend::vmul(one, *M, tmp, one, x);
    }

    /// Same as apply_pre() with zero initial guess.
    template <class Matrix, class VectorRHS, class VectorX, class VectorTMP>
    void apply_pre_zero(
            const Matrix &, const VectorRHS &rhs, VectorX &x, VectorTMP &
            ) const
    {
        backend::vmul(math::identity<scalar_type>(), *M, rhs, math::zero<scalar_type>(), x);
    }

    /// \copydoc amgcl::relaxation::damped_jacobi::apply_post
    template <class Matrix, class VectorRHS, class VectorX, class VectorTMP>
    void apply_post(
            const Matrix &A, const VectorRHS &rhs, VectorX &x, VectorTMP &tmp
            ) const
    {
        static const scalar_type one = math::identity<scalar_type>();
        backend::residual(rhs, A, x, tmp);
        backend::vmul(one, *M, tmp, one, x);
    }

    template <class Matrix, class VectorRHS, class VectorX>
    void apply( const Matrix&, const VectorRHS &rhs, VectorX &x) const
    {
        backend::vmul(math::identity<scalar_type>(), *M, rhs, math::zero<scalar_type>(), x);
    }

    size_t bytes() const {
        return backend::bytes(*M);
    }

    std::shared_ptr<matrix_diagonal> M;

    private:
        size_t n;

        // The matrix and the diagonal are in the memory of the device.
        template <class Matrix>
        auto refresh(const Matrix &A, const typename Backend::params&, int)
            -> decltype(spai0_diagonal(A, std::declval<matrix_diagonal&>()), bool())
        {
            spai0_diagonal(A, *M);
            return true;
        }

        template <class Matrix>
        bool refresh(const Matrix &A, const typename Backend::params &backend_prm, long) {
            return backend::detail::update_vector<Backend>(*M, *spai0_diagonal(A), backend_prm, 0);
        }
};

} // namespace relaxation
} // namespace amgcl

#endif
