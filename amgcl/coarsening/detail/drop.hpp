#ifndef AMGCL_COARSENING_DETAIL_DROP_HPP
#define AMGCL_COARSENING_DETAIL_DROP_HPP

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
 * \file   amgcl/coarsening/detail/drop.hpp
 * \brief  Removal of the small matrix entries.
 */

#include <algorithm>
#include <memory>

#include <amgcl/backend/builtin.hpp>
#include <amgcl/value_type/interface.hpp>
#include <amgcl/util.hpp>

namespace amgcl {
namespace coarsening {
namespace detail {

/// Largest norm of the entries in the given row.
template <class Matrix>
typename math::scalar_of<typename backend::value_type<Matrix>::type>::type
row_max_norm(const Matrix &A, ptrdiff_t i) {
    typename math::scalar_of<typename backend::value_type<Matrix>::type>::type m = 0;
    for(ptrdiff_t j = A.ptr[i], e = A.ptr[i+1]; j < e; ++j)
        m = std::max(m, math::norm(A.val[j]));
    return m;
}

/// Removes the entries that are small in comparison with the largest one in the row.
/**
 * \param A      The matrix.
 * \param tol    The entry a_ij is removed when |a_ij| < tol max_k |a_ik|.
 * \param anchor anchor(i, col) tells if this entry of the row i is always kept.
 * \param lump   Add the removed entries to the anchor, which preserves the row
 *               sums. Rows without the anchor are copied as is in this case.
 *
 * The order of the remaining entries is preserved.
 */
template <class Matrix, class Anchor>
std::shared_ptr<Matrix> drop_small(const Matrix &A, float tol, Anchor anchor, bool lump) {
    typedef typename backend::value_type<Matrix>::type Val;
    typedef typename math::scalar_of<Val>::type        Scalar;

    const ptrdiff_t n = backend::rows(A);

    auto B = std::make_shared<Matrix>();
    B->set_size(n, backend::cols(A), true);

    auto threshold = [&](ptrdiff_t i) -> Scalar {
        if (lump) {
            bool found = false;
            for(ptrdiff_t j = A.ptr[i], e = A.ptr[i+1]; !found && j < e; ++j)
                found = anchor(i, A.col[j]);
            if (!found) return 0;
        }
        return static_cast<Scalar>(tol) * row_max_norm(A, i);
    };

#pragma omp parallel for
    for(ptrdiff_t i = 0; i < n; ++i) {
        const Scalar eps = threshold(i);
        ptrdiff_t w = 0;
        for(ptrdiff_t j = A.ptr[i], e = A.ptr[i+1]; j < e; ++j)
            if (anchor(i, A.col[j]) || !(math::norm(A.val[j]) < eps)) ++w;
        B->ptr[i+1] = w;
    }

    B->set_nonzeros(B->scan_row_sizes());

#pragma omp parallel for
    for(ptrdiff_t i = 0; i < n; ++i) {
        const Scalar eps = threshold(i);
        ptrdiff_t head = B->ptr[i], dia = -1;
        Val removed = math::zero<Val>();

        for(ptrdiff_t j = A.ptr[i], e = A.ptr[i+1]; j < e; ++j) {
            const bool keep = anchor(i, A.col[j]);
            if (keep || !(math::norm(A.val[j]) < eps)) {
                if (keep) dia = head;
                B->col[head] = A.col[j];
                B->val[head] = A.val[j];
                ++head;
            } else {
                removed += A.val[j];
            }
        }

        if (lump && dia >= 0) B->val[dia] += removed;
    }

    return B;
}

/// Lumps the small entries of the square matrix to its diagonal.
template <class Matrix>
std::shared_ptr<Matrix> lump_small(const Matrix &A, float tol) {
    return drop_small(A, tol, [](ptrdiff_t i, ptrdiff_t c) { return i == c; }, /*lump*/true);
}

/// Lumps the entries of A missing in B to the diagonal of B.
/**
 * The sparsity pattern of B should be a subset of the one of A, and the rows
 * of both matrices should be sorted. Returns false when this is not so, or
 * when any of the entries missing in B has become large in comparison with
 * tol. The values of B are not usable after that.
 */
template <class Matrix>
bool lump_to_pattern(const Matrix &A, float tol, Matrix &B) {
    typedef typename backend::value_type<Matrix>::type Val;
    typedef typename math::scalar_of<Val>::type        Scalar;

    const ptrdiff_t n = backend::rows(A);
    if (static_cast<ptrdiff_t>(backend::rows(B)) != n || backend::cols(A) != backend::cols(B))
        return false;

    int bad = 0;
#pragma omp parallel for reduction(+:bad)
    for(ptrdiff_t i = 0; i < n; ++i) {
        const Scalar eps = static_cast<Scalar>(tol) * row_max_norm(A, i);
        ptrdiff_t head = B.ptr[i], end = B.ptr[i+1], dia = -1;
        Val removed = math::zero<Val>();

        for(ptrdiff_t j = A.ptr[i], e = A.ptr[i+1]; j < e; ++j) {
            if (head < end && B.col[head] == A.col[j]) {
                if (A.col[j] == i) dia = head;
                B.val[head++] = A.val[j];
            } else {
                if (!(math::norm(A.val[j]) <= eps)) ++bad;
                removed += A.val[j];
            }
        }

        if (head != end) ++bad;

        if (dia >= 0)
            B.val[dia] += removed;
        else if (A.ptr[i+1] - A.ptr[i] != B.ptr[i+1] - B.ptr[i])
            ++bad;
    }

    return bad == 0;
}

/// Lumps the small entries of the coarse matrix to its diagonal.
/**
 * \param B      The result of the previous call, if any. Its pattern is kept
 *               unless any of the entries missing there exceeds ten times the
 *               tolerance.
 * \param reuse  B may be updated in place.
 */
template <typename V, typename C, typename P>
std::shared_ptr< backend::crs<V, C, P> > lump_coarse(
        const backend::crs<V, C, P> &A, float tol,
        std::shared_ptr< backend::crs<V, C, P> > B = nullptr, bool reuse = false)
{
    if (B && !reuse) B = std::make_shared< backend::crs<V, C, P> >(*B);
    if (B && lump_to_pattern(A, 10 * tol, *B)) return B;
    return lump_small(A, tol);
}

/// Same for the matrices in the device memory. This is done on the host.
template <class Matrix>
std::shared_ptr<Matrix> lump_coarse(
        const Matrix &A, float tol, std::shared_ptr<Matrix> B = nullptr, bool = false)
{
    auto H = A.to_host();
    backend::sort_rows(*H);

    decltype(H) K;
    if (B) {
        K = B->to_host();
        backend::sort_rows(*K);
    }

    return std::make_shared<Matrix>(*lump_coarse(*H, tol, K, true));
}

} // namespace detail
} // namespace coarsening
} // namespace amgcl

#endif
