#ifndef AMGCL_COARSENING_DETAIL_GALERKIN_HPP
#define AMGCL_COARSENING_DETAIL_GALERKIN_HPP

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
 * \file   amgcl/coarsening/detail/galerkin.hpp
 * \author Denis Demidov <dennis.demidov@gmail.com>
 * \brief  Galerkin operator.
 */

#include <memory>
#include <amgcl/backend/builtin.hpp>
#include <amgcl/backend/detail/setup.hpp>

namespace amgcl {
namespace coarsening {
namespace detail {

// Matrices of the backends that do not provide the triple product.
template <class Matrix>
std::shared_ptr<Matrix> galerkin(
        const Matrix &A, const Matrix &P, const Matrix &R
        )
{
    return product(R, *product(A, P));
}

template <class V, class C, class P>
std::shared_ptr< backend::crs<V, C, P> > galerkin(
        const backend::crs<V, C, P> &A,
        const backend::crs<V, C, P> &Pr,
        const backend::crs<V, C, P> &R
        )
{
    return product(R, A, Pr);
}

/// Results of the previous Galerkin product.
/**
 * Allows to skip the symbolic part of the product when the hierarchy is rebuilt
 * for a matrix with the same sparsity pattern.
 */
template <class Matrix>
struct galerkin_workspace {
    std::shared_ptr<Matrix> AP;
    std::shared_ptr<Matrix> RAP;

    // RAP without the small entries, see amgcl/coarsening/detail/drop.hpp.
    std::shared_ptr<Matrix> lumped;

    galerkin_workspace() {}

    // The matrices are updated in place, so they are never shared by copies.
    galerkin_workspace(const galerkin_workspace&) {}

    galerkin_workspace& operator=(const galerkin_workspace&) {
        AP.reset();
        RAP.reset();
        lumped.reset();
        return *this;
    }

    // The coarse matrix may only be overwritten when it is not used by anyone
    // except for the workspace itself and the hierarchy level it belongs to.
    bool reusable() const {
        using backend::shared_views;
        return AP && RAP && RAP.use_count() + shared_views(*RAP) <= 2;
    }

    // Same for the matrix without the small entries.
    bool lumped_reusable() const {
        using backend::shared_views;
        return lumped && lumped.use_count() + shared_views(*lumped) <= 2;
    }
};

/// Galerkin operator that reuses the sparsity patterns saved in the workspace.
/**
 * The patterns are verified during the numeric product. When the workspace is
 * empty, or when any of the patterns has changed, the full product is computed
 * and saved to the workspace.
 *
 * \note The returned matrix is owned by the workspace, and its values are
 * overwritten by the next call. Its rows are sorted.
 */
template <class Matrix>
std::shared_ptr<Matrix> galerkin(
        const Matrix &A, const Matrix &P, const Matrix &R,
        galerkin_workspace<Matrix> &w
        )
{
    using backend::spgemm_numeric;

    if (!w.reusable() ||
            !spgemm_numeric(A, P, *w.AP) ||
            !spgemm_numeric(R, *w.AP, *w.RAP)
            )
    {
        w.RAP.reset();
        w.AP  = product(A, P);
        w.RAP = product(R, *w.AP);
        sort_rows(*w.RAP);
    }

    return w.RAP;
}

} // namespace detail
} // namespace coarsening
} // namespace amgcl

#endif
