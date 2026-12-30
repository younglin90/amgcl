#ifndef AMGCL_COARSENING_DETAIL_GALERKIN_DROP_HPP
#define AMGCL_COARSENING_DETAIL_GALERKIN_DROP_HPP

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
 * \file   amgcl/coarsening/detail/galerkin_drop.hpp
 * \brief  Galerkin operator without the small entries.
 */

#include <algorithm>
#include <limits>
#include <memory>
#include <vector>

#include <amgcl/backend/builtin.hpp>
#include <amgcl/coarsening/detail/drop.hpp>
#include <amgcl/coarsening/detail/galerkin.hpp>
#include <amgcl/coarsening/detail/small_row.hpp>
#include <amgcl/detail/spgemm.hpp>
#include <amgcl/detail/triple_product.hpp>
#include <amgcl/value_type/interface.hpp>

namespace amgcl {
namespace coarsening {
namespace detail {

/// Lumps the small entries of the row i of a square matrix to its diagonal.
/** Does the same as lump_small() does with a complete matrix. */
template <class Col, class Val>
void lump_row(ptrdiff_t i, backend::row_accumulator<Col, Val> &row, float tol) {
    typedef typename math::scalar_of<Val>::type Scalar;

    const Col *col = row.cols();
    const Val *val = row.vals();

    ptrdiff_t dia = -1;
    Scalar    top = 0;
    for(ptrdiff_t k = 0, n = row.size(); k < n; ++k) {
        if (static_cast<ptrdiff_t>(col[k]) == i) dia = k;
        top = std::max<Scalar>(top, math::norm(val[k]));
    }

    if (dia < 0) return;

    const Scalar eps = static_cast<Scalar>(tol) * top;
    row.lump(dia, [&](ptrdiff_t k) { return k == dia || !(math::norm(val[k]) < eps); });
}

/// Finds the only nonzero in each row of the interpolation.
/**
 * c[i] is set to its column, and to -1 for the empty rows. Returns false when P
 * is not a selection of the coarse points, i.e. when some of the rows have more
 * than a single nonzero, or when its value is not one.
 */
template <class Matrix>
bool selected_points(const Matrix &P, std::unique_ptr<int[]> &c) {
    typedef typename backend::value_type<Matrix>::type Val;

    const ptrdiff_t n = backend::rows(P);
    if (static_cast<ptrdiff_t>(backend::nonzeros(P)) > n ||
            backend::cols(P) >= static_cast<size_t>(std::numeric_limits<int>::max()))
        return false;

    c.reset(new int[n]);
    const Val one = math::identity<Val>();
    int bad = 0;

#pragma omp parallel for reduction(+:bad)
    for(ptrdiff_t i = 0; i < n; ++i) {
        const ptrdiff_t j = P.ptr[i], w = P.ptr[i+1] - j;
        c[i] = -1;
        if (w == 0) continue;
        if (w > 1) { ++bad; continue; }

        Val d = P.val[j];
        d -= one;
        if (!math::is_zero(d)) ++bad;
        c[i] = static_cast<int>(P.col[j]);
    }

    return bad == 0;
}

/// Galerkin operator for the interpolation from a single point.
/**
 * \param c   The result of selected_points() for the interpolation.
 * \param nc  The number of the coarse points.
 * \param tol The entries smaller than this in comparison with the largest one
 *            in the row are lumped to the diagonal.
 *
 * The rows of the result are sorted.
 */
template <class Matrix>
std::shared_ptr<Matrix> selection_galerkin(
        const Matrix &A, const Matrix &R, const int *c, ptrdiff_t nc, float tol)
{
    typedef typename backend::value_type<Matrix>::type Val;
    typedef typename backend::col_type<Matrix>::type   Col;

    auto C = std::make_shared<Matrix>();
    C->set_size(backend::rows(R), nc);

    per_thread< small_row<Val> > buffer;

    backend::assemble_rows(*C,
            [&](ptrdiff_t i) {
                small_row<Val> &r = buffer.get(nc);

                ptrdiff_t w = 0;
                for(ptrdiff_t j = R.ptr[i], e = R.ptr[i+1]; j < e; ++j)
                    w += A.ptr[R.col[j] + 1] - A.ptr[R.col[j]];

                r.start(w);
                return w;
            },
            [&](ptrdiff_t i, backend::row_accumulator<Col, Val> &row) {
                small_row<Val> &r = buffer.get(nc);

                for(ptrdiff_t j = R.ptr[i], e = R.ptr[i+1]; j < e; ++j) {
                    const ptrdiff_t k = R.col[j], beg = A.ptr[k];
                    r.add(R.val[j], A.col + beg, A.val + beg, A.ptr[k+1] - beg, c);
                }

                r.finish(i, tol, row);
            }, /*sort*/false, /*mark*/false);

    return C;
}

/// Same, but with the known sparsity pattern of the result.
/**
 * C should be the result of the previous call. The entries missing there are
 * lumped to the diagonal. Returns false when any of those exceeds ten times the
 * tolerance. The values of C are not usable in this case.
 */
template <class Matrix>
bool selection_galerkin_numeric(
        const Matrix &A, const Matrix &R, const int *c, float tol, Matrix &C)
{
    typedef typename backend::value_type<Matrix>::type Val;
    typedef typename math::scalar_of<Val>::type        Scalar;

    const ptrdiff_t n = backend::rows(R);
    if (static_cast<ptrdiff_t>(backend::rows(C)) != n) return false;

    int bad = 0;

#pragma omp parallel reduction(+:bad)
    {
        small_row<Val> r(backend::cols(C));

#pragma omp for schedule(static)
        for(ptrdiff_t i = 0; i < n; ++i) {
            const ptrdiff_t head = C.ptr[i];

            ptrdiff_t w = C.ptr[i+1] - head;
            for(ptrdiff_t j = R.ptr[i], e = R.ptr[i+1]; j < e; ++j)
                w += A.ptr[R.col[j] + 1] - A.ptr[R.col[j]];

            r.start(w);
            r.expect(C.col + head, C.ptr[i+1] - head);

            for(ptrdiff_t j = R.ptr[i], e = R.ptr[i+1]; j < e; ++j) {
                const ptrdiff_t k = R.col[j], beg = A.ptr[k];
                r.add(R.val[j], A.col + beg, A.val + beg, A.ptr[k+1] - beg, c);
            }

            bad += !r.finish_expected(i, 10 * static_cast<Scalar>(tol), C.val + head);
        }
    }

    return bad == 0;
}

/// Galerkin operator without the small entries.
/** The entries are lumped to the diagonal, see lump_small(). */
template <typename V, typename C, typename P>
std::shared_ptr< backend::crs<V, C, P> > galerkin_drop(
        const backend::crs<V, C, P> &A,
        const backend::crs<V, C, P> &Pr,
        const backend::crs<V, C, P> &R, float tol)
{
    std::unique_ptr<int[]> c;
    if (selected_points(Pr, c))
        return selection_galerkin(A, R, c.get(), backend::cols(Pr), tol);

    if (!(tol > 0)) return galerkin(A, Pr, R);

#ifdef _OPENMP
    // See the product of three matrices in amgcl/backend/builtin.hpp
    if (omp_get_max_threads() <= 16)
#endif
    {
        auto Ac = std::make_shared< backend::crs<V, C, P> >();
        if (backend::triple_product(R, A, Pr, *Ac,
                    [tol](ptrdiff_t i, backend::row_accumulator<C, V> &row) { lump_row(i, row, tol); },
                    /*sort*/true))
            return Ac;
    }

    return lump_small(*galerkin(A, Pr, R), tol);
}

/// Matrices in the device memory.
template <class Matrix>
std::shared_ptr<Matrix> galerkin_drop(
        const Matrix &A, const Matrix &P, const Matrix &R, float tol)
{
    auto Ac = galerkin(A, P, R);
    return tol > 0 ? lump_coarse(*Ac, tol) : Ac;
}

/// Same as above, but reuses the sparsity patterns saved in the workspace.
/**
 * The set of the removed entries is selected by the first call. The following
 * calls keep it, so that the patterns on the coarser levels do not change
 * either, unless any of the removed entries exceeds ten times the tolerance.
 */
template <class Matrix>
std::shared_ptr<Matrix> galerkin_drop_generic(
        const Matrix &A, const Matrix &P, const Matrix &R, float tol,
        galerkin_workspace<Matrix> &w)
{
    auto Ac = galerkin(A, P, R, w);
    if (!(tol > 0)) return Ac;

    w.lumped = lump_coarse(*Ac, tol, w.lumped, w.lumped_reusable());
    return w.lumped;
}

template <typename V, typename C, typename P>
std::shared_ptr< backend::crs<V, C, P> > galerkin_drop(
        const backend::crs<V, C, P> &A,
        const backend::crs<V, C, P> &Pr,
        const backend::crs<V, C, P> &R, float tol,
        galerkin_workspace< backend::crs<V, C, P> > &w)
{
    std::unique_ptr<int[]> c;
    if (!selected_points(Pr, c))
        return galerkin_drop_generic(A, Pr, R, tol, w);

    // The intermediate products are not needed here.
    w.AP.reset();
    w.RAP.reset();

    if (w.lumped && !w.lumped_reusable())
        w.lumped = std::make_shared< backend::crs<V, C, P> >(*w.lumped);

    if (!w.lumped || backend::cols(*w.lumped) != backend::cols(Pr) ||
            !selection_galerkin_numeric(A, R, c.get(), tol, *w.lumped))
        w.lumped = selection_galerkin(A, R, c.get(), backend::cols(Pr), tol);

    return w.lumped;
}

template <class Matrix>
std::shared_ptr<Matrix> galerkin_drop(
        const Matrix &A, const Matrix &P, const Matrix &R, float tol,
        galerkin_workspace<Matrix> &w)
{
    return galerkin_drop_generic(A, P, R, tol, w);
}

} // namespace detail
} // namespace coarsening
} // namespace amgcl

#endif
