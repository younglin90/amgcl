#ifndef AMGCL_MPI_DETAIL_SUBTRACT_HPP
#define AMGCL_MPI_DETAIL_SUBTRACT_HPP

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
 * \file   amgcl/mpi/detail/subtract.hpp
 * \brief  Difference of the parts of two distributed matrices.
 */

#include <memory>

#include <amgcl/backend/builtin.hpp>

namespace amgcl {
namespace mpi {
namespace detail {

/// A - B, with sorted rows. Sorts the rows of the arguments as well.
/**
 * Does not depend on the number of columns, so is suitable for the remote parts
 * with the global column numbers.
 */
template <class V, class C, class P>
std::shared_ptr< backend::crs<V, C, P> > subtract(backend::crs<V, C, P> &A, backend::crs<V, C, P> &B) {
    const ptrdiff_t n = A.nrows;

    backend::sort_rows(A);
    backend::sort_rows(B);

    auto r = std::make_shared< backend::crs<V, C, P> >();
    backend::crs<V, C, P> &R = *r;
    R.set_size(n, A.ncols, true);

#pragma omp parallel for
    for(ptrdiff_t i = 0; i < n; ++i) {
        P a = A.ptr[i], ae = A.ptr[i+1], b = B.ptr[i], be = B.ptr[i+1], w = (ae - a) + (be - b);
        while(a < ae && b < be) {
            const C ca = A.col[a], cb = B.col[b];
            if (ca == cb) --w;
            if (ca <= cb) ++a;
            if (cb <= ca) ++b;
        }
        R.ptr[i+1] = w;
    }

    R.set_nonzeros(R.scan_row_sizes());

#pragma omp parallel for
    for(ptrdiff_t i = 0; i < n; ++i) {
        P a = A.ptr[i], ae = A.ptr[i+1], b = B.ptr[i], be = B.ptr[i+1], h = R.ptr[i];
        while(a < ae || b < be) {
            if (b == be || (a < ae && A.col[a] < B.col[b])) {
                R.col[h] = A.col[a];
                R.val[h] = A.val[a];
                ++a;
            } else if (a == ae || B.col[b] < A.col[a]) {
                R.col[h] = B.col[b];
                R.val[h] = -B.val[b];
                ++b;
            } else {
                R.col[h] = A.col[a];
                R.val[h] = A.val[a] - B.val[b];
                ++a;
                ++b;
            }
            ++h;
        }
    }

    return r;
}

} // namespace detail
} // namespace mpi
} // namespace amgcl

#endif
