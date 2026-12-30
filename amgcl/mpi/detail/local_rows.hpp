#ifndef AMGCL_MPI_DETAIL_LOCAL_ROWS_HPP
#define AMGCL_MPI_DETAIL_LOCAL_ROWS_HPP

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
 * \file   amgcl/mpi/detail/local_rows.hpp
 * \brief  The rows of the current process as a shared memory matrix.
 */

#include <memory>

#include <amgcl/backend/builtin.hpp>
#include <amgcl/mpi/distributed_matrix.hpp>
#include <amgcl/value_type/interface.hpp>

namespace amgcl {
namespace mpi {
namespace detail {

/// Local rows of the matrix with the remote elements kept at the end of a row.
/**
 * The column number of each remote element is equal to the number of the local
 * rows, so there may be several of those in a row. For the algorithms that need
 * the values of the remote elements, but not their positions.
 */
template <class Backend>
std::shared_ptr< backend::crs<typename Backend::value_type> >
local_rows(const distributed_matrix<Backend> &A) {
    typedef typename Backend::value_type value_type;
    typedef backend::crs<value_type> build_matrix;

    const ptrdiff_t n = A.loc_rows();
    const build_matrix &A_loc = *A.local();
    const build_matrix &A_rem = *A.remote();

    auto M = std::make_shared<build_matrix>();
    M->set_size(n, n + 1, false);
    M->ptr[0] = 0;

#pragma omp parallel for
    for(ptrdiff_t i = 0; i < n; ++i)
        M->ptr[i+1] = A_loc.ptr[i+1] + A_rem.ptr[i+1];

    M->set_nonzeros(M->ptr[n]);

#pragma omp parallel for
    for(ptrdiff_t i = 0; i < n; ++i) {
        ptrdiff_t head = M->ptr[i];

        for(ptrdiff_t j = A_loc.ptr[i], e = A_loc.ptr[i+1]; j < e; ++j, ++head) {
            M->col[head] = A_loc.col[j];
            M->val[head] = A_loc.val[j];
        }

        for(ptrdiff_t j = A_rem.ptr[i], e = A_rem.ptr[i+1]; j < e; ++j, ++head) {
            M->col[head] = n;
            M->val[head] = A_rem.val[j];
        }
    }

    return M;
}

/// Local part of the matrix with the remote elements added to the diagonal.
/** Preserves the row sums. */
template <class Backend>
std::shared_ptr< backend::crs<typename Backend::value_type> >
lumped_local_rows(const distributed_matrix<Backend> &A) {
    typedef typename Backend::value_type value_type;
    typedef backend::crs<value_type> build_matrix;

    const ptrdiff_t n = A.loc_rows();
    const build_matrix &A_rem = *A.remote();

    auto M = std::make_shared<build_matrix>(*A.local());

#pragma omp parallel for
    for(ptrdiff_t i = 0; i < n; ++i) {
        value_type s = math::zero<value_type>();
        for(ptrdiff_t j = A_rem.ptr[i], e = A_rem.ptr[i+1]; j < e; ++j) s += A_rem.val[j];

        for(ptrdiff_t j = M->ptr[i], e = M->ptr[i+1]; j < e; ++j) {
            if (static_cast<ptrdiff_t>(M->col[j]) == i) {
                M->val[j] += s;
                break;
            }
        }
    }

    return M;
}

} // namespace detail
} // namespace mpi
} // namespace amgcl

#endif
