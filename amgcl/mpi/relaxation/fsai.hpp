#ifndef AMGCL_MPI_RELAXATION_FSAI_HPP
#define AMGCL_MPI_RELAXATION_FSAI_HPP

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
 * \file   amgcl/mpi/relaxation/fsai.hpp
 * \brief  Distributed memory factorized sparse approximate inverse relaxation.
 */

#include <algorithm>
#include <memory>
#include <numeric>
#include <vector>

#include <amgcl/relaxation/fsai.hpp>
#include <amgcl/mpi/util.hpp>
#include <amgcl/mpi/distributed_matrix.hpp>

namespace amgcl {
namespace mpi {
namespace relaxation {

/// Distributed factorized sparse approximate inverse smoother.
/**
 * The factors include the connections between the processes, so the result is
 * the same as with a single process that has the same order of the unknowns.
 *
 * \sa amgcl::relaxation::fsai
 */
template <class Backend>
class fsai : public amgcl::relaxation::detail::fsai_solve< Backend, distributed_matrix<Backend> > {
    public:
        typedef Backend                                    backend_type;
        typedef typename Backend::value_type               value_type;
        typedef typename Backend::params                   backend_params;
        typedef typename math::scalar_of<value_type>::type scalar_type;
        typedef amgcl::relaxation::detail::fsai_params     params;

        fsai(
                const distributed_matrix<Backend> &A,
                const params &prm = params(),
                const backend_params &bprm = backend_params()
            )
        {
            typedef backend::crs<value_type> build_matrix;
            typedef comm_pattern<Backend>    CommPattern;

            const rows R(A);
            const ptrdiff_t n = A.loc_rows();

            auto L_loc = std::make_shared<build_matrix>();
            auto L_rem = std::make_shared<build_matrix>();
            auto T_loc = std::make_shared<build_matrix>();
            auto T_rem = std::make_shared<build_matrix>();

            // The number of elements that belong to the other processes is not
            // known until the pattern is limited, so the rows are stored first.
            std::vector<ptrdiff_t> ptr(n + 1, 0);
#pragma omp parallel for
            for(ptrdiff_t i = 0; i < n; ++i) {
                size_t w = 0;
                R.for_each(i + R.beg, [&](ptrdiff_t c, const value_type&) { if (c < i + R.beg) ++w; });
                ptr[i+1] = 1 + std::min<size_t>(w, prm.max_row);
            }
            std::partial_sum(ptr.begin(), ptr.end(), ptr.begin());

            backend::numa_vector<ptrdiff_t>  col(ptr[n], false);
            backend::numa_vector<value_type> l(ptr[n], false), u(ptr[n], false);

            L_loc->set_size(n, n, true);
            L_rem->set_size(n, 0, true);

#pragma omp parallel
            {
                amgcl::relaxation::detail::fsai_row<value_type> row;

#pragma omp for
                for(ptrdiff_t i = 0; i < n; ++i) {
                    row.compute(R, i + R.beg, prm.max_row);
                    for(size_t k = 0, j = ptr[i]; k < row.col.size(); ++k, ++j) {
                        col[j] = row.col[k];
                        l[j]   = row.l[k];
                        // Will be transposed again together with the matrix.
                        u[j]   = math::adjoint(row.u[k]);
                        ++(R.is_local(row.col[k]) ? L_loc : L_rem)->ptr[i+1];
                    }
                }
            }

            T_loc->set_size(n, n);
            T_rem->set_size(n, 0);

            L_loc->set_nonzeros(L_loc->scan_row_sizes());
            L_rem->set_nonzeros(L_rem->scan_row_sizes());

            std::copy(L_loc->ptr, L_loc->ptr + n + 1, T_loc->ptr);
            std::copy(L_rem->ptr, L_rem->ptr + n + 1, T_rem->ptr);

            T_loc->set_nonzeros(L_loc->nnz);
            T_rem->set_nonzeros(L_rem->nnz);

#pragma omp parallel for
            for(ptrdiff_t i = 0; i < n; ++i) {
                ptrdiff_t loc = L_loc->ptr[i];
                ptrdiff_t rem = L_rem->ptr[i];
                for(ptrdiff_t j = ptr[i]; j < ptr[i+1]; ++j) {
                    if (R.is_local(col[j])) {
                        L_loc->col[loc] = T_loc->col[loc] = col[j] - R.beg;
                        L_loc->val[loc] = l[j];
                        T_loc->val[loc] = u[j];
                        ++loc;
                    } else {
                        L_rem->col[rem] = T_rem->col[rem] = col[j];
                        L_rem->val[rem] = l[j];
                        T_rem->val[rem] = u[j];
                        ++rem;
                    }
                }
            }

            ptrdiff_t nnz = ptr[n];
            auto C = std::make_shared<CommPattern>(
                    A.comm(), A.row_partition(), L_rem->nnz, L_rem->col, &nnz);

            this->U = transpose(distributed_matrix<Backend>(A.row_partition(), C, nnz, T_loc, T_rem));
            this->L = std::make_shared< distributed_matrix<Backend> >(A.row_partition(), C, nnz, L_loc, L_rem);

            this->U->move_to_backend(bprm);
            this->L->move_to_backend(bprm);

            this->t = Backend::create_vector(n, bprm);
            this->damping = static_cast<scalar_type>(prm.damping);
        }

    private:
        // Access to the local rows, and to the rows of the neighbors. The rows
        // and the columns have global numbers.
        struct rows {
            typedef backend::crs<value_type> build_matrix;

            const comm_pattern<Backend> &C;
            const build_matrix &A_loc;
            const build_matrix &A_rem;
            ptrdiff_t beg, end;

            std::shared_ptr<build_matrix> A_nbr;
            std::vector<scalar_type> dia, dia_nbr;

            rows(const distributed_matrix<Backend> &A)
                : C(A.cpat()), A_loc(*A.local()), A_rem(*A.remote()),
                  beg(A.loc_col_shift()), end(beg + A.loc_rows()),
                  A_nbr(remote_rows(C, A)),
                  dia(A.loc_rows()), dia_nbr(C.recv.count())
            {
#pragma omp parallel for
                for(ptrdiff_t i = 0; i < static_cast<ptrdiff_t>(dia.size()); ++i)
                    dia[i] = diagonal(A_loc, i, i);

                const std::vector<ptrdiff_t> &id = C.remote_columns();
#pragma omp parallel for
                for(ptrdiff_t i = 0; i < static_cast<ptrdiff_t>(dia_nbr.size()); ++i)
                    dia_nbr[i] = diagonal(*A_nbr, i, id[i]);
            }

            static scalar_type diagonal(const build_matrix &A, ptrdiff_t i, ptrdiff_t c) {
                scalar_type d = math::zero<scalar_type>();
                for(ptrdiff_t j = A.ptr[i]; j < A.ptr[i+1]; ++j)
                    if (A.col[j] == c) d += math::norm(A.val[j]);
                return d;
            }

            bool is_local(ptrdiff_t i) const { return beg <= i && i < end; }

            template <class F>
            void for_each(ptrdiff_t i, F &&f) const {
                if (is_local(i)) {
                    i -= beg;
                    for(ptrdiff_t j = A_loc.ptr[i]; j < A_loc.ptr[i+1]; ++j)
                        f(A_loc.col[j] + beg, A_loc.val[j]);
                    for(ptrdiff_t j = A_rem.ptr[i]; j < A_rem.ptr[i+1]; ++j)
                        f(A_rem.col[j], A_rem.val[j]);
                } else {
                    i = C.local_index(i);
                    for(ptrdiff_t j = A_nbr->ptr[i]; j < A_nbr->ptr[i+1]; ++j)
                        f(A_nbr->col[j], A_nbr->val[j]);
                }
            }

            scalar_type scale(ptrdiff_t i) const {
                return is_local(i) ? dia[i - beg] : dia_nbr[C.local_index(i)];
            }
        };
};

} // namespace relaxation
} // namespace mpi
} // namespace amgcl

#endif
