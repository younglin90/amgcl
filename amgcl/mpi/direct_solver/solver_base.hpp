#ifndef AMGCL_MPI_DIRECT_SOLVER_SOLVER_BASE_HPP
#define AMGCL_MPI_DIRECT_SOLVER_SOLVER_BASE_HPP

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
\file   amgcl/mpi/direct_solver/solver_base.hpp
\author Denis Demidov <dennis.demidov@gmail.com>
\brief  Basic functionality for distributed direct solvers.
*/

#include <algorithm>
#include <numeric>
#include <vector>

#include <amgcl/mpi/util.hpp>
#include <amgcl/mpi/distributed_matrix.hpp>

namespace amgcl {
namespace mpi {
namespace direct {

template <class value_type, class Solver>
class solver_base {
    public:
        typedef typename math::scalar_of<value_type>::type scalar_type;
        typedef typename math::rhs_of<value_type>::type    rhs_type;
        typedef backend::crs<value_type> build_matrix;

        solver_base() {}

        void init(communicator comm, const build_matrix &Astrip) {
            this->comm = comm;
            n = Astrip.nrows;

            std::vector<int> domain = comm.exclusive_sum(n);
            std::vector<int> active; active.reserve(comm.size);

            // Find out how many ranks are active (own non-zero matrix rows):
            int active_rank = 0;
            for(int i = 0; i < comm.size; ++i) {
                if (domain[i+1] - domain[i] > 0) {
                    if (comm.rank == i) active_rank = active.size();
                    active.push_back(i);
                }
            }

            // Consolidate the matrix on a fewer processes.
            int nmasters = std::min<int>(active.size(), solver().comm_size(domain.back()));
            int slaves_per_master = (active.size() + nmasters - 1) / nmasters;
            int group_beg = (active_rank / slaves_per_master) * slaves_per_master;

            group_master = active[group_beg];

            // Communicator for masters (used to solve the coarse problem):
            MPI_Comm_split(comm,
                    comm.rank == group_master ? 0 : MPI_UNDEFINED,
                    comm.rank, &masters_comm
                    );

            // Communicator for the group (used to exchange data with the master).
            MPI_Comm_split(comm, n ? group_master : MPI_UNDEFINED, comm.rank, &group_comm);

            if (!n) return; // I am not active

            const bool master = comm.rank == group_master;

            // Row widths, columns, and values of the matrix.
            // The master is always the first in its group.
            std::vector<ptrdiff_t> widths(n);
            for(ptrdiff_t i = 0; i < n; ++i)
                widths[i] = Astrip.ptr[i+1] - Astrip.ptr[i];

            const int nnz = static_cast<int>(Astrip.nnz);
            std::vector<int> nnz_counts, nnz_displs;

            gather_sizes(n,   counts,     displs);
            gather_sizes(nnz, nnz_counts, nnz_displs);

            build_matrix A;
            if (master) {
                A.set_size(displs.back(), domain.back(), false);
                A.set_nonzeros(nnz_displs.back());
                A.ptr[0] = 0;

                cons_f.resize(A.nrows);
                cons_x.resize(A.nrows);
            }

            gather(widths.data(), n,   master ? A.ptr + 1 : nullptr, counts,     displs);
            gather(Astrip.col,    nnz, A.col,                        nnz_counts, nnz_displs);
            gather(Astrip.val,    nnz, A.val,                        nnz_counts, nnz_displs);

            if (master) {
                A.scan_row_sizes();
                solver().init(masters_comm, A);
            }

            host_v.resize(n);
        }

        template <class B>
        void init(communicator comm, const distributed_matrix<B> &A) {
            const build_matrix &A_loc = *A.local();
            const build_matrix &A_rem = *A.remote();

            build_matrix a;

            a.set_size(A.loc_rows(), A.glob_cols(), false);
            a.set_nonzeros(A_loc.nnz + A_rem.nnz);
            a.ptr[0] = 0;

            for(size_t i = 0, head = 0; i < A_loc.nrows; ++i) {
                ptrdiff_t shift = A.loc_col_shift();

                for(ptrdiff_t j = A_loc.ptr[i], e = A_loc.ptr[i+1]; j < e; ++j) {
                    a.col[head] = A_loc.col[j] + shift;
                    a.val[head] = A_loc.val[j];
                    ++head;
                }

                for(ptrdiff_t j = A_rem.ptr[i], e = A_rem.ptr[i+1]; j < e; ++j) {
                    a.col[head] = A_rem.col[j];
                    a.val[head] = A_rem.val[j];
                    ++head;
                }

                a.ptr[i+1] = head;
            }

            init(comm, a);
        }

        virtual ~solver_base() {
            if (masters_comm != MPI_COMM_NULL) MPI_Comm_free(&masters_comm);
            if (group_comm   != MPI_COMM_NULL) MPI_Comm_free(&group_comm);
        }

        Solver& solver() {
            return *static_cast<Solver*>(this);
        }

        const Solver& solver() const {
            return *static_cast<const Solver*>(this);
        }

        template <class VecF, class VecX>
        void operator()(const VecF &f, VecX &x) const {
            static const MPI_Datatype T = datatype<rhs_type>();

            if (!n) return;

            backend::copy(f, host_v);

            // Collectives do not make the master talk to each of the processes.
            gather(host_v.data(), n, cons_f.data(), counts, displs);

            if (comm.rank == group_master) solver().solve(cons_f, cons_x);

            MPI_Scatterv(cons_x.data(), counts.data(), displs.data(), T,
                    host_v.data(), n, T, 0, group_comm);

            backend::copy(host_v, x);
        }
    private:
        void gather_sizes(int size, std::vector<int> &cnt, std::vector<int> &dsp) const {
            communicator c(group_comm);
            if (c.rank == 0) cnt.resize(c.size);
            MPI_Gather(&size, 1, MPI_INT, cnt.data(), 1, MPI_INT, 0, c);

            if (c.rank == 0) {
                dsp.assign(c.size + 1, 0);
                std::partial_sum(cnt.begin(), cnt.end(), dsp.begin() + 1);
            }
        }

        template <class T>
        void gather(const T *send, int n, T *recv,
                const std::vector<int> &cnt, const std::vector<int> &dsp) const
        {
            MPI_Gatherv(send, n, datatype<T>(),
                    recv, cnt.data(), dsp.data(), datatype<T>(), 0, group_comm);
        }

        communicator comm;
        int          n;
        int          group_master;
        MPI_Comm     masters_comm = MPI_COMM_NULL;
        MPI_Comm     group_comm   = MPI_COMM_NULL;
        std::vector<int> counts, displs;
        mutable std::vector<rhs_type> cons_f, cons_x, host_v;
};

} // namespace direct
} // namespace mpi
} // namespace amgcl

#endif
