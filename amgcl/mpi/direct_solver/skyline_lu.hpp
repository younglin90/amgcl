#ifndef AMGCL_MPI_DIRECT_SOLVER_SKYLINE_LU_HPP
#define AMGCL_MPI_DIRECT_SOLVER_SKYLINE_LU_HPP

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
\file   amgcl/mpi/direct_solver/skyline_lu.hpp
\author Denis Demidov <dennis.demidov@gmail.com>
\brief  Distributed direct solver for small matrices, based on the skyline LU.

The matrix is replicated on all of the processes that own its rows, so the
solution only needs a single collective operation, and no process has to wait
for the others. When there are enough processes, each of those also computes its
own rows of the inverse matrix, and the solution is reduced to a product with a
dense n/p by n matrix. This may be requested for a few processes as well.
*/

#include <mpi.h>

#include <memory>
#include <string>
#include <vector>
#include <algorithm>

#include <amgcl/backend/builtin.hpp>
#include <amgcl/solver/skyline_lu.hpp>
#include <amgcl/util.hpp>
#include <amgcl/backend/builtin_multi.hpp>
#include <amgcl/mpi/util.hpp>
#include <amgcl/mpi/distributed_matrix.hpp>

namespace amgcl {
namespace mpi {
namespace direct {

/// Solver for the global problem.
template <class value_type, class rhs_type>
struct skyline_lu_impl {
    typedef amgcl::solver::skyline_lu<value_type> type;
};

template <class T, int K>
struct skyline_lu_impl< T, static_matrix<T, 1, K> > {
    typedef amgcl::solver::multi_skyline_lu<T, K> type;
};

/// Provides distributed direct solver interface for Skyline LU solver.
/** Rhs is the type of the elements of a vector. */
template <typename value_type, class Rhs = typename math::rhs_of<value_type>::type>
class skyline_lu {
    public:
        typedef typename skyline_lu_impl<value_type, Rhs>::type Solver;
        typedef Rhs rhs_type;
        typedef backend::crs<value_type> build_matrix;

        struct params {
            /// Use the inverse matrix whenever it makes the solution faster.
            /**
             * By default the inverse is only used when it is also cheap to
             * compute, that is, with enough processes. With just a few of
             * those its setup takes as long as dozens of linear solver runs
             * save, so this should only be enabled when the preconditioner is
             * reused for many right-hand sides.
             */
            bool inverse;

            params() : inverse(false) {}

#ifndef AMGCL_NO_BOOST
            params(const boost::property_tree::ptree &p)
                : AMGCL_PARAMS_IMPORT_VALUE(p, inverse)
            {
                check_params(p, {"inverse"});
            }

            void get(boost::property_tree::ptree &p, const std::string &path) const {
                AMGCL_PARAMS_EXPORT_VALUE(p, path, inverse);
            }
#endif
        };

        /// The matrix strip owned by the process has global column numbers.
        skyline_lu(communicator comm, const build_matrix &A, const params &prm = params())
            : prm(prm)
        {
            init(comm, A);
        }

        template <class B>
        skyline_lu(communicator comm, const distributed_matrix<B> &A, const params &prm = params())
            : prm(prm)
        {
            const build_matrix &A_loc = *A.local();
            const build_matrix &A_rem = *A.remote();
            const ptrdiff_t shift = A.loc_col_shift();

            build_matrix a;
            a.set_size(A.loc_rows(), A.glob_cols());
            a.set_nonzeros(A_loc.nnz + A_rem.nnz);
            a.ptr[0] = 0;

            for(size_t i = 0, head = 0; i < A_loc.nrows; ++i) {
                for(ptrdiff_t j = A_loc.ptr[i], e = A_loc.ptr[i+1]; j < e; ++j, ++head) {
                    a.col[head] = A_loc.col[j] + shift;
                    a.val[head] = A_loc.val[j];
                }

                for(ptrdiff_t j = A_rem.ptr[i], e = A_rem.ptr[i+1]; j < e; ++j, ++head) {
                    a.col[head] = A_rem.col[j];
                    a.val[head] = A_rem.val[j];
                }

                a.ptr[i+1] = head;
            }

            init(comm, a);
        }

        /// Smaller than in the shared memory.
        /**
         * The triangular solution is not parallel unless there are enough
         * processes to use the inverse matrix, and an extra level of the
         * hierarchy is cheaper than that for the larger problems.
         */
        static size_t coarse_enough() {
            return 1000 / math::static_rows<value_type>::value;
        }

        /// Solves the problem for the given right-hand side.
        /**
         * \param rhs The right-hand side.
         * \param x   The solution.
         */
        template <class Vec1, class Vec2>
        void operator()(const Vec1 &rhs, Vec2 &x) const {
            if (!n) return;

            backend::copy(rhs, loc);

            const rhs_type *f = loc.data();

            if (size > 1) {
                MPI_Allgatherv(loc.data(), n, datatype<rhs_type>(),
                        glob_f.data(), cnt.data(), dsp.data(), datatype<rhs_type>(), *active);
                f = glob_f.data();
            }

            if (inverse.empty()) {
                if (size > 1) {
                    (*S)(glob_f, glob_x);
                    std::copy_n(glob_x.begin() + beg, n, loc.begin());
                } else {
                    glob_f.assign(loc.begin(), loc.end());
                    (*S)(glob_f, loc);
                }
            } else {
#pragma omp parallel for if (inverse.size() > 100000)
                for(int i = 0; i < n; ++i)
                    loc[i] = Solver::dot(N, &inverse[static_cast<size_t>(i) * N], f);
            }

            backend::copy(loc, x);
        }
    private:
        params prm;

        int n, N, beg, size;    // Local and global sizes, first row, active processes.
        std::vector<int> cnt, dsp;
        std::shared_ptr<MPI_Comm> active;

        std::shared_ptr<Solver> S;
        std::vector<value_type> inverse;

        mutable std::vector<rhs_type> loc, glob_f, glob_x;

        // The processes that share the work on the factorization.
        struct team {
            communicator comm;

            team(communicator comm) : comm(comm) {}

            int rank() const { return comm.rank; }
            int size() const { return comm.size; }

            void gather(value_type *buf, const std::vector<int> &count, const std::vector<int> &displ) const {
                MPI_Allgatherv(MPI_IN_PLACE, 0, MPI_DATATYPE_NULL, buf,
                        count.data(), displ.data(), datatype<value_type>(), comm);
            }
        };

        static void free_comm(MPI_Comm *c) {
            int done;
            MPI_Finalized(&done);
            if (!done && *c != MPI_COMM_NULL) MPI_Comm_free(c);
            delete c;
        }

        void init(communicator comm, const build_matrix &A) {
            n = A.nrows;
            N = beg = size = 0;

            // The processes without rows do not take part in the solution.
            active = std::shared_ptr<MPI_Comm>(new MPI_Comm(MPI_COMM_NULL), free_comm);
            MPI_Comm_split(comm, n ? 0 : MPI_UNDEFINED, comm.rank, active.get());

            if (!n) return;

            communicator c(*active);
            size = c.size;

            const int size_loc[2] = {n, static_cast<int>(A.nnz)};
            std::vector<int> size_all(2 * size);
            MPI_Allgather(size_loc, 2, MPI_INT, size_all.data(), 2, MPI_INT, c);

            std::vector<int> nnz_cnt(size), nnz_dsp(size + 1, 0);
            cnt.resize(size);
            dsp.assign(size + 1, 0);
            for(int i = 0; i < size; ++i) {
                cnt[i]         = size_all[2 * i];
                nnz_cnt[i]     = size_all[2 * i + 1];
                dsp[i + 1]     = dsp[i] + cnt[i];
                nnz_dsp[i + 1] = nnz_dsp[i] + nnz_cnt[i];
            }

            N   = dsp.back();
            beg = dsp[c.rank];

            std::vector<ptrdiff_t> width(n);
            for(int i = 0; i < n; ++i) width[i] = A.ptr[i+1] - A.ptr[i];

            build_matrix G;
            G.set_size(N, N);
            G.set_nonzeros(nnz_dsp.back());
            G.ptr[0] = 0;

            MPI_Allgatherv(width.data(), n, datatype<ptrdiff_t>(),
                    G.ptr + 1, cnt.data(), dsp.data(), datatype<ptrdiff_t>(), c);
            G.scan_row_sizes();

            const int nnz = static_cast<int>(A.nnz);
            MPI_Allgatherv(A.col, nnz, datatype<ptrdiff_t>(),
                    G.col, nnz_cnt.data(), nnz_dsp.data(), datatype<ptrdiff_t>(), c);
            MPI_Allgatherv(A.val, nnz, datatype<value_type>(),
                    G.val, nnz_cnt.data(), nnz_dsp.data(), datatype<value_type>(), c);

            S = std::make_shared<Solver>(G, typename Solver::params(), team(c));

            loc.resize(n);
            glob_f.resize(N);

            // A row of the inverse matrix costs about as much as a single
            // solution with the factors, so the inverse only pays off when each
            // process has a couple of dozens of rows, and has less work to do.
            // The user may ask for it as long as there is less work to do.
            const int max_rows = *std::max_element(cnt.begin(), cnt.end());
            const size_t work = static_cast<size_t>(max_rows) * N;
            if (size > 1 && (prm.inverse
                        ? work <= S->nonzeros()
                        : max_rows <= 64 && 2 * work <= S->nonzeros()))
            {
                inverse = S->inverse_rows(beg, beg + n);
                S.reset();
            } else {
                glob_x.resize(N);
            }
        }
};

} // namespace direct
} // namespace mpi
} // namespace amgcl

#endif
