#ifndef AMGCL_MPI_COARSENING_DETAIL_GALERKIN_HPP
#define AMGCL_MPI_COARSENING_DETAIL_GALERKIN_HPP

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
 * \file   amgcl/mpi/coarsening/detail/galerkin.hpp
 * \brief  Distributed Galerkin operator that reuses the sparsity patterns.
 */

#include <algorithm>
#include <memory>
#include <vector>

#include <amgcl/backend/builtin.hpp>
#include <amgcl/coarsening/detail/drop.hpp>
#include <amgcl/coarsening/detail/galerkin.hpp>
#include <amgcl/detail/spgemm_replay.hpp>
#include <amgcl/util.hpp>
#include <amgcl/mpi/util.hpp>
#include <amgcl/mpi/distributed_matrix.hpp>

namespace amgcl {
namespace mpi {
namespace coarsening {
namespace detail {

/// Distributed Galerkin operator.
template <class Backend>
std::shared_ptr< distributed_matrix<Backend> > galerkin(
        const distributed_matrix<Backend> &A,
        const distributed_matrix<Backend> &P,
        const distributed_matrix<Backend> &R
        )
{
    return product(R, A, P);
}

/// Joins the local and the remote parts of the matrix.
/** The local columns are followed by the ghost ones. */
template <class Backend>
void join(const distributed_matrix<Backend> &D, backend::crs<typename Backend::value_type> &M) {
    typedef backend::crs<typename Backend::value_type> build_matrix;

    const build_matrix &L = *D.local();
    const build_matrix &G = *D.remote();
    const ptrdiff_t n = D.loc_rows(), m = D.loc_cols();

    M.free_data();
    M.own_data = true;
    M.set_size(n, m + D.cpat().recv.count(), true);

#pragma omp parallel for
    for(ptrdiff_t i = 0; i < n; ++i)
        M.ptr[i+1] = L.ptr[i+1] - L.ptr[i] + G.ptr[i+1] - G.ptr[i];
    M.set_nonzeros(M.scan_row_sizes());

#pragma omp parallel for
    for(ptrdiff_t i = 0; i < n; ++i) {
        ptrdiff_t head = M.ptr[i];
        for(ptrdiff_t j = L.ptr[i], e = L.ptr[i+1]; j < e; ++j, ++head) {
            M.col[head] = L.col[j];
            M.val[head] = L.val[j];
        }
        for(ptrdiff_t j = G.ptr[i], e = G.ptr[i+1]; j < e; ++j, ++head) {
            M.col[head] = m + D.cpat().local_index(G.col[j]);
            M.val[head] = G.val[j];
        }
    }
}

/// Splits the matrix into the local and the remote parts.
/**
 * \param c         Local rows. The first n_cols columns are the local ones, and
 *                  precede the ghosts in each row.
 * \param n_cols    Number of the local columns.
 * \param ghost     Global numbers of the ghost columns.
 * \param pattern   Communication pattern, is created when empty.
 * \param nonzeros  Global number of nonzeros, is set together with the pattern.
 */
template <class Backend>
std::shared_ptr< distributed_matrix<Backend> > split(
        communicator comm,
        const backend::crs<typename Backend::value_type> &c,
        ptrdiff_t n_cols, const std::vector<ptrdiff_t> &ghost,
        partition_ptr row_part, partition_ptr col_part,
        std::shared_ptr< comm_pattern<Backend> > &pattern, ptrdiff_t &nonzeros
        )
{
    typedef backend::crs<typename Backend::value_type> build_matrix;

    const ptrdiff_t n = c.nrows;

    auto L = std::make_shared<build_matrix>();
    auto G = std::make_shared<build_matrix>();

    L->set_size(n, n_cols, true);
    G->set_size(n, 0, true);

    std::vector<ptrdiff_t> mid(n);
#pragma omp parallel for
    for(ptrdiff_t i = 0; i < n; ++i) {
        // The ghosts are at the end of the row.
        mid[i] = std::lower_bound(c.col + c.ptr[i], c.col + c.ptr[i+1], n_cols) - c.col;
        L->ptr[i+1] = mid[i] - c.ptr[i];
        G->ptr[i+1] = c.ptr[i+1] - mid[i];
    }

    L->set_nonzeros(L->scan_row_sizes());
    G->set_nonzeros(G->scan_row_sizes());

#pragma omp parallel for
    for(ptrdiff_t i = 0; i < n; ++i) {
        std::copy(c.col + c.ptr[i], c.col + mid[i], L->col + L->ptr[i]);
        std::copy(c.val + c.ptr[i], c.val + mid[i], L->val + L->ptr[i]);
        std::copy(c.val + mid[i], c.val + c.ptr[i+1], G->val + G->ptr[i]);
        for(ptrdiff_t j = mid[i], k = G->ptr[i]; j < static_cast<ptrdiff_t>(c.ptr[i+1]); ++j, ++k)
            G->col[k] = ghost[c.col[j] - n_cols];
    }

    if (!pattern) {
        nonzeros = c.nnz;
        pattern = std::make_shared<comm_pattern<Backend>>(comm, col_part, G->nnz, G->col, &nonzeros);
    }

    return std::make_shared< distributed_matrix<Backend> >(row_part, pattern, nonzeros, L, G);
}

/// Lumps the small entries of the distributed square matrix to its diagonal.
/** \sa amgcl::coarsening::detail::lump_small */
template <class Backend>
std::shared_ptr< distributed_matrix<Backend> >
lump_small(const distributed_matrix<Backend> &A, float tol) {
    backend::crs<typename Backend::value_type> M;
    join(A, M);

    std::shared_ptr< comm_pattern<Backend> > pattern;
    ptrdiff_t nonzeros;

    return split(A.comm(), *amgcl::coarsening::detail::lump_small(M, tol),
            A.loc_cols(), A.cpat().remote_columns(), A.row_partition(), A.col_partition(),
            pattern, nonzeros);
}

// Is defined in amgcl/mpi/coarsening/detail/selection_galerkin.hpp
template <class Backend>
class selection_product;

/// Results of the previous distributed Galerkin product.
/**
 * Allows to skip the symbolic part of the products, and to exchange only the
 * values, when the hierarchy is rebuilt for a matrix with the same sparsity
 * pattern. The transfer operators should stay the same.
 */
template <class Backend>
class galerkin_workspace {
    public:
        typedef typename Backend::value_type value_type;
        typedef backend::crs<value_type>     build_matrix;
        typedef distributed_matrix<Backend>  matrix;
        typedef comm_pattern<Backend>        CommPattern;

        galerkin_workspace() {}

        // The saved matrices are updated in place, so are not shared by copies.
        galerkin_workspace(const galerkin_workspace&) {}

        galerkin_workspace& operator=(const galerkin_workspace&) {
            ready = false;
            selection.reset();
            selection_checked = false;
            return *this;
        }

        /// Used instead of this class by the coarsenings that are able to.
        std::shared_ptr< selection_product<Backend> > selection;

        /// Set when it is known whether the transfer operators allow that.
        bool selection_checked = false;

        /// Computes R A P.
        /**
         * The small entries of the product are lumped to the diagonal when
         * drop_tol is positive. The set of those is kept by the following
         * calls, unless any of them exceeds ten times the tolerance.
         */
        std::shared_ptr<matrix> operator()(const matrix &A, const matrix &P, const matrix &R,
                float drop_tol = 0)
        {
            communicator comm = A.comm();

            // All processes should take the same path.
            int valid = ready && update(A);
            if (comm.reduce(MPI_MIN, valid)) {
                save_terms = updates == 1;
                ++updates;

                valid = multiply(a, p, x, ap_terms);
                exchange_values();
                valid = multiply(r, ap, *c, c_terms) && valid;
                valid = comm.reduce(MPI_MIN, valid);
            } else {
                valid = 0;
            }

            if (!valid) init(A, P, R);

            if (drop_tol > 0) {
                // The communication pattern has to be updated by everyone.
                int same = c_lumped && amgcl::coarsening::detail::lump_to_pattern(*c, 10 * drop_tol, *c_lumped);
                if (!comm.reduce(MPI_MIN, same)) {
                    c_lumped = amgcl::coarsening::detail::lump_small(*c, drop_tol);
                    c_pat.reset();
                }
            }

            // The coarse matrix may be modified or moved to the backend, so this
            // returns a copy of the saved one.
            return split(comm, drop_tol > 0 ? *c_lumped : *c,
                    c_cols, c_ghost, c_row_part, c_col_part, c_pat, c_nonzeros);
        }

    private:
        // The matrices below have local rows followed by the rows of the
        // ghosts, and local columns followed by the ghost columns.
        bool ready = false;
        build_matrix a, p, ap, r;
        build_matrix x;                  // A P for the local rows (a view into ap)
        std::shared_ptr<build_matrix> c; // R A P for the local rows

        std::vector<ptrdiff_t> a_ghost;    // Ghosts of the system matrix

        // Exchange of the rows of A P between the owners and the neighbors.
        std::vector<ptrdiff_t> send_nbr, send_ptr, send_pos, recv_nbr, recv_ptr;
        communicator ap_comm;

        // R A P without the small entries.
        std::shared_ptr<build_matrix> c_lumped;

        // Coarse matrix pattern.
        std::vector<ptrdiff_t> c_ghost;
        ptrdiff_t c_cols;
        std::shared_ptr<CommPattern> c_pat;
        partition_ptr c_row_part, c_col_part;
        ptrdiff_t c_nonzeros;

        // Positions of the terms of the two products. These are saved during
        // the second update, so that a single rebuild does not pay for that.
        backend::spgemm_replay ap_terms, c_terms;
        bool   save_terms = false;
        size_t updates = 0;

        static const int tag_ap = 6001;

        // Computes the values of C = A B. The patterns of A and B are known to
        // be the same as before.
        bool multiply(const build_matrix &A, const build_matrix &B, build_matrix &C, backend::spgemm_replay &terms) {
            if (terms) return terms.replay(A, B, C, false);

            // The positions should not take more memory than the matrices.
            if (save_terms && terms.record(A, B, C,
                        backend::bytes(A) + backend::nonzeros(C) * (sizeof(value_type) + sizeof(ptrdiff_t))))
                return true;

            return backend::spgemm_numeric(A, B, C);
        }

        static void make_unique(std::vector<ptrdiff_t> &v) {
            std::sort(v.begin(), v.end());
            v.erase(std::unique(v.begin(), v.end()), v.end());
        }

        static ptrdiff_t find(const std::vector<ptrdiff_t> &g, ptrdiff_t c) {
            return std::lower_bound(g.begin(), g.end(), c) - g.begin();
        }

        // Updates values of the system matrix. Returns false if the sparsity
        // pattern of the matrix has changed.
        bool update(const matrix &A) {
            const build_matrix &L = *A.local();
            const build_matrix &G = *A.remote();
            const ptrdiff_t n = A.loc_rows(), m = A.loc_cols();

            if (static_cast<ptrdiff_t>(a.nrows) != n || a.nnz != L.nnz + G.nnz || A.cpat().remote_columns() != a_ghost)
                return false;

            int mismatch = 0;
#pragma omp parallel for reduction(+:mismatch)
            for(ptrdiff_t i = 0; i < n; ++i) {
                ptrdiff_t head = a.ptr[i];

                if (a.ptr[i+1] - head != L.ptr[i+1] - L.ptr[i] + G.ptr[i+1] - G.ptr[i]) {
                    ++mismatch;
                    continue;
                }

                for(ptrdiff_t j = L.ptr[i], e = L.ptr[i+1]; j < e; ++j, ++head) {
                    if (a.col[head] != L.col[j]) ++mismatch;
                    a.val[head] = L.val[j];
                }
                for(ptrdiff_t j = G.ptr[i], e = G.ptr[i+1]; j < e; ++j, ++head) {
                    const ptrdiff_t k = a.col[head] - m;
                    if (k < 0 || a_ghost[k] != G.col[j]) ++mismatch;
                    a.val[head] = G.val[j];
                }
            }

            return mismatch == 0;
        }

        template <class T>
        void exchange(const std::vector<T> &send, T *recv) const {
            std::vector<MPI_Request> req(send_nbr.size() + recv_nbr.size());
            size_t k = 0;

            for(size_t i = 0; i < recv_nbr.size(); ++i, ++k)
                MPI_Irecv(recv + recv_ptr[i], static_cast<int>(recv_ptr[i+1] - recv_ptr[i]),
                        datatype<T>(), static_cast<int>(recv_nbr[i]), tag_ap, ap_comm, &req[k]);

            for(size_t i = 0; i < send_nbr.size(); ++i, ++k)
                MPI_Isend(const_cast<T*>(send.data()) + send_ptr[i],
                        static_cast<int>(send_ptr[i+1] - send_ptr[i]),
                        datatype<T>(), static_cast<int>(send_nbr[i]), tag_ap, ap_comm, &req[k]);

            AMGCL_TIC("MPI Wait");
            MPI_Waitall(static_cast<int>(req.size()), req.data(), MPI_STATUSES_IGNORE);
            AMGCL_TOC("MPI Wait");
        }

        // Fills the values of A P for the ghosts.
        void exchange_values() {
            std::vector<value_type> send(send_pos.size());
            for(size_t i = 0; i < send.size(); ++i) send[i] = ap.val[send_pos[i]];

            exchange(send, ap.val + x.nnz);
        }

        void init(const matrix &A, const matrix &P, const matrix &R) {
            ap_terms.clear();
            c_terms.clear();
            updates = 0;

            const CommPattern &Ca = A.cpat();
            const CommPattern &Cr = R.cpat();

            const ptrdiff_t n = A.loc_rows();
            const ptrdiff_t cbeg = P.loc_col_shift(), nc = P.loc_cols(), cend = cbeg + nc;

            a_ghost = Ca.remote_columns();
            join(A, a);
            join(R, r);

            // Rows of P for the local points and the ghosts of A.
            std::vector<ptrdiff_t> x_ghost;
            {
                auto G = remote_rows(Ca, P);
                const build_matrix &L = *P.local();
                const build_matrix &M = *P.remote();

                x_ghost.assign(M.col, M.col + M.nnz);
                for(size_t j = 0; j < G->nnz; ++j)
                    if (G->col[j] < cbeg || G->col[j] >= cend) x_ghost.push_back(G->col[j]);
                make_unique(x_ghost);

                const ptrdiff_t g = G->nrows;

                p.free_data();
                p.own_data = true;
                p.set_size(n + g, nc + x_ghost.size(), true);
                for(ptrdiff_t i = 0; i < n; ++i)
                    p.ptr[i+1] = L.ptr[i+1] - L.ptr[i] + M.ptr[i+1] - M.ptr[i];
                for(ptrdiff_t i = 0; i < g; ++i)
                    p.ptr[n+i+1] = G->ptr[i+1] - G->ptr[i];
                p.set_nonzeros(p.scan_row_sizes());

                auto put = [&](ptrdiff_t &head, ptrdiff_t c, const value_type &v) {
                    p.col[head] = c >= cbeg && c < cend ? c - cbeg : nc + find(x_ghost, c);
                    p.val[head] = v;
                    ++head;
                };

#pragma omp parallel for
                for(ptrdiff_t i = 0; i < n; ++i) {
                    ptrdiff_t head = p.ptr[i];
                    for(ptrdiff_t j = L.ptr[i], e = L.ptr[i+1]; j < e; ++j) put(head, L.col[j] + cbeg, L.val[j]);
                    for(ptrdiff_t j = M.ptr[i], e = M.ptr[i+1]; j < e; ++j) put(head, M.col[j], M.val[j]);
                }
#pragma omp parallel for
                for(ptrdiff_t i = 0; i < g; ++i) {
                    ptrdiff_t head = p.ptr[n+i];
                    for(ptrdiff_t j = G->ptr[i], e = G->ptr[i+1]; j < e; ++j) put(head, G->col[j], G->val[j]);
                }
            }

            // Rows of A P for the local points and the ghosts of R.
            const ptrdiff_t g = Cr.recv.count();

            ap.free_data();
            ap.own_data = true;
            ap.set_size(n + g, p.ncols, false);

            x.own_data = false;
            x.nrows = n;
            x.ncols = p.ncols;
            x.ptr   = ap.ptr;

            ap_comm = Cr.mpi_comm();
            send_nbr = Cr.send.nbr;
            recv_nbr = Cr.recv.nbr;

            backend::spgemm_saad(a, p, x, /*sort*/false, [&]() {
                // Sizes of the rows needed by the neighbors.
                std::vector<ptrdiff_t> send_width(Cr.send.count()), recv_width(g);
                for(size_t i = 0; i < send_width.size(); ++i) {
                    const ptrdiff_t k = Cr.send.col[i];
                    send_width[i] = x.ptr[k+1] - x.ptr[k];
                }
                Cr.exchange(send_width.data(), recv_width.data());

                auto shifts = [](const std::vector<ptrdiff_t> &ptr, const std::vector<ptrdiff_t> &width) {
                    std::vector<ptrdiff_t> s(1, 0);
                    for(size_t k = 0; k + 1 < ptr.size(); ++k) {
                        ptrdiff_t w = 0;
                        for(ptrdiff_t i = ptr[k]; i < ptr[k+1]; ++i) w += width[i];
                        s.push_back(s.back() + w);
                    }
                    return s;
                };

                send_ptr = shifts(Cr.send.ptr, send_width);
                recv_ptr = shifts(Cr.recv.ptr, recv_width);

                for(ptrdiff_t i = 0; i < g; ++i)
                    ap.ptr[n+i+1] = ap.ptr[n+i] + recv_width[i];
                ap.set_nonzeros(ap.ptr[n + g]);

                x.nnz = ap.ptr[n];
                x.col = ap.col;
                x.val = ap.val;
            });

            // Global column numbers of the rows needed by the neighbors.
            std::vector<ptrdiff_t> send_col, recv_col(recv_ptr.back());
            send_pos.clear();
            send_pos.reserve(send_ptr.back());
            send_col.reserve(send_ptr.back());
            for(ptrdiff_t i : Cr.send.col) {
                for(ptrdiff_t j = x.ptr[i], e = x.ptr[i+1]; j < e; ++j) {
                    const ptrdiff_t k = x.col[j];
                    send_pos.push_back(j);
                    send_col.push_back(k < nc ? cbeg + k : x_ghost[k - nc]);
                }
            }
            exchange(send_col, recv_col.data());

            c_cols  = nc;
            c_ghost = x_ghost;
            for(ptrdiff_t k : recv_col)
                if (k < cbeg || k >= cend) c_ghost.push_back(k);
            make_unique(c_ghost);

            // Switch P and A P to the ghost columns of the coarse matrix.
            if (c_ghost.size() != x_ghost.size()) {
                std::vector<ptrdiff_t> renum(x_ghost.size());
                for(size_t i = 0; i < renum.size(); ++i) renum[i] = nc + find(c_ghost, x_ghost[i]);

                for(build_matrix *m : {&p, &x}) {
#pragma omp parallel for
                    for(ptrdiff_t j = 0; j < static_cast<ptrdiff_t>(m->nnz); ++j)
                        if (m->col[j] >= nc) m->col[j] = renum[m->col[j] - nc];
                    m->ncols = nc + c_ghost.size();
                }
            }

            ap.ncols = x.ncols;
            for(size_t j = 0; j < recv_col.size(); ++j) {
                const ptrdiff_t k = recv_col[j];
                ap.col[x.nnz + j] = k >= cbeg && k < cend ? k - cbeg : nc + find(c_ghost, k);
            }

            exchange_values();

            // The rows of A P are not sorted, so product() can not be used here.
            c = std::make_shared<build_matrix>();
            backend::spgemm_saad(r, ap, *c, /*sort*/true);
            c_lumped.reset();
            c_pat.reset();
            c_row_part = R.row_partition();
            c_col_part = P.col_partition();
            ready = true;
        }
};

} // namespace detail
} // namespace coarsening
} // namespace mpi
} // namespace amgcl

#endif
