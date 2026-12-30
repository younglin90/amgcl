#ifndef AMGCL_MPI_COARSENING_DETAIL_SELECTION_GALERKIN_HPP
#define AMGCL_MPI_COARSENING_DETAIL_SELECTION_GALERKIN_HPP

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
 * \file   amgcl/mpi/coarsening/detail/selection_galerkin.hpp
 * \brief  Distributed Galerkin operator for the interpolation from a single point.
 */

#include <algorithm>
#include <limits>
#include <memory>
#include <vector>

#include <amgcl/backend/builtin.hpp>
#include <amgcl/coarsening/detail/small_row.hpp>
#include <amgcl/detail/spgemm.hpp>
#include <amgcl/util.hpp>
#include <amgcl/mpi/util.hpp>
#include <amgcl/mpi/distributed_matrix.hpp>
#include <amgcl/mpi/coarsening/detail/galerkin.hpp>

namespace amgcl {
namespace mpi {
namespace coarsening {
namespace detail {

/// Distributed version of amgcl::coarsening::detail::galerkin_drop().
/**
 * Works when each row of P has at most one nonzero that is equal to one, which
 * makes the product A * P unnecessary: this only renumbers the columns of A.
 *
 * The sparsity pattern of the result is kept between the calls for the same P
 * and R, see the shared memory version.
 */
template <class Backend>
class selection_product {
    public:
        typedef typename Backend::value_type               value_type;
        typedef typename math::scalar_of<value_type>::type scalar_type;
        typedef backend::crs<value_type>                   build_matrix;
        typedef distributed_matrix<Backend>                matrix;

        selection_product() {}

        // The saved matrices are not shared by copies.
        selection_product(const selection_product&) {}

        selection_product& operator=(const selection_product&) {
            fine.reset();
            c.reset();
            pattern.reset();
            return *this;
        }

        /// Checks if P is supported. This is a collective operation.
        static bool supports(const matrix &P) {
            const build_matrix &L = *P.local();
            const build_matrix &G = *P.remote();
            const ptrdiff_t n = P.loc_rows();
            const value_type one = math::identity<value_type>();

            int bad = P.glob_cols() >= std::numeric_limits<int>::max();

#pragma omp parallel for reduction(+:bad)
            for(ptrdiff_t i = 0; i < n; ++i) {
                bad += L.ptr[i+1] - L.ptr[i] + G.ptr[i+1] - G.ptr[i] > 1;
                for(ptrdiff_t j = L.ptr[i], e = L.ptr[i+1]; j < e; ++j) bad += differs(L.val[j], one);
                for(ptrdiff_t j = G.ptr[i], e = G.ptr[i+1]; j < e; ++j) bad += differs(G.val[j], one);
            }

            bad = bad > 0;
            return P.comm().reduce(MPI_MAX, bad) == 0;
        }

        /// Computes R A P, and lumps the entries smaller than tol to the diagonal.
        std::shared_ptr<matrix> operator()(
                const matrix &A, const matrix &P, const matrix &R, float tol)
        {
            typedef amgcl::coarsening::detail::small_row<value_type> row_buffer;

            communicator comm = A.comm();

            // All processes should take the same path.
            int same = 0;
            if (fine) same = comm.reduce(MPI_MIN, static_cast<int>(collect_values(A, R)));

            // The columns of the saved result have the same numbers when the
            // ghosts are the same.
            int known = same;
            if (same) {
                exchange_values(R);
            } else {
                const std::vector<ptrdiff_t> old = std::move(ghost);
                renumber(A, P, R);
                known = c && static_cast<ptrdiff_t>(c->nrows) == R.loc_rows() && ghost == old;
            }

            const build_matrix &Al = *A.local(), &Ag = *A.remote();
            const build_matrix &Rl = *R.local(), &Rg = *R.remote();
            const build_matrix *F = fine.get();

            const ptrdiff_t nr = R.loc_rows();
            const ptrdiff_t nc = P.loc_cols();

            auto width = [&](ptrdiff_t i) {
                ptrdiff_t w = 0;
                for(ptrdiff_t j = Rl.ptr[i], e = Rl.ptr[i+1]; j < e; ++j) {
                    const ptrdiff_t k = Rl.col[j];
                    w += Al.ptr[k+1] - Al.ptr[k] + Ag.ptr[k+1] - Ag.ptr[k];
                }
                for(ptrdiff_t j = Rg.ptr[i], e = Rg.ptr[i+1]; j < e; ++j)
                    w += F->ptr[pos_r[j] + 1] - F->ptr[pos_r[j]];
                return w;
            };

            auto fill = [&](ptrdiff_t i, row_buffer &r) {
                for(ptrdiff_t j = Rl.ptr[i], e = Rl.ptr[i+1]; j < e; ++j) {
                    const ptrdiff_t k = Rl.col[j], l = Al.ptr[k], m = Ag.ptr[k];
                    r.add(Rl.val[j], Al.col + l, Al.val + l, Al.ptr[k+1] - l, map.data());
                    r.add(Rl.val[j], pos_a.data() + m, Ag.val + m, Ag.ptr[k+1] - m, map_ghost.data());
                }
                for(ptrdiff_t j = Rg.ptr[i], e = Rg.ptr[i+1]; j < e; ++j) {
                    const ptrdiff_t l = F->ptr[pos_r[j]];
                    r.add(Rg.val[j], F->col + l, F->val + l, F->ptr[pos_r[j] + 1] - l, map_fine.data());
                }
            };

            const ptrdiff_t ncols = nc + ghost.size();

            // The pattern of the result is kept unless one of the entries missing
            // there becomes large.
            if (known) {
                int bad = 0;
#pragma omp parallel reduction(+:bad)
                {
                    row_buffer r(ncols);
#pragma omp for schedule(static)
                    for(ptrdiff_t i = 0; i < nr; ++i) {
                        const ptrdiff_t head = c->ptr[i], w = c->ptr[i+1] - head;
                        r.start(w + width(i));
                        r.expect(c->col + head, w);
                        fill(i, r);
                        bad += !r.finish_expected(i, 10 * static_cast<scalar_type>(tol), c->val + head);
                    }
                }
                known = bad == 0;
            }

            if (!c || !comm.reduce(MPI_MIN, known)) {
                typedef typename backend::col_type<build_matrix>::type Col;

                c = std::make_shared<build_matrix>();
                c->set_size(nr, ncols);

                amgcl::coarsening::detail::per_thread<row_buffer> buffer;

                backend::assemble_rows(*c,
                        [&](ptrdiff_t i) {
                            const ptrdiff_t w = width(i);
                            buffer.get(ncols).start(w);
                            return w;
                        },
                        [&](ptrdiff_t i, backend::row_accumulator<Col, value_type> &row) {
                            row_buffer &r = buffer.get(ncols);
                            fill(i, r);
                            r.finish(i, tol, row);
                        }, /*sort*/false, /*mark*/false);

                pattern.reset();
            }

            return split(comm, *c, nc, ghost, R.row_partition(), P.col_partition(), pattern, nonzeros);
        }

    private:
        // The local coarse points are followed by the remote ones.
        std::vector<ptrdiff_t> ghost;

        // Coarse points for the columns of A, and for the nonzeros of `fine`.
        std::vector<int> map, map_ghost, map_fine;

        // Positions of the remote columns of A and R in the received values.
        std::vector<int> pos_a, pos_r;

        // Rows of A for the remote points used by R. The columns hold the
        // positions of the nonzeros, see map_fine.
        std::shared_ptr<build_matrix> fine;

        // Rows of A sent to the neighbors: the sizes, the original columns (the
        // remote ones are ~position), and the values.
        std::vector<ptrdiff_t>  sent_ptr, sent_col;
        std::vector<value_type> sent_val;

        // Remote part of A.
        std::vector<ptrdiff_t> a_ghost, a_col;

        // The result, and its communication pattern.
        std::shared_ptr<build_matrix> c;
        std::shared_ptr< comm_pattern<Backend> > pattern;
        ptrdiff_t nonzeros;

        static const int tag_val = 6101;

        static int differs(value_type a, const value_type &b) {
            a -= b;
            return !math::is_zero(a);
        }

        // Numbers the coarse points, and gets the remote rows.
        void renumber(const matrix &A, const matrix &P, const matrix &R) {
            const build_matrix &Al = *A.local(), &Ag = *A.remote();
            const build_matrix &Pl = *P.local(), &Pg = *P.remote();
            const build_matrix &Rg = *R.remote();

            const ptrdiff_t n    = A.loc_rows();
            const ptrdiff_t nc   = P.loc_cols();
            const ptrdiff_t cbeg = P.loc_col_shift();

            a_ghost = A.cpat().remote_columns();
            a_col.assign(Ag.col, Ag.col + Ag.nnz);

            pos_a.resize(Ag.nnz);
            pos_r.resize(Rg.nnz);
            for(size_t j = 0; j < Ag.nnz; ++j) pos_a[j] = A.cpat().local_index(Ag.col[j]);
            for(size_t j = 0; j < Rg.nnz; ++j) pos_r[j] = R.cpat().local_index(Rg.col[j]);

            // Global coarse numbers for the columns of A.
            std::vector<ptrdiff_t> to(n), to_ghost(A.cpat().recv.count());
#pragma omp parallel for
            for(ptrdiff_t i = 0; i < n; ++i)
                to[i] = Pl.ptr[i] < Pl.ptr[i+1] ? static_cast<ptrdiff_t>(Pl.col[Pl.ptr[i]]) + cbeg :
                        Pg.ptr[i] < Pg.ptr[i+1] ? static_cast<ptrdiff_t>(Pg.col[Pg.ptr[i]]) : -1;
            {
                std::vector<ptrdiff_t> send(A.cpat().send.count());
                for(size_t i = 0; i < send.size(); ++i) send[i] = to[A.cpat().send.col[i]];
                A.cpat().exchange(send.data(), to_ghost.data());
            }

            // Rows of A P for the remote points used by R. The points without
            // the interpolation are marked with -1.
            {
                const std::vector<ptrdiff_t> &rows = R.cpat().send.col;

                build_matrix S, none;
                S.set_size(n, 0, true);
                none.set_size(n, 0, true);

                for(ptrdiff_t i : rows)
                    S.ptr[i+1] = Al.ptr[i+1] - Al.ptr[i] + Ag.ptr[i+1] - Ag.ptr[i];
                S.set_nonzeros(S.scan_row_sizes());

                sent_ptr.assign(1, 0);
                sent_col.clear();
                for(ptrdiff_t i : rows) {
                    ptrdiff_t head = S.ptr[i];
                    for(ptrdiff_t j = Al.ptr[i], e = Al.ptr[i+1]; j < e; ++j, ++head) {
                        S.col[head] = to[Al.col[j]];
                        S.val[head] = Al.val[j];
                        sent_col.push_back(Al.col[j]);
                    }
                    for(ptrdiff_t j = Ag.ptr[i], e = Ag.ptr[i+1]; j < e; ++j, ++head) {
                        S.col[head] = to_ghost[pos_a[j]];
                        S.val[head] = Ag.val[j];
                        sent_col.push_back(~static_cast<ptrdiff_t>(pos_a[j]));
                    }
                    sent_ptr.push_back(sent_col.size());
                }

                fine = remote_rows(R.cpat(), S, none, 0);
            }

            auto is_remote = [cbeg, nc](ptrdiff_t k) { return k >= 0 && (k < cbeg || k >= cbeg + nc); };

            ghost.clear();
            for(ptrdiff_t k : to_ghost) if (is_remote(k)) ghost.push_back(k);
            ghost.insert(ghost.end(), Pg.col, Pg.col + Pg.nnz);
            for(size_t j = 0; j < fine->nnz; ++j)
                if (is_remote(fine->col[j])) ghost.push_back(fine->col[j]);
            std::sort(ghost.begin(), ghost.end());
            ghost.erase(std::unique(ghost.begin(), ghost.end()), ghost.end());

            auto local = [&](ptrdiff_t k) -> int {
                return static_cast<int>(!is_remote(k) ? (k < 0 ? k : k - cbeg) :
                    nc + (std::lower_bound(ghost.begin(), ghost.end(), k) - ghost.begin()));
            };

            map.resize(n);
            map_ghost.resize(to_ghost.size());
            map_fine.resize(fine->nnz);
#pragma omp parallel for
            for(ptrdiff_t i = 0; i < n; ++i) map[i] = local(to[i]);
            for(size_t i = 0; i < to_ghost.size(); ++i) map_ghost[i] = local(to_ghost[i]);
            for(size_t j = 0; j < fine->nnz; ++j) {
                map_fine[j] = local(fine->col[j]);
                fine->col[j] = j;
            }
        }

        // Prepares the values for the neighbors. Returns false when the part of
        // the pattern of A that the saved numbers depend on is not the same.
        bool collect_values(const matrix &A, const matrix &R) {
            const build_matrix &Al = *A.local(), &Ag = *A.remote();
            const std::vector<ptrdiff_t> &rows = R.cpat().send.col;

            if (map.size() != Al.nrows || Ag.nnz != a_col.size() || rows.size() + 1 != sent_ptr.size() ||
                    A.cpat().remote_columns() != a_ghost ||
                    !std::equal(a_col.begin(), a_col.end(), Ag.col))
                return false;

            sent_val.resize(sent_col.size());

            int bad = 0;
            const ptrdiff_t m = rows.size();
#pragma omp parallel for reduction(+:bad)
            for(ptrdiff_t k = 0; k < m; ++k) {
                const ptrdiff_t i = rows[k];
                ptrdiff_t head = sent_ptr[k];

                if (sent_ptr[k+1] - head != Al.ptr[i+1] - Al.ptr[i] + Ag.ptr[i+1] - Ag.ptr[i]) {
                    ++bad;
                    continue;
                }
                for(ptrdiff_t j = Al.ptr[i], e = Al.ptr[i+1]; j < e; ++j, ++head) {
                    bad += sent_col[head] != static_cast<ptrdiff_t>(Al.col[j]);
                    sent_val[head] = Al.val[j];
                }
                for(ptrdiff_t j = Ag.ptr[i], e = Ag.ptr[i+1]; j < e; ++j, ++head) {
                    bad += sent_col[head] != ~static_cast<ptrdiff_t>(pos_a[j]);
                    sent_val[head] = Ag.val[j];
                }
            }
            return bad == 0;
        }

        // Gets the new values for the remote rows.
        void exchange_values(const matrix &R) {
            const auto &send = R.cpat().send;
            const auto &recv = R.cpat().recv;
            communicator comm = R.cpat().mpi_comm();

            std::vector<MPI_Request> req;
            req.reserve(send.nbr.size() + recv.nbr.size());

            for(size_t k = 0; k < recv.nbr.size(); ++k) {
                const ptrdiff_t beg = fine->ptr[recv.ptr[k]], end = fine->ptr[recv.ptr[k+1]];
                req.emplace_back();
                MPI_Irecv(fine->val + beg, static_cast<int>(end - beg), datatype<value_type>(),
                        static_cast<int>(recv.nbr[k]), tag_val, comm, &req.back());
            }
            for(size_t k = 0; k < send.nbr.size(); ++k) {
                const ptrdiff_t beg = sent_ptr[send.ptr[k]], end = sent_ptr[send.ptr[k+1]];
                req.emplace_back();
                MPI_Isend(sent_val.data() + beg, static_cast<int>(end - beg), datatype<value_type>(),
                        static_cast<int>(send.nbr[k]), tag_val, comm, &req.back());
            }

            AMGCL_TIC("MPI Wait");
            MPI_Waitall(static_cast<int>(req.size()), req.data(), MPI_STATUSES_IGNORE);
            AMGCL_TOC("MPI Wait");
        }
};

} // namespace detail
} // namespace coarsening
} // namespace mpi
} // namespace amgcl

#endif
