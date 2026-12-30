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

            const build_matrix &Al = *A.local(), &Ag = *A.remote();
            const build_matrix &Rl = *R.local(), &Rg = *R.remote();

            const ptrdiff_t n    = A.loc_rows();
            const ptrdiff_t nr   = R.loc_rows();
            const ptrdiff_t nc   = P.loc_cols();
            const ptrdiff_t cbeg = P.loc_col_shift();

            // Global coarse numbers for the columns of A.
            std::vector<ptrdiff_t> to(n), to_ghost(A.cpat().recv.count());
#pragma omp parallel for
            for(ptrdiff_t i = 0; i < n; ++i) {
                const build_matrix &L = *P.local(), &G = *P.remote();
                to[i] = L.ptr[i] < L.ptr[i+1] ? static_cast<ptrdiff_t>(L.col[L.ptr[i]]) + cbeg :
                        G.ptr[i] < G.ptr[i+1] ? static_cast<ptrdiff_t>(G.col[G.ptr[i]]) : -1;
            }
            {
                std::vector<ptrdiff_t> send(A.cpat().send.count());
                for(size_t i = 0; i < send.size(); ++i) send[i] = to[A.cpat().send.col[i]];
                A.cpat().exchange(send.data(), to_ghost.data());
            }

            // Rows of A P for the remote points used by R.
            std::shared_ptr<build_matrix> F = fine_rows(A, R, to, to_ghost);

            // The local coarse points are followed by the remote ones.
            std::vector<ptrdiff_t> g;
            auto is_remote = [cbeg, nc](ptrdiff_t k) { return k >= 0 && (k < cbeg || k >= cbeg + nc); };
            for(ptrdiff_t k : to_ghost) if (is_remote(k)) g.push_back(k);
            for(size_t j = 0; j < P.remote()->nnz; ++j) g.push_back(P.remote()->col[j]);
            for(size_t j = 0; j < F->nnz; ++j) if (is_remote(F->col[j])) g.push_back(F->col[j]);
            std::sort(g.begin(), g.end());
            g.erase(std::unique(g.begin(), g.end()), g.end());

            auto local = [&](ptrdiff_t k) -> int {
                return static_cast<int>(!is_remote(k) ? (k < 0 ? k : k - cbeg) :
                    nc + (std::lower_bound(g.begin(), g.end(), k) - g.begin()));
            };

            std::vector<int> map(n), map_ghost(to_ghost.size()), map_fine(F->nnz);
#pragma omp parallel for
            for(ptrdiff_t i = 0; i < n; ++i) map[i] = local(to[i]);
            for(size_t i = 0; i < to_ghost.size(); ++i) map_ghost[i] = local(to_ghost[i]);
            for(size_t j = 0; j < F->nnz; ++j) {
                map_fine[j] = local(F->col[j]);
                F->col[j] = j;
            }

            // Positions of the remote columns are needed instead of the numbers.
            std::vector<int> pos_a(Ag.nnz), pos_r(Rg.nnz);
            for(size_t j = 0; j < Ag.nnz; ++j) pos_a[j] = A.cpat().local_index(Ag.col[j]);
            for(size_t j = 0; j < Rg.nnz; ++j) pos_r[j] = R.cpat().local_index(Rg.col[j]);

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

            const ptrdiff_t ncols = nc + g.size();

            // All processes should take the same path. The columns are numbered
            // in the same way only when the ghosts are the same.
            int known = c && static_cast<ptrdiff_t>(c->nrows) == nr && ghost == g;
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

            if (!comm.reduce(MPI_MIN, known)) {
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

                ghost.swap(g);
                pattern.reset();
            }

            return split(comm, *c, nc, ghost, R.row_partition(), P.col_partition(), pattern, nonzeros);
        }

    private:
        std::shared_ptr<build_matrix> c;
        std::vector<ptrdiff_t> ghost;
        std::shared_ptr< comm_pattern<Backend> > pattern;
        ptrdiff_t nonzeros;

        static int differs(value_type a, const value_type &b) {
            a -= b;
            return !math::is_zero(a);
        }

        // Gets the rows of A P for the remote columns of R.
        static std::shared_ptr<build_matrix> fine_rows(const matrix &A, const matrix &R,
                const std::vector<ptrdiff_t> &to, const std::vector<ptrdiff_t> &to_ghost)
        {
            const build_matrix &Al = *A.local(), &Ag = *A.remote();
            const std::vector<ptrdiff_t> &rows = R.cpat().send.col;

            // The rest of the rows are left empty.
            build_matrix S, none;
            S.set_size(A.loc_rows(), 0, true);
            none.set_size(A.loc_rows(), 0, true);

            for(ptrdiff_t i : rows)
                S.ptr[i+1] = Al.ptr[i+1] - Al.ptr[i] + Ag.ptr[i+1] - Ag.ptr[i];
            S.set_nonzeros(S.scan_row_sizes());

            // The points without the interpolation are marked with -1.
            for(ptrdiff_t i : rows) {
                ptrdiff_t head = S.ptr[i];
                for(ptrdiff_t j = Al.ptr[i], e = Al.ptr[i+1]; j < e; ++j, ++head) {
                    S.col[head] = to[Al.col[j]];
                    S.val[head] = Al.val[j];
                }
                for(ptrdiff_t j = Ag.ptr[i], e = Ag.ptr[i+1]; j < e; ++j, ++head) {
                    S.col[head] = to_ghost[A.cpat().local_index(Ag.col[j])];
                    S.val[head] = Ag.val[j];
                }
            }

            return remote_rows(R.cpat(), S, none, 0);
        }
};

} // namespace detail
} // namespace coarsening
} // namespace mpi
} // namespace amgcl

#endif
