#ifndef AMGCL_MPI_COARSENING_DETAIL_CF_SPLIT_HPP
#define AMGCL_MPI_COARSENING_DETAIL_CF_SPLIT_HPP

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
 * \file   amgcl/mpi/coarsening/detail/cf_split.hpp
 * \brief  Building blocks for the distributed coarsenings based on C/F splitting.
 */

#include <algorithm>
#include <cstdint>
#include <memory>
#include <numeric>
#include <tuple>
#include <vector>

#ifdef _OPENMP
#  include <omp.h>
#endif

#include <amgcl/backend/builtin.hpp>
#ifdef _OPENMP
#  include <omp.h>
#endif

#include <amgcl/coarsening/detail/cf_split.hpp>
#include <amgcl/detail/sort_row.hpp>
#include <amgcl/util.hpp>
#include <amgcl/mpi/util.hpp>
#include <amgcl/mpi/distributed_matrix.hpp>

namespace amgcl {
namespace mpi {
namespace coarsening {
namespace detail {

/// Local part of a distributed square matrix extended with the ghost points.
/**
 * The first n points are the local ones, those are followed by the ghosts. The
 * entries of each row keep the order of their global numbers, so the
 * algorithms working on the extended matrix do the same operations (in the
 * same order) as they would do with the complete matrix.
 */
template <class Backend>
struct extended_matrix {
    typedef typename Backend::value_type value_type;
    typedef backend::crs<value_type>     build_matrix;
    typedef distributed_matrix<Backend>  matrix;
    typedef comm_pattern<Backend>        CommPattern;

    ptrdiff_t n;                    ///< Number of the local points.
    ptrdiff_t beg;                  ///< Global number of the first local point.
    std::vector<ptrdiff_t> ghost;   ///< Global numbers of the ghosts (sorted).

    std::shared_ptr<CommPattern> C; ///< Exchange pattern for the ghosts.
    std::shared_ptr<build_matrix> A;

    /**
     * \param layers The number of ghost layers: the ghosts are the points
     *               reached from the local ones in at most `layers` steps.
     * \param ghost_rows Fetch the matrix rows for the ghosts. Those are left
     *               empty otherwise. The connections to the points outside of
     *               the extended matrix are dropped from the ghost rows.
     */
    extended_matrix(const matrix &D, int layers = 1, bool ghost_rows = false)
        : n(D.loc_rows()), beg(D.loc_col_shift())
    {
        const build_matrix &L = *D.local();
        const build_matrix &R = *D.remote();

        std::vector<ptrdiff_t> cols(R.col, R.col + R.nnz);
        make_unique(cols);
        ghost = cols;
        C = std::make_shared<CommPattern>(D.comm(), n, cols.size(), cols.data());

        for(int l = 1; l < layers; ++l) {
            auto rows = remote_rows(*C, D, false);
            for(size_t j = 0; j < rows->nnz; ++j)
                if (rows->col[j] < beg || rows->col[j] >= beg + n)
                    cols.push_back(rows->col[j]);
            make_unique(cols);
            ghost = cols;
            C = std::make_shared<CommPattern>(D.comm(), n, cols.size(), cols.data());
        }

        const ptrdiff_t g = ghost.size();

        std::shared_ptr<build_matrix> G;
        std::vector<ptrdiff_t> gcol;

        A = std::make_shared<build_matrix>();
        A->set_size(n + g, n + g, true);

        if (ghost_rows) {
            G = remote_rows(*C, D);
            gcol.resize(G->nnz);

#pragma omp parallel for
            for(ptrdiff_t i = 0; i < g; ++i) {
                ptrdiff_t w = 0;
                amgcl::detail::sort_row(G->col + G->ptr[i], G->val + G->ptr[i],
                        static_cast<int>(G->ptr[i+1] - G->ptr[i]));
                for(ptrdiff_t j = G->ptr[i], e = G->ptr[i+1]; j < e; ++j)
                    if ((gcol[j] = local_index(G->col[j])) >= 0) ++w;
                A->ptr[n + i + 1] = w;
            }
        }

#pragma omp parallel for
        for(ptrdiff_t i = 0; i < n; ++i)
            A->ptr[i+1] = L.ptr[i+1] - L.ptr[i] + R.ptr[i+1] - R.ptr[i];

        A->set_nonzeros(A->scan_row_sizes());

#pragma omp parallel for
        for(ptrdiff_t i = 0; i < n; ++i) {
            ptrdiff_t head = A->ptr[i];

            // Ghosts with smaller numbers, local points, all other ghosts.
            for(ptrdiff_t j = R.ptr[i], e = R.ptr[i+1]; j < e; ++j)
                if (R.col[j] < beg) append(head, local_index(R.col[j]), R.val[j]);
            for(ptrdiff_t j = L.ptr[i], e = L.ptr[i+1]; j < e; ++j)
                append(head, L.col[j], L.val[j]);
            for(ptrdiff_t j = R.ptr[i], e = R.ptr[i+1]; j < e; ++j)
                if (R.col[j] >= beg) append(head, local_index(R.col[j]), R.val[j]);
        }

        if (ghost_rows) {
#pragma omp parallel for
            for(ptrdiff_t i = 0; i < g; ++i) {
                ptrdiff_t head = A->ptr[n + i];
                for(ptrdiff_t j = G->ptr[i], e = G->ptr[i+1]; j < e; ++j)
                    if (gcol[j] >= 0) append(head, gcol[j], G->val[j]);
            }
        }
    }

    size_t size() const {
        return n + ghost.size();
    }

    ptrdiff_t global_index(ptrdiff_t i) const {
        return i < n ? beg + i : ghost[i - n];
    }

    /// Returns -1 if the point does not belong to the extended matrix.
    ptrdiff_t local_index(ptrdiff_t c) const {
        if (c >= beg && c < beg + n) return c - beg;
        auto g = std::lower_bound(ghost.begin(), ghost.end(), c);
        return g != ghost.end() && *g == c ? n + (g - ghost.begin()) : -1;
    }

    /// Updates the ghost values of x from their owners.
    template <class T>
    void exchange(std::vector<T> &x) const {
        std::vector<T> send(C->send.count());
        for(size_t i = 0; i < send.size(); ++i) send[i] = x[C->send.col[i]];
        C->exchange(send.data(), x.data() + n);
    }

    /// View of the rows corresponding to the local points.
    build_matrix local_rows() const {
        build_matrix V;
        V.own_data = false;
        V.nrows = n;
        V.ncols = A->ncols;
        V.nnz   = A->ptr[n];
        V.ptr   = A->ptr;
        V.col   = A->col;
        V.val   = A->val;
        return V;
    }

    private:
        static void make_unique(std::vector<ptrdiff_t> &c) {
            std::sort(c.begin(), c.end());
            c.erase(std::unique(c.begin(), c.end()), c.end());
        }

        void append(ptrdiff_t &head, ptrdiff_t c, const value_type &v) {
            A->col[head] = c;
            A->val[head] = v;
            ++head;
        }
};

/// Splits a matrix with global column numbers into the local and remote parts.
template <class Backend, class GlobalColumn>
std::shared_ptr< distributed_matrix<Backend> >
make_distributed(
        communicator comm, const backend::crs<typename Backend::value_type> &M,
        ptrdiff_t beg, ptrdiff_t end, const GlobalColumn &global)
{
    typedef backend::crs<typename Backend::value_type> build_matrix;

    const ptrdiff_t n = M.nrows;

    auto loc = std::make_shared<build_matrix>();
    auto rem = std::make_shared<build_matrix>();

    loc->set_size(n, end - beg, true);
    rem->set_size(n, 0, true);

#pragma omp parallel for
    for(ptrdiff_t i = 0; i < n; ++i) {
        for(ptrdiff_t j = M.ptr[i], e = M.ptr[i+1]; j < e; ++j) {
            const ptrdiff_t c = global(M.col[j]);
            ++(c >= beg && c < end ? loc : rem)->ptr[i+1];
        }
    }

    loc->set_nonzeros(loc->scan_row_sizes());
    rem->set_nonzeros(rem->scan_row_sizes());

#pragma omp parallel for
    for(ptrdiff_t i = 0; i < n; ++i) {
        ptrdiff_t loc_head = loc->ptr[i];
        ptrdiff_t rem_head = rem->ptr[i];

        for(ptrdiff_t j = M.ptr[i], e = M.ptr[i+1]; j < e; ++j) {
            const ptrdiff_t c = global(M.col[j]);
            if (c >= beg && c < end) {
                loc->col[loc_head] = c - beg;
                loc->val[loc_head] = M.val[j];
                ++loc_head;
            } else {
                rem->col[rem_head] = c;
                rem->val[rem_head] = M.val[j];
                ++rem_head;
            }
        }
    }

    return std::make_shared< distributed_matrix<Backend> >(comm, loc, rem);
}

/// Strength graph S together with its transpose.
/**
 * A point may be influenced by a remote point which it does not influence
 * itself, so the graph has its own set of the ghost points.
 */
class strength_graph {
    public:
        /**
         * \param E      Extended system matrix.
         * \param strong Flags of the strong connections for its nonzeros.
         */
        template <class Backend, class Flags>
        strength_graph(communicator comm, const extended_matrix<Backend> &E, const Flags &strong)
            : n(E.n), beg(E.beg), comm(comm), dep(E.n), inf(E.n)
        {
            auto s = std::make_shared< backend::crs<char> >();
            {
                const auto &A = *E.A;
                s->set_size(n, A.ncols, true);
#pragma omp parallel for
                for(ptrdiff_t i = 0; i < n; ++i)
                    for(ptrdiff_t j = A.ptr[i], e = A.ptr[i+1]; j < e; ++j)
                        if (strong[j]) ++s->ptr[i+1];

                s->set_nonzeros(s->scan_row_sizes());

#pragma omp parallel for
                for(ptrdiff_t i = 0; i < n; ++i) {
                    ptrdiff_t head = s->ptr[i];
                    for(ptrdiff_t j = A.ptr[i], e = A.ptr[i+1]; j < e; ++j) {
                        if (strong[j]) {
                            s->col[head] = A.col[j];
                            s->val[head] = 1;
                            ++head;
                        }
                    }
                }
            }

            auto S = make_distributed<bool_backend>(comm, *s, beg, beg + n,
                    [&E](ptrdiff_t i) { return E.global_index(i); });
            auto T = transpose(*S);

            // The ghosts of both the graph and its transpose.
            const backend::crs<char> *rem[] = {S->remote().get(), T->remote().get()};
            const backend::crs<char> *loc[] = {S->local().get(),  T->local().get()};

            for(auto m : rem) ghost.insert(ghost.end(), m->col, m->col + m->nnz);
            std::sort(ghost.begin(), ghost.end());
            ghost.erase(std::unique(ghost.begin(), ghost.end()), ghost.end());

            C = std::make_shared< comm_pattern<bool_backend> >(comm, n, ghost.size(), ghost.data());

            ptr.resize(2 * n + 1, false);
            ptr[0] = 0;
#pragma omp parallel for
            for(ptrdiff_t i = 0; i < n; ++i)
                for(int k = 0; k < 2; ++k)
                    ptr[2 * i + k + 1] =
                          loc[k]->ptr[i+1] - loc[k]->ptr[i]
                        + rem[k]->ptr[i+1] - rem[k]->ptr[i];
            std::partial_sum(ptr.data(), ptr.data() + ptr.size(), ptr.data());

            col.resize(ptr[2 * n], false);
            interior.resize(n);

#pragma omp parallel for
            for(ptrdiff_t i = 0; i < n; ++i) {
                for(int k = 0; k < 2; ++k) {
                    ptrdiff_t head = ptr[2 * i + k];
                    for(ptrdiff_t j = loc[k]->ptr[i], e = loc[k]->ptr[i+1]; j < e; ++j)
                        col[head++] = loc[k]->col[j];
                    for(ptrdiff_t j = rem[k]->ptr[i], e = rem[k]->ptr[i+1]; j < e; ++j)
                        col[head++] = n + C->local_index(rem[k]->col[j]);
                }

                dep[i] = ptr[2 * i + 1] - ptr[2 * i];
                inf[i] = ptr[2 * i + 2] - ptr[2 * i + 1];
                interior[i] =
                    rem[0]->ptr[i] == rem[0]->ptr[i+1] &&
                    rem[1]->ptr[i] == rem[1]->ptr[i+1];
            }
        }

        /// Number of the points that strongly influence the point i.
        ptrdiff_t dependencies(ptrdiff_t i) const { return dep[i]; }

        /// Number of the points that strongly depend on the point i.
        ptrdiff_t influence(ptrdiff_t i) const { return inf[i]; }

        /// The point has no strong connections with other processes.
        bool is_interior(ptrdiff_t i) const { return interior[i]; }

        /// Parallel modified independent set (PMIS).
        /**
         * Decides on the undefined ('U') points; the points that are already
         * marked as 'C' or 'F' are not changed. The points that influence more
         * of the others come first. Does not depend on the number of processes.
         */
        void pmis(std::vector<char> &cf) const {
            const size_t g = ghost.size();

            backend::numa_vector<ptrdiff_t> weight(n + g, false);
#pragma omp parallel for
            for(ptrdiff_t i = 0; i < n; ++i)
                weight[i] = inf[i];
            exchange(weight);

            backend::numa_vector<uint32_t> key(n + g, false);
#pragma omp parallel for
            for(ptrdiff_t i = 0; i < static_cast<ptrdiff_t>(n + g); ++i)
                key[i] = hash(global_index(i));

            auto wins = [&](ptrdiff_t i, ptrdiff_t j) {
                if (weight[i] != weight[j]) return weight[i] > weight[j];
                if (key[i] != key[j]) return key[i] > key[j];
                return global_index(i) > global_index(j);
            };

            std::vector<char> state(cf.begin(), cf.begin() + n), next;
            state.resize(n + g);

            // The first m entries are the points that are still undefined.
            backend::numa_vector<ptrdiff_t> active(n, false);
#pragma omp parallel for
            for(ptrdiff_t i = 0; i < n; ++i)
                active[i] = i;
            ptrdiff_t m = filter(active.data(), n,
                    [&](ptrdiff_t, ptrdiff_t i) { return state[i] == 'U'; });

            // Sets the state of the marked points, and removes those from the list.
            auto decide = [&](char mark) {
                m = filter(active.data(), m, [&](ptrdiff_t k, ptrdiff_t i) {
                            if (next[k] != mark) return true;
                            state[i] = mark;
                            return false;
                        });
            };

            while(true) {
                next.assign(m, 'U');
                exchange(state);

                // The points that depend on the coarse points become fine.
#pragma omp parallel for
                for(ptrdiff_t k = 0; k < m; ++k) {
                    const ptrdiff_t i = active[k];
                    for(ptrdiff_t j = ptr[2 * i], e = ptr[2 * i + 1]; j < e; ++j) {
                        if (state[col[j]] == 'C') {
                            next[k] = 'F';
                            break;
                        }
                    }
                }

                decide('F');

                if (comm.reduce(MPI_SUM, m) == 0) break;

                next.assign(m, 'U');
                exchange(state);

#pragma omp parallel for
                for(ptrdiff_t k = 0; k < m; ++k) {
                    const ptrdiff_t i = active[k];
                    bool best = true;
                    for(ptrdiff_t j = ptr[2 * i], e = ptr[2 * i + 2]; best && j < e; ++j)
                        if (state[col[j]] == 'U' && wins(col[j], i)) best = false;
                    if (best) next[k] = 'C';
                }

                decide('C');
            }

            std::copy(state.begin(), state.begin() + n, cf.begin());
        }

    private:
        typedef backend::builtin<char> bool_backend;

        ptrdiff_t n, beg;
        communicator comm;
        std::vector<ptrdiff_t> dep, inf, ghost;
        std::vector<char> interior;

        // The points that influence the point i are followed by the points
        // that depend on it.
        backend::numa_vector<ptrdiff_t> ptr, col;
        std::shared_ptr< comm_pattern<bool_backend> > C;

        ptrdiff_t global_index(ptrdiff_t i) const {
            return i < n ? beg + i : ghost[i - n];
        }

        template <class Vector>
        void exchange(Vector &x) const {
            std::vector<typename Vector::value_type> send(C->send.count());
            for(size_t i = 0; i < send.size(); ++i) send[i] = x[C->send.col[i]];
            C->exchange(send.data(), x.data() + n);
        }

        // Keeps the entries of the list with keep(position, entry), in the same
        // order. Returns the number of those.
        template <class Keep>
        static ptrdiff_t filter(ptrdiff_t *list, ptrdiff_t m, const Keep &keep) {
#ifdef _OPENMP
            const int nt = m < 4096 ? 1 : omp_get_max_threads();
#else
            const int nt = 1;
#endif
            std::vector<ptrdiff_t> end(nt);

#pragma omp parallel for schedule(static,1) num_threads(nt)
            for(int t = 0; t < nt; ++t) {
                ptrdiff_t head = m * t / nt;
                for(ptrdiff_t k = head, e = m * (t + 1) / nt; k < e; ++k) {
                    const ptrdiff_t i = list[k];
                    if (keep(k, i)) list[head++] = i;
                }
                end[t] = head;
            }

            ptrdiff_t left = end[0];
            for(int t = 1; t < nt; ++t)
                left = std::copy(list + m * t / nt, list + end[t], list + left) - list;

            return left;
        }

        // Pseudorandom weight, the same as in the shared memory version.
        static uint32_t hash(uint64_t i) {
            i = (i ^ (i >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
            i = (i ^ (i >> 27)) * UINT64_C(0x94d049bb133111eb);
            return static_cast<uint32_t>(i ^ (i >> 31));
        }
};

/// Parallel modified independent set (PMIS) for the strong connections of the local points.
/**
 * \param E  Extended system matrix.
 * \param S  Strong connections of the local points, see
 *           amgcl::coarsening::detail::strong_rows.
 *
 * Gives the same splitting as amgcl::coarsening::detail::pmis(). The connections
 * are only seen by the points that depend on them, so what a process finds out
 * about its ghosts is sent back to their owners. This makes the transposed graph
 * unnecessary, see strength_graph::pmis().
 */
template <class Backend, class Graph>
std::vector<char> pmis(communicator comm, const extended_matrix<Backend> &E, const Graph &S) {
    const ptrdiff_t n = E.n, m = E.size();
    const auto &C = *E.C;

    // Number of the points that depend on this one, followed by a pseudorandom
    // number. The ties are resolved with the global index.
    std::vector<uint64_t> weight(m, 0);
    std::vector<char> cf(m, 'F'), lost(m, 0);
    std::vector<ptrdiff_t> active;

#ifdef _OPENMP
    const bool serial = omp_get_max_threads() == 1;
#else
    const bool serial = true;
#endif

    if (serial) {
        for(ptrdiff_t i = 0; i < n; ++i)
            for(ptrdiff_t j = S.row_begin(i), e = S.row_end(i); j < e; ++j)
                weight[S.col[j]] += UINT64_C(1) << 32;
    } else {
#pragma omp parallel for
        for(ptrdiff_t i = 0; i < n; ++i) {
            for(ptrdiff_t j = S.row_begin(i), e = S.row_end(i); j < e; ++j) {
#pragma omp atomic
                weight[S.col[j]] += UINT64_C(1) << 32;
            }
        }
    }

    {
        std::vector<uint64_t> count(C.send.count());
        C.reverse_exchange(weight.data() + n, count.data());
        for(size_t i = 0; i < count.size(); ++i) weight[C.send.col[i]] += count[i];
    }

#pragma omp parallel for
    for(ptrdiff_t i = 0; i < n; ++i) {
        uint64_t h = E.beg + i;
        h = (h ^ (h >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
        h = (h ^ (h >> 27)) * UINT64_C(0x94d049bb133111eb);
        h = h ^ (h >> 31);

        if (weight[i]) cf[i] = 'U';
        weight[i] |= h & UINT64_C(0xffffffff);
    }

    E.exchange(weight);
    E.exchange(cf);

    for(ptrdiff_t i = 0; i < n; ++i)
        if (cf[i] == 'U') active.push_back(i);

    std::vector<char> back(C.send.count());

    while(comm.reduce(MPI_SUM, static_cast<ptrdiff_t>(active.size()))) {
        const ptrdiff_t na = active.size();

        // The point is coarse when its weight is the largest one among the
        // undecided neighbors in both directions.
#pragma omp parallel for
        for(ptrdiff_t k = 0; k < na; ++k) {
            const ptrdiff_t i = active[k];
            const uint64_t w = weight[i];
            for(ptrdiff_t j = S.row_begin(i), e = S.row_end(i); j < e; ++j) {
                const ptrdiff_t c = S.col[j];
                if (cf[c] != 'U') continue;

                const uint64_t v = weight[c];
                const bool wins = w != v ? w > v : E.global_index(i) > E.global_index(c);
                const ptrdiff_t loser = wins ? c : i;
                amgcl::coarsening::detail::raise_flag(lost[loser]);
            }
        }

        C.reverse_exchange(lost.data() + n, back.data());
        for(size_t i = 0; i < back.size(); ++i) lost[C.send.col[i]] |= back[i];
        std::fill(lost.begin() + n, lost.end(), 0);

#pragma omp parallel for
        for(ptrdiff_t k = 0; k < na; ++k) {
            const ptrdiff_t i = active[k];
            if (lost[i]) lost[i] = 0; else cf[i] = 'C';
        }
        E.exchange(cf);

        // The points that depend on the new coarse points become fine.
#pragma omp parallel for
        for(ptrdiff_t k = 0; k < na; ++k) {
            const ptrdiff_t i = active[k];
            if (cf[i] == 'C') continue;
            for(ptrdiff_t j = S.row_begin(i), e = S.row_end(i); j < e; ++j)
                if (cf[S.col[j]] == 'C') { lost[i] = 1; break; }
        }

        ptrdiff_t left = 0;
        for(ptrdiff_t i : active) {
            if (cf[i] == 'C') continue;
            if (lost[i]) { cf[i] = 'F'; lost[i] = 0; } else active[left++] = i;
        }
        active.resize(left);
        E.exchange(cf);
    }

    cf.resize(n);
    return cf;
}

/// Global numbering of the coarse points.
struct coarse_numbering {
    ptrdiff_t beg, end, total;
    std::vector<ptrdiff_t> idx; ///< Global coarse numbers, -1 for the fine points.

    /// On output the flags in cf are set for the ghosts as well.
    template <class Backend>
    coarse_numbering(communicator comm, const extended_matrix<Backend> &E, std::vector<char> &cf)
        : idx(E.size(), -1)
    {
        cf.resize(E.size());
        E.exchange(cf);

        ptrdiff_t nc = std::count(cf.begin(), cf.begin() + E.n, 'C');
        std::vector<ptrdiff_t> dom = comm.exclusive_sum(nc);

        beg   = dom[comm.rank];
        end   = dom[comm.rank + 1];
        total = dom.back();

        for(ptrdiff_t i = 0, c = beg; i < E.n; ++i)
            if (cf[i] == 'C') idx[i] = c++;

        E.exchange(idx);
    }
};

} // namespace detail
} // namespace coarsening
} // namespace mpi
} // namespace amgcl

#endif
