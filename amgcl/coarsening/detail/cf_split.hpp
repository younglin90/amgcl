#ifndef AMGCL_COARSENING_DETAIL_CF_SPLIT_HPP
#define AMGCL_COARSENING_DETAIL_CF_SPLIT_HPP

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
 * \file   amgcl/coarsening/detail/cf_split.hpp
 * \brief  Parallel splitting of the variables into coarse and fine ones.
 */

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include <amgcl/backend/interface.hpp>
#include <amgcl/util.hpp>

namespace amgcl {
namespace coarsening {
namespace detail {

/// Sets the flag, which may be set by several threads at the same time.
inline void raise_flag(char &flag) {
#if defined(_OPENMP) && _OPENMP < 201107
    // Atomic writes are not available, for example with MSVC.
#  pragma omp atomic
    flag |= 1;
#else
#  pragma omp atomic write
    flag = 1;
#endif
}

/// Adjacency lists of a directed graph.
struct graph {
    std::vector<ptrdiff_t> ptr, col;

    ptrdiff_t size() const { return static_cast<ptrdiff_t>(ptr.size()) - 1; }
    ptrdiff_t degree(ptrdiff_t i) const { return ptr[i+1] - ptr[i]; }
    ptrdiff_t row_begin(ptrdiff_t i) const { return ptr[i]; }
    ptrdiff_t row_end(ptrdiff_t i) const { return ptr[i+1]; }

    void scan() {
        for(size_t i = 1; i < ptr.size(); ++i) ptr[i] += ptr[i-1];
        col.resize(ptr.back());
    }
};

/// Graph of the nonzeros j of the matrix with strong[j] set.
template <class Matrix>
graph strong_graph(const Matrix &A, const std::vector<char> &strong) {
    const ptrdiff_t n = backend::rows(A);

    graph S;
    S.ptr.assign(n + 1, 0);

#pragma omp parallel for
    for(ptrdiff_t i = 0; i < n; ++i) {
        ptrdiff_t w = 0;
        for(ptrdiff_t j = A.ptr[i], e = A.ptr[i+1]; j < e; ++j) if (strong[j]) ++w;
        S.ptr[i+1] = w;
    }

    S.scan();

#pragma omp parallel for
    for(ptrdiff_t i = 0; i < n; ++i) {
        ptrdiff_t head = S.ptr[i];
        for(ptrdiff_t j = A.ptr[i], e = A.ptr[i+1]; j < e; ++j)
            if (strong[j]) S.col[head++] = A.col[j];
    }

    return S;
}

/// Paths of length one or two between the coarse points.
/**
 * This is the pattern of (S S + S)_CC without the diagonal, with the points
 * renumbered.
 *
 * \param S    Strength graph.
 * \param cpt  The coarse points.
 * \param cidx Coarse index for the coarse points, and -1 for the rest.
 */
inline graph distance_two(const graph &S,
        const std::vector<ptrdiff_t> &cpt, const std::vector<ptrdiff_t> &cidx)
{
    const ptrdiff_t nc = cpt.size();

    graph D;
    D.ptr.assign(nc + 1, 0);

#pragma omp parallel
    {
        std::vector<ptrdiff_t> mark(nc, -1), buf;

        // Static schedule, so that both loops give the same rows to a thread.
#pragma omp for schedule(static)
        for(ptrdiff_t ic = 0; ic < nc; ++ic) {
            const ptrdiff_t i = cpt[ic];
            const size_t start = buf.size();
            mark[ic] = ic;

            auto add = [&](ptrdiff_t c) {
                const ptrdiff_t k = cidx[c];
                if (k >= 0 && mark[k] != ic) { mark[k] = ic; buf.push_back(k); }
            };

            for(ptrdiff_t j = S.ptr[i], e = S.ptr[i+1]; j < e; ++j) {
                const ptrdiff_t c = S.col[j];
                add(c);
                for(ptrdiff_t k = S.ptr[c], ke = S.ptr[c+1]; k < ke; ++k) add(S.col[k]);
            }

            D.ptr[ic+1] = buf.size() - start;
        }

#pragma omp single
        D.scan();

        size_t head = 0;
#pragma omp for schedule(static)
        for(ptrdiff_t ic = 0; ic < nc; ++ic) {
            const ptrdiff_t w = D.degree(ic);
            std::copy_n(buf.begin() + head, w, D.col.begin() + D.ptr[ic]);
            head += w;
        }
    }

    return D;
}

/// Strong connections of a matrix, found in a single pass.
/**
 * The row i takes the first `count[i]` of the places its nonzeros have in the
 * matrix, so neither the number of the strong connections has to be known in
 * advance, nor do these have to be moved.
 */
template <class Index, class Ptr>
struct strong_rows {
    const Ptr *ptr;
    std::unique_ptr<Index[]> col;
    std::unique_ptr<Index[]> count;
    ptrdiff_t n;

    ptrdiff_t size() const { return n; }
    ptrdiff_t row_begin(ptrdiff_t i) const { return ptr[i]; }
    ptrdiff_t row_end(ptrdiff_t i) const { return ptr[i] + count[i]; }

    /// amax[i] is set to the largest off-diagonal norm in the row i.
    /**
     * The connection is strong when its norm is positive and is not less than
     * eps * amax[i].
     */
    template <class Matrix, class Norm, class Scalar>
    strong_rows(const Matrix &A, const Norm &norm, float eps, Scalar *amax)
        : ptr(A.ptr), col(new Index[backend::nonzeros(A)]),
          count(new Index[backend::rows(A)]), n(backend::rows(A))
    {
#pragma omp parallel for schedule(static)
        for(ptrdiff_t i = 0; i < n; ++i) {
            const ptrdiff_t beg = A.ptr[i], end = A.ptr[i+1];

            Scalar m = 0;
            for(ptrdiff_t j = beg; j < end; ++j) {
                const Scalar v = A.col[j] == i ? Scalar(0) : norm[j];
                m = std::max(m, v);
            }
            amax[i] = m;

            ptrdiff_t head = beg;
            for(ptrdiff_t j = beg; j < end; ++j) {
                const Scalar v = norm[j];
                const bool strong = A.col[j] != i && v > 0 && v >= eps * m;
                // The place is free: head never passes j.
                col[head] = static_cast<Index>(A.col[j]);
                head += strong;
            }
            count[i] = static_cast<Index>(head - beg);
        }
    }
};

/// Parallel modified independent set (PMIS).
/**
 * Marks the points with either 'C' or 'F'. The result does not depend on the
 * number of threads.
 *
 * No two coarse points are connected, and a fine point depends on a coarse one.
 * The latter may be not so for the points nobody depends on, see below.
 *
 * \param S        Strength graph. The point i depends on the points in its list.
 * \param complete Let the points nobody depends on be coarse too. Otherwise they
 *                 are fine from the start, even when they do not depend on a
 *                 coarse point, or are not connected to anything.
 *
 * \sa H. De Sterck, U. M. Yang, J. J. Heys. Reducing complexity in parallel
 * algebraic multigrid preconditioners. SIAM J. Matrix Anal. Appl. 27 (2006),
 * 1019-1039.
 */
template <class Graph>
std::vector<char> pmis(const Graph &S, bool complete = false) {
    const ptrdiff_t n = S.size();

    // The points that influence more of the others come first. The ties are
    // resolved with a pseudorandom number, and then with the index.
    std::unique_ptr<uint64_t[]> weight(new uint64_t[n]);
    std::vector<char> cf(n), lost(n, 0);
    ptrdiff_t undecided = 0;

#pragma omp parallel
    {
        // The rows are divided between the threads once. Most of the neighbors
        // belong to the same thread, so only the rest need the atomic updates.
        std::vector<ptrdiff_t> remote, active;
        ptrdiff_t beg = n, end = 0;

#pragma omp for schedule(static)
        for(ptrdiff_t i = 0; i < n; ++i) {
            beg = std::min(beg, i);
            end = std::max(end, i + 1);
            weight[i] = 0;
        }

        for(ptrdiff_t i = beg; i < end; ++i) {
            for(ptrdiff_t j = S.row_begin(i), e = S.row_end(i); j < e; ++j) {
                const ptrdiff_t c = S.col[j];
                if (c >= beg && c < end)
                    weight[c] += UINT64_C(1) << 32;
                else
                    remote.push_back(c);
            }
        }

#pragma omp barrier
        for(ptrdiff_t c : remote) {
#pragma omp atomic
            weight[c] += UINT64_C(1) << 32;
        }
#pragma omp barrier

        for(ptrdiff_t i = beg; i < end; ++i) {
            uint64_t h = i;
            h = (h ^ (h >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
            h = (h ^ (h >> 27)) * UINT64_C(0x94d049bb133111eb);
            h = h ^ (h >> 31);

            cf[i] = complete || weight[i] ? 'U' : 'F';
            weight[i] |= h & UINT64_C(0xffffffff);
            if (cf[i] == 'U') active.push_back(i);
        }

        while(true) {
#pragma omp barrier
#pragma omp single
            undecided = 0;

#pragma omp atomic
            undecided += static_cast<ptrdiff_t>(active.size());
#pragma omp barrier
            if (!undecided) break;

            // The point is coarse when its weight is the largest one among the
            // undecided neighbors in both directions. Each edge is seen by its
            // source, which marks the loser.
            for(ptrdiff_t i : active) {
                const uint64_t w = weight[i];
                for(ptrdiff_t j = S.row_begin(i), e = S.row_end(i); j < e; ++j) {
                    const ptrdiff_t c = S.col[j];
                    if (cf[c] != 'U' || c == i) continue;

                    // The outcome is not predictable, so there is no branch.
                    const uint64_t v = weight[c];
                    const bool wins = (w > v) | ((w == v) & (i > c));
                    const ptrdiff_t loser = wins ? c : i;
                    raise_flag(lost[loser]);
                }
            }

#pragma omp barrier
            for(ptrdiff_t i : active)
                if (lost[i]) lost[i] = 0; else cf[i] = 'C';

            // The points that depend on the new coarse points become fine.
#pragma omp barrier
            for(ptrdiff_t i : active) {
                if (cf[i] == 'C') continue;
                for(ptrdiff_t j = S.row_begin(i), e = S.row_end(i); j < e; ++j)
                    if (cf[S.col[j]] == 'C') { lost[i] = 1; break; }
            }

#pragma omp barrier
            size_t left = 0;
            for(ptrdiff_t i : active) {
                if (cf[i] == 'C') continue;
                if (lost[i]) { cf[i] = 'F'; lost[i] = 0; } else active[left++] = i;
            }
            active.resize(left);
        }
    }

    return cf;
}

/// Improves the diagonal dominance of the fine-fine block.
/**
 * Moves the fine points with the largest ratio of the off-diagonal norms in
 * A_FF to the diagonal one to the coarse set.
 *
 * \param A        The matrix.
 * \param norm     Norms of its nonzeros.
 * \param n        The number of rows to process.
 * \param cf       The splitting for all columns of the matrix.
 * \param fraction The share of the fine points that may be moved.
 * \param max      Finds the maximum over the processes in place.
 * \param sum      Same for the sum of a vector.
 *
 * The ratios are compared with a finite resolution. The points with the same
 * ratio are either moved together or left alone, so that the result does not
 * depend on the number of threads or processes.
 *
 * \sa S. Dargaville, R. P. Smedley-Stevenson, P. N. Smith, C. C. Pain. Coarsening
 * and parallelism with reduction multigrids for hyperbolic Boltzmann transport.
 * arXiv:2408.08262 (2024).
 */
template <class Matrix, class Norm, class Max, class Sum>
void improve_dominance(const Matrix &A, const Norm &norm, ptrdiff_t n,
        std::vector<char> &cf, float fraction, const Max &max, const Sum &sum)
{
    typedef typename math::scalar_of<typename backend::value_type<Matrix>::type>::type Scalar;

    const int bins = 1000;

    std::vector<Scalar> ratio(n, 0);
    std::vector<ptrdiff_t> hist(bins + 1, 0);

#pragma omp parallel for
    for(ptrdiff_t i = 0; i < n; ++i) {
        if (cf[i] != 'F') continue;
        Scalar dia = 0, off = 0;
        for(ptrdiff_t j = A.ptr[i], e = A.ptr[i+1]; j < e; ++j) {
            if (A.col[j] == i) dia = norm[j];
            else if (cf[A.col[j]] == 'F') off += norm[j];
        }
        if (dia > 0) ratio[i] = off / dia;
    }

    Scalar largest = 0;
    for(ptrdiff_t i = 0; i < n; ++i) {
        if (cf[i] == 'F') ++hist[bins];
        largest = std::max(largest, ratio[i]);
    }

    max(largest);
    if (!(largest > 0)) return;

    auto bin = [&](Scalar r) { return std::min(bins - 1, static_cast<int>(r / largest * bins)); };

    for(ptrdiff_t i = 0; i < n; ++i)
        if (ratio[i] > 0) ++hist[bin(ratio[i])];

    // The last element holds the number of the fine points.
    sum(hist);

    double left = static_cast<double>(fraction) * hist[bins];
    int first = bins;
    while(first > 0 && hist[first - 1] <= left) left -= hist[--first];

#pragma omp parallel for
    for(ptrdiff_t i = 0; i < n; ++i)
        if (ratio[i] > 0 && bin(ratio[i]) >= first) cf[i] = 'C';
}

} // namespace detail
} // namespace coarsening
} // namespace amgcl

#endif
