#ifndef AMGCL_RELAXATION_DETAIL_TEMPORAL_BLOCKING_HPP
#define AMGCL_RELAXATION_DETAIL_TEMPORAL_BLOCKING_HPP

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
 * \file   amgcl/relaxation/detail/temporal_blocking.hpp
 * \brief  Several sparse matrix-vector products in a single pass over the matrix.
 */

#include <algorithm>
#include <cstddef>
#include <vector>

#ifdef _OPENMP
#  include <omp.h>
#endif

#include <amgcl/backend/interface.hpp>

namespace amgcl {
namespace relaxation {
namespace detail {

/// Order of operations for a sequence of sparse matrix-vector products.
/**
 * Let step k compute the i-th element of a vector from the elements j of the
 * result of the step k-1 such that a_ij is not zero. Instead of going through
 * all rows of the matrix at each step, a thread starts with the first rows,
 * and does the next step for a row as soon as its neighbors are ready. The rows
 * are then still in the cache.
 *
 * Each thread works with its own range of rows, which gets narrower with each
 * step because the neighbors in the other ranges are not available. What is left
 * between the ranges is computed after that. This is similar to the matrix power
 * kernels of
 *
 *    C. L. Alappat, J. Thies, G. Hager, H. Fehske, G. Wellein. Algebraic
 *    temporal blocking for sparse iterative solvers on multi-core CPUs, 2023,
 *    https://arxiv.org/abs/2309.02228,
 *
 * but keeps the order of the rows, so it only works when the bandwidth of the
 * matrix is small compared to the number of rows per thread.
 *
 * A step for a row is only made when the previous step is done for all rows
 * that are connected to it in either direction. So it is safe to have two
 * vectors and write the result of each step over the result of the step before
 * the previous one.
 */
class temporal_blocking {
    public:
        temporal_blocking() : n(0), nb(0), shift(0), nsteps(0), nt(1), ok(false) {}

        /**
         * \param A      The matrix.
         * \param steps  Number of steps.
         * \param rows   Number of rows to process at once. Is rounded up to a power of two.
         */
        template <class Matrix>
        temporal_blocking(const Matrix &A, int steps, ptrdiff_t rows)
            : n(backend::rows(A)), nb(0), shift(0), nsteps(steps), nt(max_threads()), ok(false)
        {
            while((ptrdiff_t(1) << shift) < rows) ++shift;
            nb = (n + (ptrdiff_t(1) << shift) - 1) >> shift;

            if (nsteps < 2 || nb < nt) return;

            find_neighbors(A);
            ok = split();
        }

        /// Number of rows in the matrix.
        size_t rows() const { return n; }

        /// Checks if the order may be used by the current number of threads.
        bool valid() const { return ok && nt == max_threads(); }

        /// Calls f(step, begin, end) for each of the steps and all ranges of rows.
        template <class F>
        void run(const F &f) const {
#pragma omp parallel
            {
#ifdef _OPENMP
                const int id = omp_get_thread_num();
                const int team = omp_get_num_threads();
#else
                const int id = 0;
                const int team = 1;
#endif
                if (team == nt) {
                    inner(id, f);
#pragma omp barrier
                    if (id + 1 < nt) {
                        for(int k = 0; k < nsteps; ++k)
                            apply(f, k, last(id, k), first(id + 1, k));
                    }
                } else if (id == 0) {
                    // The team is smaller than requested.
                    for(int k = 0; k < nsteps; ++k) apply(f, k, 0, nb);
                }
            }
        }

        size_t bytes() const {
            return sizeof(ptrdiff_t) * (lo.size() + hi.size() + beg.size() + end.size());
        }

    private:
        ptrdiff_t n, nb;
        int shift, nsteps, nt;
        bool ok;

        // Range of blocks connected to the given one.
        std::vector<ptrdiff_t> lo, hi;

        // Range of blocks that are processed by a thread on its own at each step.
        std::vector<ptrdiff_t> beg, end;

        static int max_threads() {
#ifdef _OPENMP
            return omp_get_max_threads();
#else
            return 1;
#endif
        }

        ptrdiff_t first(int id, int k) const { return beg[id * nsteps + k]; }
        ptrdiff_t last (int id, int k) const { return end[id * nsteps + k]; }

        template <class Matrix>
        void find_neighbors(const Matrix &A) {
            lo.resize(nb);
            hi.resize(nb);
            for(ptrdiff_t b = 0; b < nb; ++b) lo[b] = hi[b] = b;

#pragma omp parallel
            {
                std::vector<ptrdiff_t> l(lo), h(hi);

#pragma omp for
                for(ptrdiff_t b = 0; b < nb; ++b) {
                    ptrdiff_t previous = b;
                    for(ptrdiff_t i = b << shift, e = std::min(n, (b + 1) << shift); i < e; ++i) {
                        for(auto a = backend::row_begin(A, i); a; ++a) {
                            const ptrdiff_t c = static_cast<ptrdiff_t>(a.col()) >> shift;
                            if (c == previous) continue;
                            previous = c;

                            l[b] = std::min(l[b], c);
                            h[b] = std::max(h[b], c);
                            l[c] = std::min(l[c], b);
                            h[c] = std::max(h[c], b);
                        }
                    }
                }

#pragma omp critical
                for(ptrdiff_t b = 0; b < nb; ++b) {
                    lo[b] = std::min(lo[b], l[b]);
                    hi[b] = std::max(hi[b], h[b]);
                }
            }
        }

        // Returns false if the ranges of the threads are too narrow.
        bool split() {
            beg.resize(nt * nsteps);
            end.resize(nt * nsteps);

            for(int t = 0; t < nt; ++t) {
                ptrdiff_t b = nb * t / nt;
                ptrdiff_t e = nb * (t + 1) / nt;

                for(int k = 0; k < nsteps; ++k) {
                    if (k) {
                        const ptrdiff_t pb = b, pe = e;
                        for(ptrdiff_t i = pe; i-- > pb; )
                            if (lo[i] < pb) { b = i + 1; break; }
                        for(ptrdiff_t i = b; i < pe; ++i)
                            if (hi[i] >= pe) { e = i; break; }
                        if (b >= e) return false;
                    }
                    beg[t * nsteps + k] = b;
                    end[t * nsteps + k] = e;
                }
            }

            // The rows between the ranges of two threads should not depend on
            // what is computed between the ranges of the others.
            for(int t = 0; t + 1 < nt; ++t)
                for(int k = 1; k < nsteps; ++k)
                    for(ptrdiff_t i = last(t, k); i < first(t + 1, k); ++i)
                        if (lo[i] < first(t, k - 1) || hi[i] >= last(t + 1, k - 1)) return false;

            return true;
        }

        template <class F>
        void apply(const F &f, int k, ptrdiff_t b, ptrdiff_t e) const {
            for(; b < e; ++b) f(k, b << shift, std::min(n, (b + 1) << shift));
        }

        template <class F>
        void inner(int id, const F &f) const {
            std::vector<ptrdiff_t> done(nsteps);
            for(int k = 0; k < nsteps; ++k) done[k] = first(id, k);

            // The other steps are complete as soon as the first one is.
            while(done[0] < last(id, 0)) {
                apply(f, 0, done[0], done[0] + 1);
                ++done[0];

                for(int k = 1; k < nsteps; ++k) {
                    // The end of the range is only defined by the neighbors
                    // that are not available.
                    const bool complete = done[k-1] == last(id, k-1);
                    while(done[k] < last(id, k) && (complete || hi[done[k]] < done[k-1])) {
                        apply(f, k, done[k], done[k] + 1);
                        ++done[k];
                    }
                }
            }
        }
};

} // namespace detail
} // namespace relaxation
} // namespace amgcl

#endif
