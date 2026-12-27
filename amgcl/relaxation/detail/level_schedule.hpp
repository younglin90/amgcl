#ifndef AMGCL_RELAXATION_DETAIL_LEVEL_SCHEDULE_HPP
#define AMGCL_RELAXATION_DETAIL_LEVEL_SCHEDULE_HPP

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
 * \file   amgcl/relaxation/detail/level_schedule.hpp
 * \author Denis Demidov <dennis.demidov@gmail.com>
 * \brief  Level scheduling for triangular dependencies between matrix rows.
 */

#include <algorithm>
#include <cstddef>
#include <utility>
#include <vector>

#include <amgcl/backend/builtin.hpp>
#include <amgcl/util.hpp>

namespace amgcl {
namespace relaxation {
namespace detail {

/// Splits matrix rows into levels that should be processed one after another.
/**
 * Rows of the same level do not depend on each other. With lower = true the
 * i-th row depends on the rows j < i such that a_ij is in the sparsity pattern
 * of the matrix, with lower = false it depends on the rows j > i. A row is only
 * scanned up to the first column that does not belong to the triangle.
 *
 * If possible, the levels consist of blocks of consecutive rows. Rows of a
 * block may depend on each other, and should be processed in the natural order
 * (in the reverse one with lower = false). This is much better for data
 * locality than scattered rows, but only works for matrices like those on
 * structured grids. In the general case each of the blocks is a single row.
 */
class level_schedule {
    public:
        template <class Matrix>
        level_schedule(const Matrix &A, bool lower, int nthreads) {
            if (lower)
                init<true >(A, nthreads);
            else
                init<false>(A, nthreads);
        }

        /// Number of levels.
        ptrdiff_t size() const { return nlev; }

        /// Checks if the blocks consist of several rows.
        bool has_blocks() const { return !bounds.empty(); }

        /// The first row and the number of rows in the block at the given position.
        std::pair<ptrdiff_t, ptrdiff_t> operator[](ptrdiff_t pos) const {
            const ptrdiff_t b = order[pos];
            return bounds.empty() ?
                std::make_pair(b, ptrdiff_t(1)) :
                std::make_pair(bounds[b], bounds[b + 1] - bounds[b]);
        }

        /// Keep dependency blocks indivisible. Wide rows have more scatter
        /// work in ILU, so weight each block by the sum of its row costs.
        template<class Matrix>
        void balance(const Matrix &A) {
            costs.resize(order.size()+1);
            costs[0]=0;
            for(size_t j=0;j<order.size();++j) {
                auto block=(*this)[j];
                double cost=0;
                for(ptrdiff_t i=block.first;i<block.first+block.second;++i) {
                    double w=A.ptr[i+1]-A.ptr[i];
                    cost+=16+w*(4+w/4);
                }
                costs[j+1]=costs[j]+cost;
            }
        }

        /// Range of positions in the level that belong to the given task.
        std::pair<ptrdiff_t, ptrdiff_t> split(ptrdiff_t level, int task, int ntasks) const {
            const ptrdiff_t size  = start[level + 1] - start[level];
            if (!costs.empty() && size>=2*ntasks) {
                const auto a=start[level], b=start[level+1];
                auto cut=[&](int i)->ptrdiff_t {
                    if(!i) return a;
                    if(i==ntasks) return b;
                    const double w=costs[a]+(costs[b]-costs[a])*i/ntasks;
                    return std::lower_bound(costs.begin()+a,costs.begin()+b,w)-costs.begin();
                };
                return std::make_pair(cut(task),cut(task+1));
            }
            const ptrdiff_t chunk = (size + ntasks - 1) / ntasks;

            const ptrdiff_t beg = std::min(task * chunk, size);
            const ptrdiff_t end = std::min(beg + chunk, size);

            return std::make_pair(start[level] + beg, start[level] + end);
        }

        /// Checks if the levels may be processed in the reverse order as well.
        /**
         * The schedule is for the lower triangle of the matrix. In the reverse
         * order it works for the upper triangle when each of the rows only
         * depends on the rows of the following levels, or on the following rows
         * of the same block. This is so if the sparsity pattern is symmetric.
         */
        template <class Matrix>
        bool reversible(const Matrix &A) const {
            const ptrdiff_t n = backend::rows(A);

            // Levels and blocks of the rows
            backend::numa_vector<ptrdiff_t> level(n, false), block(n, false);
#pragma omp parallel for
            for(ptrdiff_t l = 0; l < nlev; ++l) {
                for(ptrdiff_t p = start[l]; p < start[l+1]; ++p) {
                    const ptrdiff_t b = order[p];
                    const ptrdiff_t e = bounds.empty() ? b + 1 : bounds[b + 1];
                    for(ptrdiff_t i = first(b); i < e; ++i) {
                        level[i] = l;
                        block[i] = b;
                    }
                }
            }

            ptrdiff_t bad = 0;
#pragma omp parallel for reduction(+:bad)
            for(ptrdiff_t i = 0; i < n; ++i) {
                for(ptrdiff_t j = A.ptr[i], e = A.ptr[i+1]; j < e; ++j) {
                    const ptrdiff_t c = A.col[j];
                    if (c > i && level[c] <= level[i] && block[c] != block[i]) ++bad;
                }
            }

            return !bad;
        }

        /// Checks if the levels are wide enough to be split between threads.
        /**
         * The work is in the units of a single multiply-add operation (about a
         * nanosecond).
         */
        bool pays_off(double total_work, int nthreads) const {
            // Synchronization after each of the levels
            const double sync = 200.0 * nthreads;
            return nthreads > 1 && total_work > sync * nlev;
        }

    private:
        ptrdiff_t nlev;
        std::vector<double> costs;
        std::vector<ptrdiff_t> bounds; // where the blocks start, empty for single rows
        std::vector<ptrdiff_t> order;  // blocks ordered by levels
        std::vector<ptrdiff_t> start;  // where each of the levels starts in order

        template <bool lower, class Matrix>
        void init(const Matrix &A, int nthreads) {
            const ptrdiff_t n = backend::rows(A);

            // Levels of the rows, and then of the blocks.
            std::vector<ptrdiff_t> level(n);

            // Use the blocks if these are large enough, and there are enough of
            // these in an average level. The attempt stops as soon as it is
            // clear that there are not.
            find_blocks<lower>(n, A.ptr, A.col);

            ptrdiff_t nb = bounds.empty() ? n : bounds.size() - 1;
            const ptrdiff_t max_levels = nb / (4 * nthreads);

            if (bounds.empty() || !find_levels<lower>(nb, A.ptr, A.col, max_levels, level)) {
                bounds.clear();
                nb = n;
                find_levels<lower>(nb, A.ptr, A.col, n, level);
            }

            // Position of the next block of each of the levels goes to
            // start[level+1].
            start.resize(nlev + 2, 0);
            for(ptrdiff_t b = 0; b < nb; ++b) ++start[level[first(b)] + 2];
            for(ptrdiff_t l = 2; l < nlev + 2; ++l) start[l] += start[l-1];

            order.resize(nb);
            for(ptrdiff_t b = 0; b < nb; ++b) order[start[level[first(b)] + 1]++] = b;

            start.pop_back();
        }

        ptrdiff_t first(ptrdiff_t b) const { return bounds.empty() ? b : bounds[b]; }

        // Consecutive rows that depend on each other form a chain (a line of a
        // structured grid). Splits these into blocks of similar size. A block
        // should not cross the end of a chain, since it would then depend on
        // the previous block, and there would be nothing to parallelize. Leaves
        // the bounds empty if the chains are too short.
        template <bool lower, class Ptr, class Col>
        void find_blocks(ptrdiff_t n, const Ptr &ptr, const Col &col) {
            static const ptrdiff_t max_size = 32;

            static const ptrdiff_t min_size = 8;

            // Does the row start a new chain?
            std::vector<char> head(n + 1, 1);
            ptrdiff_t chains = n;

#pragma omp parallel for reduction(-:chains)
            for(ptrdiff_t i = 0; i < n; ++i) {
                const ptrdiff_t next = lower ? i - 1 : i + 1;
                for(ptrdiff_t j = ptr[i], e = ptr[i+1]; j < e; ++j) {
                    const ptrdiff_t c = col[j];
                    if (lower ? c >= i : c <= i) break;
                    if (c == next) {
                        head[lower ? i : i + 1] = 0;
                        --chains;
                        break;
                    }
                }
            }

            if (min_size * chains > n) return;

            bounds.reserve(n / max_size + chains + 1);
            bounds.push_back(0);

            for(ptrdiff_t beg = 0; beg < n; ) {
                ptrdiff_t end = beg + 1;
                while(!head[end]) ++end;

                const ptrdiff_t size   = end - beg;
                const ptrdiff_t blocks = (size + max_size - 1) / max_size;
                for(ptrdiff_t k = 1; k <= blocks; ++k)
                    bounds.push_back(beg + size * k / blocks);

                beg = end;
            }
        }

        // Returns false if there are more than max_levels levels.
        template <bool lower, class Ptr, class Col>
        bool find_levels(ptrdiff_t nb, const Ptr &ptr, const Col &col,
                ptrdiff_t max_levels, std::vector<ptrdiff_t> &level)
        {
            nlev = 0;

            for(ptrdiff_t k = 0; k < nb; ++k) {
                const ptrdiff_t b   = lower ? k : nb - 1 - k;
                const ptrdiff_t beg = first(b);
                const ptrdiff_t end = bounds.empty() ? b + 1 : bounds[b + 1];

                ptrdiff_t l = 0;

                for(ptrdiff_t i = beg; i < end; ++i) {
                    for(ptrdiff_t j = ptr[i], e = ptr[i+1]; j < e; ++j) {
                        const ptrdiff_t c = col[j];
                        if (lower ? c >= i : c <= i) break;
                        if (lower ? c < beg : c >= end)
                            l = std::max(l, level[c] + 1);
                    }
                }

                std::fill(level.begin() + beg, level.begin() + end, l);
                nlev = std::max(nlev, l + 1);

                if (nlev > max_levels) return false;
            }

            return true;
        }
};

} // namespace detail
} // namespace relaxation
} // namespace amgcl

#endif
