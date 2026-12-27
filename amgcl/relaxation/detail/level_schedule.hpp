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

#include <amgcl/backend/interface.hpp>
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
 * block may depend on each other, and are listed in the order they should be
 * processed in. This is much better for data locality than scattered rows, but
 * only works for matrices like those on structured grids. In the general case
 * the size of a block is one.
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

        /// Number of consecutive rows that are kept together.
        ptrdiff_t block_size() const { return block; }

        /// The row at the given position.
        ptrdiff_t operator[](ptrdiff_t pos) const { return order[pos]; }

        /// The first row and the size of the block at the given position.
        std::pair<ptrdiff_t, ptrdiff_t> block_at(ptrdiff_t pos) const {
            const ptrdiff_t n   = order.size();
            const ptrdiff_t beg = order[pos] / block * block;
            return std::make_pair(beg, std::min(block, n - beg));
        }

        /// Range of positions in the level that belong to the given task.
        std::pair<ptrdiff_t, ptrdiff_t> split(ptrdiff_t level, int task, int ntasks) const {
            const ptrdiff_t size  = start[level + 1] - start[level];
            const ptrdiff_t chunk = (size + ntasks * block - 1) / (ntasks * block) * block;

            const ptrdiff_t beg = std::min(task * chunk, size);
            const ptrdiff_t end = std::min(beg + chunk, size);

            return std::make_pair(start[level] + beg, start[level] + end);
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
        ptrdiff_t nlev, block;
        std::vector<ptrdiff_t> order; // rows ordered by levels
        std::vector<ptrdiff_t> start; // where each of the levels starts in order

        template <bool lower, class Matrix>
        void init(const Matrix &A, int nthreads) {
            const ptrdiff_t n = backend::rows(A);
            std::vector<ptrdiff_t> level;

            // Use the blocks if there are enough of these in an average level.
            // The attempt stops as soon as it is clear that there are not.
            block = 32;
            const ptrdiff_t max_levels = n / (4 * block * nthreads);

            if (!max_levels || !find_levels<lower, 32>(n, A.ptr, A.col, max_levels, level)) {
                block = 1;
                find_levels<lower, 1>(n, A.ptr, A.col, n, level);
            }

            // Position of the next block of each of the levels goes to
            // start[level+1].
            const ptrdiff_t nb = level.size();

            start.resize(nlev + 2, 0);
            for(ptrdiff_t b = 0; b < nb; ++b)
                start[level[b] + 2] += std::min(n, (b + 1) * block) - b * block;
            for(ptrdiff_t l = 2; l < nlev + 2; ++l) start[l] += start[l-1];

            order.resize(n);
            for(ptrdiff_t b = 0; b < nb; ++b) {
                const ptrdiff_t beg = b * block;
                const ptrdiff_t end = std::min(n, beg + block);

                ptrdiff_t &pos = start[level[b] + 1];
                if (lower)
                    for(ptrdiff_t i = beg; i < end; ++i) order[pos++] = i;
                else
                    for(ptrdiff_t i = end; i-- > beg; ) order[pos++] = i;
            }

            start.pop_back();
        }

        // Returns false if there are more than max_levels levels.
        template <bool lower, int block_size, class Ptr, class Col>
        bool find_levels(ptrdiff_t n, const Ptr &ptr, const Col &col,
                ptrdiff_t max_levels, std::vector<ptrdiff_t> &level)
        {
            const ptrdiff_t nb = (n + block_size - 1) / block_size;

            nlev = 0;
            level.resize(nb);

            for(ptrdiff_t k = 0; k < nb; ++k) {
                const ptrdiff_t b   = lower ? k : nb - 1 - k;
                const ptrdiff_t beg = b * block_size;
                const ptrdiff_t end = std::min(n, beg + block_size);

                ptrdiff_t l = 0;

                for(ptrdiff_t i = beg; i < end; ++i) {
                    for(ptrdiff_t j = ptr[i], e = ptr[i+1]; j < e; ++j) {
                        const ptrdiff_t c = col[j];
                        if (lower ? c >= i : c <= i) break;
                        if (lower ? c < beg : c >= end)
                            l = std::max(l, level[c / block_size] + 1);
                    }
                }

                level[b] = l;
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
