#ifndef AMGCL_RELAXATION_DETAIL_INTERLEAVED_ROWS_HPP
#define AMGCL_RELAXATION_DETAIL_INTERLEAVED_ROWS_HPP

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
 * \file   amgcl/relaxation/detail/interleaved_rows.hpp
 * \brief  Storage for level-scheduled triangular solvers that allows to process
 *         several independent rows at once.
 */

#include <algorithm>
#include <cstddef>
#include <limits>
#include <tuple>
#include <type_traits>
#include <vector>

#include <amgcl/backend/builtin.hpp>
#include <amgcl/relaxation/detail/level_schedule.hpp>

// Asks for a vectorized loop. GCC would otherwise unroll the short loops over the
// lanes, and Clang does without that.
#if defined(__GNUC__) && !defined(__clang__) && defined(_OPENMP) && _OPENMP >= 201307
#  define AMGCL_SIMD_LOOP _Pragma("omp simd")
#else
#  define AMGCL_SIMD_LOOP
#endif

namespace amgcl {
namespace relaxation {
namespace detail {

/// The number of rows that are processed together.
/**
 * This is the length of the innermost loops, which are simple enough for a
 * compiler to vectorize. The rows also do not have to wait for each other, as
 * they do in the natural order, so there is a gain without that as well.
 */
template <class T>
struct simd_lanes {
    static const int value = std::is_floating_point<T>::value ? 8 : 1;
};

/// Rows of a level schedule that belong to a single task.
/**
 * A level consists of blocks of consecutive rows, and the blocks do not depend
 * on each other (see level_schedule). The blocks are joined into groups, so
 * that the first rows of the blocks may be processed together, followed by the
 * second ones, and so on. Each of these is a step of the group.
 *
 * The blocks go to the lanes of a group. The number of lanes is either
 * max_lanes or one. In the former case some of the lanes may be left without a
 * block. These repeat the first one, which does not change the result.
 */
template <class Index, int max_lanes>
class interleaved_rows {
    public:
        struct group {
            ptrdiff_t step;  // Number of steps in the preceding groups.
            ptrdiff_t slot;  // Number of rows there, including repeated ones.
            ptrdiff_t lane;  // Number of lanes there.
            int steps, lanes;
        };

        /**
         * The matrix rows of the similar size are put together, unless they are
         * in the blocks already. size(i) returns the size of the i-th row.
         */
        template <class RowSize>
        interleaved_rows(const level_schedule &levels, int task, int ntasks, RowSize &&size) {
            struct block {
                ptrdiff_t beg, rows, size;

                bool operator<(const block &b) const {
                    return size < b.size || (size == b.size && beg < b.beg);
                }
            };

            const bool scattered = levels.block_size() == 1;

            std::vector<group> grp;
            std::vector<Index> fst;
            std::vector<block> blk;

            group g = {0, 0, 0, 0, 0};

            level.reserve(levels.size() + 1);
            level.push_back(0);

            for(ptrdiff_t lev = 0; lev < levels.size(); ++lev) {
                ptrdiff_t pos, end;
                std::tie(pos, end) = levels.split(lev, task, ntasks);

                blk.clear();
                while(pos < end) {
                    block b;
                    std::tie(b.beg, b.rows) = levels.block_at(pos);
                    b.size = scattered ? static_cast<ptrdiff_t>(size(b.beg)) : 0;
                    blk.push_back(b);
                    pos += b.rows;
                }

                if (scattered && max_lanes > 1) std::sort(blk.begin(), blk.end());

                for(size_t i = 0, n = blk.size(); i < n; ) {
                    // The last block of a matrix may have less rows
                    size_t m = 1;
                    while(m < max_lanes && i + m < n && blk[i + m].rows == blk[i].rows) ++m;

                    // Two rows are not worth a full set of lanes.
                    if (4 * m <= max_lanes) m = 1;

                    g.steps = blk[i].rows;
                    g.lanes = m > 1 ? max_lanes : 1;

                    grp.push_back(g);
                    for(size_t k = 0; k < static_cast<size_t>(g.lanes); ++k)
                        fst.push_back(blk[k < m ? i + k : i].beg);

                    g.step += g.steps;
                    g.slot += g.steps * g.lanes;
                    g.lane += g.lanes;

                    i += m;
                }

                level.push_back(grp.size());
            }

            nsteps = g.step;
            nslots = g.slot;

            groups.assign(grp.begin(), grp.end());
            first .assign(fst.begin(), fst.end());
        }

        /// Calls f(g, first) for the groups of the level.
        /**
         * The row of the k-th lane at the s-th step is first[k] + s.
         */
        template <class F>
        void for_each(ptrdiff_t lev, F &&f) const {
            for(ptrdiff_t i = level[lev], e = level[lev + 1]; i < e; ++i)
                f(groups[i], first.data() + groups[i].lane);
        }

        ptrdiff_t levels() const { return level.size() - 1; }
        ptrdiff_t steps()  const { return nsteps; }
        ptrdiff_t slots()  const { return nslots; }

        size_t bytes() const {
            return
                sizeof(level[0])  * level.size()  +
                sizeof(groups[0]) * groups.size() +
                sizeof(first[0])  * first.size();
        }

    private:
        ptrdiff_t nsteps, nslots;

        std::vector<ptrdiff_t> level;
        std::vector<group>     groups;
        std::vector<Index>     first;
};

/// Nonzeros of the interleaved rows.
/**
 * The columns and the values of a step take ptr[step] to ptr[step+1]. The first
 * nonzeros of each of the lanes are followed by the second ones, and so on. The
 * shorter rows are padded with zeros.
 */
template <class Value, class Index>
struct interleaved_values {
    backend::numa_vector<ptrdiff_t> ptr;
    backend::numa_vector<Index>     col;
    backend::numa_vector<Value>     val;

    template <int max_lanes, class Matrix>
    interleaved_values(const interleaved_rows<Index, max_lanes> &rows, const Matrix &A) {
        typedef typename interleaved_rows<Index, max_lanes>::group group;

        ptr.resize(rows.steps() + 1, false);
        ptrdiff_t *p = ptr.data();
        ptrdiff_t head = 0;

        for(ptrdiff_t lev = 0; lev < rows.levels(); ++lev) {
            rows.for_each(lev, [&](const group &g, const Index *first) {
                for(int s = 0; s < g.steps; ++s) {
                    ptrdiff_t width = 0;
                    for(int k = 0; k < g.lanes; ++k) {
                        const ptrdiff_t i = static_cast<ptrdiff_t>(first[k]) + s;
                        width = std::max<ptrdiff_t>(width, A.ptr[i+1] - A.ptr[i]);
                    }
                    p[g.step + s] = head;
                    head += width * g.lanes;
                }
            });
        }
        p[rows.steps()] = head;

        col.resize(head, false);
        val.resize(head, false);
        Index *c = col.data();
        Value *v = val.data();

        for(ptrdiff_t lev = 0; lev < rows.levels(); ++lev) {
            rows.for_each(lev, [&](const group &g, const Index *first) {
                for(int s = 0; s < g.steps; ++s) {
                    const ptrdiff_t end = p[g.step + s + 1];
                    for(int k = 0; k < g.lanes; ++k) {
                        const ptrdiff_t i = static_cast<ptrdiff_t>(first[k]) + s;
                        ptrdiff_t h = p[g.step + s] + k;
                        for(ptrdiff_t j = A.ptr[i], e = A.ptr[i+1]; j < e; ++j, h += g.lanes) {
                            c[h] = A.col[j];
                            v[h] = A.val[j];
                        }
                        for(; h < end; h += g.lanes) {
                            c[h] = i;
                            v[h] = math::zero<Value>();
                        }
                    }
                }
            });
        }
    }

    size_t bytes() const {
        return backend::bytes(ptr) + backend::bytes(col) + backend::bytes(val);
    }
};

/// Copies values of the interleaved rows.
template <class Value, class Index, int max_lanes, class Vector>
void interleave(const interleaved_rows<Index, max_lanes> &rows,
        const Vector &x, backend::numa_vector<Value> &y)
{
    typedef typename interleaved_rows<Index, max_lanes>::group group;

    y.resize(rows.slots(), false);
    Value *p = y.data();

    for(ptrdiff_t lev = 0; lev < rows.levels(); ++lev) {
        rows.for_each(lev, [&](const group &g, const Index *first) {
            for(int s = 0; s < g.steps; ++s)
                for(int k = 0; k < g.lanes; ++k)
                    p[g.slot + s * g.lanes + k] = x[static_cast<ptrdiff_t>(first[k]) + s];
        });
    }
}

} // namespace detail
} // namespace relaxation
} // namespace amgcl

#endif
