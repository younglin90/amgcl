#ifndef AMGCL_MPI_DETAIL_COLUMN_INDEX_HPP
#define AMGCL_MPI_DETAIL_COLUMN_INDEX_HPP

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
 * \file   amgcl/mpi/detail/column_index.hpp
 * \brief  Set of global column numbers with a fast lookup.
 */

#include <vector>
#include <algorithm>
#include <memory>
#include <stdexcept>
#include <cstddef>
#include <cstdint>

namespace amgcl {
namespace mpi {
namespace detail {

/// Set of the global column numbers with a fast lookup of their positions.
/**
 * Replaces sorting of all remote columns of a matrix (most of those are
 * duplicates) followed by an std::unordered_map lookup for each of the
 * nonzeros. This is an open addressing hash table with linear probing, so that
 * a lookup usually touches a single cache line.
 *
 * The columns are added with insert(); finalize() sorts them, after which the
 * position of a column in the sorted set may be found with find().
 */
class column_index {
    public:
        column_index() : mask(0) {}

        /// Add n columns.
        void insert(size_t n, const ptrdiff_t *c) {
            for(size_t i = 0; i < n; ++i)
                if (i == 0 || c[i] != c[i-1]) insert(c[i]);
        }

        /// Add n columns, skip those in the range [beg, end).
        void insert(size_t n, const ptrdiff_t *c, ptrdiff_t beg, ptrdiff_t end) {
            for(size_t i = 0; i < n; ++i)
                if ((c[i] < beg || c[i] >= end) && (i == 0 || c[i] != c[i-1]))
                    insert(c[i]);
        }

        void finalize() {
            std::sort(col.begin(), col.end());
            rehash(2 * col.size());
        }

        size_t size() const { return col.size(); }

        /// Sorted columns.
        const std::vector<ptrdiff_t>& columns() const { return col; }

        /// Position of the column, or -1 if it is not in the set.
        ptrdiff_t find(ptrdiff_t c) const {
            if (col.empty()) return -1;
            for(size_t i = hash(c) & mask; ; i = (i + 1) & mask) {
                if (slot[i].col == c) return slot[i].pos;
                if (slot[i].pos < 0) return -1;
            }
        }

        /// Position of the column. Throws if it is not in the set.
        ptrdiff_t at(ptrdiff_t c) const {
            const ptrdiff_t i = find(c);
            if (i < 0) throw std::out_of_range("Unknown remote column");
            return i;
        }

    private:
        struct entry {
            ptrdiff_t col, pos;
            entry() : col(-1), pos(-1) {}
        };

        std::vector<ptrdiff_t> col;
        std::vector<entry> slot;
        size_t mask;

        static size_t hash(ptrdiff_t c) {
            const uint64_t h = static_cast<uint64_t>(c) * UINT64_C(0x9e3779b97f4a7c15);
            return static_cast<size_t>(h ^ (h >> 32));
        }

        void insert(ptrdiff_t c) {
            if (2 * (col.size() + 1) > slot.size())
                rehash(4 * (col.size() + 1));

            if (put(c, col.size())) col.push_back(c);
        }

        bool put(ptrdiff_t c, ptrdiff_t pos) {
            size_t i = hash(c) & mask;
            for(; slot[i].pos >= 0; i = (i + 1) & mask)
                if (slot[i].col == c) return false;
            slot[i].col = c;
            slot[i].pos = pos;
            return true;
        }

        // Rebuild the table, so that there are at least n slots.
        void rehash(size_t n) {
            size_t m = 16;
            while(m < n) m *= 2;

            slot.assign(m, entry());
            mask = m - 1;

            for(size_t i = 0; i < col.size(); ++i) put(col[i], i);
        }
};

} // namespace detail
} // namespace mpi
} // namespace amgcl

#endif

