#ifndef AMGCL_COARSENING_DETAIL_MIS2_PRIORITY_HPP
#define AMGCL_COARSENING_DETAIL_MIS2_PRIORITY_HPP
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
 * \file   amgcl/coarsening/detail/mis2_priority.hpp
 * \brief  Priorities for the search of an independent set of distance two.
 */

#include <cstddef>
#include <cstdint>

namespace amgcl {
namespace coarsening {
namespace detail {

/// Priority of a variable: its state, 22 pseudorandom bits (splitmix64), and the variable index.
/**
 * The index makes the priorities unique. Variables that are out of the game have
 * zero priority. The priorities are the same as in backend::device_aggregates,
 * and so are the aggregates.
 */
struct mis2_priority {
    static const int      index_bits = 40;
    static const uint64_t undecided  = UINT64_C(1) << 62;
    static const uint64_t selected   = UINT64_C(2) << 62;

    static uint64_t get(ptrdiff_t i) {
        uint64_t h = static_cast<uint64_t>(i) + UINT64_C(0x9E3779B97F4A7C15);
        h = (h ^ (h >> 30)) * UINT64_C(0xBF58476D1CE4E5B9);
        h = (h ^ (h >> 27)) * UINT64_C(0x94D049BB133111EB);
        h = (h ^ (h >> 31));

        // Copies avoid references to the static members (C++11).
        const uint64_t state = undecided;
        const int      bits  = index_bits;

        return state | (h >> (64 - 62 + bits) << bits) | static_cast<uint64_t>(i);
    }
};

} // namespace detail
} // namespace coarsening
} // namespace amgcl

#endif
