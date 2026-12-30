#ifndef AMGCL_DETAIL_PMASK_HPP
#define AMGCL_DETAIL_PMASK_HPP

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
 * \file   amgcl/detail/pmask.hpp
 * \brief  Runtime parameters that select the pressure unknowns.
 */

#ifndef AMGCL_NO_BOOST

#include <algorithm>
#include <cstdlib>
#include <string>
#include <vector>

#include <boost/property_tree/ptree.hpp>

#include <amgcl/util.hpp>

namespace amgcl {
namespace detail {

/// Reads pmask_size with either pmask_pattern, or pmask (a pointer to char).
/**
 * The patterns are:
 *  - "%b:m": each m-th unknown, starting from the unknown b;
 *  - "<n":   the unknowns before n;
 *  - ">n":   the unknown n and everything after it.
 */
inline std::vector<char> read_pmask(const boost::property_tree::ptree &p) {
    std::vector<char> pmask;
    const size_t n = p.get("pmask_size", static_cast<size_t>(0));

    precondition(n > 0, "Error in the parameters of a coupled preconditioner: pmask_size is not set");

    if (p.count("pmask_pattern")) {
        pmask.resize(n, 0);

        const std::string pattern = p.get("pmask_pattern", std::string());
        const char *c = pattern.c_str();
        size_t beg = 0, end = n, step = 1;
        switch (*c) {
            case '%':
                beg = std::strtoull(c + 1, const_cast<char**>(&c), 10);
                precondition(*c == ':', "Wrong value of pmask_pattern");
                step = std::strtoull(c + 1, 0, 10);
                precondition(step > 0, "Wrong value of pmask_pattern");
                break;
            case '<':
                end = std::min<size_t>(n, std::strtoull(c + 1, 0, 10));
                break;
            case '>':
                beg = std::strtoull(c + 1, 0, 10);
                break;
            default:
                precondition(false, "Unknown pattern in pmask_pattern");
        }
        for(size_t i = beg; i < end; i += step) pmask[i] = 1;
    } else if (p.count("pmask")) {
        void *pm = 0;
        pm = p.get("pmask", pm);
        pmask.assign(static_cast<char*>(pm), static_cast<char*>(pm) + n);
    } else {
        precondition(false,
                "Error in the parameters of a coupled preconditioner: "
                "neither pmask_pattern, nor pmask is set"
                );
    }

    return pmask;
}

} // namespace detail
} // namespace amgcl

#endif
#endif
