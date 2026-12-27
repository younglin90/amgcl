#ifndef AMGCL_RELAXATION_DETAIL_SPLITTING_HPP
#define AMGCL_RELAXATION_DETAIL_SPLITTING_HPP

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
 * \file   amgcl/relaxation/detail/splitting.hpp
 * \brief  Passes the C/F splitting from the coarsening to the relaxation.
 *
 * The coarsening may provide splitting(), which returns the pointer to the
 * vector of 'C' and 'F' marks found by the last call to transfer_operators().
 * The relaxation may provide set_splitting(cf, bprm), and copy_splitting(r,
 * bprm), which takes the splitting from another instance. The latter is used
 * by the hierarchy rebuild. Both parts are optional.
 */

#include <vector>

namespace amgcl {
namespace relaxation {
namespace detail {

template <class Coarsening>
auto get_splitting(const Coarsening &C, int) -> decltype(C.splitting()) {
    return C.splitting();
}

template <class Coarsening>
const std::vector<char>* get_splitting(const Coarsening&, long) {
    return nullptr;
}

template <class Relaxation, class Coarsening, class BackendParams>
auto set_splitting(Relaxation &relax, const Coarsening &C, const BackendParams &bprm, int)
    -> decltype(relax.set_splitting(get_splitting(C, 0), bprm), void())
{
    relax.set_splitting(get_splitting(C, 0), bprm);
}

template <class Relaxation, class Coarsening, class BackendParams>
void set_splitting(Relaxation&, const Coarsening&, const BackendParams&, long) {}

/// Gives the splitting found by the coarsening to the relaxation.
template <class Relaxation, class Coarsening, class BackendParams>
void set_splitting(Relaxation &relax, const Coarsening &C, const BackendParams &bprm) {
    set_splitting(relax, C, bprm, 0);
}

template <class Relaxation, class BackendParams>
auto copy_splitting(Relaxation &dst, const Relaxation &src, const BackendParams &bprm, int)
    -> decltype(dst.copy_splitting(src, bprm), void())
{
    dst.copy_splitting(src, bprm);
}

template <class Relaxation, class BackendParams>
void copy_splitting(Relaxation&, const Relaxation&, const BackendParams&, long) {}

/// Gives the splitting used by src to dst.
template <class Relaxation, class BackendParams>
void copy_splitting(Relaxation &dst, const Relaxation &src, const BackendParams &bprm) {
    copy_splitting(dst, src, bprm, 0);
}

} // namespace detail
} // namespace relaxation
} // namespace amgcl

#endif
