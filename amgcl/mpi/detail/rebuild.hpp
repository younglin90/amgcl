#ifndef AMGCL_MPI_DETAIL_REBUILD_HPP
#define AMGCL_MPI_DETAIL_REBUILD_HPP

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
 * \file   amgcl/mpi/detail/rebuild.hpp
 * \author Denis Demidov <dennis.demidov@gmail.com>
 * \brief  Helpers for the distributed preconditioners that are able to rebuild themselves.
 */

#include <cstdint>

#include <amgcl/detail/rebuild.hpp>

namespace amgcl {
namespace mpi {

template <class Backend, class Coarsening, class Relaxation, class DirectSolver, class Repartition>
class amg;

template <class Precond, class IterativeSolver>
class make_solver;

namespace detail {

/// Hash of the local part of the distributed matrix pattern.
/**
 * The columns of the remote part should have the global numbers, so this should
 * be called before the matrix is moved to the backend.
 */
template <class Matrix>
std::uint64_t pattern_hash(const Matrix &A) {
    return amgcl::detail::pattern_hash(*A.local()) + amgcl::detail::pattern_hash(*A.remote(), 1);
}

} // namespace detail
} // namespace mpi

namespace detail {

template <class B, class C, class R, class D, class I>
struct rebuild_in_place< amgcl::mpi::amg<B, C, R, D, I> > {
    template <class Matrix, class Params>
    static bool apply(amgcl::mpi::amg<B, C, R, D, I> &P, const Matrix &A, const Params &bprm) {
        if (!P.prm.allow_rebuild) return false;
        P.rebuild(A, bprm);
        return true;
    }
};

template <class P, class S>
struct rebuild_in_place< amgcl::mpi::make_solver<P, S> > {
    template <class Matrix, class Params>
    static bool apply(amgcl::mpi::make_solver<P, S> &s, const Matrix &A, const Params &bprm) {
        return rebuild_in_place<P>::apply(s.precond(), A, bprm);
    }
};

} // namespace detail
} // namespace amgcl

#endif
