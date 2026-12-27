#ifndef AMGCL_DETAIL_REBUILD_HPP
#define AMGCL_DETAIL_REBUILD_HPP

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
 * \file   amgcl/detail/rebuild.hpp
 * \author Denis Demidov <dennis.demidov@gmail.com>
 * \brief  Helpers for the composite preconditioners that are able to rebuild themselves.
 */

#include <cstddef>
#include <cstdint>
#include <memory>

namespace amgcl {

template <class Backend, template <class> class Coarsening, template <class> class Relax>
class amg;

template <class Precond, class IterativeSolver>
class make_solver;

namespace detail {

/// Updates a preconditioner in place for a new matrix, if that is possible.
/**
 * apply() returns false and leaves the preconditioner intact otherwise. The
 * caller should create a new preconditioner in this case.
 *
 * Any class may support this by providing a member function
 * \code
 * template <class Matrix>
 * bool try_rebuild(const Matrix &A, const backend_params &bprm);
 * \endcode
 */
template <class Precond>
struct rebuild_in_place {
    template <class Matrix, class Params>
    static bool apply(Precond &P, const Matrix &A, const Params &bprm) {
        return call(P, A, bprm, 0);
    }

    private:
        template <class T, class Matrix, class Params>
        static auto call(T &P, const Matrix &A, const Params &bprm, int)
            -> decltype(static_cast<bool>(P.try_rebuild(A, bprm)))
        {
            return P.try_rebuild(A, bprm);
        }

        template <class T, class Matrix, class Params>
        static bool call(T&, const Matrix&, const Params&, long) {
            return false;
        }
};

// The transfer operators are only available with allow_rebuild.
template <class B, template <class> class C, template <class> class R>
struct rebuild_in_place< amgcl::amg<B, C, R> > {
    template <class Matrix, class Params>
    static bool apply(amgcl::amg<B, C, R> &P, const Matrix &A, const Params &bprm) {
        if (!P.prm.allow_rebuild) return false;
        P.rebuild(A, bprm);
        return true;
    }
};

// The iterative solver does not depend on the matrix.
template <class P, class S>
struct rebuild_in_place< amgcl::make_solver<P, S> > {
    template <class Matrix, class Params>
    static bool apply(amgcl::make_solver<P, S> &s, const Matrix &A, const Params &bprm) {
        return rebuild_in_place<P>::apply(s.precond(), A, bprm);
    }
};

/// Updates the preconditioner in place, or replaces it with the result of create().
/**
 * The preconditioner is also replaced when it is shared with a copy of its
 * owner, since the copy should not change.
 */
template <class Precond, class Matrix, class Params, class Create>
void rebuild_or_create(std::shared_ptr<Precond> &P, const Matrix &A, const Params &bprm, Create &&create) {
    if (P.use_count() > 1 || !rebuild_in_place<Precond>::apply(*P, A, bprm))
        P = create();
}

/// Hash of the nonzero pattern of a matrix in the CRS format.
/**
 * Does not depend on the order of the nonzeros in a row or on the number of
 * threads. The salt allows to tell the matrices with equal patterns apart.
 */
template <class Matrix>
std::uint64_t pattern_hash(const Matrix &A, std::uint64_t salt = 0) {
    struct mix {
        static std::uint64_t apply(std::uint64_t x) {
            x += UINT64_C(0x9e3779b97f4a7c15);
            x = (x ^ (x >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
            x = (x ^ (x >> 27)) * UINT64_C(0x94d049bb133111eb);
            return x ^ (x >> 31);
        }
    };

    const std::ptrdiff_t n = A.nrows;
    std::uint64_t h = 0;

#pragma omp parallel for reduction(+:h)
    for(std::ptrdiff_t i = 0; i < n; ++i) {
        const std::uint64_t row = mix::apply(salt + static_cast<std::uint64_t>(i));
        std::uint64_t s = 0;
        for(std::ptrdiff_t j = A.ptr[i], e = A.ptr[i+1]; j < e; ++j)
            s += mix::apply(row ^ static_cast<std::uint64_t>(A.col[j]));
        h += s;
    }

    return mix::apply(h ^ mix::apply(static_cast<std::uint64_t>(n)));
}

} // namespace detail
} // namespace amgcl

#endif
