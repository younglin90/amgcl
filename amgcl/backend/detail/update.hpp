#ifndef AMGCL_BACKEND_DETAIL_UPDATE_HPP
#define AMGCL_BACKEND_DETAIL_UPDATE_HPP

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
 * \file   amgcl/backend/detail/update.hpp
 * \brief  Reuse of the backend matrices and vectors when only the values change.
 *
 * A backend may provide
 * \code
 * static bool update_matrix(matrix &M, const Matrix &A, const params &prm);
 * static bool update_vector(vector &v, const Vector &x, const params &prm);
 * \endcode
 * which overwrite the values without allocating the memory again, or return
 * false when that is not possible or not wanted.
 */

#include <cstddef>
#include <cstdint>
#include <memory>

#include <amgcl/backend/interface.hpp>

namespace amgcl {
namespace backend {
namespace detail {

template <class Params>
auto reuse_pattern(const Params &prm, int) -> decltype(static_cast<bool>(prm.reuse_pattern)) {
    return prm.reuse_pattern;
}

template <class Params>
bool reuse_pattern(const Params&, long) { return false; }

/// Did the user ask to keep the memory of the matrices with the same nonzero pattern?
template <class Params>
bool reuse_pattern(const Params &prm) { return reuse_pattern(prm, 0); }

template <class Backend, class T, class S, class Params>
auto update_matrix(T &M, const S &A, const Params &prm, int)
    -> decltype(static_cast<bool>(Backend::update_matrix(M, A, prm)))
{
    return Backend::update_matrix(M, A, prm);
}

template <class Backend, class T, class S, class Params>
bool update_matrix(T&, const S&, const Params&, long) { return false; }

template <class Backend, class T, class S, class Params>
auto update_vector(T &v, const S &x, const Params &prm, int)
    -> decltype(static_cast<bool>(Backend::update_vector(v, x, prm)))
{
    return Backend::update_vector(v, x, prm);
}

template <class Backend, class T, class S, class Params>
bool update_vector(T&, const S&, const Params&, long) { return false; }

/// Overwrites the values of M if possible. M is left alone when it is shared.
template <class Backend, class Matrix, class Source, class Params>
bool update_in_place(const std::shared_ptr<Matrix> &M, const Source &A, const Params &prm) {
    return M.use_count() == 1 &&
        (update_matrix<Backend>(*M, A, prm, 0) || backend::update_values(*M, A));
}

/// Same as M = Backend::copy_matrix(A, prm), but uses the memory of M when possible.
/** M is left alone when it is shared with someone else. */
template <class Backend, class Matrix, class Source, class Params>
void assign_matrix(std::shared_ptr<Matrix> &M, std::shared_ptr<Source> A, const Params &prm) {
    if (!update_in_place<Backend>(M, *A, prm))
        M = Backend::copy_matrix(std::move(A), prm);
}

/// Same as v = Backend::copy_vector(x, prm), but uses the memory of v when possible.
template <class Backend, class Vector, class Source, class Params>
void assign_vector(std::shared_ptr<Vector> &v, std::shared_ptr<Source> x, const Params &prm) {
    if (!v || v.use_count() > 1 || !update_vector<Backend>(*v, *x, prm, 0))
        v = Backend::copy_vector(x, prm);
}

// A direct solver may provide bool update(A) for the matrices in the host memory.
template <class Solver, class Matrix>
auto update_solver(Solver &S, const Matrix &A, int) -> decltype(static_cast<bool>(S.update(A))) {
    return S.update(A);
}

template <class Solver, class Matrix>
auto update_solver(Solver &S, const Matrix &A, int) -> decltype(static_cast<bool>(S.update(*A.to_host()))) {
    return S.update(*A.to_host());
}

template <class Solver, class Matrix>
bool update_solver(Solver&, const Matrix&, long) { return false; }

/// Hash of the nonzero pattern, depends on the order of the nonzeros in a row.
/** Is never equal to zero. \sa amgcl::detail::pattern_hash */
template <class Matrix>
std::uint64_t ordered_pattern(const Matrix &A) {
    struct mix {
        static std::uint64_t apply(std::uint64_t x) {
            x = (x ^ (x >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
            x = (x ^ (x >> 27)) * UINT64_C(0x94d049bb133111eb);
            return x ^ (x >> 31);
        }
    };

    const std::ptrdiff_t n = A.nrows;
    std::uint64_t h = 0;

#pragma omp parallel for reduction(+:h)
    for(std::ptrdiff_t i = 0; i < n; ++i) {
        std::uint64_t s = mix::apply(static_cast<std::uint64_t>(i) + UINT64_C(0x9e3779b97f4a7c15));
        for(std::ptrdiff_t j = A.ptr[i], e = A.ptr[i+1]; j < e; ++j) {
            s = (s ^ static_cast<std::uint64_t>(A.col[j])) * UINT64_C(0x9ddfea08eb382d69);
            s ^= s >> 32;
        }
        h += mix::apply(s);
    }

    h = mix::apply(h ^ mix::apply(static_cast<std::uint64_t>(n)));
    return h ? h : 1;
}

} // namespace detail
} // namespace backend
} // namespace amgcl

#endif
