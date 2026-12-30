#ifndef AMGCL_BACKEND_DETAIL_SETUP_HPP
#define AMGCL_BACKEND_DETAIL_SETUP_HPP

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
 * \file   amgcl/backend/detail/setup.hpp
 * \brief  Customization points for the construction of the AMG hierarchy.
 *
 * The hierarchy is built in the host memory by default. A backend may override
 * the templates below in order to do that elsewhere, see
 * amgcl/backend/device_setup.hpp.
 */

#include <memory>
#include <tuple>
#include <type_traits>

#include <amgcl/backend/builtin.hpp>
#include <amgcl/backend/detail/update.hpp>

namespace amgcl {
namespace backend {

/// Types used during the setup for the given backend.
template <class Backend, class Enable = void>
struct setup_traits {
    /// The matrix the hierarchy is built from.
    typedef typename builtin<
        typename Backend::value_type,
        typename Backend::col_type,
        typename Backend::ptr_type
        >::matrix matrix;

    /// The backend the coarsening and the relaxation are instantiated with.
    typedef Backend solve_backend;

    /// Set when Backend::copy_matrix() does not copy the data.
    static const bool shares_matrices = std::is_same<typename Backend::matrix, matrix>::value;
};

namespace detail {

template <class Source>
struct update_source {
    static const Source& get(const Source &M) { return M; }

    template <class Matrix>
    static std::shared_ptr<Matrix> pointer(const Source &M) { return std::make_shared<Matrix>(M); }
};

template <class Source>
struct update_source< std::shared_ptr<Source> > {
    static const Source& get(const std::shared_ptr<Source> &M) { return *M; }

    template <class Matrix>
    static std::shared_ptr<Source> pointer(const std::shared_ptr<Source> &M) { return M; }
};

} // namespace detail

/// Copies the matrix M to the backend, and uses the memory of A for that if possible.
/**
 * A is the result of the previous call, or an empty pointer. The matrix is
 * updated in place when only its values have changed and nobody else has a
 * pointer to it. Otherwise A is set to a new matrix.
 *
 * M is any matrix that is accepted by the solvers, or a shared pointer to a
 * matrix that is accepted by Backend::copy_matrix(). The nonzeros of M are
 * copied in the order they have in its rows.
 */
template <class Backend, class Source>
void update_matrix(std::shared_ptr<typename Backend::matrix> &A, const Source &M,
        const typename Backend::params &prm = typename Backend::params())
{
    typedef detail::update_source<Source> source;
    if (A.use_count() == 1 && update_values(*A, source::get(M))) return;

    // The other backends only do that when told to.
    if (!detail::reuse_pattern(prm)) A.reset();

    auto H = source::template pointer<typename setup_traits<Backend>::matrix>(M);
    if (A.use_count() == 1 && detail::update_matrix<Backend>(*A, *H, prm, 0)) return;

    A.reset();
    A = Backend::copy_matrix(H, prm);
}

/// Keeps the matrix the hierarchy is built from, and uses its memory for the next one.
/** By default, the matrix is created each time. */
template <class Matrix>
struct setup_matrix {
    template <class Ops, class Source, class Stored>
    std::shared_ptr<Matrix> get(const Source &A, const Stored&) { return Ops::create_matrix(A); }

    template <class Stored>
    size_t bytes(const Stored&) const { return 0; }
};

template <class V, class C, class P>
struct setup_matrix< crs<V, C, P> > {
    typedef crs<V, C, P> Matrix;

    std::shared_ptr<Matrix> M;

    setup_matrix() {}

    // The copies do not share the memory.
    setup_matrix(const setup_matrix&) {}

    setup_matrix& operator=(const setup_matrix&) {
        M.reset();
        return *this;
    }

    // The matrix of the finest level may be the same as the one here.
    template <class Ops, class Source, class Stored>
    std::shared_ptr<Matrix> get(const Source &A, const Stored &fine) {
        if (!M || M.use_count() > (same(fine) ? 2 : 1) || !copy(A, *M)) {
            M.reset();
            M = Ops::create_matrix(A);
        }
        return M;
    }

    template <class Stored>
    size_t bytes(const Stored &fine) const {
        return M && !same(fine) ? M->bytes() : 0;
    }

    private:
        bool same(const std::shared_ptr<Matrix> &A) const { return A == M; }

        template <class Other>
        bool same(const Other&) const { return false; }

        // The numbers of nonzeros in the rows should be the same. Otherwise the
        // contents of B is lost.
        template <class Source>
        static bool copy(const Source &A, Matrix &B);
};

template <class V, class C, class P>
template <class Source>
bool setup_matrix< crs<V, C, P> >::copy(const Source &A, crs<V, C, P> &B) {
    if (backend::rows(A) != B.nrows || backend::cols(A) != B.ncols || !B.own_data) return false;

    int mismatch = 0;
#pragma omp parallel for reduction(+:mismatch)
    for(ptrdiff_t i = 0; i < static_cast<ptrdiff_t>(B.nrows); ++i) {
        ptrdiff_t j = B.ptr[i];
        const ptrdiff_t e = B.ptr[i+1];

        auto a = backend::row_begin(A, i);
        for(; a && j < e; ++a, ++j) {
            B.col[j] = a.col();
            B.val[j] = a.value();
        }

        if (a || j < e) mismatch = 1;
    }

    return mismatch == 0;
}

/// Operations used during the setup for the given matrix type.
template <class Matrix, class Enable = void>
struct setup_ops {
    /// Creates the matrix from the user input.
    template <class M>
    static std::shared_ptr<Matrix> create_matrix(const M &A) {
        return std::make_shared<Matrix>(A);
    }

    template <class Coarsening>
    static std::tuple< std::shared_ptr<Matrix>, std::shared_ptr<Matrix> >
    transfer_operators(Coarsening &C, const Matrix &A) {
        return C.transfer_operators(A);
    }

    template <class Relaxation, class Params, class BackendParams>
    static std::unique_ptr<Relaxation>
    create_relaxation(const Matrix &A, const Params &prm, const BackendParams &bprm) {
        return std::unique_ptr<Relaxation>(new Relaxation(A, prm, bprm));
    }

    template <class Backend>
    static std::shared_ptr<typename Backend::direct_solver>
    create_solver(std::shared_ptr<Matrix> A, const typename Backend::params &bprm) {
        return Backend::create_solver(A, bprm);
    }
};

/// Number of additional references to the data of the matrix.
/** These are not reflected by the use count of the pointer to the matrix. */
template <class Matrix>
long shared_views(const Matrix&) { return 0; }

} // namespace backend
} // namespace amgcl

#endif
