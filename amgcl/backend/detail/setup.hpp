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
