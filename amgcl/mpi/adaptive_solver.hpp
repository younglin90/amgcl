#ifndef AMGCL_MPI_ADAPTIVE_SOLVER_HPP
#define AMGCL_MPI_ADAPTIVE_SOLVER_HPP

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
 * \file   amgcl/mpi/adaptive_solver.hpp
 * \brief  Distributed solver for a sequence of linear systems that chooses when to set up the preconditioner.
 */

#include <cmath>
#include <cstddef>
#include <memory>
#include <type_traits>
#include <utility>

#include <amgcl/adaptive_solver.hpp>
#include <amgcl/mpi/detail/rebuild.hpp>
#include <amgcl/mpi/distributed_matrix.hpp>
#include <amgcl/mpi/inner_product.hpp>
#include <amgcl/mpi/util.hpp>

namespace amgcl {
namespace mpi {
namespace detail {

template <class Solver>
struct adaptive_system {
    typedef typename Solver::backend_type      backend_type;
    typedef typename Solver::backend_params    backend_params;
    typedef typename Solver::scalar_type       scalar_type;
    typedef typename Solver::matrix            solver_matrix;
    typedef distributed_matrix<backend_type>   dmatrix;
    typedef typename dmatrix::build_matrix     build_matrix;

    // The solver and the preconditioner may use different precision.
    typedef std::is_same<dmatrix, solver_matrix> same_values;

    // The matrix stored by the preconditioner is good enough for the solver.
    typedef typename std::decay<decltype(std::declval<Solver&>().precond())>::type Precond;
    typedef std::integral_constant<bool,
        same_values::value && !backend::approximate_matrix<typename Precond::backend_type>::value
        > same_matrix;

    communicator comm;

    explicit adaptive_system(communicator comm) : comm(comm) {}

    template <class Matrix>
    std::shared_ptr<dmatrix> matrix(const Matrix &A) const {
        return std::make_shared<dmatrix>(comm, A, backend::rows(A));
    }

    std::shared_ptr<dmatrix> matrix(std::shared_ptr<dmatrix> A) const { return A; }

    template <class Matrix>
    static size_t rows(const Matrix &A) { return backend::rows(A); }

    static size_t rows(const std::shared_ptr<dmatrix> &A) { return A->loc_rows(); }

    typedef mpi::inner_product inner_product;

    inner_product dot() const { return inner_product(comm); }

    void release() {}

    std::shared_ptr<Solver> create(const std::shared_ptr<dmatrix> &K,
            const typename Solver::params &prm, const backend_params &bprm) const
    {
        return std::make_shared<Solver>(comm, copy(*K, same_values()), prm, bprm);
    }

    bool rebuild(Solver &S, const std::shared_ptr<dmatrix> &K, const backend_params &bprm) const {
        return amgcl::detail::rebuild_in_place<Solver>::apply(S, copy(*K, same_values()), bprm);
    }

    // The matrix to use for the solution. The solver already has it, unless
    // the preconditioner was built from another one.
    template <class Source>
    static std::shared_ptr<dmatrix> backend_matrix(
            const Solver &S, Source &K, bool another, const backend_params &bprm)
    {
        if (!another) if (auto A = own_matrix(S, same_matrix())) return A;

        // Keep the host matrix, since it may be needed for a new setup.
        auto A = std::make_shared<dmatrix>(*K.get());
        A->move_to_backend(bprm, /*keep_src = */true);
        return A;
    }

    template <class Vector>
    double norm(const Vector &x) const {
        return std::sqrt(static_cast<double>(math::norm(dot()(x, x))));
    }

    double max(double v) const { return comm.reduce(MPI_MAX, v); }
    bool any(bool v) const { return comm.reduce(MPI_MAX, static_cast<int>(v)); }

    private:
        static std::shared_ptr<dmatrix> own_matrix(const Solver &S, std::true_type) {
            return S.system_matrix_ptr();
        }

        static std::shared_ptr<dmatrix> own_matrix(const Solver&, std::false_type) {
            return std::shared_ptr<dmatrix>();
        }

        // The setup takes over the matrix it is given, and changes the numbers
        // of its remote columns.
        std::shared_ptr<solver_matrix> copy(const dmatrix &K, std::true_type) const {
            return std::make_shared<dmatrix>(comm, K.local(), std::make_shared<build_matrix>(*K.remote()));
        }

        std::shared_ptr<solver_matrix> copy(const dmatrix &K, std::false_type) const {
            return std::make_shared<solver_matrix>(K);
        }
};

} // namespace detail

/// Solves a sequence of linear systems, and chooses when to set up the preconditioner.
/**
 * Solver is an instance of amgcl::mpi::make_solver. The decisions are based on
 * the longest of the times measured by the processes, so those are the same
 * everywhere.
 *
 * \sa amgcl::adaptive_solver
 */
template <class Solver>
class adaptive_solver : public amgcl::detail::adaptive_solver_base< Solver, detail::adaptive_system<Solver> > {
    typedef amgcl::detail::adaptive_solver_base< Solver, detail::adaptive_system<Solver> > Base;

    public:
        typedef typename Base::params         params;
        typedef typename Base::backend_params backend_params;

        explicit adaptive_solver(
                communicator comm,
                const params &prm = params(),
                const backend_params &bprm = backend_params()
                )
            : Base(detail::adaptive_system<Solver>(comm), prm, bprm) {}
};

} // namespace mpi
} // namespace amgcl

#endif
