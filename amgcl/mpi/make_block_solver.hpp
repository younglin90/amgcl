#ifndef AMGCL_MPI_MAKE_BLOCK_SOLVER_HPP
#define AMGCL_MPI_MAKE_BLOCK_SOLVER_HPP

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
 * \file   amgcl/mpi/make_block_solver.hpp
 * \brief  Distributed solver that converts a scalar matrix to a block-valued one.
 */

#include <iostream>
#include <memory>
#include <tuple>

#include <amgcl/adapter/block_matrix.hpp>
#include <amgcl/backend/interface.hpp>
#include <amgcl/util.hpp>
#include <amgcl/mpi/util.hpp>
#include <amgcl/mpi/make_solver.hpp>

namespace amgcl {
namespace mpi {

/// Distributed solver for block-valued backends with scalar input.
/**
 * Accepts the local strip of a scalar matrix together with scalar vectors. The
 * numbers of the rows on each of the processes should be divisible by the
 * block size.
 *
 * \sa amgcl::make_block_solver
 */
template <class Precond, class IterativeSolver>
class make_block_solver {
    public:
        typedef typename Precond::backend_type             backend_type;
        typedef typename backend_type::value_type          value_type;
        typedef typename backend_type::params              backend_params;
        typedef typename math::scalar_of<value_type>::type scalar_type;

        typedef make_solver<Precond, IterativeSolver> Solver;
        typedef typename Solver::params               params;
        typedef typename Solver::matrix               matrix;

        template <class Matrix>
        make_block_solver(
                communicator comm,
                const Matrix &A,
                const params &prm = params(),
                const backend_params &bprm = backend_params()
                )
            : S(comm, adapter::block_matrix<value_type>(A), prm, bprm)
        {}

        template <class Matrix, class Vec1, class Vec2>
        std::tuple<size_t, scalar_type> operator()(
                const Matrix &A, const Vec1 &rhs, Vec2 &&x) const
        {
            auto &&F = backend::reinterpret_as_rhs<value_type>(rhs);
            auto &&X = backend::reinterpret_as_rhs<value_type>(x);

            return S(A, F, X);
        }

        template <class Vec1, class Vec2>
        std::tuple<size_t, scalar_type>
        operator()(const Vec1 &rhs, Vec2 &&x) const {
            auto &&F = backend::reinterpret_as_rhs<value_type>(rhs);
            auto &&X = backend::reinterpret_as_rhs<value_type>(x);

            return S(F, X);
        }

        /// Rebuilds the preconditioner for the new scalar matrix.
        template <class Matrix>
        void rebuild(const Matrix &A, const backend_params &bprm = backend_params()) {
            S.precond().rebuild(adapter::block_matrix<value_type>(A), bprm);
        }

        const Precond& precond() const { return S.precond(); }
        Precond& precond() { return S.precond(); }

        std::shared_ptr<matrix> system_matrix_ptr() const {
            return S.system_matrix_ptr();
        }

        const matrix& system_matrix() const {
            return S.system_matrix();
        }

        friend std::ostream& operator<<(std::ostream &os, const make_block_solver &p) {
            return os << p.S << std::endl;
        }

    private:
        Solver S;
};

} // namespace mpi
} // namespace amgcl

#endif
