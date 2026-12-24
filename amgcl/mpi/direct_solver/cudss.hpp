#ifndef AMGCL_MPI_DIRECT_SOLVER_CUDSS_HPP
#define AMGCL_MPI_DIRECT_SOLVER_CUDSS_HPP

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
 * \file   amgcl/amgcl/mpi/direct_solver/cudss.hpp
 * \brief  Distributed direct solver interface for NVIDIA cuDSS.
 */

#include <memory>

#include <mpi.h>

#include <amgcl/backend/builtin.hpp>
#include <amgcl/backend/cuda.hpp>
#include <amgcl/solver/cudss.hpp>
#include <amgcl/util.hpp>
#include <amgcl/mpi/util.hpp>
#include <amgcl/mpi/direct_solver/solver_base.hpp>

namespace amgcl {
namespace mpi {
namespace direct {

/// Provides distributed direct solver interface for the cuDSS solver.
/**
 * The coarse matrix is gathered to a single process, and is factorized and
 * solved on the GPU used by that process.
 */
template <typename value_type>
class cudss : public solver_base< value_type, cudss<value_type> > {
    public:
        typedef amgcl::solver::cudss<value_type> Solver;
        typedef amgcl::detail::empty_params      params;
        typedef backend::crs<value_type>         build_matrix;

        /// Constructor.
        template <class Matrix>
        cudss(communicator comm, const Matrix &A, const params& = params())
        {
            static_cast<Base*>(this)->init(comm, A);
        }

        static size_t coarse_enough() {
            return Solver::coarse_enough();
        }

        int comm_size(int /*n*/) const {
            return 1;
        }

        void init(communicator, const build_matrix &A) {
            // The matrix is copied to the GPU, so there is no need to own it.
            S = std::make_shared<Solver>(
                    std::shared_ptr<const build_matrix>(&A, [](const build_matrix*) {}),
                    params());
        }

        /// Solves the problem for the given right-hand side.
        /**
         * \param rhs The right-hand side.
         * \param x   The solution.
         */
        template <class Vec1, class Vec2>
        void solve(const Vec1 &rhs, Vec2 &x) const {
            (*S)(rhs, x);
        }
    private:
        typedef solver_base< value_type, cudss<value_type> > Base;
        std::shared_ptr<Solver> S;
};

} // namespace direct
} // namespace mpi
} // namespace amgcl

#endif
