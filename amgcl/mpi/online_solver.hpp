#ifndef AMGCL_MPI_ONLINE_SOLVER_HPP
#define AMGCL_MPI_ONLINE_SOLVER_HPP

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
 * \file   amgcl/mpi/online_solver.hpp
 * \brief  Choice of the configuration for a distributed solver.
 */

#include <chrono>
#include <cmath>
#include <memory>
#include <vector>

#include <amgcl/online_solver.hpp>
#include <amgcl/mpi/inner_product.hpp>
#include <amgcl/mpi/util.hpp>

namespace amgcl {
namespace mpi {

namespace detail {

/// Distributed memory context for amgcl::online_solver.
struct online_context {
    /// The clock that measures the setup and solution times.
    typedef std::chrono::steady_clock clock;

    communicator comm;

    online_context(communicator comm) : comm(comm) {}

    /// Returns the largest value among the processes.
    /** The slowest process defines the time, and all of the processes make the
     * same decisions. */
    double max(double v) const {
        return comm.reduce(MPI_MAX, v);
    }

    // The distributed matrix may not be shared between the solvers, since the
    // setup moves it to the backend.
    template <class Solver>
    std::shared_ptr<Solver> setup(
            std::shared_ptr<typename Solver::build_matrix> A,
            const typename Solver::params &prm,
            const typename Solver::backend_params &bprm
            ) const
    {
        return std::make_shared<Solver>(comm, *A, prm, bprm);
    }

    template <class Vec>
    double norm(const Vec &x) const {
        using std::sqrt;
        return static_cast<double>(sqrt(math::norm(inner_product(comm)(x, x))));
    }
};

} // namespace detail

/// Solves a sequence of distributed systems and learns which configuration is the fastest.
/**
 * The setup() method takes the local strip of the matrix with global column
 * numbers. The rest is the same as in amgcl::online_solver.
 *
 * \tparam Solver  amgcl::mpi::make_solver<> or a class with the same interface.
 * \tparam Context Provides the communication and the clock.
 */
template <class Solver, class Context = detail::online_context>
class online_solver
    : public amgcl::online_solver<Solver, Context>
{
    public:
        typedef amgcl::online_solver<Solver, Context> Base;

        typedef typename Base::config         config;
        typedef typename Base::params         params;
        typedef typename Base::backend_params backend_params;

        online_solver(
                communicator comm,
                const std::vector<config> &configs,
                const params &prm = params(),
                const backend_params &bprm = backend_params()
                )
            : Base(configs, prm, bprm, Context(comm))
        {}
};

} // namespace mpi
} // namespace amgcl

#endif
