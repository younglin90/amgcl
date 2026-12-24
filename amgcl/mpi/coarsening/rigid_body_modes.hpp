#ifndef AMGCL_MPI_COARSENING_RIGID_BODY_MODES_HPP
#define AMGCL_MPI_COARSENING_RIGID_BODY_MODES_HPP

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
 * \file   amgcl/amgcl/mpi/coarsening/rigid_body_modes.hpp
 * \brief  Rigid body modes for distributed elasticity problems.
 */

#include <vector>

#include <amgcl/coarsening/rigid_body_modes.hpp>
#include <amgcl/mpi/util.hpp>

namespace amgcl {
namespace mpi {
namespace coarsening {

/// Create rigid body modes from the coordinates of the local points.
/**
 * The modes are orthonormalized over all of the processes. The shared memory
 * version should not be used for the local parts of a distributed problem: it
 * gives a different basis on each of the processes, but the aggregates may
 * span several of those.
 *
 * \sa amgcl::coarsening::rigid_body_modes
 */
template <class Vector>
int rigid_body_modes(communicator comm, int ndim, const Vector &coo, std::vector<double> &B, bool transpose = false) {
    return amgcl::coarsening::detail::rigid_body_modes(ndim, coo, B, transpose,
            [comm](double *v, int n) {
                MPI_Allreduce(MPI_IN_PLACE, v, n, MPI_DOUBLE, MPI_SUM, comm);
            });
}

} // namespace coarsening
} // namespace mpi
} // namespace amgcl

#endif
