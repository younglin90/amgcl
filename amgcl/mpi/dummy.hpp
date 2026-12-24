#ifndef AMGCL_MPI_DUMMY_HPP
#define AMGCL_MPI_DUMMY_HPP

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
 * \file   amgcl/amgcl/mpi/dummy.hpp
 * \brief  Distributed dummy preconditioner (identity matrix).
 */

#include <iostream>
#include <memory>

#include <amgcl/backend/builtin.hpp>
#include <amgcl/util.hpp>
#include <amgcl/mpi/util.hpp>
#include <amgcl/mpi/distributed_matrix.hpp>

namespace amgcl {
namespace mpi {

/// Identity matrix as a preconditioner for a distributed system.
template <class Backend>
class dummy {
    public:
        typedef Backend                         backend_type;
        typedef typename Backend::params        backend_params;
        typedef distributed_matrix<Backend>     matrix;
        typedef amgcl::detail::empty_params     params;

        template <class Matrix>
        dummy(
                communicator comm,
                const Matrix &M,
                const params& = params(),
                const backend_params &bprm = backend_params()
             ) : A(std::make_shared<matrix>(comm, M, backend::rows(M)))
        {
            A->move_to_backend(bprm);
        }

        dummy(
                communicator,
                std::shared_ptr<matrix> M,
                const params& = params(),
                const backend_params &bprm = backend_params()
             ) : A(M)
        {
            A->move_to_backend(bprm);
        }

        template <class Vec1, class Vec2>
        void apply(const Vec1 &rhs, Vec2 &&x) const {
            backend::copy(rhs, x);
        }

        std::shared_ptr<matrix> system_matrix_ptr() const {
            return A;
        }

        const matrix& system_matrix() const {
            return *A;
        }

    private:
        std::shared_ptr<matrix> A;

        friend std::ostream& operator<<(std::ostream &os, const dummy &p) {
            os << "identity matrix as preconditioner" << std::endl;
            os << "  unknowns: " << p.system_matrix().glob_rows() << std::endl;
            os << "  nonzeros: " << p.system_matrix().glob_nonzeros() << std::endl;

            return os;
        }
};

} // namespace mpi
} // namespace amgcl

#endif
