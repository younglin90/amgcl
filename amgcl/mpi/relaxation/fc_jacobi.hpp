#ifndef AMGCL_MPI_RELAXATION_FC_JACOBI_HPP
#define AMGCL_MPI_RELAXATION_FC_JACOBI_HPP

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
 * \file   amgcl/mpi/relaxation/fc_jacobi.hpp
 * \brief  Distributed Jacobi relaxation over the fine, and then over the coarse points.
 */

#include <memory>
#include <vector>

#include <amgcl/backend/interface.hpp>
#include <amgcl/value_type/interface.hpp>
#include <amgcl/relaxation/fc_jacobi.hpp>
#include <amgcl/mpi/util.hpp>
#include <amgcl/mpi/distributed_matrix.hpp>

namespace amgcl {
namespace mpi {
namespace relaxation {

/// Distributed F-F-C Jacobi relaxation.
/**
 * Gives the same result as the shared memory version independent of the number
 * of processes. Each sweep needs a halo exchange, which overlaps with the
 * update of the local rows.
 *
 * \sa amgcl::relaxation::fc_jacobi
 */
template <class Backend>
struct fc_jacobi : public amgcl::relaxation::fc_jacobi<Backend> {
    typedef Backend                               backend_type;
    typedef amgcl::relaxation::fc_jacobi<Backend> Base;
    typedef typename Backend::params              backend_params;
    typedef typename Base::params                 params;
    typedef typename Base::scalar_type            scalar_type;

    fc_jacobi(
            const distributed_matrix<Backend> &A,
            const params &prm = params(),
            const backend_params &bprm = backend_params()
         ) : Base(*A.local(), prm, bprm)
    {
        const auto &G = *A.remote();
        for(ptrdiff_t i = 0, n = A.loc_rows(); i < n; ++i)
            if (G.ptr[i+1] > G.ptr[i]) boundary.push_back(i);
    }

    /// Sets the C/F splitting of the local points.
    void set_splitting(const std::vector<char> *cf, const backend_params &bprm) {
        Base::set_splitting(cf, bprm);
        split_boundary();
    }

    /// Takes the C/F splitting from another instance.
    void copy_splitting(const fc_jacobi &other, const backend_params &bprm) {
        Base::copy_splitting(other, bprm);
        split_boundary();
    }

    /// \copydoc amgcl::relaxation::damped_jacobi::apply_pre
    template <class Matrix, class VectorRHS, class VectorX, class VectorTMP>
    void apply_pre(const Matrix &A, const VectorRHS &rhs, VectorX &x, VectorTMP &t) const
    {
        typename Base::by_rows by_rows;
        if (!this->split) return this->jacobi(A, rhs, x, t);
        for(unsigned i = 0; i < this->prm.c_sweeps; ++i) sweep(false, A, rhs, x, t, by_rows);
        for(unsigned i = 0; i < this->prm.f_sweeps; ++i) sweep(true,  A, rhs, x, t, by_rows);
    }

    /// \copydoc amgcl::relaxation::damped_jacobi::apply_post
    template <class Matrix, class VectorRHS, class VectorX, class VectorTMP>
    void apply_post(const Matrix &A, const VectorRHS &rhs, VectorX &x, VectorTMP &t) const
    {
        typename Base::by_rows by_rows;
        if (!this->split) return this->jacobi(A, rhs, x, t);
        for(unsigned i = 0; i < this->prm.f_sweeps; ++i) sweep(true,  A, rhs, x, t, by_rows);
        for(unsigned i = 0; i < this->prm.c_sweeps; ++i) sweep(false, A, rhs, x, t, by_rows);
    }

    private:
        // Points that are connected to other processes.
        std::vector<ptrdiff_t> boundary, boundary_f, boundary_c;

        void split_boundary() {
            if (!this->split) return;

            // The coarse points are sorted.
            boundary_f.clear();
            boundary_c.clear();
            auto c = this->split->C.begin(), end = this->split->C.end();
            for(ptrdiff_t i : boundary) {
                while(c != end && *c < i) ++c;
                (c != end && *c == i ? boundary_c : boundary_f).push_back(i);
            }
            std::vector<ptrdiff_t>().swap(boundary);
        }

        template <class Matrix, class VectorRHS, class VectorX, class VectorTMP>
        void sweep(bool fine, const Matrix &A, const VectorRHS &rhs, VectorX &x, VectorTMP &t,
                std::false_type) const
        {
            Base::sweep(fine, A, rhs, x, t, std::false_type());
        }

        template <class Matrix, class VectorRHS, class VectorX, class VectorTMP>
        void sweep(bool fine, const Matrix &A, const VectorRHS &rhs, VectorX &x, VectorTMP &t,
                std::true_type) const
        {
            const std::vector<ptrdiff_t> &idx = fine ? this->split->F : this->split->C;
            const comm_pattern<Backend> &C = A.cpat();

            C.start_exchange(x);
            Base::residual_rows(idx, *A.local_backend(), rhs, x, t);
            C.finish_exchange();

            if (C.needs_remote())
                Base::residual_rows(fine ? boundary_f : boundary_c, *A.remote_backend(), t, *C.x_rem, t);

            this->update_rows(idx, t, x);
        }
};

} // namespace relaxation
} // namespace mpi
} // namespace amgcl

#endif
