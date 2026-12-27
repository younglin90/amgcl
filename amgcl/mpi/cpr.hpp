#ifndef AMGCL_MPI_CPR_HPP
#define AMGCL_MPI_CPR_HPP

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
 * \file   amgcl/mpi/cpr.hpp
 * \author Denis Demidov <dennis.demidov@gmail.com>
 * \brief  Distributed CPR preconditioner.
 */

#include <cassert>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include <amgcl/util.hpp>
#include <amgcl/mpi/inner_product.hpp>
#include <amgcl/mpi/distributed_matrix.hpp>
#include <amgcl/mpi/detail/cpr_base.hpp>

namespace amgcl {
namespace mpi {

/// Distributed two stage preconditioner of the Constrained Pressure Residual type.
/** \sa amgcl::preconditioner::cpr */
template <class PPrecond, class SPrecond>
class cpr : public detail::cpr_base<PPrecond, SPrecond> {
    typedef detail::cpr_base<PPrecond, SPrecond> Base;

    public:
        typedef typename Base::backend_type   backend_type;
        typedef typename Base::backend_params backend_params;
        typedef typename Base::value_type     value_type;
        typedef typename Base::matrix         matrix;

        struct params {
            typedef typename PPrecond::params pprecond_params;
            typedef typename SPrecond::params sprecond_params;

            pprecond_params pprecond;
            sprecond_params sprecond;

            /// Number of the unknowns in a cell. Not used with block values.
            int block_size;

            /// Number of the local rows that belong to the cells.
            /**
             * The rest of the rows (wells) do not take part in the pressure
             * system. The default value of zero means that all of the rows are
             * active.
             */
            size_t active_rows;

            params() : block_size(2), active_rows(0) {}

#ifndef AMGCL_NO_BOOST
            params(const boost::property_tree::ptree &p)
                : AMGCL_PARAMS_IMPORT_CHILD(p, pprecond),
                  AMGCL_PARAMS_IMPORT_CHILD(p, sprecond),
                  AMGCL_PARAMS_IMPORT_VALUE(p, block_size),
                  AMGCL_PARAMS_IMPORT_VALUE(p, active_rows)
            {
                check_params(p, {"pprecond", "sprecond", "block_size", "active_rows"});
            }

            void get(boost::property_tree::ptree &p, const std::string &path = "") const
            {
                AMGCL_PARAMS_EXPORT_CHILD(p, path, pprecond);
                AMGCL_PARAMS_EXPORT_CHILD(p, path, sprecond);
                AMGCL_PARAMS_EXPORT_VALUE(p, path, block_size);
                AMGCL_PARAMS_EXPORT_VALUE(p, path, active_rows);
            }
#endif
        } prm;

        template <class Matrix>
        cpr(
                communicator comm,
                const Matrix &K,
                const params &prm = params(),
                const backend_params &bprm = backend_params()
           ) : Base(comm, backend::rows(K)), prm(prm)
        {
            init(std::make_shared<matrix>(comm, K, backend::rows(K)), bprm);
        }

        cpr(
                communicator comm,
                std::shared_ptr<matrix> K,
                const params &prm = params(),
                const backend_params &bprm = backend_params()
           ) : Base(comm, K->loc_rows()), prm(prm)
        {
            init(K, bprm);
        }

        /// Perform a partial update of the CPR preconditioner.
        /**
         * This function leaves the pressure preconditioner intact, but updates
         * the global preconditioner and optionally also the transfer operator.
         */
        template <class Matrix>
        void partial_update(
                const Matrix &K,
                bool update_transfer_ops = true,
                const backend_params &bprm = backend_params()
                )
        {
            partial_update(std::make_shared<matrix>(this->comm, K, backend::rows(K)),
                    update_transfer_ops, bprm);
        }

        void partial_update(
                std::shared_ptr<matrix> K,
                bool update_transfer_ops = true,
                const backend_params &bprm = backend_params()
                )
        {
            Base::update(K, update_transfer_ops, prm.sprecond,
                    prm.block_size, prm.active_rows, weights(prm), bprm);
        }

        /// Rebuild the preconditioner for the new values of the system matrix.
        /**
         * Computes the pressure matrix and the transfer operator again, and
         * updates both of the nested preconditioners. AMG with allow_rebuild
         * set reuses its transfer operators, and any other nested
         * preconditioner is created anew.
         *
         * The nonzero pattern and the distribution of the matrix should not
         * change. Otherwise std::runtime_error is thrown by each of the
         * processes, and the preconditioner stays as it was.
         */
        template <class Matrix>
        void rebuild(
                const Matrix &K,
                const backend_params &bprm = backend_params()
                )
        {
            rebuild(std::make_shared<matrix>(this->comm, K, backend::rows(K)), bprm);
        }

        void rebuild(
                std::shared_ptr<matrix> K,
                const backend_params &bprm = backend_params()
                )
        {
            this->comm.check(try_rebuild(K, bprm),
                    "CPR: the nonzero pattern of the matrix has changed, "
                    "rebuild() is not possible. Create a new preconditioner.");
        }

        /// Same as rebuild(), but returns false if the nonzero pattern of the matrix has changed.
        template <class Matrix>
        bool try_rebuild(
                const Matrix &K,
                const backend_params &bprm = backend_params()
                )
        {
            return try_rebuild(std::make_shared<matrix>(this->comm, K, backend::rows(K)), bprm);
        }

        bool try_rebuild(
                std::shared_ptr<matrix> K,
                const backend_params &bprm = backend_params()
                )
        {
            return Base::rebuild(K, prm.pprecond, prm.sprecond,
                    prm.block_size, prm.active_rows, weights(prm), bprm);
        }

        friend std::ostream& operator<<(std::ostream &os, const cpr &p) {
            return os
                << "CPR (two-stage preconditioner)\n"
                   "### Pressure preconditioner:\n"
                << p.pprecond() << "\n"
                   "### Global preconditioner:\n"
                << p.sprecond() << std::endl;
        }

    private:
        typedef typename Base::cell         cell;
        typedef typename Base::element_type element_type;
        typedef typename Base::scalar_type  scalar_type;
        typedef typename Base::value_type_p value_type_p;

        // First column of the inverted (transposed) diagonal block.
        struct weights {
            explicit weights(const params&) {}

            void operator()(ptrdiff_t, const cell &c, value_type_p *y) const {
                const int B = c.B;

                std::vector<element_type> A(B * B);
                for(int i = 0; i < B; ++i)
                    for(int j = 0; j < B; ++j) A[j * B + i] = c.dia[i * B + j];

                // Perform LU-factorization of A in-place
                for(int k = 0; k < B; ++k) {
                    const element_type d = A[k*B+k];
                    assert(!math::is_zero(d));
                    for(int i = k+1; i < B; ++i) {
                        A[i*B+k] /= d;
                        for(int j = k+1; j < B; ++j)
                            A[i*B+j] -= A[i*B+k] * A[k*B+j];
                    }
                }

                // Lower triangular solve for the unit vector:
                for(int i = 0; i < B; ++i) {
                    value_type_p b = static_cast<value_type_p>(i == 0);
                    for(int j = 0; j < i; ++j) b -= A[i*B+j] * y[j];
                    y[i] = b;
                }

                // Upper triangular solve:
                for(int i = B; i --> 0; ) {
                    for(int j = i+1; j < B; ++j) y[i] -= A[i*B+j] * y[j];
                    y[i] /= A[i*B+i];
                }
            }
        };

        void init(std::shared_ptr<matrix> K, const backend_params &bprm) {
            Base::init(K, prm.pprecond, prm.sprecond,
                    prm.block_size, prm.active_rows, weights(prm), bprm);
        }
};

} // namespace mpi
} // namespace amgcl
#endif
