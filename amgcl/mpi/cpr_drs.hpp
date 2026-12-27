#ifndef AMGCL_MPI_CPR_DRS_HPP
#define AMGCL_MPI_CPR_DRS_HPP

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
 * \file   amgcl/mpi/cpr_drs.hpp
 * \brief  Distributed two stage preconditioner of the CPR type with dynamic row sum.
 */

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

/// Distributed two stage preconditioner of the CPR type with dynamic row sum.
/** \sa amgcl::preconditioner::cpr_drs */
template <class PPrecond, class SPrecond>
class cpr_drs : public detail::cpr_base<PPrecond, SPrecond> {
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

            /// Threshold for the diagonal dominance of the pressure couplings.
            double eps_dd;

            /// Threshold for the influence of the other unknowns on the pressure equation.
            double eps_ps;

            /// Weights of the local equations (optional).
            std::vector<double> weights;

            params() : block_size(2), active_rows(0), eps_dd(0.2), eps_ps(0.02) {}

#ifndef AMGCL_NO_BOOST
            params(const boost::property_tree::ptree &p)
                : AMGCL_PARAMS_IMPORT_CHILD(p, pprecond),
                  AMGCL_PARAMS_IMPORT_CHILD(p, sprecond),
                  AMGCL_PARAMS_IMPORT_VALUE(p, block_size),
                  AMGCL_PARAMS_IMPORT_VALUE(p, active_rows),
                  AMGCL_PARAMS_IMPORT_VALUE(p, eps_dd),
                  AMGCL_PARAMS_IMPORT_VALUE(p, eps_ps)
            {
                void  *ptr = 0;
                size_t n   = 0;

                ptr = p.get("weights",      ptr);
                n   = p.get("weights_size", n);

                if (ptr) {
                    precondition(n > 0,
                            "Error in cpr_drs parameters: "
                            "weights is set, but weights_size is not"
                            );

                    weights.assign(
                            static_cast<double*>(ptr),
                            static_cast<double*>(ptr) + n);
                }

                check_params(p, {"pprecond", "sprecond", "block_size", "active_rows", "eps_dd", "eps_ps", "weights", "weights_size"});
            }

            void get(boost::property_tree::ptree &p, const std::string &path = "") const
            {
                AMGCL_PARAMS_EXPORT_CHILD(p, path, pprecond);
                AMGCL_PARAMS_EXPORT_CHILD(p, path, sprecond);
                AMGCL_PARAMS_EXPORT_VALUE(p, path, block_size);
                AMGCL_PARAMS_EXPORT_VALUE(p, path, active_rows);
                AMGCL_PARAMS_EXPORT_VALUE(p, path, eps_dd);
                AMGCL_PARAMS_EXPORT_VALUE(p, path, eps_ps);
            }
#endif
        } prm;

        template <class Matrix>
        cpr_drs(
                communicator comm,
                const Matrix &K,
                const params &prm = params(),
                const backend_params &bprm = backend_params()
           ) : Base(comm, backend::rows(K)), prm(prm)
        {
            init(std::make_shared<matrix>(comm, K, backend::rows(K)), bprm);
        }

        cpr_drs(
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

        friend std::ostream& operator<<(std::ostream &os, const cpr_drs &p) {
            return os
                << "CPR_DRS (two-stage preconditioner)\n"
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

        // Dynamic row sum.
        struct weights {
            const params &prm;

            explicit weights(const params &prm) : prm(prm) {}

            void operator()(ptrdiff_t ip, const cell &c, value_type_p *d) const {
                const int B = c.B;

                for(int i = 0; i < B; ++i) {
                    d[i] = prm.weights.empty() ? 1.0 : prm.weights[ip * B + i];

                    if (i > 0 && (
                                c.dia[i * B] < prm.eps_dd * c.off[i] ||
                                c.top[i] < prm.eps_ps * math::norm(c.dia[0])
                                ))
                        d[i] = 0;
                }
            }
        };

        void init(std::shared_ptr<matrix> K, const backend_params &bprm) {
            const size_t N = (prm.active_rows ? prm.active_rows : this->n)
                * math::static_rows<value_type>::value;

            this->comm.check(prm.weights.empty() || prm.weights.size() == N,
                    "CPR: weights size is not equal to number of active rows.");

            Base::init(K, prm.pprecond, prm.sprecond,
                    prm.block_size, prm.active_rows, weights(prm), bprm);
        }
};

} // namespace mpi
} // namespace amgcl

#endif
