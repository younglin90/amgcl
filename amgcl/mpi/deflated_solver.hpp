#ifndef AMGCL_MPI_DEFLATED_SOLVER_HPP
#define AMGCL_MPI_DEFLATED_SOLVER_HPP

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
 * \file   amgcl/mpi/deflated_solver.hpp
 * \brief  Distributed iterative solver with a deflated preconditioner.
 */

#include <algorithm>
#include <cstddef>
#include <iostream>
#include <memory>
#include <tuple>
#include <vector>

#include <mpi.h>

// If asked explicitly, or if boost is available, enable
// using boost::propert_tree::ptree as amgcl parameters:
#ifndef AMGCL_NO_BOOST
#  include <boost/property_tree/ptree.hpp>
#endif

#include <amgcl/backend/builtin.hpp>
#include <amgcl/detail/inverse.hpp>
#include <amgcl/util.hpp>
#include <amgcl/mpi/util.hpp>
#include <amgcl/mpi/inner_product.hpp>
#include <amgcl/mpi/distributed_matrix.hpp>

namespace amgcl {
namespace mpi {

/// Bundles together a distributed preconditioner and an iterative solver, and deflates the given vectors.
/**
 * Each process provides its own part of the global deflation vectors. Use
 * amgcl::mpi::subdomain_deflation for the vectors that are local to the
 * subdomains.
 *
 * \sa amgcl::deflated_solver
 */
template <
    class Precond,
    class IterativeSolver
    >
class deflated_solver : public amgcl::detail::non_copyable {
    static_assert(
            backend::backends_compatible<
                typename IterativeSolver::backend_type,
                typename Precond::backend_type
            >::value,
            "Backends for preconditioner and iterative solver should be compatible"
            );
    static_assert(
            !backend::approximate_matrix<typename Precond::backend_type>::value,
            "The deflation needs the exact system matrix, which is rounded by the preconditioner"
            );
    public:
        typedef typename IterativeSolver::backend_type backend_type;
        typedef typename Precond::matrix               matrix;
        typedef typename backend_type::vector          vector;
        typedef typename backend_type::value_type      value_type;
        typedef typename backend_type::params          backend_params;

        typedef typename math::scalar_of<value_type>::type scalar_type;

        struct params {
            int         nvec; ///< The number of deflation vectors
            scalar_type *vec; ///< Local parts of the deflation vectors as a [nvec x n] matrix

            typename Precond::params         precond; ///< Preconditioner parameters.
            typename IterativeSolver::params solver;  ///< Iterative solver parameters.

            params() : nvec(0), vec(nullptr) {}

#ifndef AMGCL_NO_BOOST
            params(const boost::property_tree::ptree &p)
                : AMGCL_PARAMS_IMPORT_VALUE(p, nvec),
                  AMGCL_PARAMS_IMPORT_VALUE(p, vec),
                  AMGCL_PARAMS_IMPORT_CHILD(p, precond),
                  AMGCL_PARAMS_IMPORT_CHILD(p, solver)
            {
                check_params(p, {"nvec", "vec", "precond", "solver"});
            }

            void get(boost::property_tree::ptree &p, const std::string &path = "") const
            {
                AMGCL_PARAMS_EXPORT_VALUE(p, path, nvec);
                AMGCL_PARAMS_EXPORT_VALUE(p, path, vec);
                AMGCL_PARAMS_EXPORT_CHILD(p, path, precond);
                AMGCL_PARAMS_EXPORT_CHILD(p, path, solver);
            }
#endif
        } prm;

        template <class Matrix>
        deflated_solver(
                communicator comm, const Matrix &A,
                const params &prm = params(),
                const backend_params &bprm = backend_params()
                ) :
            prm(prm), comm(comm), n(backend::rows(A)),
            P(comm, A, prm.precond, bprm),
            S(n, prm.solver, bprm, mpi::inner_product(comm))
        {
            init(bprm);
        }

        deflated_solver(
                communicator comm, std::shared_ptr<matrix> A,
                const params &prm = params(),
                const backend_params &bprm = backend_params()
                ) :
            prm(prm), comm(comm), n(A->loc_rows()),
            P(comm, A, prm.precond, bprm),
            S(n, prm.solver, bprm, mpi::inner_product(comm))
        {
            init(bprm);
        }

        /// Computes the solution for the given system matrix and right-hand side.
        template <class Matrix, class Vec1, class Vec2>
        std::tuple<size_t, scalar_type> operator()(
                const Matrix &A, const Vec1 &rhs, Vec2 &&x) const
        {
            project(rhs, x);
            return S(A, *this, rhs, x);
        }

        /// Computes the solution for the given right-hand side.
        template <class Vec1, class Vec2>
        std::tuple<size_t, scalar_type> operator()(const Vec1 &rhs, Vec2 &&x) const {
            project(rhs, x);
            return S(*this, rhs, x);
        }

        template <class Vec1, class Vec2>
        void apply(const Vec1 &rhs, Vec2 &&x) const {
            P.apply(rhs, x);
            project(rhs, x);
        }

        /// x += Z E^{-1} Z^T (b - Ax)
        template <class Vec1, class Vec2>
        void project(const Vec1 &b, Vec2 &x) const {
            const int m = prm.nvec;

            backend::residual(b, P.system_matrix(), x, *r);

            // A single reduction for all of the vectors.
            for(int j = 0; j < m; ++j)
                f[j] = backend::inner_product(*Z[j], *r);
            sum(f);

            for(int i = 0; i < m; ++i) {
                d[i] = math::zero<scalar_type>();
                for(int j = 0; j < m; ++j) d[i] += E[i * m + j] * f[j];
            }

            backend::lin_comb(m, d, Z, math::identity<scalar_type>(), x);
        }

        const Precond& precond() const {
            return P;
        }

        Precond& precond() {
            return P;
        }

        const IterativeSolver& solver() const {
            return S;
        }

        std::shared_ptr<matrix> system_matrix_ptr() const {
            return P.system_matrix_ptr();
        }

        const matrix& system_matrix() const {
            return P.system_matrix();
        }

#ifndef AMGCL_NO_BOOST
        void get_params(boost::property_tree::ptree &p) const {
            prm.get(p);
        }
#endif

        /// Returns the number of the local unknowns.
        size_t size() const {
            return n;
        }

        friend std::ostream& operator<<(std::ostream &os, const deflated_solver &p) {
            return os << p.S << std::endl << p.P;
        }

    private:
        communicator    comm;
        size_t          n;
        Precond         P;
        IterativeSolver S;

        std::shared_ptr<vector> r;
        std::vector<std::shared_ptr<vector>> Z;
        std::vector<scalar_type> E; // Inverse of Z^T A Z
        mutable std::vector<scalar_type> d, f;

        void sum(std::vector<scalar_type> &v) const {
            MPI_Allreduce(MPI_IN_PLACE, v.data(), static_cast<int>(v.size()),
                    datatype<scalar_type>(), MPI_SUM, comm);
        }

        void init(const backend_params &bprm) {
            const int m = prm.nvec;

            comm.check(m > 0 && (prm.vec != nullptr || n == 0), "Deflation vectors are not set!");

            r = backend_type::create_vector(n, bprm);
            d.resize(m);
            f.resize(m);

            Z.resize(m);
            for(int i = 0; i < m; ++i) {
                Z[i] = backend_type::copy_vector(
                        std::make_shared<backend::numa_vector<scalar_type>>(
                            make_iterator_range(prm.vec + n * i, prm.vec + n * (i + 1))),
                        bprm);
            }

            E.resize(m * m);
            for(int j = 0; j < m; ++j) {
                backend::spmv(math::identity<scalar_type>(), P.system_matrix(), *Z[j],
                        math::zero<scalar_type>(), *r);
                for(int i = 0; i < m; ++i)
                    E[i * m + j] = backend::inner_product(*Z[i], *r);
            }
            sum(E);

            std::vector<scalar_type> t(E.size());
            std::vector<int> p(m);
            amgcl::detail::inverse(m, E.data(), t.data(), p.data());
        }
};

} // namespace mpi
} // namespace amgcl

#endif
