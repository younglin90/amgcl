#ifndef AMGCL_MPI_PRECONDITIONER_HPP
#define AMGCL_MPI_PRECONDITIONER_HPP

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
 * \file   amgcl/mpi/preconditioner.hpp
 * \author Denis Demidov <dennis.demidov@gmail.com>
 * \brief  Runtime wrapper around mpi preconditioners.
 */

#ifdef AMGCL_NO_BOOST
#  error Runtime interface relies on Boost.PropertyTree!
#endif

#include <iostream>

#include <boost/property_tree/ptree.hpp>

#include <amgcl/mpi/amg.hpp>
#include <amgcl/mpi/dummy.hpp>
#include <amgcl/mpi/make_solver.hpp>
#include <amgcl/mpi/solver/runtime.hpp>
#include <amgcl/mpi/coarsening/runtime.hpp>
#include <amgcl/mpi/relaxation/runtime.hpp>
#include <amgcl/mpi/direct_solver/runtime.hpp>
#include <amgcl/mpi/partition/runtime.hpp>
#include <amgcl/mpi/relaxation/as_preconditioner.hpp>
#include <amgcl/mpi/distributed_matrix.hpp>
#include <amgcl/mpi/util.hpp>
#include <amgcl/mpi/detail/rebuild.hpp>

namespace amgcl {
namespace runtime {
namespace mpi {

/// Preconditioner kinds.
namespace precond_class {
enum type {
    amg,            ///< AMG
    relaxation,     ///< Single-level relaxation
    dummy,          ///< Identity matrix as preconditioner.
    nested          ///< Nested solver as preconditioner.
};

inline std::ostream& operator<<(std::ostream &os, type p) {
    switch (p) {
        case amg:
            return os << "amg";
        case relaxation:
            return os << "relaxation";
        case dummy:
            return os << "dummy";
        case nested:
            return os << "nested";
        default:
            return os << "???";
    }
}

inline std::istream& operator>>(std::istream &in, type &p)
{
    std::string val;
    in >> val;

    if (val == "amg")
        p = amg;
    else if (val == "relaxation")
        p = relaxation;
    else if (val == "dummy")
        p = dummy;
    else if (val == "nested")
        p = nested;
    else
        throw std::invalid_argument("Invalid preconditioner class. "
                "Valid choices are: amg, relaxation, dummy, nested");

    return in;
}
} // namespace precond_class

template <class Backend>
class preconditioner {
    public:
        typedef Backend backend_type;
        typedef typename backend_type::params backend_params;
        typedef boost::property_tree::ptree params;
        typedef typename backend_type::value_type value_type;
        typedef amgcl::mpi::distributed_matrix<backend_type> matrix;

        template <class Matrix>
        preconditioner(
                amgcl::mpi::communicator comm,
                const Matrix &Astrip,
                params prm = params(),
                const backend_params &bprm = backend_params()
                ) : _class(prm.get("class", precond_class::amg)), handle(0)
        {
            init(std::make_shared<matrix>(comm, Astrip, backend::rows(Astrip)), prm, bprm);
        }

        preconditioner(
                amgcl::mpi::communicator,
                std::shared_ptr<matrix> A,
                params prm = params(),
                const backend_params &bprm = backend_params()
                ) : _class(prm.get("class", precond_class::amg)), handle(0)
        {
            init(A, prm, bprm);
        }

        ~preconditioner() {
            switch(_class) {
                case precond_class::amg:
                    delete static_cast<AMG*>(handle);
                    break;
                case precond_class::relaxation:
                    delete static_cast<Relaxation*>(handle);
                    break;
                case precond_class::dummy:
                    delete static_cast<Dummy*>(handle);
                    break;
                case precond_class::nested:
                    delete static_cast<Nested*>(handle);
                    break;
                default:
                    break;
            }
        }

        preconditioner(const preconditioner&) = delete;
        preconditioner& operator=(const preconditioner&) = delete;

        template <class Matrix>
        void rebuild(
                const Matrix &A,
                const backend_params &bprm = backend_params()
                )
        {
            switch (_class) {
                case precond_class::amg:
                    static_cast<AMG*>(handle)->rebuild(A, bprm);
                    break;
                case precond_class::nested:
                    static_cast<Nested*>(handle)->precond().rebuild(A, bprm);
                    break;
                default:
                    std::cerr << "rebuild is a noop unless the preconditioner is AMG" << std::endl;
                    return;
            }
        }

        /// Rebuilds the preconditioner in place, if that is possible.
        /**
         * Returns false and changes nothing for the single-level relaxation,
         * for AMG without allow_rebuild, and for the nested solvers with one of
         * those as a preconditioner.
         */
        template <class Matrix>
        bool try_rebuild(
                const Matrix &A,
                const backend_params &bprm = backend_params()
                )
        {
            switch (_class) {
                case precond_class::amg:
                    return amgcl::detail::rebuild_in_place<AMG>::apply(
                            *static_cast<AMG*>(handle), A, bprm);
                case precond_class::nested:
                    return static_cast<Nested*>(handle)->precond().try_rebuild(A, bprm);
                default:
                    return false;
            }
        }

        template <class Vec1, class Vec2>
        void apply(const Vec1 &rhs, Vec2 &&x) const {
            switch(_class) {
                case precond_class::amg:
                    static_cast<AMG*>(handle)->apply(rhs, x);
                    break;
                case precond_class::relaxation:
                    static_cast<Relaxation*>(handle)->apply(rhs, x);
                    break;
                case precond_class::dummy:
                    static_cast<Dummy*>(handle)->apply(rhs, x);
                    break;
                case precond_class::nested:
                    static_cast<Nested*>(handle)->apply(rhs, x);
                    break;
                default:
                    throw std::invalid_argument("Unsupported preconditioner class");
            }
        }

        /// Returns the system matrix from the finest level.
        std::shared_ptr<matrix> system_matrix_ptr() const {
            switch(_class) {
                case precond_class::amg:
                    return static_cast<AMG*>(handle)->system_matrix_ptr();
                case precond_class::relaxation:
                    return static_cast<Relaxation*>(handle)->system_matrix_ptr();
                case precond_class::dummy:
                    return static_cast<Dummy*>(handle)->system_matrix_ptr();
                case precond_class::nested:
                    return static_cast<Nested*>(handle)->system_matrix_ptr();
                default:
                    throw std::invalid_argument("Unsupported preconditioner class");
            }
        }

        const matrix& system_matrix() const {
            return *system_matrix_ptr();
        }

        friend std::ostream& operator<<(std::ostream &os, const preconditioner &p) {
            switch(p._class) {
                case precond_class::amg:
                    return os << *static_cast<AMG*>(p.handle);
                case precond_class::relaxation:
                    return os << *static_cast<Relaxation*>(p.handle);
                case precond_class::dummy:
                    return os << *static_cast<Dummy*>(p.handle);
                case precond_class::nested:
                    return os << *static_cast<Nested*>(p.handle);
                default:
                    throw std::invalid_argument("Unsupported preconditioner class");
            }
        }

    private:
        typedef
            amgcl::mpi::amg<
                Backend,
                amgcl::runtime::mpi::coarsening::wrapper<Backend>,
                amgcl::runtime::mpi::relaxation::wrapper<Backend>,
                amgcl::runtime::mpi::direct::solver<value_type>,
                amgcl::runtime::mpi::partition::wrapper<Backend>
                >
            AMG;

        typedef
            amgcl::mpi::relaxation::as_preconditioner<
                amgcl::runtime::mpi::relaxation::wrapper<Backend>
                >
            Relaxation;

        typedef amgcl::mpi::dummy<Backend> Dummy;

        typedef
            amgcl::mpi::make_solver<
                preconditioner,
                amgcl::runtime::mpi::solver::wrapper<Backend>
                >
            Nested;

        precond_class::type _class;
        void *handle;

        void init(std::shared_ptr<matrix> A, params &prm, const backend_params &bprm) {
            if (!prm.erase("class")) AMGCL_PARAM_MISSING("class");

            switch(_class) {
                case precond_class::amg:
                    handle = static_cast<void*>(new AMG(A->comm(), A, prm, bprm));
                    break;
                case precond_class::relaxation:
                    handle = static_cast<void*>(new Relaxation(A->comm(), A, prm, bprm));
                    break;
                case precond_class::dummy:
                    handle = static_cast<void*>(new Dummy(A->comm(), A, prm, bprm));
                    break;
                case precond_class::nested:
                    handle = static_cast<void*>(new Nested(A->comm(), A, prm, bprm));
                    break;
                default:
                    throw std::invalid_argument("Unsupported preconditioner class");
            }
        }
};

} // namespace mpi
} // namespace runtime
} // namespace amgcl

#endif
