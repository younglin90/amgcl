#ifndef AMGCL_MPI_COARSENING_RUNTIME_HPP
#define AMGCL_MPI_COARSENING_RUNTIME_HPP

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
 * \file   amgcl/mpi/coarsening/aggregation.hpp
 * \author Denis Demidov <dennis.demidov@gmail.com>
 * \brief  Runtime wrapper for distributed coarsening schemes.
 */

#ifdef AMGCL_NO_BOOST
#  error Runtime interface relies on Boost.PropertyTree!
#endif

#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>

#include <boost/property_tree/ptree.hpp>

#include <amgcl/util.hpp>
#include <amgcl/mpi/util.hpp>
#include <amgcl/mpi/distributed_matrix.hpp>
#include <amgcl/mpi/coarsening/aggregation.hpp>
#include <amgcl/mpi/coarsening/quality_aggregation.hpp>
#include <amgcl/mpi/coarsening/smoothed_aggregation.hpp>
#include <amgcl/mpi/coarsening/smoothed_aggr_emin.hpp>
#include <amgcl/mpi/coarsening/ruge_stuben.hpp>
#include <amgcl/mpi/coarsening/lair.hpp>
#include <amgcl/mpi/coarsening/line_aggregation.hpp>
#include <amgcl/relaxation/detail/splitting.hpp>
#include <amgcl/mpi/coarsening/as_scalar.hpp>
#include <amgcl/mpi/coarsening/detail/galerkin.hpp>

namespace amgcl {
namespace runtime {
namespace mpi {
namespace coarsening {

enum type {
    ruge_stuben,            ///< Ruge-Stueben coarsening
    aggregation,            ///< Aggregation
    smoothed_aggregation,   ///< Smoothed aggregation
    smoothed_aggr_emin,     ///< Smoothed aggregation with energy minimization
    lair,                   ///< Local approximate ideal restriction
    quality_aggregation,    ///< Aggregation with quality control
    line_aggregation        ///< Coarsening along the lines of strong connections
};

inline std::ostream& operator<<(std::ostream &os, type s)
{
    switch (s) {
        case ruge_stuben:
            return os << "ruge_stuben";
        case aggregation:
            return os << "aggregation";
        case smoothed_aggregation:
            return os << "smoothed_aggregation";
        case smoothed_aggr_emin:
            return os << "smoothed_aggr_emin";
        case lair:
            return os << "lair";
        case quality_aggregation:
            return os << "quality_aggregation";
        case line_aggregation:
            return os << "line_aggregation";
        default:
            return os << "???";
    }
}

inline std::istream& operator>>(std::istream &in, type &s)
{
    std::string val;
    in >> val;

    if (val == "ruge_stuben")
        s = ruge_stuben;
    else if (val == "aggregation")
        s = aggregation;
    else if (val == "smoothed_aggregation")
        s = smoothed_aggregation;
    else if (val == "smoothed_aggr_emin")
        s = smoothed_aggr_emin;
    else if (val == "lair")
        s = lair;
    else if (val == "quality_aggregation")
        s = quality_aggregation;
    else if (val == "line_aggregation")
        s = line_aggregation;
    else
        throw std::invalid_argument("Invalid coarsening value. Valid choices are: "
                "ruge_stuben, aggregation, smoothed_aggregation, smoothed_aggr_emin, lair, quality_aggregation, line_aggregation.");

    return in;
}

namespace detail {

template <class Backend>
struct interface {
    typedef amgcl::mpi::distributed_matrix<Backend> matrix;
    typedef amgcl::mpi::coarsening::detail::galerkin_workspace<Backend> workspace;

    virtual ~interface() {}

    virtual std::tuple< std::shared_ptr<matrix>, std::shared_ptr<matrix> >
    transfer_operators(const matrix &A) = 0;

    virtual std::shared_ptr<matrix>
    coarse_operator(const matrix &A, const matrix &P, const matrix &R) const = 0;

    virtual std::shared_ptr<matrix>
    coarse_operator(const matrix &A, const matrix &P, const matrix &R, workspace &w) const = 0;

    virtual const std::vector<char>* splitting() const = 0;

    virtual unsigned get_block_size() const = 0;

    virtual amgcl::coarsening::nullspace_params* get_near_nullspace() = 0;
};

template <class Backend, class Coarsening>
struct implementation : interface<Backend> {
    typedef typename interface<Backend>::matrix    matrix;
    typedef typename interface<Backend>::workspace workspace;

    Coarsening C;

    implementation(const boost::property_tree::ptree &prm) : C(prm) {}

    std::tuple< std::shared_ptr<matrix>, std::shared_ptr<matrix> >
    transfer_operators(const matrix &A) {
        return C.transfer_operators(A);
    }

    std::shared_ptr<matrix>
    coarse_operator(const matrix &A, const matrix &P, const matrix &R) const {
        return C.coarse_operator(A, P, R);
    }

    std::shared_ptr<matrix>
    coarse_operator(const matrix &A, const matrix &P, const matrix &R, workspace &w) const {
        return C.coarse_operator(A, P, R, w);
    }

    const std::vector<char>* splitting() const {
        return amgcl::relaxation::detail::get_splitting(C, 0);
    }

    unsigned get_block_size() const {
        return block_size(C);
    }

    amgcl::coarsening::nullspace_params* get_near_nullspace() {
        return get_near_nullspace(C, 0);
    }

    template <class T>
    static auto get_near_nullspace(T &c, int) -> decltype(near_nullspace(c)) {
        return near_nullspace(c);
    }

    template <class T>
    static amgcl::coarsening::nullspace_params* get_near_nullspace(T&, long) {
        return nullptr;
    }
};

} // namespace detail

template <class Backend>
struct wrapper {
    typedef amgcl::mpi::distributed_matrix<Backend> matrix;
    typedef amgcl::mpi::coarsening::detail::galerkin_workspace<Backend> workspace;
    typedef boost::property_tree::ptree params;
    typedef typename Backend::value_type value_type;

    type c;

    wrapper(params prm = params())
        : c(prm.get("type", smoothed_aggregation))
    {
        if (!prm.erase("type")) AMGCL_PARAM_MISSING("type");

        // The null-space vectors are only supported by the scalar version of
        // the aggregation.
        typedef std::integral_constant<bool, (math::static_rows<value_type>::value > 1)> is_block;
        const bool as_scalar = is_block::value && prm.get("aggr.nullspace.cols", 0) > 0;

        switch (c) {
            case ruge_stuben:
                create_ruge_stuben(prm, std::is_arithmetic<value_type>());
                break;
            case aggregation:
                if (as_scalar)
                    create_as_scalar<amgcl::mpi::coarsening::aggregation>(prm, is_block());
                else
                    create< amgcl::mpi::coarsening::aggregation<Backend> >(prm);
                break;
            case smoothed_aggregation:
                if (as_scalar)
                    create_as_scalar<amgcl::mpi::coarsening::smoothed_aggregation>(prm, is_block());
                else
                    create< amgcl::mpi::coarsening::smoothed_aggregation<Backend> >(prm);
                break;
            case smoothed_aggr_emin:
                if (as_scalar)
                    create_as_scalar<amgcl::mpi::coarsening::smoothed_aggr_emin>(prm, is_block());
                else
                    create< amgcl::mpi::coarsening::smoothed_aggr_emin<Backend> >(prm);
                break;
            case lair:
                create< amgcl::mpi::coarsening::lair<Backend> >(prm);
                break;
            case quality_aggregation:
                create< amgcl::mpi::coarsening::quality_aggregation<Backend> >(prm);
                break;
            case line_aggregation:
                create< amgcl::mpi::coarsening::line_aggregation<Backend> >(prm);
                break;
            default:
                throw std::invalid_argument("Unsupported coarsening type");
        }
    }

    std::tuple< std::shared_ptr<matrix>, std::shared_ptr<matrix> >
    transfer_operators(const matrix &A) {
        return impl->transfer_operators(A);
    }

    std::shared_ptr<matrix>
    coarse_operator(const matrix &A, const matrix &P, const matrix &R) const {
        return impl->coarse_operator(A, P, R);
    }

    std::shared_ptr<matrix>
    coarse_operator(const matrix &A, const matrix &P, const matrix &R, workspace &w) const {
        return impl->coarse_operator(A, P, R, w);
    }

    /// C/F splitting of the local points found by the last call to transfer_operators().
    /** Returns null if this is not provided by the coarsening. */
    const std::vector<char>* splitting() const {
        return impl->splitting();
    }

    friend unsigned block_size(const wrapper &w) {
        return w.impl->get_block_size();
    }

    friend amgcl::coarsening::nullspace_params* near_nullspace(wrapper &w) {
        return w.impl->get_near_nullspace();
    }

    private:
        std::unique_ptr< detail::interface<Backend> > impl;

        template <class Coarsening>
        void create(const params &prm) {
            impl.reset(new detail::implementation<Backend, Coarsening>(prm));
        }

        void create_ruge_stuben(const params &prm, std::true_type) {
            create< amgcl::mpi::coarsening::ruge_stuben<Backend> >(prm);
        }

        void create_ruge_stuben(const params&, std::false_type) {
            throw std::logic_error("The coarsening is not supported by the backend");
        }

        template <template <class> class Coarsening>
        void create_as_scalar(const params &prm, std::true_type) {
            create<
                typename amgcl::mpi::coarsening::as_scalar<Coarsening>::template type<Backend>
                >(prm);
        }

        template <template <class> class Coarsening>
        void create_as_scalar(const params&, std::false_type) {}
};

} // namespace coarsening
} // namespace mpi
} // namespace runtime
} // namespace amgcl

#endif
