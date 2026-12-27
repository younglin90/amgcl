#ifndef AMGCL_COARSENING_QUALITY_AGGREGATION_HPP
#define AMGCL_COARSENING_QUALITY_AGGREGATION_HPP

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
 * \file   amgcl/coarsening/quality_aggregation.hpp
 * \brief  Non-smoothed aggregation with quality control.
 */

#include <memory>
#include <tuple>

#include <amgcl/backend/builtin.hpp>
#include <amgcl/coarsening/detail/scaled_galerkin.hpp>
#include <amgcl/coarsening/quality_aggregates.hpp>
#include <amgcl/coarsening/tentative_prolongation.hpp>
#include <amgcl/util.hpp>

namespace amgcl {
namespace coarsening {

/// Non-smoothed aggregation with quality control.
/**
 * The interpolation is piecewise constant, and the aggregates are provided by
 * quality_aggregates. The coarse matrices are as sparse as the system matrix,
 * but the levels are coarsened slowly, and the V-cycle is not efficient enough.
 * The coarsening is supposed to be used with the K-cycle (cycle_kind::krylov).
 *
 * Near nullspace vectors are not supported.
 *
 * \ingroup coarsening
 */
template <class Backend>
struct quality_aggregation {
    typedef quality_aggregates Aggregates;

    /// Coarsening parameters.
    struct params {
        /// Aggregation parameters.
        Aggregates::params aggr;

        /// Over-interpolation factor \f$\alpha\f$.
        /**
         * The coarse matrix is divided by the factor, see
         * aggregation::params::over_interp. The factor does not matter with the
         * K-cycle, because the optimal scaling is found there.
         */
        float over_interp;

        params() : over_interp(1.0f) {}

#ifndef AMGCL_NO_BOOST
        params(const boost::property_tree::ptree &p)
            : AMGCL_PARAMS_IMPORT_CHILD(p, aggr),
              AMGCL_PARAMS_IMPORT_VALUE(p, over_interp)
        {
            check_params(p, {"aggr", "over_interp"});
        }

        void get(boost::property_tree::ptree &p, const std::string &path) const {
            AMGCL_PARAMS_EXPORT_CHILD(p, path, aggr);
            AMGCL_PARAMS_EXPORT_VALUE(p, path, over_interp);
        }
#endif
    } prm;

    quality_aggregation(const params &prm = params()) : prm(prm) {}

    /// Creates transfer operators for the given system matrix.
    /**
     * \param A The system matrix. Its rows should be sorted.
     * \returns A tuple of prolongation and restriction operators.
     */
    template <class Matrix>
    std::tuple<
        std::shared_ptr<Matrix>,
        std::shared_ptr<Matrix>
        >
    transfer_operators(const Matrix &A) {
        AMGCL_TIC("aggregates");
        Aggregates aggr(A, prm.aggr);
        AMGCL_TOC("aggregates");

        if (!aggr.count || aggr.stalled) throw error::empty_level();

        AMGCL_TIC("interpolation");
        nullspace_params constant;
        auto P = tentative_prolongation<Matrix>(
                rows(A), aggr.count, aggr.id, constant, prm.aggr.block_size);
        AMGCL_TOC("interpolation");

        return std::make_tuple(P, transpose(*P));
    }

    /// Creates system matrix for the coarser level.
    /**
     * \param A The system matrix at the finer level.
     * \param P Prolongation operator returned by transfer_operators().
     * \param R Restriction operator returned by transfer_operators().
     * \returns System matrix for the coarser level.
     */
    template <class Matrix>
    std::shared_ptr<Matrix>
    coarse_operator(const Matrix &A, const Matrix &P, const Matrix &R) const {
        return detail::scaled_galerkin(A, P, R, 1 / prm.over_interp);
    }

    /// Same as above, but reuses the sparsity patterns saved in the workspace.
    template <class Matrix>
    std::shared_ptr<Matrix>
    coarse_operator(const Matrix &A, const Matrix &P, const Matrix &R,
            detail::galerkin_workspace<Matrix> &w) const
    {
        return detail::scaled_galerkin(A, P, R, 1 / prm.over_interp, w);
    }
};

} // namespace coarsening
} // namespace amgcl

#endif
