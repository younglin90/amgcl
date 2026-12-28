#ifndef AMGCL_COARSENING_SMOOTHED_AGGREGATION_HPP
#define AMGCL_COARSENING_SMOOTHED_AGGREGATION_HPP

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
 * \file   amgcl/coarsening/smoothed_aggregation.hpp
 * \author Denis Demidov <dennis.demidov@gmail.com>
 * \brief  Smoothed aggregation coarsening scheme.
 */

#ifdef _OPENMP
#  include <omp.h>
#endif

#include <tuple>
#include <memory>

#include <amgcl/backend/builtin.hpp>
#include <amgcl/coarsening/detail/galerkin.hpp>
#include <amgcl/coarsening/pointwise_aggregates.hpp>
#include <amgcl/coarsening/tentative_prolongation.hpp>
#include <amgcl/coarsening/detail/strength.hpp>
#include <amgcl/util.hpp>

namespace amgcl {
namespace coarsening {

/// Smoothed aggregation coarsening.
/**
 * \ingroup coarsening
 * \sa \cite Vanek1996
 */
template <class Backend>
struct smoothed_aggregation {
    typedef pointwise_aggregates Aggregates;

    /// Coarsening parameters
    struct params {
        /// Aggregation parameters.
        Aggregates::params aggr;

        /// Near nullspace parameters.
        nullspace_params nullspace;

        /// Relaxation factor.
        /**
         * Used as a scaling for the damping factor omega.
         * When estimate_spectral_radius is set, then
         *   omega = relax * (4/3) / rho.
         * Otherwise
         *   omega = relax * (2/3).
         *
         * Piecewise constant prolongation \f$\tilde P\f$ from non-smoothed
         * aggregation is improved by a smoothing to get the final prolongation
         * matrix \f$P\f$. Simple Jacobi smoother is used here, giving the
         * prolongation matrix
         * \f[P = \left( I - \omega D^{-1} A^F \right) \tilde P.\f]
         * Here \f$A^F = (a_{ij}^F)\f$ is the filtered matrix given by
         * \f[
         * a_{ij}^F =
         * \begin{cases}
         * a_{ij} \quad \text{if} \; j \in N_i\\
         * 0 \quad \text{otherwise}
         * \end{cases}, \quad \text{if}\; i \neq j,
         * \quad a_{ii}^F = a_{ii} - \sum\limits_{j=1,j\neq i}^n
         * \left(a_{ij} - a_{ij}^F \right),
         * \f]
         * where \f$N_i\f$ is the set of variables, strongly coupled to
         * variable \f$i\f$, and \f$D\f$ denotes the diagonal of \f$A^F\f$.
         */
        float relax;

        // Estimate the matrix spectral radius.
        // This usually improves convergence rate and results in faster solves,
        // but costs some time during setup.
        bool estimate_spectral_radius;

        // Number of power iterations to apply for the spectral radius
        // estimation. Use Gershgorin disk theorem when power_iters = 0.
        int power_iters;

        /// Distributed lumping of the weak connections.
        /**
         * The weak connections in the definition of \f$A^F\f$ are lumped to the
         * diagonal. This may make the diagonal small, or even change its sign,
         * when the sum of the weak connections is negative. With this option
         * such a sum is distributed between all of the remaining elements of the
         * row in proportion to their magnitudes, which preserves the signs (C.
         * M. Siefert, R. S. Tuminaro, D. J. Sunderland, Improving Smoothed
         * Aggregation AMG Robustness on Stretched Mesh Applications,
         * arXiv:2601.20119).
         */
        bool distributed_lumping;

        params()
            : relax(1.0f), estimate_spectral_radius(false), power_iters(0),
              distributed_lumping(false)
        { }

#ifndef AMGCL_NO_BOOST
        params(const boost::property_tree::ptree &p)
            : AMGCL_PARAMS_IMPORT_CHILD(p, aggr),
              AMGCL_PARAMS_IMPORT_CHILD(p, nullspace),
              AMGCL_PARAMS_IMPORT_VALUE(p, relax),
              AMGCL_PARAMS_IMPORT_VALUE(p, estimate_spectral_radius),
              AMGCL_PARAMS_IMPORT_VALUE(p, power_iters),
              AMGCL_PARAMS_IMPORT_VALUE(p, distributed_lumping)
        {
            check_params(p, {"aggr", "nullspace", "relax", "estimate_spectral_radius", "power_iters", "distributed_lumping"});
        }

        void get(boost::property_tree::ptree &p, const std::string &path) const {
            AMGCL_PARAMS_EXPORT_CHILD(p, path, aggr);
            AMGCL_PARAMS_EXPORT_CHILD(p, path, nullspace);
            AMGCL_PARAMS_EXPORT_VALUE(p, path, relax);
            AMGCL_PARAMS_EXPORT_VALUE(p, path, estimate_spectral_radius);
            AMGCL_PARAMS_EXPORT_VALUE(p, path, power_iters);
            AMGCL_PARAMS_EXPORT_VALUE(p, path, distributed_lumping);
        }
#endif
    } prm;

    smoothed_aggregation(const params &prm = params()) : prm(prm) {}

    /// \copydoc amgcl::coarsening::aggregation::transfer_operators
    template <class Matrix>
    std::tuple< std::shared_ptr<Matrix>, std::shared_ptr<Matrix> >
    transfer_operators(const Matrix &A) {
        auto P = prolongation(A);
        return std::make_tuple(P, transpose(*P));
    }

protected:
    // Derived transfer filters can defer the transpose until P is final.
    template <class Matrix>
    std::shared_ptr<Matrix> prolongation(const Matrix &A) {
        typedef typename backend::value_type<Matrix>::type value_type;
        typedef typename backend::col_type<Matrix>::type col_type;
        typedef typename math::scalar_of<value_type>::type scalar_type;

        const size_t n = rows(A);

        AMGCL_TIC("aggregates");
        Aggregates aggr(A, prm.aggr, prm.nullspace.cols);
        prm.aggr.region.reset();
        prm.aggr.eps_strong *= 0.5;
        AMGCL_TOC("aggregates");

        auto P_tent = tentative_prolongation<Matrix>(
                n, aggr.count, aggr.id, prm.nullspace, prm.aggr.block_size
                );

        auto P = std::make_shared<Matrix>();
        P->set_size(rows(*P_tent), cols(*P_tent));

        scalar_type omega = prm.relax;
        if (prm.estimate_spectral_radius) {
            omega *= static_cast<scalar_type>(4.0/3) / backend::spectral_radius<true>(A, prm.power_iters);
        } else {
            omega *= static_cast<scalar_type>(2.0/3);
        }

        AMGCL_TIC("smoothing");
        // Skip weak off-diagonal connections.
        auto skip = [&](ptrdiff_t i, ptrdiff_t j) {
            return static_cast<ptrdiff_t>(A.col[j]) != i && !aggr.strong_connection[j];
        };

        backend::assemble_rows(*P,
                [&](ptrdiff_t i) {
                    ptrdiff_t w = 0;
                    for(ptrdiff_t j = A.ptr[i], e = A.ptr[i+1]; j < e; ++j) {
                        if (skip(i, j)) continue;
                        const ptrdiff_t c = A.col[j];
                        w += P_tent->ptr[c+1] - P_tent->ptr[c];
                    }
                    return w;
                },
                [&](ptrdiff_t i, backend::row_accumulator<col_type, value_type> &row) {
                    // Diagonal of the filtered matrix is the original matrix
                    // diagonal minus its weak connections.
                    value_type dia = math::zero<value_type>();
                    for(ptrdiff_t j = A.ptr[i], e = A.ptr[i+1]; j < e; ++j) {
                        if (A.col[j] == i || !aggr.strong_connection[j])
                            dia += A.val[j];
                    }

                    detail::distributed_lumping<value_type> lump;
                    if (prm.distributed_lumping) {
                        for(ptrdiff_t j = A.ptr[i], e = A.ptr[i+1]; j < e; ++j) {
                            if (A.col[j] == i)                  lump.keep_diagonal(A.val[j]);
                            else if (aggr.strong_connection[j]) lump.keep(A.val[j]);
                            else                                lump.drop(A.val[j]);
                        }
                    }
                    const bool distribute = prm.distributed_lumping && lump.required();
                    if (distribute) dia = lump(lump.dia);

                    if (!math::is_zero(dia)) dia = -omega * math::inverse(dia);

                    for(ptrdiff_t ja = A.ptr[i], ea = A.ptr[i + 1]; ja < ea; ++ja) {
                        if (skip(i, ja)) continue;

                        const ptrdiff_t ca = A.col[ja];
                        const value_type va = (ca == i)
                            ? static_cast<value_type>(static_cast<scalar_type>(1 - omega) * math::identity<value_type>())
                            : static_cast<value_type>(dia * (distribute ? lump(A.val[ja]) : static_cast<value_type>(A.val[ja])));

                        for(ptrdiff_t jp = P_tent->ptr[ca], ep = P_tent->ptr[ca+1]; jp < ep; ++jp)
                            row.add(P_tent->col[jp], va * P_tent->val[jp]);
                    }
                });
        AMGCL_TOC("smoothing");

        return P;
    }

public:
    /// \copydoc amgcl::coarsening::aggregation::coarse_operator
    template <class Matrix>
    std::shared_ptr<Matrix>
    coarse_operator(const Matrix &A, const Matrix &P, const Matrix &R) const {
        return detail::galerkin(A, P, R);
    }

    /// Same as above, but reuses the sparsity patterns saved in the workspace.
    template <class Matrix>
    std::shared_ptr<Matrix>
    coarse_operator(const Matrix &A, const Matrix &P, const Matrix &R,
            detail::galerkin_workspace<Matrix> &w) const
    {
        return detail::galerkin(A, P, R, w);
    }
};

} // namespace coarsening
} // namespace amgcl

#endif
