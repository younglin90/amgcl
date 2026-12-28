#ifndef AMGCL_MPI_COARSENING_SMOOTHED_AGGREGATION_HPP
#define AMGCL_MPI_COARSENING_SMOOTHED_AGGREGATION_HPP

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
 * \file   amgcl/mpi/coarsening/smoothed_aggregation.hpp
 * \author Denis Demidov <dennis.demidov@gmail.com>
 * \brief  Distributed smoothed aggregation coarsening scheme.
 */

#include <tuple>
#include <limits>
#include <memory>

#include <amgcl/backend/builtin.hpp>
#include <amgcl/util.hpp>
#include <amgcl/coarsening/detail/galerkin.hpp>
#include <amgcl/coarsening/detail/strength.hpp>
#include <amgcl/mpi/util.hpp>
#include <amgcl/mpi/distributed_matrix.hpp>
#include <amgcl/mpi/coarsening/detail/galerkin.hpp>
#include <amgcl/mpi/coarsening/pmis.hpp>

namespace amgcl {
namespace mpi {
namespace coarsening {

template <class Backend>
struct smoothed_aggregation {
    typedef typename Backend::value_type value_type;
    typedef typename math::scalar_of<value_type>::type scalar_type;
    typedef backend::crs<value_type> build_matrix;

    struct params {
        // aggregation params
        typedef typename pmis<Backend>::params aggr_params;
        aggr_params aggr;

        /// Relaxation factor.
        scalar_type relax;

        // Estimate the matrix spectral radius.
        // This usually improves convergence rate and results in faster solves,
        // but costs some time during setup.
        bool estimate_spectral_radius;

        // Number of power iterations to apply for the spectral radius
        // estimation. Use Gershgorin disk theorem when power_iters = 0.
        int power_iters;

        // Distributed lumping of the weak connections, see
        // amgcl::coarsening::smoothed_aggregation::params.
        bool distributed_lumping;

        /// Opt in to pressure interpolation selection on the finest matrix.
        bool pressure_interpolation = false;

        params()
            : relax(1.0f), estimate_spectral_radius(false), power_iters(0),
              distributed_lumping(false)
        { }

#ifndef AMGCL_NO_BOOST
        params(const boost::property_tree::ptree &p)
            : AMGCL_PARAMS_IMPORT_CHILD(p, aggr),
              AMGCL_PARAMS_IMPORT_VALUE(p, relax),
              AMGCL_PARAMS_IMPORT_VALUE(p, estimate_spectral_radius),
              AMGCL_PARAMS_IMPORT_VALUE(p, power_iters),
              AMGCL_PARAMS_IMPORT_VALUE(p, distributed_lumping),
              AMGCL_PARAMS_IMPORT_VALUE(p, pressure_interpolation)
        {
            check_params(p, {"aggr", "relax", "estimate_spectral_radius", "power_iters", "distributed_lumping", "pressure_interpolation"});
        }

        void get(boost::property_tree::ptree &p, const std::string &path) const {
            AMGCL_PARAMS_EXPORT_CHILD(p, path, aggr);
            AMGCL_PARAMS_EXPORT_VALUE(p, path, relax);
            AMGCL_PARAMS_EXPORT_VALUE(p, path, estimate_spectral_radius);
            AMGCL_PARAMS_EXPORT_VALUE(p, path, power_iters);
            AMGCL_PARAMS_EXPORT_VALUE(p, path, distributed_lumping);
            AMGCL_PARAMS_EXPORT_VALUE(p, path, pressure_interpolation);
        }
#endif
    } prm;

    smoothed_aggregation(const params &prm = params()) : prm(prm) {}

    std::tuple<
        std::shared_ptr< distributed_matrix<Backend> >,
        std::shared_ptr< distributed_matrix<Backend> >
        >
    transfer_operators(const distributed_matrix<Backend> &A) {
        typedef distributed_matrix<Backend> DM;
        typedef backend::crs<char> bool_matrix;

        pmis<Backend> aggr(A, prm.aggr);
        prm.aggr.eps_strong *= 0.5;

        const build_matrix &A_loc = *A.local();
        const build_matrix &A_rem = *A.remote();

        bool_matrix &S_loc = *aggr.conn->local();
        bool_matrix &S_rem = *aggr.conn->remote();

        AMGCL_TIC("filtered matrix");
        ptrdiff_t n = A.loc_rows();

        scalar_type omega = prm.relax;
        if (prm.estimate_spectral_radius) {
            const scalar_type radius = backend::spectral_radius<true>(A, prm.power_iters);
            // The zero-iteration row-sum bound is local. Only branch into
            // collectives on a communicator-wide condition. Pick one
            // multiplier for the hierarchy and retain local denominators.
            if (prm.pressure_interpolation && !prm.power_iters && A.comm().size > 1) {
                const auto remote = A.comm().reduce(MPI_SUM,ptrdiff_t(A_rem.nnz));
                if (remote > A.glob_rows()) {
                    // Collect both extremes in one reduction. Ignore ranks
                    // with no fine rows when comparing interpolation weights.
                    scalar_type bounds[] = {n ? radius : scalar_type(0),
                        n ? -radius : -(std::numeric_limits<scalar_type>::max)()};
                    MPI_Allreduce(MPI_IN_PLACE, bounds, 2, datatype<scalar_type>(),
                            MPI_MAX, A.comm());
                    if (prm.relax == scalar_type(1) && bounds[0] >= scalar_type(4)
                            && bounds[0] > scalar_type(1.1) * -bounds[1])
                        omega = prm.relax = scalar_type(1.4);
                }
            }
            prm.pressure_interpolation = false;
            omega *= static_cast<scalar_type>(4.0/3) / radius;
        } else {
            omega *= static_cast<scalar_type>(2.0/3);
        }

        auto af_loc = std::make_shared<build_matrix>();
        auto af_rem = std::make_shared<build_matrix>();

        build_matrix &Af_loc = *af_loc;
        build_matrix &Af_rem = *af_rem;

        backend::numa_vector<value_type> Af_loc_val(S_loc.nnz, false);
        backend::numa_vector<value_type> Af_rem_val(S_rem.nnz, false);

        Af_loc.own_data = false;
        Af_loc.nrows = S_loc.nrows;
        Af_loc.ncols = S_loc.ncols;
        Af_loc.nnz   = S_loc.nnz;
        Af_loc.ptr   = S_loc.ptr;
        Af_loc.col   = S_loc.col;
        Af_loc.val   = Af_loc_val.data();

        Af_rem.own_data = false;
        Af_rem.nrows = S_rem.nrows;
        Af_rem.ncols = S_rem.ncols;
        Af_rem.nnz   = S_rem.nnz;
        Af_rem.ptr   = S_rem.ptr;
        Af_rem.col   = S_rem.col;
        Af_rem.val   = Af_rem_val.data();

        backend::numa_vector<value_type> Df(n, false);

#pragma omp parallel for
        for(ptrdiff_t i = 0; i < n; ++i) {
            ptrdiff_t loc_head = Af_loc.ptr[i];
            ptrdiff_t rem_head = Af_rem.ptr[i];

            value_type dia_f = math::zero<value_type>();

            for(ptrdiff_t j = A_loc.ptr[i], e = A_loc.ptr[i+1]; j < e; ++j)
                if (A_loc.col[j] == i || !S_loc.val[j]) dia_f += A_loc.val[j];

            for(ptrdiff_t j = A_rem.ptr[i], e = A_rem.ptr[i+1]; j < e; ++j)
                if (!S_rem.val[j]) dia_f += A_rem.val[j];

            amgcl::coarsening::detail::distributed_lumping<value_type> lump;
            if (prm.distributed_lumping) {
                for(ptrdiff_t j = A_loc.ptr[i], e = A_loc.ptr[i+1]; j < e; ++j) {
                    if (A_loc.col[j] == i)  lump.keep_diagonal(A_loc.val[j]);
                    else if (S_loc.val[j])  lump.keep(A_loc.val[j]);
                    else                    lump.drop(A_loc.val[j]);
                }

                for(ptrdiff_t j = A_rem.ptr[i], e = A_rem.ptr[i+1]; j < e; ++j) {
                    if (S_rem.val[j]) lump.keep(A_rem.val[j]);
                    else              lump.drop(A_rem.val[j]);
                }
            }
            const bool distribute = prm.distributed_lumping && lump.required();
            if (distribute) dia_f = lump(lump.dia);

            dia_f = -omega * math::inverse(dia_f);

            for(ptrdiff_t j = A_loc.ptr[i], e = A_loc.ptr[i+1]; j < e; ++j) {
                if (A_loc.col[j] == i) {
                    Af_loc.val[loc_head++] = (1 - omega) * math::identity<value_type>();
                } else if(S_loc.val[j]) {
                    Af_loc.val[loc_head++] = dia_f * (distribute ? lump(A_loc.val[j]) : A_loc.val[j]);
                }
            }

            for(ptrdiff_t j = A_rem.ptr[i], e = A_rem.ptr[i+1]; j < e; ++j) {
                if (S_rem.val[j]) {
                    Af_rem.val[rem_head++] = dia_f * (distribute ? lump(A_rem.val[j]) : A_rem.val[j]);
                }
            }
        }

        auto Af = std::make_shared<DM>(A.row_partition(),
                std::make_shared< comm_pattern<Backend> >(aggr.conn->cpat()),
                aggr.conn->glob_nonzeros(), af_loc, af_rem);
        AMGCL_TOC("filtered matrix");

        // 5. Smooth tentative prolongation with the filtered matrix.
        AMGCL_TIC("smoothing");
        auto P = product(*Af, *aggr.p_tent);
        AMGCL_TOC("smoothing");

        return std::make_tuple(P, transpose(*P));
    }

    std::shared_ptr< distributed_matrix<Backend> >
    coarse_operator(
            const distributed_matrix<Backend> &A,
            const distributed_matrix<Backend> &P,
            const distributed_matrix<Backend> &R
            ) const
    {
        return detail::galerkin(A, P, R);
    }

    /// Same as above, but reuses the sparsity patterns saved in the workspace.
    std::shared_ptr< distributed_matrix<Backend> >
    coarse_operator(
            const distributed_matrix<Backend> &A,
            const distributed_matrix<Backend> &P,
            const distributed_matrix<Backend> &R,
            detail::galerkin_workspace<Backend> &w
            ) const
    {
        return w(A, P, R);
    }

};

template <class Backend>
unsigned block_size(const smoothed_aggregation<Backend> &c) {
    return c.prm.aggr.block_size;
}

/// The near null-space vectors for the next level (follow the matrix rows).
template <class Backend>
amgcl::coarsening::nullspace_params* near_nullspace(smoothed_aggregation<Backend> &c) {
    return &c.prm.aggr.nullspace;
}

} // namespace coarsening
} // namespace mpi
} // namespace amgcl

#endif
