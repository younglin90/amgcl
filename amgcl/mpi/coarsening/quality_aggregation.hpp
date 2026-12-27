#ifndef AMGCL_MPI_COARSENING_QUALITY_AGGREGATION_HPP
#define AMGCL_MPI_COARSENING_QUALITY_AGGREGATION_HPP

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
 * \file   amgcl/mpi/coarsening/quality_aggregation.hpp
 * \brief  Distributed non-smoothed aggregation with quality control.
 */

#include <algorithm>
#include <cmath>
#include <memory>
#include <tuple>
#include <utility>
#include <vector>

#include <amgcl/backend/builtin.hpp>
#include <amgcl/util.hpp>
#include <amgcl/coarsening/quality_aggregation.hpp>
#include <amgcl/mpi/util.hpp>
#include <amgcl/mpi/distributed_matrix.hpp>
#include <amgcl/mpi/coarsening/detail/galerkin.hpp>

namespace amgcl {
namespace mpi {
namespace coarsening {

/// Distributed non-smoothed aggregation with quality control.
/**
 * The aggregates do not cross the boundaries between the MPI processes. The
 * connections with the other processes are taken into account in the quality of
 * the aggregates, so the bound for the convergence rate still holds.
 *
 * \sa amgcl::coarsening::quality_aggregation
 */
template <class Backend>
struct quality_aggregation {
    typedef typename Backend::value_type value_type;
    typedef backend::crs<value_type>     build_matrix;
    typedef distributed_matrix<Backend>  matrix;

    typedef amgcl::coarsening::quality_aggregates Aggregates;

    typedef typename amgcl::coarsening::quality_aggregation<Backend>::params params;
    params prm;

    quality_aggregation(const params &prm = params()) : prm(prm) {}

    std::tuple< std::shared_ptr<matrix>, std::shared_ptr<matrix> >
    transfer_operators(const matrix &A) {
        communicator comm = A.comm();
        const build_matrix &A_loc = *A.local();
        const ptrdiff_t n = A_loc.nrows;

        AMGCL_TIC("aggregates");
        Aggregates aggr(A_loc, prm.aggr, external(A));

        // Whether at least one of the processes is able to coarsen its part.
        const bool good = comm.reduce(MPI_MAX,
                static_cast<int>(aggr.count > 0 && !aggr.stalled)) > 0;

        if (!good) {
            // Results in an empty coarse level.
            aggr.count = 0;
            std::fill(aggr.id.begin(), aggr.id.end(),
                    static_cast<ptrdiff_t>(Aggregates::removed));
        }
        AMGCL_TOC("aggregates");

        AMGCL_TIC("interpolation");
        amgcl::coarsening::nullspace_params constant;
        auto p_loc = amgcl::coarsening::tentative_prolongation<build_matrix>(
                n, aggr.count, aggr.id, constant, prm.aggr.block_size);

        auto p_rem = std::make_shared<build_matrix>();
        p_rem->set_size(n, 0, true);
        p_rem->set_nonzeros(0);

        auto P = std::make_shared<matrix>(comm, p_loc, p_rem);
        AMGCL_TOC("interpolation");

        return std::make_tuple(P, transpose(*P));
    }

    std::shared_ptr<matrix>
    coarse_operator(const matrix &A, const matrix &P, const matrix &R) const {
        auto Ac = detail::galerkin(A, P, R);
        scale(*Ac, 1 / prm.over_interp);
        return Ac;
    }

    /// Same as above, but reuses the sparsity patterns saved in the workspace.
    std::shared_ptr<matrix>
    coarse_operator(const matrix &A, const matrix &P, const matrix &R,
            detail::galerkin_workspace<Backend> &w) const
    {
        auto a = w(A, P, R);
        scale(*a, 1 / prm.over_interp);
        return a;
    }

    private:
        // Connections with the variables that belong to the other processes.
        Aggregates::external external(const matrix &A) const {
            auto T = transpose(A);

            const build_matrix &A_rem = *A.remote();
            const build_matrix &T_rem = *T->remote();

            const ptrdiff_t bs = prm.aggr.block_size;
            const ptrdiff_t n  = A_rem.nrows / bs;

            Aggregates::external ext;
            ext.sum.resize(n);
            ext.abs.resize(n);

#pragma omp parallel
            {
                std::vector< std::pair<ptrdiff_t, double> > row;

#pragma omp for
                for(ptrdiff_t i = 0; i < n; ++i) {
                    row.clear();
                    for(ptrdiff_t k = 0; k < bs; ++k) {
                        append(A_rem, i * bs + k, k, bs, row);
                        append(T_rem, i * bs + k, k, bs, row);
                    }

                    std::sort(row.begin(), row.end());

                    double sum = 0, abs = 0;
                    for(size_t j = 0; j < row.size(); ) {
                        const ptrdiff_t c = row[j].first;
                        double v = 0;
                        for(; j < row.size() && row[j].first == c; ++j) v += row[j].second;
                        v   *= 0.5 / bs;
                        sum += v;
                        abs += std::abs(v);
                    }

                    ext.sum[i] = sum;
                    ext.abs[i] = abs;
                }
            }

            return ext;
        }

        static void append(const build_matrix &A, ptrdiff_t i, ptrdiff_t k, ptrdiff_t bs,
                std::vector< std::pair<ptrdiff_t, double> > &row)
        {
            for(ptrdiff_t j = A.ptr[i], e = A.ptr[i+1]; j < e; ++j)
                if (A.col[j] % bs == k)
                    row.push_back(std::make_pair(
                                static_cast<ptrdiff_t>(A.col[j] / bs), Aggregates::reduce(A.val[j])));
        }
};

template <class Backend>
unsigned block_size(const quality_aggregation<Backend> &c) {
    return c.prm.aggr.block_size;
}

} // namespace coarsening
} // namespace mpi
} // namespace amgcl

#endif
