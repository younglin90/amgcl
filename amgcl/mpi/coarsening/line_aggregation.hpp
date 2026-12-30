#ifndef AMGCL_MPI_COARSENING_LINE_AGGREGATION_HPP
#define AMGCL_MPI_COARSENING_LINE_AGGREGATION_HPP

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
 * \file   amgcl/mpi/coarsening/line_aggregation.hpp
 * \brief  Distributed coarsening along the lines of strong connections.
 */

#include <memory>
#include <tuple>

#include <amgcl/backend/builtin.hpp>
#include <amgcl/coarsening/detail/lines.hpp>
#include <amgcl/coarsening/line_aggregation.hpp>
#include <amgcl/mpi/coarsening/smoothed_aggregation.hpp>
#include <amgcl/mpi/detail/local_rows.hpp>
#include <amgcl/mpi/distributed_matrix.hpp>
#include <amgcl/mpi/util.hpp>
#include <amgcl/util.hpp>

namespace amgcl {
namespace mpi {
namespace coarsening {

/// Distributed smoothed aggregation with coarsening along the lines of strong connections.
/**
 * Each process coarsens its own part of the lines as in
 * amgcl::coarsening::line_aggregation, and the aggregates do not cross the
 * boundaries between the processes on this level. The rest of the levels are made
 * by the distributed smoothed_aggregation. Use together with relaxation::line.
 *
 * The method works best when the lines are not cut by the partitioning of the
 * mesh, for example when the partitioner gets the strength of the connections as
 * the weights of the edges.
 */
template <class Backend>
struct line_aggregation : public smoothed_aggregation<Backend> {
    typedef smoothed_aggregation<Backend> Base;
    typedef typename Base::value_type     value_type;
    typedef typename Base::build_matrix   build_matrix;

    typedef amgcl::coarsening::line_aggregation< backend::builtin<value_type> > Local;

    /// Coarsening parameters, see amgcl::coarsening::line_aggregation::params.
    struct params : Base::params {
        float    strength;
        float    ratio;
        unsigned line_levels;
        float    min_part;

        params() {
            const typename Local::params p;
            strength    = p.strength;
            ratio       = p.ratio;
            line_levels = p.line_levels;
            min_part    = p.min_part;
        }

#ifndef AMGCL_NO_BOOST
        params(const boost::property_tree::ptree &p)
            : Base::params(base_params(p))
        {
            const typename Local::params def;
            strength    = p.get("strength",    def.strength);
            ratio       = p.get("ratio",       def.ratio);
            line_levels = p.get("line_levels", def.line_levels);
            min_part    = p.get("min_part",    def.min_part);
        }

        void get(boost::property_tree::ptree &p, const std::string &path) const {
            Base::params::get(p, path);
            AMGCL_PARAMS_EXPORT_VALUE(p, path, strength);
            AMGCL_PARAMS_EXPORT_VALUE(p, path, ratio);
            AMGCL_PARAMS_EXPORT_VALUE(p, path, line_levels);
            AMGCL_PARAMS_EXPORT_VALUE(p, path, min_part);
        }

        private:
            static boost::property_tree::ptree base_params(boost::property_tree::ptree p) {
                for(const char *name : {"strength", "ratio", "line_levels", "min_part"}) p.erase(name);
                return p;
            }
#endif
    };

    params line_prm;

    line_aggregation(const params &prm = params()) : Base(prm), line_prm(prm) {}

    std::tuple<
        std::shared_ptr< distributed_matrix<Backend> >,
        std::shared_ptr< distributed_matrix<Backend> >
        >
    transfer_operators(const distributed_matrix<Backend> &A) {
        auto &prm = this->prm;

        if (line_prm.line_levels && !prm.aggr.nullspace.cols && prm.aggr.block_size == 1) {
            --line_prm.line_levels;

            AMGCL_TIC("lines");
            amgcl::coarsening::detail::matrix_lines lines(
                    *mpi::detail::local_rows(A), line_prm.strength);

            // The aggregates of the other processes are not known here.
            const ptrdiff_t n = A.loc_rows();
            for(ptrdiff_t &i : lines.outer) if (i >= n) i = -1;

            const ptrdiff_t covered = A.comm().reduce(MPI_SUM,
                    static_cast<ptrdiff_t>(lines.idx.size()));
            AMGCL_TOC("lines");

            if (covered && covered >= line_prm.min_part * A.glob_rows()) {
                typename Local::params p;
                p.aggr.eps_strong = prm.aggr.eps_strong;
                p.aggr.symmetrize = prm.aggr.symmetrize;
                p.aggr.eps_signed = prm.aggr.eps_signed;
                p.relax           = prm.relax;
                p.ratio           = line_prm.ratio;

                auto P_loc = Local(p).prolongation(*mpi::detail::lumped_local_rows(A), lines);

                auto P_rem = std::make_shared<build_matrix>();
                P_rem->set_size(n, 0, true);
                P_rem->set_nonzeros(0);

                prm.aggr.eps_strong *= 0.5;

                auto P = std::make_shared< distributed_matrix<Backend> >(A.comm(), P_loc, P_rem);
                return std::make_tuple(P, transpose(*P));
            }
        }

        return Base::transfer_operators(A);
    }
};

} // namespace coarsening
} // namespace mpi
} // namespace amgcl

#endif
