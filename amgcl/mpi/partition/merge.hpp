#ifndef AMGCL_MPI_REPARTITION_MERGE_HPP
#define AMGCL_MPI_REPARTITION_MERGE_HPP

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
 * \file   amgcl/mpi/partition/merge.hpp
 * \author Denis Demidov <dennis.demidov@gmail.com>
 * \brief  Dummy partitioner (merges consecutive domains together).
 */

#include <memory>
#include <numeric>
#include <vector>
#include <algorithm>

#include <amgcl/backend/interface.hpp>
#include <amgcl/value_type/interface.hpp>
#include <amgcl/mpi/util.hpp>
#include <amgcl/mpi/distributed_matrix.hpp>
#include <amgcl/mpi/partition/util.hpp>

namespace amgcl {
namespace mpi {
namespace partition {

template <class Backend>
struct merge {
    typedef typename Backend::value_type value_type;
    typedef distributed_matrix<Backend>  matrix;

    struct params {
        /// Enable the repartitioning.
        bool      enable;

        /// Merge the domains when there are fewer rows per process on average.
        /**
         * The time of exchanging the messages dominates the work on small
         * domains, so it is faster to leave some of the processes idle.
         */
        ptrdiff_t min_per_proc;

        /// The number of consecutive processes to merge into one.
        int       shrink_ratio;

        /// Select leaders by row count instead of a fixed number of ranks.
        ptrdiff_t target_rows;

        /// Coarse-grid policy for scalar pressure systems. Apply before
        /// user overrides, leaving generic AMG and small teams unchanged.
        static params pressure(int ranks, bool reordered = false) {
            params p;
            // A successful pressure reordering already removed at least half
            // the cut. Avoid a second aggressive redistribution on wide teams.
            if (ranks >= 8 && reordered) return p;
            if (ranks >= 4) {
                // Trade small halo exchanges for larger local ILU blocks.
                // Count rows globally when choosing the number of leaders.
                p.min_per_proc = 1400;
                p.target_rows = ranks >= 8 ? 2048 : 4096;
            }
            return p;
        }

        params() :
            enable(true), min_per_proc(200), shrink_ratio(8), target_rows(0)
        {}

#ifndef AMGCL_NO_BOOST
        params(const boost::property_tree::ptree &p)
            : AMGCL_PARAMS_IMPORT_VALUE(p, enable),
              AMGCL_PARAMS_IMPORT_VALUE(p, min_per_proc),
              AMGCL_PARAMS_IMPORT_VALUE(p, shrink_ratio),
              AMGCL_PARAMS_IMPORT_VALUE(p, target_rows)
        {
            check_params(p, {"enable", "min_per_proc", "shrink_ratio", "target_rows"});
        }

        void get(
                boost::property_tree::ptree &p,
                const std::string &path = ""
                ) const
        {
            AMGCL_PARAMS_EXPORT_VALUE(p, path, enable);
            AMGCL_PARAMS_EXPORT_VALUE(p, path, min_per_proc);
            AMGCL_PARAMS_EXPORT_VALUE(p, path, shrink_ratio);
            AMGCL_PARAMS_EXPORT_VALUE(p, path, target_rows);
        }
#endif
    } prm;

    merge(const params &prm = params()) : prm(prm) {}

    bool is_needed(const matrix &A) const {
        if (!prm.enable) return false;

        communicator comm = A.comm();
        const std::vector<ptrdiff_t> &row_dom = *A.row_partition();

        int non_empty = 0;
        for(int i = 0; i < comm.size; ++i)
            if (row_dom[i+1] > row_dom[i]) ++non_empty;

        return (non_empty > 1) && (row_dom.back() <= prm.min_per_proc * non_empty);
    }

    std::shared_ptr<matrix> operator()(const matrix &A, unsigned /*block_size*/ = 1) const {
        communicator comm = A.comm();
        ptrdiff_t nrows = A.loc_rows();

        const std::vector<ptrdiff_t> &row_dom = *A.row_partition();
        std::vector<ptrdiff_t> col_dom(comm.size + 1, 0);

        // Each group of the consecutive non-empty domains is merged into the
        // first one, so that the rows stay as close as possible to where they
        // were, and the remaining domains are spread among the compute nodes.
        const int ratio = std::max(2, prm.shrink_ratio);
        // Place contiguous domains into bins by their midpoint. Do not split
        // a domain (and hence never split a block). Empty ranks stay empty.
        ptrdiff_t bins = 0;
        if (prm.target_rows > 0 && row_dom.back() > 0) {
            int active = 0;
            for(int i = 0; i < comm.size; ++i)
                active += row_dom[i+1] > row_dom[i];
            bins = (std::min)(1 + (row_dom.back()-1) / prm.target_rows,
                    static_cast<ptrdiff_t>((std::max)(1,active/2)));
        }
        const ptrdiff_t width = bins ? 1 + (row_dom.back()-1) / bins : 0;
        ptrdiff_t previous = -1;
        for(int i = 0, active = 0, leader = 0; i < comm.size; ++i) {
            const ptrdiff_t m = row_dom[i+1] - row_dom[i];
            if (!m) continue;
            const ptrdiff_t group = width ? (row_dom[i] + m/2) / width : active++ / ratio;
            if (group != previous) leader = i;
            previous = group;
            col_dom[leader + 1] += m;
        }
        std::partial_sum(col_dom.begin(), col_dom.end(), col_dom.begin());

        ptrdiff_t row_beg = row_dom[comm.rank];
        ptrdiff_t col_beg = col_dom[comm.rank];
        ptrdiff_t col_end = col_dom[comm.rank + 1];

        std::vector<ptrdiff_t> perm(nrows);
        for(ptrdiff_t i = 0; i < nrows; ++i) {
            perm[i] = i + row_beg;
        }

        return graph_perm_matrix<Backend>(comm, col_beg, col_end, perm);
    }

};


} // namespace partition
} // namespace mpi
} // namespace amgcl

#endif
