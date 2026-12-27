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
#include <cmath>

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

        /// Cost per peer and transferred scalar in equivalent nonzeros.
        /// Positive message_cost enables weighted placement and a cost guard.
        double message_cost;
        double value_cost;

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
            enable(true), min_per_proc(200), shrink_ratio(8), target_rows(0),
            message_cost(0), value_cost(1)
        {}

#ifndef AMGCL_NO_BOOST
        params(const boost::property_tree::ptree &p)
            : AMGCL_PARAMS_IMPORT_VALUE(p, enable),
              AMGCL_PARAMS_IMPORT_VALUE(p, min_per_proc),
              AMGCL_PARAMS_IMPORT_VALUE(p, shrink_ratio),
              AMGCL_PARAMS_IMPORT_VALUE(p, target_rows),
              AMGCL_PARAMS_IMPORT_VALUE(p, message_cost),
              AMGCL_PARAMS_IMPORT_VALUE(p, value_cost)
        {
            check_params(p, {"enable", "min_per_proc", "shrink_ratio", "target_rows",
                        "message_cost", "value_cost"});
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
            AMGCL_PARAMS_EXPORT_VALUE(p, path, message_cost);
            AMGCL_PARAMS_EXPORT_VALUE(p, path, value_cost);
        }
#endif
    } prm;

    merge(const params &prm = params()) : prm(prm) {
        precondition(std::isfinite(prm.message_cost) && prm.message_cost >= 0 &&
                std::isfinite(prm.value_cost) && prm.value_cost >= 0,
                "merge: invalid communication costs");
    }

    // Identical parameters on all ranks are required. The optional model adds
    // collectives only during setup and never retains a stale partition.
    struct estimate {
        double before = 0;
        double after = 0;
    };

    estimate cost(const matrix &A) const {
        const auto comm = A.comm();
        const auto owner = weighted_owners(A);
        const auto &pattern = A.cpat();
        const int leader = owner[comm.rank];
        // A row models vector work, a nonzero models sparse arithmetic.
        double local[2] = {double(A.loc_nonzeros()) + A.loc_rows(), 0};
        local[1] = local[0];
        auto charge = [&](const std::vector<ptrdiff_t> &peer,
                const std::vector<ptrdiff_t> &ptr) {
            for (size_t i=0; i<peer.size(); ++i) {
                const double traffic = prm.message_cost +
                    prm.value_cost * (ptr[i+1] - ptr[i]);
                local[0] += traffic;
                if (leader != owner[peer[i]]) local[1] += traffic;
            }
        };
        charge(pattern.send.nbr,pattern.send.ptr);
        charge(pattern.recv.nbr,pattern.recv.ptr);
        // Two extra transfers per displaced domain (restriction and
        // interpolation), amortized over two coarse operator applications.
        if (leader != comm.rank)
            local[1] += prm.message_cost + prm.value_cost * A.loc_rows();

        std::vector<double> costs(2 * size_t(comm.size)), load(comm.size,0);
        MPI_Allgather(local,2,MPI_DOUBLE,costs.data(),2,MPI_DOUBLE,comm);
        estimate result;
        for (int i=0; i<comm.size; ++i) {
            result.before = (std::max)(result.before,costs[2*size_t(i)]);
            load[owner[i]] += costs[2*size_t(i)+1];
            result.after = (std::max)(result.after,load[owner[i]]);
        }
        return result;
    }

    bool is_needed(const matrix &A) const {
        if (!prm.enable) return false;

        communicator comm = A.comm();
        const std::vector<ptrdiff_t> &row_dom = *A.row_partition();

        int non_empty = 0;
        for(int i = 0; i < comm.size; ++i)
            if (row_dom[i+1] > row_dom[i]) ++non_empty;

        if (non_empty <= 1 || prm.min_per_proc <= 0 ||
                1 + (row_dom.back()-1) / non_empty > prm.min_per_proc) return false;
        if (!prm.message_cost) return true;
        const auto estimate = cost(A);
        return estimate.after < estimate.before;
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
        const auto owners = prm.message_cost ? weighted_owners(A) : std::vector<int>();
        ptrdiff_t previous = -1;
        for(int i = 0, active = 0, leader = 0; i < comm.size; ++i) {
            const ptrdiff_t m = row_dom[i+1] - row_dom[i];
            if (!m) continue;
            if (prm.message_cost) {
                col_dom[owners[i]+1] += m;
                continue;
            }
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

    private:
        // Contiguous groups preserve the global ordering and block boundaries.
        std::vector<int> weighted_owners(const matrix &A) const {
            const auto comm = A.comm();
            const auto &row = *A.row_partition();
            const auto nnz = comm.exclusive_sum(A.loc_nonzeros());
            std::vector<int> owners(comm.size);
            int active = 0;
            for (int i=0;i<comm.size;++i) active += row[i+1]>row[i];
            const int ratio = (std::max)(2,prm.shrink_ratio);
            const ptrdiff_t bins = prm.target_rows>0 && row.back()>0
                ? (std::min)(1+(row.back()-1)/prm.target_rows,
                        ptrdiff_t((std::max)(1,active/2)))
                : 1+(active-1)/ratio;
            const double total = double(row.back()) + nnz.back();
            int leader = 0;
            ptrdiff_t previous = -1;
            for (int i=0;i<comm.size;++i) {
                owners[i] = i;
                if (row[i+1]==row[i]) continue;
                const double first = double(row[i]) + nnz[i];
                const double last = double(row[i+1]) + nnz[i+1];
                const ptrdiff_t group = ptrdiff_t((first+last)*0.5*bins/total);
                if (group != previous) leader = i;
                previous = group;
                owners[i] = leader;
            }
            return owners;
        }
};


} // namespace partition
} // namespace mpi
} // namespace amgcl

#endif
