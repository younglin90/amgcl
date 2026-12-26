#ifndef AMGCL_COARSENING_PLAIN_AGGREGATES_HPP
#define AMGCL_COARSENING_PLAIN_AGGREGATES_HPP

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
 * \file   amgcl/coarsening/plain_aggregates.hpp
 * \author Denis Demidov <dennis.demidov@gmail.com>
 * \brief  Plain aggregation.
 */

#include <algorithm>
#include <cstdlib>
#include <numeric>
#include <vector>

#ifdef _OPENMP
#  include <omp.h>
#endif

#include <amgcl/util.hpp>
#include <amgcl/backend/builtin.hpp>

namespace amgcl {
namespace coarsening {

/**
 * \defgroup aggregates Aggregates
 * \brief These classes control how fine-level variables are subdivided into
 * aggregates.
 */

/// Plain aggregation.
/**
 * Modification of a greedy aggregation scheme from \cite Vanek1996.
 * Connectivity is defined in a symmetric way, that is, two variables \f$i\f$
 * and \f$j\f$ are considered to be connected to each other if
 * \f$a_{ij}^2/a_{ii}a_{jj} > \varepsilon_{strong}\f$. Variables without
 * neighbours (resulting, e.g., from Dirichlet conditions) are excluded from
 * aggregation process. The aggregation is completed in a single pass over
 * variables: variables adjacent to a new aggregate are temporarily marked as
 * beloning to this aggregate. Later they may be claimed by other aggregates;
 * if nobody claims them, then they just stay in their initial aggregate.
 *
 * \ingroup aggregates
 */
struct plain_aggregates {
    /// Aggregation parameters.
    struct params {
        /// Parameter \f$\varepsilon_{strong}\f$ defining strong couplings.
        /**
         * Connectivity is defined in a symmetric way, that is, two variables
         * \f$i\f$ and \f$j\f$ are considered to be connected to each other if
         * \f$a_{ij}^2/a_{ii}a_{jj} > \varepsilon_{strong}\f$ with fixed \f$0 <
         * \varepsilon_{strong} < 1.\f$
         */
        float eps_strong;

        /// Find the aggregates in parallel.
        /**
         * The variables are split into blocks of consecutive ones, and each of
         * the blocks is aggregated separately. This makes the setup faster, but
         * the aggregates are not the same as in the serial version: there are
         * slightly more of them, and the number of iterations may change.
         *
         * The aggregates are the same for any number of OpenMP threads above
         * one. The serial version is used with a single thread, for small
         * matrices, and when the connected variables are numbered far from each
         * other.
         */
        bool parallel;

        params() : eps_strong(0.08f), parallel(false) {}

#ifndef AMGCL_NO_BOOST
        params(const boost::property_tree::ptree &p)
            : AMGCL_PARAMS_IMPORT_VALUE(p, eps_strong),
              AMGCL_PARAMS_IMPORT_VALUE(p, parallel)
        {
            check_params(p, {"eps_strong", "parallel", "block_size"});
        }

        void get(boost::property_tree::ptree &p, const std::string &path) const {
            AMGCL_PARAMS_EXPORT_VALUE(p, path, eps_strong);
            AMGCL_PARAMS_EXPORT_VALUE(p, path, parallel);
        }
#endif
    };

    static const ptrdiff_t undefined = -1;
    static const ptrdiff_t removed   = -2;

    /// Number of aggregates.
    size_t count;

    /// Strong connectivity matrix.
    /**
     * This is just 'values' part of CRS matrix. 'col' and 'ptr' arrays are
     * borrowed from the system matrix.
     */
    std::vector<char> strong_connection;

    /// Aggerate id that each fine-level variable belongs to.
    /** When id[i] < 0, then variable i stays at the fine level (this could be
     * the case for a Dirichelt condition variable).*/
    std::vector<ptrdiff_t> id;

    /// Constructs aggregates for a given matrix.
    /**
     * \param A   The system matrix.
     * \param prm Aggregation parameters.
     */
    template <class Matrix>
    plain_aggregates(const Matrix &A, const params &prm)
        : count(0),
          strong_connection( backend::nonzeros(A) ),
          id( backend::rows(A) )
    {
        typedef typename backend::value_type<Matrix>::type value_type;
        typedef typename math::scalar_of<value_type>::type scalar_type;

        scalar_type eps_squared = prm.eps_strong * prm.eps_strong;

        const size_t n = rows(A);

        /* 1. Get strong connections */
        auto dia = diagonal(A);

        // Sum of the distances from the diagonal to the outermost strong
        // connection over the rows.
        ptrdiff_t reach = 0;

#pragma omp parallel for reduction(+:reach)
        for(ptrdiff_t i = 0; i < static_cast<ptrdiff_t>(n); ++i) {
            value_type eps_dia_i = eps_squared * (*dia)[i];

            ptrdiff_t beg = A.ptr[i], end = A.ptr[i+1];

            for(ptrdiff_t j = beg; j < end; ++j) {
                ptrdiff_t c = A.col[j];
                value_type v = A.val[j];

                strong_connection[j] = (c != i) && (eps_dia_i * (*dia)[c] < v * v);
            }

            while(beg < end && !strong_connection[beg  ]) ++beg;
            while(beg < end && !strong_connection[end-1]) --end;

            if (beg < end) {
                const ptrdiff_t first = A.col[beg];
                const ptrdiff_t last  = A.col[end-1];

                id[i]  = undefined;
                reach += std::max(std::abs(first - i), std::abs(last - i));
            } else {
                // Remove lonely nodes.
                id[i] = removed;
            }
        }

        /* 2. Get aggregate ids */
        const ptrdiff_t blocks = prm.parallel ? count_blocks(n, reach) : 1;

        // Aggregates are numbered separately in each of the blocks first.
        std::vector<ptrdiff_t> first(blocks + 1, 0);

#pragma omp parallel for schedule(dynamic,1) if(blocks > 1)
        for(ptrdiff_t b = 0; b < blocks; ++b)
            first[b + 1] = aggregate(A, block_start(n, blocks, b), block_start(n, blocks, b + 1));

        std::partial_sum(first.begin(), first.end(), first.begin());

        count = first.back();
        if (!count) throw error::empty_level();

#pragma omp parallel for schedule(dynamic,1) if(blocks > 1)
        for(ptrdiff_t b = 1; b < blocks; ++b)
            for(ptrdiff_t i = block_start(n, blocks, b), e = block_start(n, blocks, b + 1); i < e; ++i)
                if (id[i] >= 0) id[i] += first[b];
    }

    private:
        // Number of blocks that are aggregated independently of each other.
        /*
         * Aggregates do not cross the boundaries of the blocks, so those get a
         * few extra aggregates. This does not matter as long as the blocks are
         * much wider than the usual distance between the connected variables.
         * There is a single block when the numbering of the variables does not
         * follow the connections.
         *
         * The number of threads should not be taken into account here (unless
         * there is just one), so that the outcome does not depend on it.
         */
        static ptrdiff_t count_blocks(ptrdiff_t n, ptrdiff_t reach) {
#ifdef _OPENMP
            if (n > 0 && omp_get_max_threads() > 1)
                return std::max<ptrdiff_t>(1, n / std::max<ptrdiff_t>(4096, 16 * (reach / n + 1)));
#endif
            (void)n;
            (void)reach;
            return 1;
        }

        // The first variable in the block.
        static ptrdiff_t block_start(ptrdiff_t n, ptrdiff_t blocks, ptrdiff_t b) {
            return n / blocks * b + std::min(n % blocks, b);
        }

        // Performs plain aggregation of the variables in [beg, end), ignoring
        // the rest of them. Returns the number of aggregates.
        template <class Matrix>
        ptrdiff_t aggregate(const Matrix &A, ptrdiff_t beg, ptrdiff_t end) {
            ptrdiff_t m = 0;
            std::vector<ptrdiff_t> neib;

            for(ptrdiff_t i = beg; i < end; ++i) {
                if (id[i] != undefined) continue;

                // The point is not adjacent to a core of any previous aggregate:
                // so its a seed of a new aggregate.
                const ptrdiff_t cur_id = m++;
                id[i] = cur_id;

                // (*) Include its neighbors as well.
                neib.clear();
                for(ptrdiff_t j = A.ptr[i], e = A.ptr[i+1]; j < e; ++j) {
                    ptrdiff_t c = A.col[j];
                    if (strong_connection[j] && c >= beg && c < end && id[c] != removed) {
                        id[c] = cur_id;
                        neib.push_back(c);
                    }
                }

                // Temporarily mark undefined points adjacent to the new aggregate
                // as members of the aggregate.
                // If nobody claims them later, they will stay here.
                for(ptrdiff_t c : neib) {
                    for(ptrdiff_t j = A.ptr[c], e = A.ptr[c+1]; j < e; ++j) {
                        ptrdiff_t cc = A.col[j];
                        if (strong_connection[j] && cc >= beg && cc < end && id[cc] == undefined)
                            id[cc] = cur_id;
                    }
                }
            }

            // Some of the aggregates could potentially vanish during expansion
            // step (*) above. We need to exclude those and renumber the rest.
            std::vector<ptrdiff_t> cnt(m, 0);
            for(ptrdiff_t i = beg; i < end; ++i)
                if (id[i] >= 0) cnt[id[i]] = 1;
            std::partial_sum(cnt.begin(), cnt.end(), cnt.begin());

            if (m && m > cnt.back()) {
                m = cnt.back();

                for(ptrdiff_t i = beg; i < end; ++i)
                    if (id[i] >= 0) id[i] = cnt[id[i]] - 1;
            }

            return m;
        }
};

} // namespace coarsening
} // namespace amgcl

#endif
