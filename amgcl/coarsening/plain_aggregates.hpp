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
#include <cstdint>
#include <cstdlib>
#include <numeric>
#include <vector>
#include <memory>

#ifdef _OPENMP
#  include <omp.h>
#endif

#include <amgcl/util.hpp>
#include <amgcl/backend/builtin.hpp>
#include <amgcl/coarsening/detail/strength.hpp>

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
 * \f$a_{ij}^2/a_{ii}a_{jj} > \varepsilon_{strong}\f$ (see params::symmetrize
 * for nonsymmetric matrices). Variables without
 * neighbours (resulting, e.g., from Dirichlet conditions) are excluded from
 * aggregation process. The aggregation is completed in a single pass over
 * variables: variables adjacent to a new aggregate are temporarily marked as
 * beloning to this aggregate. Later they may be claimed by other aggregates;
 * if nobody claims them, then they just stay in their initial aggregate.
 *
 * Alternatively, the aggregates may be built around a maximal independent set
 * of distance two, see params::mis2.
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

        /// Optional material or phase label per physical point. Only edges
        /// joining equal labels may be strong on this grid.
        std::shared_ptr<const std::vector<int>> region;

        /// Symmetrize the matrix before looking for the strong connections.
        /**
         * The definition above only uses the value \f$a_{ij}\f$ from the row
         * of the variable. When the matrix is not symmetric, it may happen that
         * \f$i\f$ is strongly connected to \f$j\f$, but not the other way
         * around. This is always so for the upwind discretization of a
         * convection-dominated problem. The aggregates are small in this case,
         * and the coarse matrices are expensive.
         *
         * With this option \f$|a_{ij}|\f$ is replaced with \f$(|a_{ij}| +
         * |a_{ji}|) / 2\f$ (M. Brezina, T. Manteuffel, S. McCormick, J. Ruge,
         * G. Sanders, Towards Adaptive Smoothed Aggregation (aSA) for
         * Nonsymmetric Problems, SIAM J. Sci. Comput. 32 (2010) 14-39). Only
         * the choice of the connections is affected: the system matrix does not
         * change. When \f$a_{ji}\f$ is not stored in the matrix, \f$|a_{ij}|\f$
         * is used as is.
         *
         * The option is enabled by default. The outcome is the same for
         * symmetric matrices, but the setup takes slightly longer. Set to false
         * in order to only use the values from the row of the variable.
         *
         * The rows of the matrix have to be sorted by column, which amgcl::amg
         * takes care of.
         */
        bool symmetrize;

        /// Threshold for the signed definition of the strong connections.
        /**
         * When positive, the connections are strong if \f$-a_{ij} \geq
         * \varepsilon_{signed} \max_k(-a_{ik})\f$, either in the row \f$i\f$, or
         * in the row \f$j\f$ (with the values swapped). This is the definition
         * from the classical AMG, assuming that the diagonal is positive.
         * eps_strong and symmetrize are not used in this case.
         *
         * Compared to eps_strong, the positive off-diagonal elements are never
         * strong, and the values are compared to each other instead of the
         * diagonal. This works better for finite elements on stretched grids,
         * where 0.32 is a good value. The threshold is the same on all levels.
         */
        float eps_signed;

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

        /// Build the aggregates around a maximal independent set of distance two.
        /**
         * The cores of the aggregates are at least three strong connections
         * away from each other, and each of the remaining variables joins a
         * core that is at most two connections away (N. Bell, S. Dalton, L.
         * Olson, Exposing fine-grained parallelism in algebraic multigrid
         * methods, SIAM J. Sci. Comput. 34 (2012) C123-C152). The aggregates
         * are larger than the ones found by the greedy algorithm, and the
         * coarse matrices are cheaper.
         *
         * This may considerably reduce the number of iterations for
         * convection-dominated problems, but usually takes more iterations for
         * diffusion (Poisson, elasticity) problems.
         *
         * The aggregates do not depend on the number of OpenMP threads. The
         * algorithm is always parallel, so params::parallel has no effect here.
         */
        bool mis2;

        params() : eps_strong(0.08f), symmetrize(true), eps_signed(0), parallel(false), mis2(false) {}

#ifndef AMGCL_NO_BOOST
        params(const boost::property_tree::ptree &p)
            : AMGCL_PARAMS_IMPORT_VALUE(p, eps_strong),
              AMGCL_PARAMS_IMPORT_VALUE(p, symmetrize),
              AMGCL_PARAMS_IMPORT_VALUE(p, eps_signed),
              AMGCL_PARAMS_IMPORT_VALUE(p, parallel),
              AMGCL_PARAMS_IMPORT_VALUE(p, mis2)
        {
            check_params(p, {"eps_strong", "symmetrize", "eps_signed", "parallel", "mis2", "block_size"});
        }

        void get(boost::property_tree::ptree &p, const std::string &path) const {
            AMGCL_PARAMS_EXPORT_VALUE(p, path, eps_strong);
            AMGCL_PARAMS_EXPORT_VALUE(p, path, symmetrize);
            AMGCL_PARAMS_EXPORT_VALUE(p, path, eps_signed);
            AMGCL_PARAMS_EXPORT_VALUE(p, path, parallel);
            AMGCL_PARAMS_EXPORT_VALUE(p, path, mis2);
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

        if (prm.region) precondition(prm.region->size()==n,"region label count must match points");
        /* 1. Get strong connections */
        auto dia = diagonal(A);

        const bool signed_strength = prm.eps_signed > 0;
        if (signed_strength) find_signed_connections(A, *dia, prm.eps_signed);

        // Sum of the distances from the diagonal to the outermost strong
        // connection over the rows.
        ptrdiff_t reach = 0;

#pragma omp parallel for reduction(+:reach)
        for(ptrdiff_t i = 0; i < static_cast<ptrdiff_t>(n); ++i) {
            value_type eps_dia_i = eps_squared * (*dia)[i];

            ptrdiff_t beg = A.ptr[i], end = A.ptr[i+1];

            for(ptrdiff_t j = beg; j < end && !signed_strength; ++j) {
                ptrdiff_t c = A.col[j];
                value_type v = A.val[j];
                value_type s = v * v;

                strong_connection[j] = (c != i) && (prm.symmetrize
                    ? detail::symmetrized_strong<value_type>(eps_dia_i * (*dia)[c], s,
                        [&]() { return detail::squared_magnitude(A, c, i, detail::magnitude(s)); })
                    : (eps_dia_i * (*dia)[c] < s));
            }

            if (prm.region) {
                const auto &label=*prm.region;
                for(ptrdiff_t j=beg;j<end;++j)
                    if(label[i]!=label[A.col[j]]) strong_connection[j]=false;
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
        if (prm.mis2) {
            aggregate_mis2(A);
            return;
        }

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
        // Strong connections according to the signed definition.
        template <class Matrix, class Diagonal>
        void find_signed_connections(const Matrix &A, const Diagonal &dia, float eps_signed) {
            typedef typename backend::value_type<Matrix>::type value_type;
            typedef typename math::scalar_of<value_type>::type scalar_type;

            const ptrdiff_t n = backend::rows(A);
            std::vector<char> strong(strong_connection.size());

            // The criterion for the row itself comes first.
#pragma omp parallel
            {
#pragma omp for
                for(ptrdiff_t i = 0; i < n; ++i) {
                    const ptrdiff_t beg = A.ptr[i], end = A.ptr[i+1];

                    detail::signed_strength<scalar_type> s(detail::signed_value(dia[i]), eps_signed);
                    for(ptrdiff_t j = beg; j < end; ++j)
                        if (static_cast<ptrdiff_t>(A.col[j]) != i) s.add(detail::signed_value(A.val[j]));

                    for(ptrdiff_t j = beg; j < end; ++j)
                        strong[j] = static_cast<ptrdiff_t>(A.col[j]) != i && s(detail::signed_value(A.val[j]));
                }

#pragma omp for
                for(ptrdiff_t i = 0; i < n; ++i) {
                    for(ptrdiff_t j = A.ptr[i], e = A.ptr[i+1]; j < e; ++j) {
                        strong_connection[j] = strong[j];
                        if (strong[j] || static_cast<ptrdiff_t>(A.col[j]) == i) continue;

                        const ptrdiff_t k = detail::find_element(A, A.col[j], i);
                        if (k >= 0) strong_connection[j] = strong[k];
                    }
                }
            }
        }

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

        // Priority of a variable in the search for the independent set: its
        // state, 22 pseudorandom bits (splitmix64), and the variable index.
        /*
         * The index makes the priorities unique. Variables that are out of the
         * game have zero priority. The priorities are the same as in
         * backend::device_aggregates, and so are the aggregates.
         */
        static const int      mis2_index_bits = 40;
        static const uint64_t mis2_undecided  = UINT64_C(1) << 62;
        static const uint64_t mis2_selected   = UINT64_C(2) << 62;

        static uint64_t mis2_priority(ptrdiff_t i) {
            uint64_t h = static_cast<uint64_t>(i) + UINT64_C(0x9E3779B97F4A7C15);
            h = (h ^ (h >> 30)) * UINT64_C(0xBF58476D1CE4E5B9);
            h = (h ^ (h >> 27)) * UINT64_C(0x94D049BB133111EB);
            h = (h ^ (h >> 31));

            return mis2_undecided
                | (h >> (64 - 62 + mis2_index_bits) << mis2_index_bits)
                | static_cast<uint64_t>(i);
        }

        // Builds the aggregates around a maximal independent set of distance two.
        /*
         * The strong connections do not have to be symmetric. In this case only
         * the connections present in the row of a variable are followed.
         */
        template <class Matrix>
        void aggregate_mis2(const Matrix &A) {
            const ptrdiff_t n = backend::rows(A);
            precondition(static_cast<uint64_t>(n) < (UINT64_C(1) << mis2_index_bits),
                    "The matrix is too big");

            {
                // The highest priority among the variable and its neighbors is
                // kept in top.
                std::vector<uint64_t> key(n), top(n);

#pragma omp parallel for
                for(ptrdiff_t i = 0; i < n; ++i)
                    key[i] = top[i] = (id[i] == removed) ? 0 : mis2_priority(i);

                // At least the undecided variable with the highest priority is
                // decided on each iteration, so the loop always ends.
                for(ptrdiff_t left = n; left > 0; ) {
                    // Once there is a selected neighbor, or there are no
                    // undecided ones, the value does not change anymore.
#pragma omp parallel for schedule(dynamic,4096)
                    for(ptrdiff_t i = 0; i < n; ++i)
                        if (top[i] & mis2_undecided)
                            top[i] = mis2_highest(A, i, key[i], key);

                    left = 0;

#pragma omp parallel for schedule(dynamic,4096) reduction(+:left)
                    for(ptrdiff_t i = 0; i < n; ++i) {
                        if (!(key[i] & mis2_undecided)) continue;

                        const uint64_t max = mis2_highest(A, i, top[i], top);

                        if (max == key[i])
                            key[i] = mis2_selected;
                        else if (max & mis2_selected)
                            key[i] = 0;
                        else
                            ++left;
                    }
                }

                for(ptrdiff_t i = 0; i < n; ++i)
                    if (key[i] & mis2_selected) id[i] = count++;
            }

            if (!count) throw error::empty_level();

            // The rest of the variables are at most two steps away from the
            // selected ones. Those with several adjacent aggregates join the one
            // they have the most connections with.
            std::vector<ptrdiff_t> prev;
            for(int step = 0; step < 2; ++step) {
                prev = id;

#pragma omp parallel for schedule(dynamic,4096)
                for(ptrdiff_t i = 0; i < n; ++i) {
                    if (prev[i] != undefined) continue;

                    int most = 0;
                    for(ptrdiff_t j = A.ptr[i], e = A.ptr[i+1]; j < e; ++j) {
                        if (!strong_connection[j]) continue;

                        const ptrdiff_t a = prev[A.col[j]];
                        if (a < 0 || a == id[i]) continue;

                        int m = 0;
                        for(ptrdiff_t k = j; k < e; ++k)
                            if (strong_connection[k] && prev[A.col[k]] == a) ++m;

                        if (m > most) {
                            most  = m;
                            id[i] = a;
                        }
                    }
                }
            }
        }

        // The highest of the init and the priorities of the strong neighbors.
        template <class Matrix>
        uint64_t mis2_highest(const Matrix &A, ptrdiff_t i, uint64_t init,
                const std::vector<uint64_t> &priority) const
        {
            for(ptrdiff_t j = A.ptr[i], e = A.ptr[i+1]; j < e; ++j)
                if (strong_connection[j]) init = std::max(init, priority[A.col[j]]);
            return init;
        }
};

} // namespace coarsening
} // namespace amgcl

#endif
