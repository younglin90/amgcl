#ifndef AMGCL_COARSENING_QUALITY_AGGREGATES_HPP
#define AMGCL_COARSENING_QUALITY_AGGREGATES_HPP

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
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
*/

/**
 * \file   amgcl/coarsening/quality_aggregates.hpp
 * \brief  Pairwise aggregation controlled by the quality of the aggregates.
 */

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstdlib>
#include <limits>
#include <memory>
#include <numeric>
#include <vector>

#include <amgcl/backend/builtin.hpp>
#include <amgcl/util.hpp>
#include <amgcl/value_type/interface.hpp>

namespace amgcl {
namespace coarsening {

/// Pairwise aggregation controlled by the quality of the aggregates.
/**
 * The variables are joined into pairs, and then the pairs are joined into
 * quadruples, etc. The quality of an aggregate \f$G\f$ is
 * \f[
 *   \mu(G) = 2 \sup_v \frac
 *      {v^T D_G (I - 1_G (1_G^T D_G 1_G)^{-1} 1_G^T D_G) v}
 *      {v^T A_G v},
 * \f]
 * where \f$D_G\f$ is the diagonal of the matrix restricted to \f$G\f$, and
 * \f$A_G\f$ is the symmetric part of the matrix restricted to \f$G\f$, with the
 * absolute values of the entries outside of the aggregate subtracted from the
 * diagonal. The aggregates with quality above the threshold are not accepted,
 * which bounds the convergence rate of the two-grid method when the symmetric
 * part of the matrix is diagonally dominant. When a diagonal entry is less than
 * the sum of the connections, the two are treated as equal.
 *
 * A. Napov, Y. Notay, An algebraic multigrid method with guaranteed convergence
 * rate, SIAM J. Sci. Comput. 34 (2012), A1079-A1109.
 *
 * Y. Notay, Aggregation-based algebraic multigrid for convection-diffusion
 * equations, SIAM J. Sci. Comput. 34 (2012), A2288-A2316.
 *
 * The aggregates do not depend on the number of OpenMP threads. The rows of the
 * matrix should be sorted. A matrix with block values is reduced to a scalar one
 * by taking traces of the blocks, that is, the quality is averaged over the
 * components. This is a heuristic.
 *
 * \ingroup aggregates
 */
struct quality_aggregates {
    /// Aggregation parameters.
    struct params {
        /// The highest acceptable value of the aggregate quality.
        /**
         * Is doubled (at most four times) on the levels where less than a
         * quarter of the variables could be eliminated.
         */
        float quality;

        /// Number of the pairwise aggregation passes.
        /** An aggregate has at most \f$2^{npass}\f$ variables. */
        unsigned npass;

        /// Do not make any more passes when the coarsening is fast enough.
        /**
         * The passes are stopped when the number of nonzeros in the matrix is
         * reduced by this factor.
         */
        float ratio;

        /// Block size for the system matrix.
        unsigned block_size;

        params() : quality(10), npass(2), ratio(4), block_size(1) {}

#ifndef AMGCL_NO_BOOST
        params(const boost::property_tree::ptree &p)
            : AMGCL_PARAMS_IMPORT_VALUE(p, quality),
              AMGCL_PARAMS_IMPORT_VALUE(p, npass),
              AMGCL_PARAMS_IMPORT_VALUE(p, ratio),
              AMGCL_PARAMS_IMPORT_VALUE(p, block_size)
        {
            check_params(p, {"quality", "npass", "ratio", "block_size"});
        }

        void get(boost::property_tree::ptree &p, const std::string &path) const {
            AMGCL_PARAMS_EXPORT_VALUE(p, path, quality);
            AMGCL_PARAMS_EXPORT_VALUE(p, path, npass);
            AMGCL_PARAMS_EXPORT_VALUE(p, path, ratio);
            AMGCL_PARAMS_EXPORT_VALUE(p, path, block_size);
        }
#endif
    };

    static const ptrdiff_t undefined = -1;
    static const ptrdiff_t removed   = -2;

    /// Number of aggregates (times the block size).
    size_t count;

    /// Aggregate id that each fine-level variable belongs to.
    /**
     * When id[i] < 0, then variable i stays at the fine level. This is the case
     * when the row is dominated by its diagonal so strongly that the relaxation
     * alone is enough.
     */
    std::vector<ptrdiff_t> id;

    /// Set when the coarsening is too slow to be useful.
    bool stalled;

    /// Connections with the variables that are not in the matrix.
    /**
     * Used when only a part of the system matrix (the diagonal block that
     * belongs to an MPI process) is available. The entries are the sums over the
     * missing part of the rows of the symmetric matrix \f$(A + A^T) / 2\f$. There
     * is an entry per variable, or per block when block_size > 1.
     */
    struct external {
        std::vector<double> sum; ///< Sums of the values.
        std::vector<double> abs; ///< Sums of the absolute values.
    };

    /// Constructs aggregates for a given matrix.
    /**
     * There could be no aggregates at all.
     */
    template <class Matrix>
    quality_aggregates(const Matrix &A, const params &prm, const external &ext = external())
        : count(0), stalled(false)
    {
        precondition(prm.quality > 2, "The quality threshold should be above 2");
        precondition(prm.npass > 0, "npass should be positive");
        precondition(prm.block_size > 0 && backend::rows(A) % prm.block_size == 0,
                "Matrix size should be divisible by block_size");

        const ptrdiff_t n = backend::rows(A) / prm.block_size;

        std::vector<ptrdiff_t> aggr(n);
        graph g = symmetric_part(A, prm.block_size);

        if (!ext.sum.empty()) g.ext = ext;

        // The threshold is raised when the matrix can not be coarsened with the
        // current one.
        ptrdiff_t m = 0, active = 0;
        double kappa = prm.quality;
        for(int attempt = 0; attempt < 5; ++attempt, kappa *= 2) {
            m = aggregate(g, prm, kappa, aggr, active);
            if (4 * m <= 3 * active) break;
        }

        stalled = 10 * m > 9 * active;

        count = m * prm.block_size;

        if (prm.block_size == 1) {
            id.swap(aggr);
        } else {
            id.resize(backend::rows(A));
#pragma omp parallel for
            for(ptrdiff_t i = 0; i < n; ++i)
                for(unsigned k = 0; k < prm.block_size; ++k)
                    id[i * prm.block_size + k] = aggr[i] < 0
                        ? aggr[i] : aggr[i] * prm.block_size + k;
        }
    }

    template <class T>
    static double real(const T &v) { return static_cast<double>(v); }

    template <class T>
    static double real(const std::complex<T> &v) { return static_cast<double>(v.real()); }

    /// The scalar that represents a matrix entry.
    /** Real part of the value, averaged over the diagonal of a block. */
    template <class T>
    static typename std::enable_if<!math::is_static_matrix<T>::value, double>::type
    reduce(const T &v) { return real(v); }

    template <class T>
    static typename std::enable_if<math::is_static_matrix<T>::value, double>::type
    reduce(const T &v) {
        const int n = math::static_rows<T>::value;
        double s = 0;
        for(int k = 0; k < n; ++k) s += real(v(k, k));
        return s / n;
    }

    private:
        typedef backend::crs<double, ptrdiff_t, ptrdiff_t> build_matrix;

        // Symmetric matrix. The diagonal is stored separately. Sum of the
        // connections with the variables that are not in the matrix (because
        // those stay at the fine level, or are out of reach) is stored in ext.
        struct graph {
            std::shared_ptr<build_matrix> A;
            std::vector<double> dia;
            external ext;

            size_t rows() const { return A->nrows; }

            size_t nonzeros() const { return A->nrows + A->nnz; }
        };

        // Reduces each of the blocks to a single value.
        template <class Matrix>
        static std::shared_ptr<build_matrix> scalar_matrix(const Matrix &A, ptrdiff_t bs) {
            const ptrdiff_t n = backend::rows(A) / bs;

            auto s = std::make_shared<build_matrix>();
            auto &S = *s;

            if (bs == 1) {
                S.set_size(n, n);
                S.ptr[0] = 0;

#pragma omp parallel for
                for(ptrdiff_t i = 0; i < n; ++i)
                    S.ptr[i+1] = A.ptr[i+1];

                S.set_nonzeros(A.ptr[n]);

#pragma omp parallel for
                for(ptrdiff_t i = 0; i < n; ++i) {
                    for(ptrdiff_t j = A.ptr[i], e = A.ptr[i+1]; j < e; ++j) {
                        S.col[j] = A.col[j];
                        S.val[j] = reduce(A.val[j]);
                    }
                }
            } else {
                S.set_size(n, n, true);

#pragma omp parallel
                {
                    std::vector<ptrdiff_t> marker(n, -1);

#pragma omp for
                    for(ptrdiff_t i = 0; i < n; ++i)
                        for(ptrdiff_t j = A.ptr[i * bs], e = A.ptr[(i + 1) * bs]; j < e; ++j) {
                            const ptrdiff_t c = A.col[j] / bs;
                            if (marker[c] != i) {
                                marker[c] = i;
                                ++S.ptr[i+1];
                            }
                        }
                }

                S.set_nonzeros(S.scan_row_sizes());

#pragma omp parallel
                {
                    std::vector<ptrdiff_t> marker(n, -1);

#pragma omp for
                    for(ptrdiff_t i = 0; i < n; ++i) {
                        const ptrdiff_t beg = S.ptr[i];
                        ptrdiff_t end = beg;

                        for(ptrdiff_t k = 0; k < bs; ++k)
                            for(ptrdiff_t j = A.ptr[i * bs + k], e = A.ptr[i * bs + k + 1]; j < e; ++j) {
                                const ptrdiff_t c = A.col[j] / bs;
                                const double v = A.col[j] % bs == k ? reduce(A.val[j]) / bs : 0;

                                if (marker[c] < beg) {
                                    marker[c] = end;
                                    S.col[end] = c;
                                    S.val[end] = v;
                                    ++end;
                                } else {
                                    S.val[marker[c]] += v;
                                }
                            }
                    }
                }

                backend::sort_rows(S);
            }

            return s;
        }

        // (A + A^T) / 2
        template <class Matrix>
        static graph symmetric_part(const Matrix &M, ptrdiff_t bs) {
            auto a = scalar_matrix(M, bs);
            auto t = backend::transpose(*a);

            const build_matrix &A = *a;
            const build_matrix &T = *t;
            const ptrdiff_t n = A.nrows;

            graph g;
            g.A = std::make_shared<build_matrix>();
            g.dia.resize(n);
            g.ext.sum.assign(n, 0);
            g.ext.abs.assign(n, 0);

            auto &S = *g.A;
            S.set_size(n, n);
            S.ptr[0] = 0;

#pragma omp parallel for
            for(ptrdiff_t i = 0; i < n; ++i) {
                ptrdiff_t w = 0;
                merge(A, T, i, [&w, i](ptrdiff_t c, double) { w += (c != i); });
                S.ptr[i+1] = w;
            }

            S.set_nonzeros(S.scan_row_sizes());

#pragma omp parallel for
            for(ptrdiff_t i = 0; i < n; ++i) {
                ptrdiff_t head = S.ptr[i];
                double d = 0;
                merge(A, T, i, [&](ptrdiff_t c, double v) {
                        if (c == i) {
                            d += v;
                        } else {
                            S.col[head] = c;
                            S.val[head] = v;
                            ++head;
                        }
                        });
                g.dia[i] = d;
            }

            return g;
        }

        // Calls f(column, value) for each nonzero in row i of (A + B) / 2.
        template <class F>
        static void merge(const build_matrix &A, const build_matrix &B, ptrdiff_t i, F &&f) {
            ptrdiff_t a = A.ptr[i], ae = A.ptr[i+1];
            ptrdiff_t b = B.ptr[i], be = B.ptr[i+1];

            while(a < ae || b < be) {
                if (b == be || (a < ae && A.col[a] < B.col[b])) {
                    f(A.col[a], 0.5 * A.val[a]);
                    ++a;
                } else if (a == ae || B.col[b] < A.col[a]) {
                    f(B.col[b], 0.5 * B.val[b]);
                    ++b;
                } else {
                    f(A.col[a], 0.5 * (A.val[a] + B.val[b]));
                    ++a;
                    ++b;
                }
            }
        }

        // Returns the number of aggregates.
        static ptrdiff_t aggregate(const graph &g, const params &prm, double kappa,
                std::vector<ptrdiff_t> &aggr, ptrdiff_t &active)
        {
            const ptrdiff_t n = g.rows();

            // Sums of the absolute values of the offdiagonal entries.
            std::vector<double> sum(n);

            // The rows that are strongly dominated by the diagonal are left out.
            ptrdiff_t left = 0;

#pragma omp parallel for reduction(+:left)
            for(ptrdiff_t i = 0; i < n; ++i) {
                double s = g.ext.abs[i];
                for(ptrdiff_t j = g.A->ptr[i], e = g.A->ptr[i+1]; j < e; ++j)
                    s += std::abs(g.A->val[j]);
                sum[i] = s;

                if (g.dia[i] >= kappa / (kappa - 2) * s) {
                    aggr[i] = removed;
                } else {
                    aggr[i] = undefined;
                    ++left;
                }
            }

            active = left;
            if (!active) return 0;

            // First pass
            ptrdiff_t m = match(*g.A, aggr, first_pass(g, kappa));

            const size_t enough = g.nonzeros() / prm.ratio;

            // The members of each of the aggregates.
            std::vector<ptrdiff_t> ptr, order;

            for(unsigned pass = 1; pass < prm.npass; ++pass) {
                members(aggr, m, ptr, order);

                graph c = collapse(g, aggr, ptr, order);
                if (c.nonzeros() <= enough) break;

                std::vector<ptrdiff_t> next(m, static_cast<ptrdiff_t>(undefined));
                m = match(*c.A, next, next_pass(g, sum, c, ptr, order, kappa));

#pragma omp parallel for
                for(ptrdiff_t i = 0; i < n; ++i)
                    if (aggr[i] >= 0) aggr[i] = next[aggr[i]];
            }

            return m;
        }

        // Quality of the pair of variables (or of its lower bound, when the
        // variables stand for aggregates). d is the diagonal, s is the sum of
        // the connections, and v is the connection between the variables.
        // Returns a negative value when the pair is not acceptable.
        static double pair_quality(double di, double dj, double si, double sj, double v) {
            if (!(di > 0 && dj > 0)) return -1;

            const double pi = std::max(di - si, 0.0);
            const double pj = std::max(dj - sj, 0.0);
            const double p  = pi + pj;

            const double a = (p > 0 ? pi * pj / p : 0) - v;
            if (!(a > 0)) return -1;

            return 2 * di * dj / ((di + dj) * a);
        }

        struct first_pass {
            const graph &g;
            const double kappa;
            std::vector<double> s;

            first_pass(const graph &g, double kappa)
                : g(g), kappa(kappa), s(g.rows())
            {
#pragma omp parallel for
                for(ptrdiff_t i = 0; i < static_cast<ptrdiff_t>(g.rows()); ++i) {
                    double sum = -g.ext.sum[i];
                    for(ptrdiff_t j = g.A->ptr[i], e = g.A->ptr[i+1]; j < e; ++j)
                        sum -= g.A->val[j];
                    s[i] = sum;
                }
            }

            double quality(ptrdiff_t i, ptrdiff_t j, double v) const {
                return pair_quality(g.dia[i], g.dia[j], s[i], s[j], v);
            }

            bool accept(ptrdiff_t, ptrdiff_t) const { return true; }
        };

        struct next_pass {
            const graph &g;
            const std::vector<double> &sum;
            const graph &c;
            const std::vector<ptrdiff_t> &ptr, &order;
            const double kappa;
            std::vector<double> s;

            next_pass(const graph &g, const std::vector<double> &sum, const graph &c,
                    const std::vector<ptrdiff_t> &ptr, const std::vector<ptrdiff_t> &order,
                    double kappa)
                : g(g), sum(sum), c(c), ptr(ptr), order(order), kappa(kappa), s(c.rows())
            {
#pragma omp parallel for
                for(ptrdiff_t i = 0; i < static_cast<ptrdiff_t>(c.rows()); ++i) {
                    double sum = c.ext.abs[i];
                    for(ptrdiff_t j = c.A->ptr[i], e = c.A->ptr[i+1]; j < e; ++j)
                        sum += std::abs(c.A->val[j]);
                    s[i] = sum;
                }
            }

            double quality(ptrdiff_t i, ptrdiff_t j, double v) const {
                return pair_quality(c.dia[i], c.dia[j], s[i], s[j], v);
            }

            // Checks that the quality of the joined aggregate is below the
            // threshold, that is, the matrix
            //   (kappa / 2) A_G - D_G (I - 1 (1^T D_G 1)^-1 1^T D_G)
            // is not negative.
            bool accept(ptrdiff_t a, ptrdiff_t b) const {
                const ptrdiff_t na = ptr[a+1] - ptr[a], nb = ptr[b+1] - ptr[b], n = na + nb;

                double buf[max_dense * max_dense];
                std::vector<double> dyn;
                double *M = buf;
                ptrdiff_t mem[max_dense];
                std::vector<ptrdiff_t> dynm;
                ptrdiff_t *idx = mem;

                if (n > max_dense) {
                    dyn.resize(n * n);
                    dynm.resize(n);
                    M = dyn.data();
                    idx = dynm.data();
                }

                std::copy(&order[ptr[a]], &order[ptr[a]] + na, idx);
                std::copy(&order[ptr[b]], &order[ptr[b]] + nb, idx + na);

                double d = 0;
                for(ptrdiff_t i = 0; i < n; ++i) d += g.dia[idx[i]];

                double shift = 0;
                for(ptrdiff_t i = 0; i < n; ++i) {
                    const ptrdiff_t r = idx[i];
                    double *m = M + i * n;

                    std::fill(m, m + n, 0.0);

                    double inner = 0;
                    for(ptrdiff_t j = g.A->ptr[r], e = g.A->ptr[r+1]; j < e; ++j) {
                        const ptrdiff_t k = std::find(idx, idx + n, g.A->col[j]) - idx;
                        if (k < n) {
                            m[k] = 0.5 * kappa * g.A->val[j];
                            inner += std::abs(g.A->val[j]);
                        }
                    }

                    m[i] = 0.5 * kappa * (inner + std::max(g.dia[r] - sum[r], 0.0)) - g.dia[r];
                    for(ptrdiff_t k = 0; k < n; ++k)
                        m[k] += g.dia[r] * g.dia[idx[k]] / d;

                    shift = std::max(shift, std::abs(m[i]));
                }

                // The matrix may be singular, so allow for the rounding errors.
                shift *= 1e-10;

                // Cholesky factorization
                for(ptrdiff_t k = 0; k < n; ++k) {
                    const double p = M[k * n + k] + shift;
                    if (!(p > 0)) return false;

                    for(ptrdiff_t i = k + 1; i < n; ++i) {
                        const double l = M[i * n + k] / p;
                        for(ptrdiff_t j = k + 1; j <= i; ++j)
                            M[i * n + j] -= l * M[j * n + k];
                    }
                }

                return true;
            }
        };

        static const ptrdiff_t max_dense = 8;

        // Joins the undefined variables into pairs, and assigns ids to the pairs
        // and to the single variables that are left. Returns number of the ids.
        /*
         * Each variable is joined with the free neighbor that gives the best
         * quality. The variables are split into blocks that are processed in
         * parallel. A variable is left for the serial step that follows when
         * its best neighbor could be in another block. The blocks do not depend
         * on the number of threads, and neither does the result.
         */
        template <class Pass>
        static ptrdiff_t match(const build_matrix &A, std::vector<ptrdiff_t> &aggr, const Pass &pass) {
            const ptrdiff_t n = A.nrows;

            // The other variable in the pair.
            std::vector<ptrdiff_t> mate(aggr);

            const ptrdiff_t blocks = count_blocks(A);

            if (blocks > 1) {
#pragma omp parallel for schedule(dynamic,1)
                for(ptrdiff_t b = 0; b < blocks; ++b)
                    match(A, mate, pass, block_start(n, blocks, b), block_start(n, blocks, b + 1));
            }

            match(A, mate, pass, 0, n);

            ptrdiff_t m = 0;
            for(ptrdiff_t i = 0; i < n; ++i) {
                if (mate[i] < 0) {
                    aggr[i] = mate[i];
                } else if (mate[i] < i) {
                    aggr[i] = aggr[mate[i]];
                } else {
                    aggr[i] = m++;
                }
            }

            return m;
        }

        template <class Pass>
        static void match(const build_matrix &A, std::vector<ptrdiff_t> &mate, const Pass &pass, ptrdiff_t beg, ptrdiff_t end) {
            std::vector<ptrdiff_t> skip;

            for(ptrdiff_t i = beg; i < end; ++i) {
                if (mate[i] != undefined) continue;

                skip.clear();

                while(true) {
                    ptrdiff_t best = i;
                    double    q    = pass.kappa;

                    for(ptrdiff_t j = A.ptr[i], e = A.ptr[i+1]; j < e; ++j) {
                        const ptrdiff_t c = A.col[j];
                        if (c >= beg && c < end && mate[c] != undefined) continue;

                        const double v = pass.quality(i, c, A.val[j]);
                        if (v <= 0 || v > q || (v == q && best != i && c > best)) continue;
                        if (std::find(skip.begin(), skip.end(), c) != skip.end()) continue;

                        best = c;
                        q    = v;
                    }

                    if (best == i) {
                        mate[i] = i;
                    } else if (best >= beg && best < end) {
                        if (!pass.accept(i, best)) {
                            skip.push_back(best);
                            continue;
                        }
                        mate[i] = best;
                        mate[best] = i;
                    }

                    break;
                }
            }
        }

        // Number of the blocks processed in parallel. The blocks should be much
        // wider than the usual distance between the connected variables.
        static ptrdiff_t count_blocks(const build_matrix &A) {
            const ptrdiff_t n = A.nrows;
            if (n < 8192) return 1;

            double reach = 0;

#pragma omp parallel for reduction(+:reach)
            for(ptrdiff_t i = 0; i < n; ++i) {
                ptrdiff_t r = 0;
                for(ptrdiff_t j = A.ptr[i], e = A.ptr[i+1]; j < e; ++j)
                    r = std::max<ptrdiff_t>(r, std::abs(A.col[j] - i));
                reach += r;
            }

            return std::max<ptrdiff_t>(1, n / std::max<ptrdiff_t>(4096,
                        8 * static_cast<ptrdiff_t>(reach / n + 1)));
        }

        // The first variable in the block.
        static ptrdiff_t block_start(ptrdiff_t n, ptrdiff_t blocks, ptrdiff_t b) {
            return n / blocks * b + std::min(n % blocks, b);
        }

        // Lists the variables that belong to each of the aggregates.
        static void members(const std::vector<ptrdiff_t> &aggr, ptrdiff_t m,
                std::vector<ptrdiff_t> &ptr, std::vector<ptrdiff_t> &order)
        {
            const ptrdiff_t n = aggr.size();

            ptr.assign(m + 1, 0);
            for(ptrdiff_t i = 0; i < n; ++i)
                if (aggr[i] >= 0) ++ptr[aggr[i] + 1];

            std::partial_sum(ptr.begin(), ptr.end(), ptr.begin());
            order.resize(ptr.back());

            for(ptrdiff_t i = 0; i < n; ++i)
                if (aggr[i] >= 0) order[ptr[aggr[i]]++] = i;

            std::rotate(ptr.begin(), ptr.end() - 1, ptr.end());
            ptr[0] = 0;
        }

        // The Galerkin operator for the piecewise constant interpolation.
        static graph collapse(const graph &g, const std::vector<ptrdiff_t> &aggr,
                const std::vector<ptrdiff_t> &ptr, const std::vector<ptrdiff_t> &order)
        {
            const build_matrix &A = *g.A;
            const ptrdiff_t m = ptr.size() - 1;

            graph c;
            c.A = std::make_shared<build_matrix>();
            c.dia.resize(m);
            c.ext.sum.resize(m);
            c.ext.abs.resize(m);

            auto &C = *c.A;
            C.set_size(m, m);
            C.ptr[0] = 0;

#pragma omp parallel
            {
                std::vector<ptrdiff_t> marker(m, -1);

#pragma omp for
                for(ptrdiff_t i = 0; i < m; ++i) {
                    ptrdiff_t w = 0;
                    marker[i] = i;
                    for(ptrdiff_t k = ptr[i]; k < ptr[i+1]; ++k) {
                        for(ptrdiff_t j = A.ptr[order[k]], e = A.ptr[order[k]+1]; j < e; ++j) {
                            const ptrdiff_t a = aggr[A.col[j]];
                            if (a >= 0 && marker[a] != i) {
                                marker[a] = i;
                                ++w;
                            }
                        }
                    }
                    C.ptr[i+1] = w;
                }
            }

            C.set_nonzeros(C.scan_row_sizes());

#pragma omp parallel
            {
                std::vector<ptrdiff_t> marker(m, -1);

#pragma omp for
                for(ptrdiff_t i = 0; i < m; ++i) {
                    const ptrdiff_t beg = C.ptr[i];
                    ptrdiff_t end = beg;
                    double d = 0, xs = 0, xa = 0;

                    for(ptrdiff_t k = ptr[i]; k < ptr[i+1]; ++k) {
                        d  += g.dia[order[k]];
                        xs += g.ext.sum[order[k]];
                        xa += g.ext.abs[order[k]];

                        for(ptrdiff_t j = A.ptr[order[k]], e = A.ptr[order[k]+1]; j < e; ++j) {
                            const ptrdiff_t a = aggr[A.col[j]];
                            if (a == i) {
                                d += A.val[j];
                            } else if (a < 0) {
                                xs += A.val[j];
                                xa += std::abs(A.val[j]);
                            } else if (marker[a] < beg) {
                                marker[a] = end;
                                C.col[end] = a;
                                C.val[end] = A.val[j];
                                ++end;
                            } else {
                                C.val[marker[a]] += A.val[j];
                            }
                        }
                    }

                    c.dia[i] = d;
                    c.ext.sum[i] = xs;
                    c.ext.abs[i] = xa;
                }
            }

            return c;
        }
};

} // namespace coarsening
} // namespace amgcl

#endif
