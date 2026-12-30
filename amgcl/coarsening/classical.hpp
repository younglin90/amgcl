#ifndef AMGCL_COARSENING_CLASSICAL_HPP
#define AMGCL_COARSENING_CLASSICAL_HPP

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
 * \file   amgcl/coarsening/classical.hpp
 * \brief  Classical coarsening with distance-two interpolation.
 */

#include <algorithm>
#include <cmath>
#include <memory>
#include <tuple>
#include <type_traits>
#include <vector>

#include <amgcl/backend/builtin.hpp>
#include <amgcl/coarsening/detail/cf_split.hpp>
#include <amgcl/coarsening/detail/galerkin.hpp>
#include <amgcl/coarsening/detail/strength.hpp>
#include <amgcl/util.hpp>

namespace amgcl {
namespace coarsening {

/// Classical coarsening with distance-two interpolation.
/**
 * The coarse points are found with a parallel independent set algorithm
 * (PMIS), and the fine points are interpolated from the coarse ones at the
 * distance of up to two:
 * \f[W = -(D_{FF} + D_\gamma)^{-1} (A^s_{FF} + D_\beta) D_\beta^{-1} A^s_{FC},\f]
 * where \f$A^s\f$ holds the strong connections, \f$D_\beta\f$ has the row sums
 * of \f$A^s_{FC}\f$, and \f$D_\gamma\f$ the ones of the weak connections. This
 * is the matrix-matrix based extended interpolation (MM-ext).
 *
 * On the first aggressive_levels levels the splitting is applied twice, which
 * leaves several times less coarse points. The interpolation is the product of
 * two operators in this case. The same formula is used for the second one, with
 * the rows restricted to the points selected by the first splitting.
 *
 * In contrast to ruge_stuben, every step is parallel, and the result does not
 * depend on the number of threads. Works with real scalar values.
 *
 * \ingroup coarsening
 * \sa R. Li, B. Sjogreen, U. M. Yang. A new class of AMG interpolation methods
 * based on matrix-matrix multiplications. SIAM J. Sci. Comput. 43 (2021),
 * S540-S564.
 */
template <class Backend>
struct classical {
    /// Coarsening parameters.
    struct params {
        /// Strength threshold.
        /**
         * The connection (i,j) is strong when
         * \f$-a_{ij} \geq \varepsilon_{str} \max_{k \neq i} (-a_{ik})\f$,
         * assuming that the diagonal is positive.
         */
        float eps_strong;

        /// Number of the levels with the aggressive coarsening.
        /**
         * Makes the setup faster and the hierarchy smaller at the cost of more
         * iterations. Suits matrices with many nonzeros per row. Does not suit
         * strong anisotropy.
         */
        unsigned aggressive_levels;

        /// Largest number of nonzeros in a row of the interpolation.
        /** The largest weights are kept and rescaled to preserve the row sum.
         * No limit when zero. */
        unsigned max_elements;

        /// Relative size of the interpolation weights that are removed.
        /** The weight w_ij is removed when |w_ij| < eps_trunc max_k |w_ik|. */
        float eps_trunc;

        params() :
            eps_strong(0.25f), aggressive_levels(0), max_elements(3), eps_trunc(0)
        {}

#ifndef AMGCL_NO_BOOST
        params(const boost::property_tree::ptree &p)
            : AMGCL_PARAMS_IMPORT_VALUE(p, eps_strong),
              AMGCL_PARAMS_IMPORT_VALUE(p, aggressive_levels),
              AMGCL_PARAMS_IMPORT_VALUE(p, max_elements),
              AMGCL_PARAMS_IMPORT_VALUE(p, eps_trunc)
        {
            check_params(p, {"eps_strong", "aggressive_levels", "max_elements", "eps_trunc"});
        }

        void get(boost::property_tree::ptree &p, const std::string &path) const {
            AMGCL_PARAMS_EXPORT_VALUE(p, path, eps_strong);
            AMGCL_PARAMS_EXPORT_VALUE(p, path, aggressive_levels);
            AMGCL_PARAMS_EXPORT_VALUE(p, path, max_elements);
            AMGCL_PARAMS_EXPORT_VALUE(p, path, eps_trunc);
        }
#endif
    } prm;

    classical(const params &prm = params()) : prm(prm), level(0) {
        precondition(prm.eps_strong >= 0 && prm.eps_strong <= 1,
                "classical coarsening: eps_strong should be in the range [0, 1]");
        precondition(prm.eps_trunc >= 0 && prm.eps_trunc < 1,
                "classical coarsening: eps_trunc should be in the range [0, 1)");
    }

    /// \copydoc amgcl::coarsening::aggregation::transfer_operators
    template <class Matrix>
    std::tuple< std::shared_ptr<Matrix>, std::shared_ptr<Matrix> >
    transfer_operators(const Matrix &A) {
        const ptrdiff_t n = backend::rows(A);
        const bool aggressive = level++ < prm.aggressive_levels;

        AMGCL_TIC("C/F split");
        const std::vector<char> strong = strong_connections(A);
        const detail::graph S = detail::strong_graph(A, strong);
        cf = detail::pmis(S);

        std::vector<ptrdiff_t> cidx, cpt;
        enumerate(cf, cidx, cpt);
        if (cpt.empty()) throw error::empty_level();

        // The second pass selects some of the coarse points.
        std::vector<char> cf2;
        std::vector<ptrdiff_t> cidx2, cpt2;
        if (aggressive) {
            const std::vector<char> part = detail::pmis(
                    detail::distance_two(S, cpt, cidx), /*complete*/true);

            cf2.assign(n, 'F');
            for(size_t i = 0; i < cpt.size(); ++i)
                if (part[i] == 'C') cf2[cpt[i]] = 'C';

            enumerate(cf2, cidx2, cpt2);
        }
        AMGCL_TOC("C/F split");

        AMGCL_TIC("interpolation");
        auto P = interpolation(A, strong, cf, cidx, cpt.size(), nullptr);
        if (!cpt2.empty()) {
            auto P2 = interpolation(A, strong, cf2, cidx2, cpt2.size(), &cpt);
            P = truncate(*product(*P, *P2));
            cf.swap(cf2);
        }
        AMGCL_TOC("interpolation");

        return std::make_tuple(P, transpose(*P));
    }

    /// C/F splitting found by the last call to transfer_operators().
    /** The points are marked with either 'C' or 'F'. */
    const std::vector<char>* splitting() const {
        return &cf;
    }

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

    private:
        unsigned level;
        std::vector<char> cf;

        static void enumerate(const std::vector<char> &cf,
                std::vector<ptrdiff_t> &cidx, std::vector<ptrdiff_t> &cpt)
        {
            cidx.assign(cf.size(), -1);
            cpt.clear();
            for(size_t i = 0; i < cf.size(); ++i) {
                if (cf[i] == 'C') {
                    cidx[i] = cpt.size();
                    cpt.push_back(i);
                }
            }
        }

        template <class Matrix>
        std::vector<char> strong_connections(const Matrix &A) const {
            typedef typename backend::value_type<Matrix>::type Val;

            const ptrdiff_t n = backend::rows(A);
            std::vector<char> strong(backend::nonzeros(A));

#pragma omp parallel for
            for(ptrdiff_t i = 0; i < n; ++i) {
                Val dia = 0;
                for(ptrdiff_t j = A.ptr[i], e = A.ptr[i+1]; j < e; ++j)
                    if (A.col[j] == i) dia += A.val[j];

                detail::signed_strength<Val> is_strong(dia, static_cast<Val>(prm.eps_strong));
                for(ptrdiff_t j = A.ptr[i], e = A.ptr[i+1]; j < e; ++j)
                    if (A.col[j] != i) is_strong.add(A.val[j]);

                for(ptrdiff_t j = A.ptr[i], e = A.ptr[i+1]; j < e; ++j)
                    strong[j] = A.col[j] != i && is_strong(A.val[j]);
            }

            return strong;
        }

        // One row of the interpolation matrix.
        template <class Val>
        struct row_builder {
            std::vector<ptrdiff_t> pos;
            std::vector<std::pair<ptrdiff_t, Val>> row;

            row_builder(ptrdiff_t n) : pos(n, -1) {}

            void add(ptrdiff_t c, Val v) {
                if (pos[c] < 0) {
                    pos[c] = row.size();
                    row.emplace_back(c, v);
                } else {
                    row[pos[c]].second += v;
                }
            }

            // Removes the small weights, keeps the sum, sorts by columns.
            void finish(size_t max_elements, Val eps_trunc) {
                for(const auto &e : row) pos[e.first] = -1;

                if ((max_elements && row.size() > max_elements) || eps_trunc > 0) {
                    Val total = 0, kept = 0;
                    for(const auto &e : row) total += e.second;

                    auto larger = [](const std::pair<ptrdiff_t, Val> &a, const std::pair<ptrdiff_t, Val> &b) {
                        const Val x = std::abs(a.second), y = std::abs(b.second);
                        return x != y ? x > y : a.first < b.first;
                    };

                    if (max_elements && row.size() > max_elements) {
                        std::partial_sort(row.begin(), row.begin() + max_elements, row.end(), larger);
                        row.resize(max_elements);
                    }

                    if (eps_trunc > 0 && !row.empty()) {
                        const Val eps = eps_trunc * std::abs(
                                std::min_element(row.begin(), row.end(), larger)->second);
                        row.erase(std::remove_if(row.begin(), row.end(),
                                    [eps](const std::pair<ptrdiff_t, Val> &e) { return std::abs(e.second) < eps; }),
                                row.end());
                    }

                    // The weights may have different signs.
                    for(const auto &e : row) kept += e.second;
                    if (std::abs(kept) > static_cast<Val>(0.1) * std::abs(total)) {
                        const Val s = total / kept;
                        for(auto &e : row) e.second *= s;
                    }
                }

                std::sort(row.begin(), row.end(),
                        [](const std::pair<ptrdiff_t, Val> &a, const std::pair<ptrdiff_t, Val> &b) {
                            return a.first < b.first;
                        });
            }
        };

        // Makes a matrix from the rows returned by fill(i, builder).
        template <class Matrix, class Fill>
        static std::shared_ptr<Matrix> build(ptrdiff_t n, ptrdiff_t m, Fill fill) {
            typedef typename backend::value_type<Matrix>::type Val;

            auto P = std::make_shared<Matrix>();
            P->set_size(n, m, true);

#pragma omp parallel
            {
                row_builder<Val> b(m);
                std::vector<std::pair<ptrdiff_t, Val>> buf;

                // Static schedule, so that both loops give the same rows to a thread.
#pragma omp for schedule(static)
                for(ptrdiff_t i = 0; i < n; ++i) {
                    b.row.clear();
                    fill(i, b);
                    P->ptr[i+1] = b.row.size();
                    buf.insert(buf.end(), b.row.begin(), b.row.end());
                }

#pragma omp single
                P->set_nonzeros(P->scan_row_sizes());

                size_t k = 0;
#pragma omp for schedule(static)
                for(ptrdiff_t i = 0; i < n; ++i) {
                    for(ptrdiff_t j = P->ptr[i], e = P->ptr[i+1]; j < e; ++j, ++k) {
                        P->col[j] = buf[k].first;
                        P->val[j] = buf[k].second;
                    }
                }
            }

            return P;
        }

        template <class Matrix>
        std::shared_ptr<Matrix> truncate(const Matrix &P) const {
            typedef typename backend::value_type<Matrix>::type Val;

            return build<Matrix>(backend::rows(P), backend::cols(P),
                    [&](ptrdiff_t i, row_builder<Val> &b) {
                        for(ptrdiff_t j = P.ptr[i], e = P.ptr[i+1]; j < e; ++j)
                            b.add(P.col[j], P.val[j]);
                        b.finish(prm.max_elements, prm.eps_trunc);
                    });
        }

        // The interpolation for the given rows of A (all rows by default).
        template <class Matrix>
        std::shared_ptr<Matrix> interpolation(
                const Matrix &A, const std::vector<char> &strong,
                const std::vector<char> &cf, const std::vector<ptrdiff_t> &cidx, ptrdiff_t nc,
                const std::vector<ptrdiff_t> *rows
                ) const
        {
            typedef typename backend::value_type<Matrix>::type Val;

            const ptrdiff_t n = backend::rows(A);

            // Strong connections of the fine points to the coarse ones, and
            // their sums. All values have the sign opposite to the diagonal, so
            // that the sum is zero for an empty row only.
            std::vector<ptrdiff_t> ptr(n + 1, 0), col;
            std::vector<Val> val, beta(n, math::zero<Val>());

#pragma omp parallel for
            for(ptrdiff_t i = 0; i < n; ++i) {
                if (cf[i] == 'C') continue;
                ptrdiff_t w = 0;
                for(ptrdiff_t j = A.ptr[i], e = A.ptr[i+1]; j < e; ++j)
                    if (strong[j] && cf[A.col[j]] == 'C') ++w;
                ptr[i+1] = w;
            }

            for(ptrdiff_t i = 0; i < n; ++i) ptr[i+1] += ptr[i];
            col.resize(ptr[n]);
            val.resize(ptr[n]);

#pragma omp parallel for
            for(ptrdiff_t i = 0; i < n; ++i) {
                ptrdiff_t head = ptr[i];
                if (head == ptr[i+1]) continue;

                Val s = 0;
                for(ptrdiff_t j = A.ptr[i], e = A.ptr[i+1]; j < e; ++j) {
                    if (strong[j] && cf[A.col[j]] == 'C') {
                        col[head] = cidx[A.col[j]];
                        val[head] = A.val[j];
                        s += A.val[j];
                        ++head;
                    }
                }
                beta[i] = s;
            }

            return build<Matrix>(rows ? rows->size() : n, nc,
                    [&](ptrdiff_t row, row_builder<Val> &b) {
                        const ptrdiff_t i = rows ? (*rows)[row] : row;

                        if (cf[i] == 'C') {
                            b.row.emplace_back(cidx[i], math::identity<Val>());
                            return;
                        }

                        // The weak connections, and the strong ones to the fine
                        // points without strong coarse neighbors are lumped to
                        // the diagonal. This preserves constants for the rows
                        // with zero sums.
                        Val dia = 0, lump = 0;

                        for(ptrdiff_t j = ptr[i], e = ptr[i+1]; j < e; ++j)
                            b.add(col[j], val[j]);

                        for(ptrdiff_t j = A.ptr[i], e = A.ptr[i+1]; j < e; ++j) {
                            const ptrdiff_t k = A.col[j];
                            const Val v = A.val[j];

                            if (k == i) {
                                dia += v;
                            } else if (!strong[j]) {
                                lump += v;
                            } else if (cf[k] != 'C') {
                                if (ptr[k] == ptr[k+1]) {
                                    lump += v;
                                } else {
                                    const Val s = v / beta[k];
                                    for(ptrdiff_t q = ptr[k], qe = ptr[k+1]; q < qe; ++q)
                                        b.add(col[q], s * val[q]);
                                }
                            }
                        }

                        // The lumping may cancel the diagonal.
                        lump += dia;
                        if (!(lump * dia > static_cast<Val>(0.05) * dia * dia)) lump = dia;

                        const Val d = lump == math::zero<Val>() ? math::zero<Val>() : -1 / lump;
                        for(auto &e : b.row) e.second *= d;

                        b.finish(prm.max_elements, prm.eps_trunc);
                    });
        }
};

} // namespace coarsening

namespace backend {

template <class Backend>
struct coarsening_is_supported<
    Backend,
    coarsening::classical,
    typename std::enable_if<
        !std::is_arithmetic<typename backend::value_type<Backend>::type>::value
        >::type
    > : std::false_type
{};

} // namespace backend
} // namespace amgcl

#endif
