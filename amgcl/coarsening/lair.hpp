#ifndef AMGCL_COARSENING_LAIR_HPP
#define AMGCL_COARSENING_LAIR_HPP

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
 * \file   amgcl/coarsening/lair.hpp
 * \brief  Reduction-based coarsening for nonsymmetric problems.
 */

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <numeric>
#include <tuple>
#include <type_traits>
#include <vector>

#ifdef _OPENMP
#  include <omp.h>
#endif

#include <amgcl/backend/builtin.hpp>
#include <amgcl/coarsening/detail/cf_split.hpp>
#include <amgcl/coarsening/detail/galerkin_drop.hpp>
#include <amgcl/coarsening/detail/small_row.hpp>
#include <amgcl/detail/spgemm.hpp>
#include <amgcl/util.hpp>

namespace amgcl {

namespace mpi { namespace coarsening {
template <class Backend> struct lair;
} }

namespace coarsening {

namespace detail {

/// Norms of the matrix nonzeros.
/** Are computed in advance unless the values are plain numbers. */
template <class Matrix, class Enable = void>
struct entry_norms {
    typedef typename math::scalar_of<
        typename backend::value_type<Matrix>::type>::type Scalar;

    std::unique_ptr<Scalar[]> v;

    explicit entry_norms(const Matrix &A) : v(new Scalar[backend::nonzeros(A)]) {
        const ptrdiff_t n = backend::rows(A);
#pragma omp parallel for
        for(ptrdiff_t i = 0; i < n; ++i)
            for(ptrdiff_t j = A.ptr[i], e = A.ptr[i+1]; j < e; ++j)
                v[j] = math::norm(A.val[j]);
    }

    Scalar operator[](ptrdiff_t j) const { return v[j]; }
};

template <class Matrix>
struct entry_norms<Matrix, typename std::enable_if<
        std::is_arithmetic<typename backend::value_type<Matrix>::type>::value
    >::type>
{
    typedef typename backend::value_type<Matrix>::type Scalar;

    const Scalar *v;

    explicit entry_norms(const Matrix &A) : v(A.val) {}

    Scalar operator[](ptrdiff_t j) const { return std::abs(v[j]); }
};

} // namespace detail

/// Local approximate ideal restriction (lAIR).
/**
 * The restriction R = [Z I] approximates the ideal one, which eliminates the
 * error at the F-points from the coarse problem: Z is found from the small
 * dense systems (R A)_ij = 0 for the F-points j around the C-point i. The
 * transfer operators are not transposes of each other, so the method suits
 * nonsymmetric (convection-dominated) problems. Should not be used with CG.
 *
 * Works with scalar, complex, and block values.
 *
 * \ingroup coarsening
 * \sa T. A. Manteuffel, S. Muenzenmaier, J. Ruge, B. S. Southworth.
 * Nonsymmetric reduction-based algebraic multigrid. SIAM J. Sci. Comput. 41
 * (2019), S242-S268.
 */
template <class Backend>
struct lair {
    /// Coarsening parameters.
    struct params {
        /// Strength threshold for the C/F splitting and the interpolation.
        /**
         * The connection (i,j) is strong when
         * \f$|a_{ij}| \geq \varepsilon_{str} \max_{k \neq i} |a_{ik}|\f$.
         */
        float eps_strong;

        /// Strength threshold for the restriction.
        float eps_restrict;

        /// Maximum distance between a C-point and the F-points in its row of R.
        /** Either 1 or 2 */
        unsigned degree;

        /// Interpolate from the strongest C-neighbor only.
        /**
         * Is cheaper and gives sparser coarse matrices, and is sufficient for
         * pure advection. The classical interpolation, which is used by
         * default, is necessary when the diffusion is significant.
         */
        bool one_point;

        /// Drop tolerance for the restriction.
        /**
         * The entry r_ij is removed when
         * \f$|r_{ij}| < \varepsilon_R \max_k |r_{ik}|\f$. Nothing is removed
         * when the tolerance is zero.
         */
        float drop_r;

        /// Drop tolerance for the coarse matrices.
        /**
         * The off-diagonal entry a_ij of a coarse matrix is removed and added
         * to the diagonal, which preserves the row sums, when
         * \f$|a_{ij}| < \varepsilon_A \max_k |a_{ik}|\f$. Nothing is removed
         * when the tolerance is zero.
         */
        float drop_a;

        /// Share of the fine points moved to the coarse set after the splitting.
        /**
         * Selects the points with the least diagonally dominant rows of
         * \f$A_{FF}\f$, where the restriction is the least accurate. Reduces the
         * number of iterations for unstructured grids, and makes the hierarchy
         * larger. Nothing is moved when this is zero.
         */
        float dominance;

        params() :
            eps_strong(0.25f), eps_restrict(0.05f), degree(1), one_point(false),
            drop_r(0), drop_a(0), dominance(0)
        {}

#ifndef AMGCL_NO_BOOST
        params(const boost::property_tree::ptree &p)
            : AMGCL_PARAMS_IMPORT_VALUE(p, eps_strong),
              AMGCL_PARAMS_IMPORT_VALUE(p, eps_restrict),
              AMGCL_PARAMS_IMPORT_VALUE(p, degree),
              AMGCL_PARAMS_IMPORT_VALUE(p, one_point),
              AMGCL_PARAMS_IMPORT_VALUE(p, drop_r),
              AMGCL_PARAMS_IMPORT_VALUE(p, drop_a),
              AMGCL_PARAMS_IMPORT_VALUE(p, dominance)
        {
            check_params(p, {"eps_strong", "eps_restrict", "degree",
                    "one_point", "drop_r", "drop_a", "dominance"});
        }

        void get(boost::property_tree::ptree &p, const std::string &path) const {
            AMGCL_PARAMS_EXPORT_VALUE(p, path, eps_strong);
            AMGCL_PARAMS_EXPORT_VALUE(p, path, eps_restrict);
            AMGCL_PARAMS_EXPORT_VALUE(p, path, degree);
            AMGCL_PARAMS_EXPORT_VALUE(p, path, one_point);
            AMGCL_PARAMS_EXPORT_VALUE(p, path, drop_r);
            AMGCL_PARAMS_EXPORT_VALUE(p, path, drop_a);
            AMGCL_PARAMS_EXPORT_VALUE(p, path, dominance);
        }
#endif
    } prm;

    lair(const params &prm = params()) : prm(prm) {
        precondition(prm.degree == 1 || prm.degree == 2,
                "lAIR: degree should be either 1 or 2");
        precondition(prm.drop_r >= 0 && prm.drop_r < 1 && prm.drop_a >= 0 && prm.drop_a < 1,
                "lAIR: drop tolerances should be in the range [0, 1)");
        precondition(prm.dominance >= 0 && prm.dominance < 1,
                "lAIR: dominance should be in the range [0, 1)");
    }

    /// \copydoc amgcl::coarsening::aggregation::transfer_operators
    template <class Matrix>
    std::tuple< std::shared_ptr<Matrix>, std::shared_ptr<Matrix> >
    transfer_operators(const Matrix &A) {
        typedef typename math::scalar_of<
            typename backend::value_type<Matrix>::type>::type Scalar;

        const ptrdiff_t n = backend::rows(A);

        AMGCL_TIC("C/F split");
        const detail::entry_norms<Matrix> nrm(A);

        // Largest off-diagonal norm in each row.
        std::unique_ptr<Scalar[]> amax(new Scalar[n]);

        // The points without strong connections become fine.
        if (n < std::numeric_limits<int>::max())
            cf = split<int>(A, nrm, amax.get());
        else
            cf = split<ptrdiff_t>(A, nrm, amax.get());

        if (prm.dominance > 0)
            detail::improve_dominance(A, nrm, n, cf, prm.dominance,
                    [](Scalar&) {}, [](std::vector<ptrdiff_t>&) {});

        std::unique_ptr<ptrdiff_t[]> cidx(new ptrdiff_t[n]);
        const std::vector<ptrdiff_t> cpt = coarse_points(cidx.get());
        AMGCL_TOC("C/F split");

        if (cpt.empty()) throw error::empty_level();

        AMGCL_TIC("interpolation");
        auto P = interpolation(A, nrm, amax, cf, cidx, cpt.size());
        AMGCL_TOC("interpolation");

        AMGCL_TIC("restriction");
        auto R = restriction(A, nrm, amax, cf, cpt);
        AMGCL_TOC("restriction");

        return std::make_tuple(P, R);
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
        return detail::galerkin_drop(A, P, R, prm.drop_a);
    }

    /// Same as above, but reuses the sparsity patterns saved in the workspace.
    /**
     * When drop_a is set, the set of the removed entries is selected by the
     * first call. The following calls keep it, so that the patterns on the
     * coarser levels do not change either, unless any of the removed entries
     * exceeds ten times the tolerance.
     */
    template <class Matrix>
    std::shared_ptr<Matrix>
    coarse_operator(const Matrix &A, const Matrix &P, const Matrix &R,
            detail::galerkin_workspace<Matrix> &w) const
    {
        return detail::galerkin_drop(A, P, R, prm.drop_a, w);
    }

    private:
        std::vector<char> cf;

        // The distributed version reuses the interpolation and the restriction.
        template <class B>
        friend struct amgcl::mpi::coarsening::lair;

        template <class Index, class Matrix, class Norms, class Scalar>
        std::vector<char> split(const Matrix &A, const Norms &nrm, Scalar *amax) const {
            return detail::pmis(
                    detail::strong_rows<Index, typename backend::ptr_type<Matrix>::type>(
                        A, nrm, prm.eps_strong, amax));
        }

        // Numbers the coarse points in the same order as the fine ones.
        std::vector<ptrdiff_t> coarse_points(ptrdiff_t *cidx) const {
            const ptrdiff_t n = cf.size();
            std::vector<ptrdiff_t> cpt;

#ifdef _OPENMP
            const int nt = omp_get_max_threads();
#else
            const int nt = 1;
#endif
            std::vector<ptrdiff_t> head(nt + 1, 0);

#pragma omp parallel for schedule(static,1) num_threads(nt)
            for(int t = 0; t < nt; ++t)
                head[t + 1] = std::count(
                        cf.begin() + n * t / nt, cf.begin() + n * (t + 1) / nt, 'C');

            std::partial_sum(head.begin(), head.end(), head.begin());
            cpt.resize(head[nt]);

#pragma omp parallel for schedule(static,1) num_threads(nt)
            for(int t = 0; t < nt; ++t) {
                ptrdiff_t k = head[t];
                for(ptrdiff_t i = n * t / nt, e = n * (t + 1) / nt; i < e; ++i) {
                    cidx[i] = -1;
                    if (cf[i] == 'C') {
                        cidx[i] = k;
                        cpt[k++] = i;
                    }
                }
            }

            return cpt;
        }

        template <class Matrix, class Norms, class RowMax, class CoarseIndex>
        std::shared_ptr<Matrix> interpolation(
                const Matrix &A, const Norms &nrm, const RowMax &amax,
                const std::vector<char> &cf, const CoarseIndex &cidx, size_t nc
                ) const
        {
            typedef typename backend::value_type<Matrix>::type Val;
            typedef typename math::scalar_of<Val>::type        Scalar;

            const ptrdiff_t n = backend::rows(A);

            auto P = std::make_shared<Matrix>();
            P->set_size(n, nc, true);

            auto is_coarse = [&](ptrdiff_t i, ptrdiff_t j) {
                return cf[A.col[j]] == 'C' && nrm[j] > 0 && nrm[j] >= prm.eps_strong * amax[i];
            };

            if (prm.one_point) {
                std::unique_ptr<ptrdiff_t[]> from(new ptrdiff_t[n]);

#pragma omp parallel for
                for(ptrdiff_t i = 0; i < n; ++i) {
                    ptrdiff_t best = -1;
                    if (cf[i] == 'C') {
                        best = i;
                    } else {
                        // The strongest neighbor is strong when any of them is.
                        Scalar top = 0;
                        for(ptrdiff_t j = A.ptr[i], e = A.ptr[i+1]; j < e; ++j) {
                            const ptrdiff_t c = A.col[j];
                            const Scalar v = cf[c] == 'C' ? nrm[j] : Scalar(0);
                            best = v > top ? c : best;
                            top  = v > top ? v : top;
                        }
                        if (!(top >= prm.eps_strong * amax[i])) best = -1;
                    }
                    from[i] = best < 0 ? -1 : cidx[best];
                    P->ptr[i+1] = best >= 0;
                }

                P->set_nonzeros(P->scan_row_sizes());

#pragma omp parallel for
                for(ptrdiff_t i = 0; i < n; ++i) {
                    if (from[i] < 0) continue;
                    P->col[P->ptr[i]] = from[i];
                    P->val[P->ptr[i]] = math::identity<Val>();
                }

                return P;
            }

#pragma omp parallel for
            for(ptrdiff_t i = 0; i < n; ++i) {
                ptrdiff_t w = 0;
                if (cf[i] == 'C') {
                    w = 1;
                } else {
                    for(ptrdiff_t j = A.ptr[i], e = A.ptr[i+1]; j < e; ++j)
                        if (is_coarse(i, j)) ++w;
                }
                P->ptr[i+1] = w;
            }

            P->set_nonzeros(P->scan_row_sizes());

#pragma omp parallel for
            for(ptrdiff_t i = 0; i < n; ++i) {
                ptrdiff_t head = P->ptr[i];

                if (cf[i] == 'C') {
                    P->col[head] = cidx[i];
                    P->val[head] = math::identity<Val>();
                    continue;
                }

                if (head == static_cast<ptrdiff_t>(P->ptr[i+1])) continue;

                // Connections to the points that are not used for the
                // interpolation are lumped to the diagonal, which preserves
                // constants for the matrices with zero row sums.
                Val dia = math::zero<Val>(), lump = math::zero<Val>();
                for(ptrdiff_t j = A.ptr[i], e = A.ptr[i+1]; j < e; ++j) {
                    if (A.col[j] == i) dia += A.val[j];
                    if (!is_coarse(i, j)) lump += A.val[j];
                }

                // Lumping of the positive connections may cancel the diagonal.
                if (math::norm(lump) < static_cast<Scalar>(0.05) * math::norm(dia)) lump = dia;
                if (math::is_zero(lump)) lump = math::identity<Val>();

                const Val d = math::inverse(lump);

                for(ptrdiff_t j = A.ptr[i], e = A.ptr[i+1]; j < e; ++j) {
                    if (is_coarse(i, j)) {
                        P->col[head] = cidx[A.col[j]];
                        P->val[head] = -d * A.val[j];
                        ++head;
                    }
                }
            }

            return P;
        }

        // Local problem for a row of the restriction.
        template <class Val>
        struct local_problem {
            std::vector<ptrdiff_t> nbr; // The fine points.
            std::vector<int>       loc; // Their local numbers starting with 1, or 0.
            int m;                      // The number of the fine points.
            std::vector<int> perm;
            std::vector<Val> M, z, w;

            explicit local_problem(ptrdiff_t n) : loc(n, 0), m(0) {}
        };

        template <class Matrix, class Norms, class RowMax>
        std::shared_ptr<Matrix> restriction(
                const Matrix &A, const Norms &nrm, const RowMax &amax,
                const std::vector<char> &cf, const std::vector<ptrdiff_t> &cpt
                ) const
        {
            typedef typename backend::value_type<Matrix>::type Val;
            typedef typename backend::col_type<Matrix>::type   Col;
            typedef typename math::scalar_of<Val>::type        Scalar;

            const ptrdiff_t n = backend::rows(A);

            auto R = std::make_shared<Matrix>();
            R->set_size(cpt.size(), n);

            detail::per_thread< local_problem<Val> > local;

            // Appends the F-points strongly connected to i to the neighborhood.
            auto expand = [&](ptrdiff_t i, local_problem<Val> &L) {
                const size_t w = L.m + A.ptr[i+1] - A.ptr[i];
                if (L.nbr.size() < w) L.nbr.resize(2 * w);

                const Scalar eps = prm.eps_restrict * amax[i];
                for(ptrdiff_t j = A.ptr[i], e = A.ptr[i+1]; j < e; ++j) {
                    const ptrdiff_t c = A.col[j];
                    const Scalar v = nrm[j];
                    const bool add = (cf[c] == 'F') & (L.loc[c] == 0) & (v > 0) & (v >= eps);
                    L.nbr[L.m] = c;
                    L.m += add;
                    L.loc[c] = add ? L.m : L.loc[c];
                }
            };

            backend::assemble_rows(*R,
                    [&](ptrdiff_t ic) {
                        // This is called right before the row is computed.
                        local_problem<Val> &L = local.get(n);

                        L.m = 0;
                        expand(cpt[ic], L);
                        if (prm.degree == 2)
                            for(int k = 0, m = L.m; k < m; ++k)
                                expand(L.nbr[k], L);

                        return static_cast<ptrdiff_t>(L.m) + 1;
                    },
                    [&](ptrdiff_t ic, backend::row_accumulator<Col, Val> &row) {
                        local_problem<Val> &L = local.get(n);

                        const ptrdiff_t i = cpt[ic];
                        const int m = L.m;

                        // sum_k z_k A(k,l) = -A(i,l) for each l in the neighborhood.
                        // The connections to the other points go to the unused
                        // first place of each row.
                        const int stride = m + 1;
                        const Val zero = math::zero<Val>();
                        L.M.assign(static_cast<size_t>(m) * stride, zero);
                        L.z.assign(stride, zero);

                        for(int k = 0; k < m; ++k) {
                            Val *row = &L.M[k * stride];
                            for(ptrdiff_t j = A.ptr[L.nbr[k]], e = A.ptr[L.nbr[k]+1]; j < e; ++j)
                                row[L.loc[A.col[j]]] += A.val[j];
                        }

                        for(ptrdiff_t j = A.ptr[i], e = A.ptr[i+1]; j < e; ++j)
                            L.z[L.loc[A.col[j]]] -= A.val[j];

                        for(int k = 0; k < m; ++k) L.loc[L.nbr[k]] = 0;

                        Val *z = &L.z[1];

                        // Falls back to the injection for a singular local problem.
                        if (m && !solve_left(m, stride, &L.M[1], z, L.w, L.perm))
                            std::fill(z, z + m, zero);

                        const Val one = math::identity<Val>();

                        Scalar eps = 0;
                        if (prm.drop_r > 0) {
                            Scalar top = math::norm(one);
                            for(int k = 0; k < m; ++k) top = std::max<Scalar>(top, math::norm(z[k]));
                            eps = static_cast<Scalar>(prm.drop_r) * top;
                        }

                        for(int k = 0; k < m; ++k)
                            if (!(math::norm(z[k]) < eps)) row.append(L.nbr[k], z[k]);
                        row.append(i, one);
                    }, /*sort*/true, /*mark*/false);

            return R;
        }

        // Solves z M = b with the LU decomposition of the m x m matrix M (by
        // rows) with partial pivoting. On input z holds the right-hand side.
        // The rows of M are lda values apart.
        // The values do not commute in case of blocks.
        template <class Val>
        static bool solve_left(int m, int lda, Val *M, Val *z,
                std::vector<Val> &w, std::vector<int> &perm)
        {
            typedef typename math::scalar_of<Val>::type Scalar;

            // The fine points around a coarse one are often not connected to
            // each other.
            Scalar scale = 0;
            bool diagonal = true;
            for(int k = 0; k < m; ++k) {
                for(int j = 0; j < m; ++j) {
                    const Scalar v = math::norm(M[k * lda + j]);
                    scale = std::max(scale, v);
                    diagonal &= (j == k) | !(v > 0);
                }
            }
            const Scalar tiny = scale * amgcl::detail::eps<Scalar>(1);

            if (diagonal) {
                for(int k = 0; k < m; ++k) {
                    if (!(math::norm(M[k * lda + k]) > tiny)) return false;
                    z[k] = z[k] * math::inverse(M[k * lda + k]);
                }
                return true;
            }

            perm.resize(m);
            std::iota(perm.begin(), perm.end(), 0);

            // P M = L U, with the unit diagonal in L, and inverted one in U.
            for(int k = 0; k < m; ++k) {
                int p = k;
                Scalar best = math::norm(M[k * lda + k]);
                for(int i = k + 1; i < m; ++i) {
                    const Scalar v = math::norm(M[i * lda + k]);
                    if (v > best) { best = v; p = i; }
                }

                if (!(best > tiny)) return false;

                if (p != k) {
                    std::swap_ranges(M + k * lda, M + k * lda + m, M + p * lda);
                    std::swap(perm[k], perm[p]);
                }

                const Val d = math::inverse(M[k * lda + k]);
                M[k * lda + k] = d;

                for(int i = k + 1; i < m; ++i) {
                    if (math::is_zero(M[i * lda + k])) continue;
                    const Val f = M[i * lda + k] * d;
                    M[i * lda + k] = f;
                    for(int j = k + 1; j < m; ++j)
                        M[i * lda + j] -= f * M[k * lda + j];
                }
            }

            // y U = b
            for(int l = 0; l < m; ++l) {
                for(int k = 0; k < l; ++k) z[l] -= z[k] * M[k * lda + l];
                z[l] = z[l] * M[l * lda + l];
            }

            // w L = y
            for(int l = m; l --> 0; )
                for(int k = l + 1; k < m; ++k) z[l] -= z[k] * M[k * lda + l];

            // z = w P
            w.assign(z, z + m);
            for(int k = 0; k < m; ++k) z[perm[k]] = w[k];

            return true;
        }
};

} // namespace coarsening
} // namespace amgcl

#endif
