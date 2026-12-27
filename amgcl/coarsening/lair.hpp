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
#include <cstdint>
#include <memory>
#include <numeric>
#include <tuple>
#include <vector>

#include <amgcl/backend/builtin.hpp>
#include <amgcl/coarsening/detail/drop.hpp>
#include <amgcl/coarsening/detail/galerkin.hpp>
#include <amgcl/util.hpp>

namespace amgcl {

namespace mpi { namespace coarsening {
template <class Backend> struct lair;
} }

namespace coarsening {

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

        params() :
            eps_strong(0.25f), eps_restrict(0.05f), degree(1), one_point(false),
            drop_r(0), drop_a(0)
        {}

#ifndef AMGCL_NO_BOOST
        params(const boost::property_tree::ptree &p)
            : AMGCL_PARAMS_IMPORT_VALUE(p, eps_strong),
              AMGCL_PARAMS_IMPORT_VALUE(p, eps_restrict),
              AMGCL_PARAMS_IMPORT_VALUE(p, degree),
              AMGCL_PARAMS_IMPORT_VALUE(p, one_point),
              AMGCL_PARAMS_IMPORT_VALUE(p, drop_r),
              AMGCL_PARAMS_IMPORT_VALUE(p, drop_a)
        {
            check_params(p, {"eps_strong", "eps_restrict", "degree",
                    "one_point", "drop_r", "drop_a"});
        }

        void get(boost::property_tree::ptree &p, const std::string &path) const {
            AMGCL_PARAMS_EXPORT_VALUE(p, path, eps_strong);
            AMGCL_PARAMS_EXPORT_VALUE(p, path, eps_restrict);
            AMGCL_PARAMS_EXPORT_VALUE(p, path, degree);
            AMGCL_PARAMS_EXPORT_VALUE(p, path, one_point);
            AMGCL_PARAMS_EXPORT_VALUE(p, path, drop_r);
            AMGCL_PARAMS_EXPORT_VALUE(p, path, drop_a);
        }
#endif
    } prm;

    lair(const params &prm = params()) : prm(prm) {
        precondition(prm.degree == 1 || prm.degree == 2,
                "lAIR: degree should be either 1 or 2");
        precondition(prm.drop_r >= 0 && prm.drop_r < 1 && prm.drop_a >= 0 && prm.drop_a < 1,
                "lAIR: drop tolerances should be in the range [0, 1)");
    }

    /// \copydoc amgcl::coarsening::aggregation::transfer_operators
    template <class Matrix>
    std::tuple< std::shared_ptr<Matrix>, std::shared_ptr<Matrix> >
    transfer_operators(const Matrix &A) {
        typedef typename backend::value_type<Matrix>::type Val;
        typedef typename math::scalar_of<Val>::type        Scalar;

        const ptrdiff_t n = backend::rows(A);

        AMGCL_TIC("C/F split");
        // Largest off-diagonal norm in each row; the norms are used repeatedly.
        std::vector<Scalar> nrm(backend::nonzeros(A)), amax(n);

#pragma omp parallel for
        for(ptrdiff_t i = 0; i < n; ++i) {
            Scalar m = 0;
            for(ptrdiff_t j = A.ptr[i], e = A.ptr[i+1]; j < e; ++j) {
                nrm[j] = math::norm(A.val[j]);
                if (A.col[j] != i) m = std::max(m, nrm[j]);
            }
            amax[i] = m;
        }

        cf = split(A, nrm, amax);
        AMGCL_TOC("C/F split");

        std::vector<ptrdiff_t> cidx(n, -1), cpt;
        for(ptrdiff_t i = 0; i < n; ++i) {
            if (cf[i] == 'C') {
                cidx[i] = cpt.size();
                cpt.push_back(i);
            }
        }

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
        auto Ac = detail::galerkin(A, P, R);
        return prm.drop_a > 0 ? detail::lump_small(*Ac, prm.drop_a) : Ac;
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
        auto Ac = detail::galerkin(A, P, R, w);
        if (!(prm.drop_a > 0)) return Ac;

        if (!w.lumped_reusable() || !detail::lump_to_pattern(*Ac, 10 * prm.drop_a, *w.lumped))
            w.lumped = detail::lump_small(*Ac, prm.drop_a);

        return w.lumped;
    }

    private:
        std::vector<char> cf;

        // The distributed version reuses the interpolation and the restriction.
        template <class B>
        friend struct amgcl::mpi::coarsening::lair;

        // Pseudorandom weight that does not depend on the number of threads.
        static uint32_t hash(uint64_t i) {
            i = (i ^ (i >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
            i = (i ^ (i >> 27)) * UINT64_C(0x94d049bb133111eb);
            return static_cast<uint32_t>(i ^ (i >> 31));
        }

        // Parallel modified independent set (PMIS).
        // The points without strong connections become fine.
        template <class Matrix, class Scalar>
        std::vector<char> split(
                const Matrix &A, const std::vector<Scalar> &nrm, const std::vector<Scalar> &amax
                ) const
        {
            const ptrdiff_t n = backend::rows(A);

            std::vector<char> strong(nrm.size());
            std::vector<ptrdiff_t> tptr(n + 1, 0);

#pragma omp parallel for
            for(ptrdiff_t i = 0; i < n; ++i)
                for(ptrdiff_t j = A.ptr[i], e = A.ptr[i+1]; j < e; ++j)
                    strong[j] = A.col[j] != i && nrm[j] > 0 && nrm[j] >= prm.eps_strong * amax[i];

            // Transposed strength graph.
            for(size_t j = 0; j < strong.size(); ++j)
                if (strong[j]) ++tptr[A.col[j] + 1];
            std::partial_sum(tptr.begin(), tptr.end(), tptr.begin());

            std::vector<ptrdiff_t> tcol(tptr[n]);
            {
                std::vector<ptrdiff_t> head(tptr.begin(), tptr.end() - 1);
                for(ptrdiff_t i = 0; i < n; ++i)
                    for(ptrdiff_t j = A.ptr[i], e = A.ptr[i+1]; j < e; ++j)
                        if (strong[j]) tcol[head[A.col[j]]++] = i;
            }

            // Is the point i preferred to the point j? The points that
            // influence more of the others come first.
            auto wins = [&](ptrdiff_t i, ptrdiff_t j) {
                const ptrdiff_t wi = tptr[i+1] - tptr[i], wj = tptr[j+1] - tptr[j];
                if (wi != wj) return wi > wj;
                const uint32_t hi = hash(i), hj = hash(j);
                return hi != hj ? hi > hj : i > j;
            };

            std::vector<char> cf(n), next;
            std::vector<ptrdiff_t> active;

            for(ptrdiff_t i = 0; i < n; ++i) {
                // Nobody depends on the point, so it is useless as a coarse one.
                cf[i] = tptr[i+1] == tptr[i] ? 'F' : 'U';
                if (cf[i] == 'U') active.push_back(i);
            }

            while(!active.empty()) {
                const ptrdiff_t m = active.size();
                next.assign(m, 'U');

#pragma omp parallel for
                for(ptrdiff_t k = 0; k < m; ++k) {
                    const ptrdiff_t i = active[k];
                    bool best = true;

                    for(ptrdiff_t j = A.ptr[i], e = A.ptr[i+1]; best && j < e; ++j)
                        if (strong[j] && cf[A.col[j]] == 'U' && wins(A.col[j], i)) best = false;

                    for(ptrdiff_t j = tptr[i], e = tptr[i+1]; best && j < e; ++j)
                        if (cf[tcol[j]] == 'U' && wins(tcol[j], i)) best = false;

                    if (best) next[k] = 'C';
                }

#pragma omp parallel for
                for(ptrdiff_t k = 0; k < m; ++k)
                    if (next[k] == 'C') cf[active[k]] = 'C';

                // The points that depend on the new coarse points become fine.
#pragma omp parallel for
                for(ptrdiff_t k = 0; k < m; ++k) {
                    if (next[k] == 'C') continue;
                    const ptrdiff_t i = active[k];
                    for(ptrdiff_t j = A.ptr[i], e = A.ptr[i+1]; j < e; ++j) {
                        if (strong[j] && cf[A.col[j]] == 'C') {
                            next[k] = 'F';
                            break;
                        }
                    }
                }

                ptrdiff_t left = 0;
                for(ptrdiff_t k = 0; k < m; ++k) {
                    if (next[k] == 'F') cf[active[k]] = 'F';
                    if (next[k] == 'U') active[left++] = active[k];
                }
                active.resize(left);
            }

            return cf;
        }

        template <class Matrix, class Scalar>
        std::shared_ptr<Matrix> interpolation(
                const Matrix &A, const std::vector<Scalar> &nrm, const std::vector<Scalar> &amax,
                const std::vector<char> &cf, const std::vector<ptrdiff_t> &cidx, size_t nc
                ) const
        {
            typedef typename backend::value_type<Matrix>::type Val;

            const ptrdiff_t n = backend::rows(A);

            auto P = std::make_shared<Matrix>();
            P->set_size(n, nc, true);

            auto is_coarse = [&](ptrdiff_t i, ptrdiff_t j) {
                return cf[A.col[j]] == 'C' && nrm[j] > 0 && nrm[j] >= prm.eps_strong * amax[i];
            };

#pragma omp parallel for
            for(ptrdiff_t i = 0; i < n; ++i) {
                ptrdiff_t w = 0;
                if (cf[i] == 'C') {
                    w = 1;
                } else {
                    for(ptrdiff_t j = A.ptr[i], e = A.ptr[i+1]; j < e; ++j)
                        if (is_coarse(i, j)) ++w;
                    if (prm.one_point) w = std::min<ptrdiff_t>(w, 1);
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

                if (prm.one_point) {
                    ptrdiff_t best = -1;
                    for(ptrdiff_t j = A.ptr[i], e = A.ptr[i+1]; j < e; ++j)
                        if (is_coarse(i, j) && (best < 0 || nrm[j] > nrm[best])) best = j;

                    P->col[head] = cidx[A.col[best]];
                    P->val[head] = math::identity<Val>();
                    continue;
                }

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

        template <class Matrix, class Scalar>
        std::shared_ptr<Matrix> restriction(
                const Matrix &A, const std::vector<Scalar> &nrm, const std::vector<Scalar> &amax,
                const std::vector<char> &cf, const std::vector<ptrdiff_t> &cpt
                ) const
        {
            typedef typename backend::value_type<Matrix>::type Val;

            const ptrdiff_t n  = backend::rows(A);
            const ptrdiff_t nc = cpt.size();

            auto R = std::make_shared<Matrix>();
            R->set_size(nc, n, true);

            // Appends the F-points strongly connected to i to the neighborhood.
            auto expand = [&](ptrdiff_t i, ptrdiff_t root, std::vector<ptrdiff_t> &nbr, std::vector<ptrdiff_t> &mark) {
                for(ptrdiff_t j = A.ptr[i], e = A.ptr[i+1]; j < e; ++j) {
                    const ptrdiff_t c = A.col[j];
                    if (cf[c] == 'F' && mark[c] != root && nrm[j] > 0 && nrm[j] >= prm.eps_restrict * amax[i]) {
                        mark[c] = root;
                        nbr.push_back(c);
                    }
                }
            };

            auto neighborhood = [&](ptrdiff_t i, std::vector<ptrdiff_t> &nbr, std::vector<ptrdiff_t> &mark) {
                nbr.clear();
                expand(i, i, nbr, mark);
                if (prm.degree == 2)
                    for(size_t k = 0, m = nbr.size(); k < m; ++k)
                        expand(nbr[k], i, nbr, mark);
            };

#pragma omp parallel
            {
                std::vector<ptrdiff_t> nbr, mark(n, -1);
#pragma omp for schedule(dynamic, 1024)
                for(ptrdiff_t ic = 0; ic < nc; ++ic) {
                    neighborhood(cpt[ic], nbr, mark);
                    R->ptr[ic+1] = nbr.size() + 1;
                }
            }

            R->set_nonzeros(R->scan_row_sizes());

#pragma omp parallel
            {
                std::vector<ptrdiff_t> nbr, mark(n, -1), loc(n, -1);
                std::vector<int> perm;
                std::vector<Val> M, z, w;

#pragma omp for schedule(dynamic, 1024)
                for(ptrdiff_t ic = 0; ic < nc; ++ic) {
                    const ptrdiff_t i = cpt[ic];
                    neighborhood(i, nbr, mark);

                    const int m = static_cast<int>(nbr.size());
                    for(int k = 0; k < m; ++k) loc[nbr[k]] = k;

                    // sum_k z_k A(k,l) = -A(i,l) for each l in the neighborhood
                    M.assign(static_cast<size_t>(m) * m, math::zero<Val>());
                    z.assign(m, math::zero<Val>());

                    for(int k = 0; k < m; ++k)
                        for(ptrdiff_t j = A.ptr[nbr[k]], e = A.ptr[nbr[k]+1]; j < e; ++j)
                            if (loc[A.col[j]] >= 0) M[k * m + loc[A.col[j]]] += A.val[j];

                    for(ptrdiff_t j = A.ptr[i], e = A.ptr[i+1]; j < e; ++j)
                        if (loc[A.col[j]] >= 0) z[loc[A.col[j]]] -= A.val[j];

                    for(int k = 0; k < m; ++k) loc[nbr[k]] = -1;

                    // Falls back to the injection for a singular local problem.
                    if (!solve_left(m, M, z, w, perm))
                        std::fill(z.begin(), z.end(), math::zero<Val>());

                    ptrdiff_t head = R->ptr[ic];
                    for(int k = 0; k < m; ++k, ++head) {
                        R->col[head] = nbr[k];
                        R->val[head] = z[k];
                    }
                    R->col[head] = i;
                    R->val[head] = math::identity<Val>();
                }
            }

            backend::sort_rows(*R);

            if (prm.drop_r > 0)
                R = detail::drop_small(*R, prm.drop_r,
                        [&](ptrdiff_t, ptrdiff_t c) { return cf[c] == 'C'; }, /*lump*/false);

            return R;
        }

        // Solves z M = b with the LU decomposition of the m x m matrix M (by
        // rows) with partial pivoting. On input z holds the right-hand side.
        // The values do not commute in case of blocks.
        template <class Val>
        static bool solve_left(int m, std::vector<Val> &M, std::vector<Val> &z,
                std::vector<Val> &w, std::vector<int> &perm)
        {
            typedef typename math::scalar_of<Val>::type Scalar;

            perm.resize(m);
            std::iota(perm.begin(), perm.end(), 0);

            Scalar scale = 0;
            for(const Val &v : M) scale = std::max<Scalar>(scale, math::norm(v));
            const Scalar tiny = scale * amgcl::detail::eps<Scalar>(1);

            // P M = L U, with the unit diagonal in L, and inverted one in U.
            for(int k = 0; k < m; ++k) {
                int p = k;
                Scalar best = math::norm(M[k * m + k]);
                for(int i = k + 1; i < m; ++i) {
                    const Scalar v = math::norm(M[i * m + k]);
                    if (v > best) { best = v; p = i; }
                }

                if (!(best > tiny)) return false;

                if (p != k) {
                    std::swap_ranges(&M[k * m], &M[k * m] + m, &M[p * m]);
                    std::swap(perm[k], perm[p]);
                }

                const Val d = math::inverse(M[k * m + k]);
                M[k * m + k] = d;

                for(int i = k + 1; i < m; ++i) {
                    if (math::is_zero(M[i * m + k])) continue;
                    const Val f = M[i * m + k] * d;
                    M[i * m + k] = f;
                    for(int j = k + 1; j < m; ++j)
                        M[i * m + j] -= f * M[k * m + j];
                }
            }

            // y U = b
            for(int l = 0; l < m; ++l) {
                for(int k = 0; k < l; ++k) z[l] -= z[k] * M[k * m + l];
                z[l] = z[l] * M[l * m + l];
            }

            // w L = y
            for(int l = m; l --> 0; )
                for(int k = l + 1; k < m; ++k) z[l] -= z[k] * M[k * m + l];

            // z = w P
            w.swap(z);
            z.resize(m);
            for(int k = 0; k < m; ++k) z[perm[k]] = w[k];

            return true;
        }
};

} // namespace coarsening
} // namespace amgcl

#endif
