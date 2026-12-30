#ifndef AMGCL_PRECONDITIONER_CPTR_HPP
#define AMGCL_PRECONDITIONER_CPTR_HPP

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
 * \file   amgcl/preconditioner/cptr.hpp
 * \brief  Two stage preconditioner with several elliptic unknowns (CPTR).
 */

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <limits>
#include <memory>
#include <type_traits>
#include <vector>

#include <amgcl/backend/builtin.hpp>
#include <amgcl/backend/detail/mixing.hpp>
#include <amgcl/backend/detail/update.hpp>
#include <amgcl/detail/inverse.hpp>
#include <amgcl/detail/rebuild.hpp>
#include <amgcl/util.hpp>
#include <amgcl/value_type/interface.hpp>

namespace amgcl {
namespace preconditioner {

/// Constrained pressure-temperature residual (CPTR) preconditioner.
/**
 * The CPR preconditioner extracts the pressure from a coupled system, and leaves
 * the rest of the unknowns to the global preconditioner, usually ILU(0). This is
 * not enough when another unknown has an elliptic nature too, such as the
 * temperature with a strong heat conduction. CPTR keeps the first m unknowns e of
 * each cell in the reduced system
 * \code
 *     B_ee = A_ee - D_es D_ss^-1 A_se,
 * \endcode
 * where s are the remaining unknowns, and D_es, D_ss are the diagonal (cell-wise)
 * blocks of the matrix. The reduced system has the same cell connectivity as the
 * original one.
 *
 * M. A. Cremon, N. Castelletto, J. A. White, "Multi-stage preconditioners for
 * thermal-compositional-reactive flow in porous media", J. Comput. Phys. 418
 * (2020), 109607, equations (28) to (30).
 *
 * T. Roy, T. B. Jonsthovel, C. Lemon, A. J. Wathen, "A constrained
 * pressure-temperature residual (CPTR) method for non-isothermal multiphase flow
 * in porous media", SIAM J. Sci. Comput. 42 (2020), B1014-B1040.
 *
 * \tparam EPrecond Preconditioner for the elliptic unknowns. The value type of
 *         its backend sets their number: static_matrix<T, m, m>, or a scalar for
 *         the pressure alone.
 * \tparam SPrecond Global preconditioner. Has either scalar or block values.
 */
template <class EPrecond, class SPrecond>
class cptr {
    static_assert(
            backend::detail::composable_backends<
                typename EPrecond::backend_type,
                typename SPrecond::backend_type
                >::value,
            "Backends for the elliptic and the global preconditioners should coincide!"
            );

    public:
        typedef typename SPrecond::backend_type backend_type;
        typedef typename EPrecond::backend_type backend_type_e;

        typedef typename backend_type::value_type value_type;
        typedef typename backend_type::matrix     matrix;
        typedef typename backend_type::vector     vector;
        typedef typename backend_type::params     backend_params;

        typedef typename backend_type_e::value_type value_type_e;

        // Backend with scalar values for the transfer operators.
        typedef typename backend::detail::common_scalar_backend<
            backend_type_e, backend_type_e>::type backend_type_t;
        typedef typename backend_type_t::value_type value_type_t;
        typedef typename backend_type_t::matrix     matrix_t;
        typedef typename backend_type_t::vector     vector_t;

        typedef typename backend::builtin<value_type>::matrix   build_matrix;
        typedef typename backend::builtin<value_type_e>::matrix build_matrix_e;
        typedef typename backend::builtin<value_type_t>::matrix build_matrix_t;

        typedef typename math::scalar_of<value_type>::type scalar_type;

        /// Number of the elliptic unknowns in a cell.
        static const int elliptic = math::static_rows<value_type_e>::value;

        struct params {
            typedef typename EPrecond::params eprecond_params;
            typedef typename SPrecond::params sprecond_params;

            eprecond_params eprecond; ///< Parameters for the elliptic unknowns.
            sprecond_params sprecond; ///< Parameters for the global preconditioner.

            /// Number of unknowns in a cell. The elliptic ones go first.
            int block_size;

            /// When not zero, only the first active_rows rows belong to the cells.
            /** The rest of the unknowns is left to the global preconditioner. */
            size_t active_rows;

            params()
                : block_size(math::static_rows<value_type>::value == 1 ? elliptic + 1 : math::static_rows<value_type>::value),
                  active_rows(0) {}

#ifndef AMGCL_NO_BOOST
            params(const boost::property_tree::ptree &p)
                : AMGCL_PARAMS_IMPORT_CHILD(p, eprecond),
                  AMGCL_PARAMS_IMPORT_CHILD(p, sprecond),
                  AMGCL_PARAMS_IMPORT_VALUE(p, block_size),
                  AMGCL_PARAMS_IMPORT_VALUE(p, active_rows)
            {
                check_params(p, {"eprecond", "sprecond", "block_size", "active_rows"});
            }

            void get(boost::property_tree::ptree &p, const std::string &path = "") const
            {
                AMGCL_PARAMS_EXPORT_CHILD(p, path, eprecond);
                AMGCL_PARAMS_EXPORT_CHILD(p, path, sprecond);
                AMGCL_PARAMS_EXPORT_VALUE(p, path, block_size);
                AMGCL_PARAMS_EXPORT_VALUE(p, path, active_rows);
            }
#endif
        } prm;

        template <class Matrix>
        cptr(
                const Matrix &K,
                const params &prm = params(),
                const backend_params &bprm = backend_params()
           ) : prm(prm), n(backend::rows(K))
        {
            init(std::make_shared<build_matrix>(K), bprm);
        }

        cptr(
                std::shared_ptr<build_matrix> K,
                const params &prm = params(),
                const backend_params &bprm = backend_params()
           ) : prm(prm), n(backend::rows(*K))
        {
            init(K, bprm);
        }

        template <class Vec1, class Vec2>
        void apply(const Vec1 &rhs, Vec2 &&x) const {
            const auto one = math::identity<value_type_t>();
            const auto zero = math::zero<value_type_t>();

            backend::spmv(one, *R, rhs, zero, *re);
            AMGCL_TIC("eprecond");
            {
                auto &&f = backend::reinterpret_as_rhs<value_type_e>(*re);
                auto &&z = backend::reinterpret_as_rhs<value_type_e>(*xe);
                E->apply(f, z);
            }
            AMGCL_TOC("eprecond");
            backend::spmv(one, *Q, *xe, zero, x);

            backend::residual(rhs, S->system_matrix(), x, *rs);
            AMGCL_TIC("sprecond");
            S->apply(*rs, *xs);
            AMGCL_TOC("sprecond");
            backend::axpby(math::identity<scalar_type>(), *xs, math::identity<scalar_type>(), x);
        }

        /// Rebuild the preconditioner for the new values of the system matrix.
        /** See cpr::rebuild(). */
        template <class Matrix>
        void rebuild(
                const Matrix &K,
                const backend_params &bprm = backend_params()
                )
        {
            precondition(try_rebuild(K, bprm),
                    "CPTR: the nonzero pattern of the matrix has changed, "
                    "rebuild() is not possible. Create a new preconditioner.");
        }

        /// Same as rebuild(), but returns false if the nonzero pattern of the matrix has changed.
        template <class Matrix>
        bool try_rebuild(
                const Matrix &K,
                const backend_params &bprm = backend_params()
                )
        {
            return try_rebuild(std::make_shared<build_matrix>(K), bprm);
        }

        bool try_rebuild(
                std::shared_ptr<build_matrix> K,
                const backend_params &bprm = backend_params()
                )
        {
            if (backend::rows(*K) != n || detail::pattern_hash(*K) != pattern)
                return false;

            AMGCL_TIC("rebuild");
            auto w = weights(*K);
            auto A = reduced_matrix(*K, *w);

            detail::rebuild_or_create(E, A, bprm, [&]() {
                    return std::make_shared<EPrecond>(A, prm.eprecond, bprm); });
            detail::rebuild_or_create(S, K, bprm, [&]() {
                    return std::make_shared<SPrecond>(K, prm.sprecond, bprm); });

            backend::detail::assign_matrix<backend_type_t>(R, w, bprm);
            AMGCL_TOC("rebuild");

            return true;
        }

        std::shared_ptr<matrix> system_matrix_ptr() const {
            return S->system_matrix_ptr();
        }

        const matrix& system_matrix() const {
            return S->system_matrix();
        }

        const EPrecond& eprecond() const { return *E; }
        const SPrecond& sprecond() const { return *S; }

        size_t bytes() const {
            return backend::bytes(*E) + backend::bytes(*S)
                 + backend::bytes(*R) + backend::bytes(*Q)
                 + backend::bytes(*re) + backend::bytes(*xe)
                 + backend::bytes(*rs) + backend::bytes(*xs);
        }

    private:
        static const int m = elliptic;                          // Elliptic unknowns in a cell,
        static const int b = math::static_rows<value_type>::value;  // rows in a value of the matrix.

        typedef std::integral_constant<bool, b == 1> is_scalar;
        typedef std::integral_constant<bool, elliptic == 1> is_scalar_e;

        size_t n;
        std::uint64_t pattern;
        ptrdiff_t nc;   // Number of cells

        std::shared_ptr<EPrecond> E;
        std::shared_ptr<SPrecond> S;

        std::shared_ptr<matrix_t> R, Q; // Restriction and interpolation
        std::shared_ptr<vector_t> re, xe;
        std::shared_ptr<vector>   rs, xs;

        void init(std::shared_ptr<build_matrix> K, const backend_params &bprm) {
            const int B = prm.block_size;
            const size_t active = prm.active_rows ? prm.active_rows : n * b;

            precondition(B >= m && B % b == 0 && (b == 1 || B == b),
                    "CPTR: wrong block_size");
            precondition(active <= n * b && active % B == 0,
                    "CPTR: the number of active rows is not divisible by block_size");

            nc = active / B;
            pattern = detail::pattern_hash(*K);

            auto w = weights(*K);

            AMGCL_TIC("eprecond");
            E = std::make_shared<EPrecond>(reduced_matrix(*K, *w), prm.eprecond, bprm);
            AMGCL_TOC("eprecond");
            AMGCL_TIC("sprecond");
            S = std::make_shared<SPrecond>(K, prm.sprecond, bprm);
            AMGCL_TOC("sprecond");

            R = backend_type_t::copy_matrix(w, bprm);
            Q = backend_type_t::copy_matrix(interpolation(), bprm);

            re = backend_type_t::create_vector(nc * m, bprm);
            xe = backend_type_t::create_vector(nc * m, bprm);
            rs = backend_type::create_vector(n, bprm);
            xs = backend_type::create_vector(n, bprm);
        }

        static value_type_t get(const value_type &v, int, int, std::true_type) { return v; }

        template <class V>
        static value_type_t get(const V &v, int i, int j, std::false_type) { return v(i, j); }

        static value_type_t& ref(value_type_e &v, int, int, std::true_type) { return v; }

        template <class V>
        static value_type_t& ref(V &v, int i, int j, std::false_type) { return v(i, j); }

        // Calls f(i, c, j, v) for the elements of a cell: i is the row and j is
        // the column in the cell c.
        template <class F>
        void for_each(const build_matrix &K, ptrdiff_t cell, F &&f) const {
            const int B = prm.block_size;
            const int s = B / b;
            for(int r = 0; r < s; ++r) {
                for(ptrdiff_t k = K.ptr[cell * s + r], e = K.ptr[cell * s + r + 1]; k < e; ++k) {
                    const ptrdiff_t c = K.col[k] / s;
                    if (c >= nc) continue;
                    const int j = (K.col[k] % s) * b;
                    for(int bi = 0; bi < b; ++bi)
                        for(int bj = 0; bj < b; ++bj)
                            f(r * b + bi, c, j + bj, get(K.val[k], bi, bj, is_scalar()));
                }
            }
        }

        // Rows [I, -D_es D_ss^-1] for each of the cells.
        std::shared_ptr<build_matrix_t> weights(const build_matrix &K) const {
            const int B = prm.block_size, s = B - m;

            auto W = std::make_shared<build_matrix_t>();
            W->set_size(nc * m, n * b, true);
            W->set_nonzeros(nc * m * (s + 1));
            W->ptr[0] = 0;

            ptrdiff_t bad = 0;

#pragma omp parallel reduction(+:bad)
            {
                std::vector<value_type_t> d(B * B), a(s * s), t(s * s);
                std::vector<int> p(s);

#pragma omp for
                for(ptrdiff_t c = 0; c < nc; ++c) {
                    std::fill(d.begin(), d.end(), math::zero<value_type_t>());
                    for_each(K, c, [&](int i, ptrdiff_t cc, int j, value_type_t v) {
                            if (cc == c) d[i * B + j] += v; });

                    for(int i = 0; i < s; ++i)
                        for(int j = 0; j < s; ++j)
                            a[i * s + j] = d[(m + i) * B + m + j];

                    if (s) amgcl::detail::inverse(s, a.data(), t.data(), p.data());

                    for(int i = 0; i < m; ++i) {
                        ptrdiff_t head = (c * m + i) * (s + 1);
                        W->col[head] = c * B + i;
                        W->val[head] = math::identity<value_type_t>();
                        ++head;
                        for(int j = 0; j < s; ++j, ++head) {
                            value_type_t w = math::zero<value_type_t>();
                            for(int k = 0; k < s; ++k)
                                w -= d[i * B + m + k] * a[k * s + j];
                            W->col[head] = c * B + m + j;
                            W->val[head] = w;
                            if (!(math::norm(w) < std::numeric_limits<scalar_type>::max())) ++bad;
                        }
                        W->ptr[c * m + i + 1] = head;
                    }
                }
            }

            precondition(!bad, "CPTR: the diagonal block of the eliminated unknowns is singular");

            return W;
        }

        // The elliptic columns of W K.
        std::shared_ptr<build_matrix_e> reduced_matrix(const build_matrix &K, const build_matrix_t &W) const {
            const int s = prm.block_size - m;

            auto A = std::make_shared<build_matrix_e>();
            A->set_size(nc, nc, true);

#pragma omp parallel
            {
                std::vector<ptrdiff_t> marker(nc, -1);

#pragma omp for
                for(ptrdiff_t c = 0; c < nc; ++c) {
                    ptrdiff_t w = 0;
                    for_each(K, c, [&](int, ptrdiff_t cc, int j, value_type_t) {
                            if (j < m && marker[cc] != c) { marker[cc] = c; ++w; } });
                    A->ptr[c+1] = w;
                }
            }

            A->set_nonzeros(A->scan_row_sizes());

#pragma omp parallel
            {
                std::vector<ptrdiff_t> marker(nc, -1);

#pragma omp for
                for(ptrdiff_t c = 0; c < nc; ++c) {
                    const ptrdiff_t beg = A->ptr[c];
                    ptrdiff_t head = beg;
                    const value_type_t *w = W.val + W.ptr[c * m];

                    for_each(K, c, [&](int i, ptrdiff_t cc, int j, value_type_t v) {
                            if (j >= m) return;
                            if (marker[cc] < beg) {
                                marker[cc] = head;
                                A->col[head] = cc;
                                A->val[head] = math::zero<value_type_e>();
                                ++head;
                            }
                            value_type_e &a = A->val[marker[cc]];
                            if (i < m) {
                                ref(a, i, j, is_scalar_e()) += v;
                            } else {
                                for(int k = 0; k < m; ++k)
                                    ref(a, k, j, is_scalar_e()) += w[k * (s + 1) + 1 + i - m] * v;
                            }
                        });
                }
            }

            backend::sort_rows(*A);
            return A;
        }

        // Copies the elliptic unknowns to the complete vector.
        std::shared_ptr<build_matrix_t> interpolation() const {
            const int B = prm.block_size;
            const ptrdiff_t N = n * b;

            auto P = std::make_shared<build_matrix_t>();
            P->set_size(N, nc * m, true);
            P->set_nonzeros(nc * m);
            P->ptr[0] = 0;

#pragma omp parallel for
            for(ptrdiff_t i = 0; i < N; ++i)
                P->ptr[i+1] = i / B < nc ? i / B * m + std::min<ptrdiff_t>(i % B + 1, m) : nc * m;

#pragma omp parallel for
            for(ptrdiff_t i = 0; i < nc * m; ++i) {
                P->col[i] = i;
                P->val[i] = math::identity<value_type_t>();
            }

            return P;
        }

        friend std::ostream& operator<<(std::ostream &os, const cptr &p) {
            os << "CPTR (two-stage preconditioner)\n"
                  "### Preconditioner for the " << m << " elliptic unknowns:\n"
               << *p.E << "\n"
                  "### Global preconditioner:\n"
               << *p.S << std::endl;
            return os;
        }
};

template <class E, class S>
const int cptr<E, S>::elliptic;
template <class E, class S>
const int cptr<E, S>::m;
template <class E, class S>
const int cptr<E, S>::b;

} // namespace preconditioner
} // namespace amgcl

#endif
