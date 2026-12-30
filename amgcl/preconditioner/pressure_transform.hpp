#ifndef AMGCL_PRECONDITIONER_PRESSURE_TRANSFORM_HPP
#define AMGCL_PRECONDITIONER_PRESSURE_TRANSFORM_HPP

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
 * \file   amgcl/preconditioner/pressure_transform.hpp
 * \brief  Monolithic preconditioner for coupled pressure-velocity systems.
 */

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <iostream>
#include <memory>
#include <string>
#include <vector>

#include <amgcl/backend/builtin.hpp>
#include <amgcl/backend/detail/update.hpp>
#include <amgcl/detail/rebuild.hpp>
#include <amgcl/util.hpp>

namespace amgcl {
namespace preconditioner {

/// Preconditioner for a coupled system after a transformation of the unknowns.
/**
 * The pressure block of the system
 * \code
 *     K = | Kuu Kup |
 *         | Kpu Kpp |
 * \endcode
 * is empty or small for an incompressible flow, and a multigrid method or an
 * incomplete factorization of the complete matrix do not work well. The change
 * of the unknowns
 * \code
 *     | u |       | v |          | I  -D^-1 Kup |
 *     | p |  =  T | p |,     T = | 0      I     |,    D = dia(Kuu)
 * \endcode
 * results in the matrix
 * \code
 *     K T = | Kuu   (I - Kuu D^-1) Kup    |
 *           | Kpu   Kpp - Kpu D^-1 Kup    |
 * \endcode
 * with an approximation of the Schur complement in the pressure block. Now all
 * of the unknowns may be solved for at once with a single AMG preconditioner,
 * as long as each kind of the unknowns is coarsened on its own, see
 * coarsening::unknown_based. The transformation was proposed and analyzed for
 * the Stokes equations in
 *
 * Y. Notay, "Algebraic multigrid for Stokes equations", SIAM J. Sci. Comput. 39
 * (2017), S88-S111, equation (3.4) with alpha = 1.
 *
 * The iterative solver works with the original system. The diagonal of Kuu should
 * not have zeros. The sign of the continuity equation only matters for
 * coarsening::ruge_stuben, where the diagonal of the new pressure block should be
 * positive.
 *
 * \tparam Precond Preconditioner for the transformed matrix, for example
 *         amgcl::amg with coarsening::unknown_based.
 */
template <class Precond>
class pressure_transform {
    public:
        typedef typename Precond::backend_type    backend_type;
        typedef typename backend_type::value_type value_type;
        typedef typename backend_type::col_type   col_type;
        typedef typename backend_type::ptr_type   ptr_type;
        typedef typename backend_type::matrix     matrix;
        typedef typename backend_type::vector     vector;
        typedef typename backend_type::params     backend_params;

        typedef typename math::scalar_of<value_type>::type scalar_type;

        typedef typename backend::builtin<value_type, col_type, ptr_type>::matrix build_matrix;

        static_assert(math::static_rows<value_type>::value == 1,
                "The system matrix should have scalar values!");

        struct params {
            typedef typename Precond::params precond_params;

            /// Parameters of the preconditioner for the transformed matrix.
            precond_params precond;

            /// Nonzero for the pressure unknowns.
            /**
             * The runtime interface is the same as that of the
             * schur_pressure_correction.
             */
            std::vector<char> pmask;

            params() {}

#ifndef AMGCL_NO_BOOST
            params(const boost::property_tree::ptree &p)
                : AMGCL_PARAMS_IMPORT_CHILD(p, precond)
            {
                const size_t n = p.get("pmask_size", static_cast<size_t>(0));

                precondition(n > 0, "Error in pressure_transform parameters: pmask_size is not set");

                if (p.count("pmask_pattern")) {
                    pmask.resize(n, 0);

                    const std::string pattern = p.get("pmask_pattern", std::string());
                    const char *c = pattern.c_str();
                    size_t beg = 0, end = n, step = 1;
                    switch (*c) {
                        case '%':
                            beg = std::strtoull(c + 1, const_cast<char**>(&c), 10);
                            precondition(*c == ':', "Wrong value of pmask_pattern");
                            step = std::strtoull(c + 1, 0, 10);
                            precondition(step > 0, "Wrong value of pmask_pattern");
                            break;
                        case '<':
                            end = std::min<size_t>(n, std::strtoull(c + 1, 0, 10));
                            break;
                        case '>':
                            beg = std::strtoull(c + 1, 0, 10);
                            break;
                        default:
                            precondition(false, "Unknown pattern in pmask_pattern");
                    }
                    for(size_t i = beg; i < end; i += step) pmask[i] = 1;
                } else if (p.count("pmask")) {
                    void *pm = 0;
                    pm = p.get("pmask", pm);
                    pmask.assign(static_cast<char*>(pm), static_cast<char*>(pm) + n);
                } else {
                    precondition(false,
                            "Error in pressure_transform parameters: "
                            "neither pmask_pattern, nor pmask is set"
                            );
                }

                check_params(p, {"precond", "pmask_size"}, {"pmask", "pmask_pattern"});
            }

            void get(boost::property_tree::ptree &p, const std::string &path = "") const
            {
                AMGCL_PARAMS_EXPORT_CHILD(p, path, precond);
            }
#endif
        } prm;

        template <class Matrix>
        pressure_transform(
                const Matrix &K,
                const params &prm = params(),
                const backend_params &bprm = backend_params()
                ) : prm(prm), n(backend::rows(K))
        {
            init(std::make_shared<build_matrix>(K), bprm);
        }

        pressure_transform(
                std::shared_ptr<build_matrix> K,
                const params &prm = params(),
                const backend_params &bprm = backend_params()
                ) : prm(prm), n(backend::rows(*K))
        {
            init(K, bprm);
        }

        template <class Vec1, class Vec2>
        void apply(const Vec1 &rhs, Vec2 &&x) const {
            const auto one = math::identity<scalar_type>();

            P->apply(rhs, x);

            backend::copy(x, *y);
            backend::spmv(-one, *W, *y, one, x);
        }

        /// Rebuild the preconditioner for the new values of the system matrix.
        /**
         * AMG with allow_rebuild set reuses its transfer operators, and any
         * other nested preconditioner is created anew.
         *
         * The nonzero pattern of the matrix should not change. Otherwise
         * std::runtime_error is thrown, and the preconditioner stays as it was.
         */
        template <class Matrix>
        void rebuild(
                const Matrix &K,
                const backend_params &bprm = backend_params()
                )
        {
            precondition(try_rebuild(K, bprm),
                    "pressure_transform: the nonzero pattern of the matrix has changed, "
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
            auto KT = transform(K, bprm);
            detail::rebuild_or_create(P, KT, bprm, [&]() {
                    return std::make_shared<Precond>(KT, prm.precond, bprm); });
            AMGCL_TOC("rebuild");

            return true;
        }

        std::shared_ptr<matrix> system_matrix_ptr() const {
            return K;
        }

        const matrix& system_matrix() const {
            return *K;
        }

        const Precond& precond() const { return *P; }

        size_t bytes() const {
            return backend::bytes(*K) + backend::bytes(*W)
                 + backend::bytes(*y) + backend::bytes(*P);
        }

    private:
        size_t n;
        std::uint64_t pattern;

        std::shared_ptr<matrix>  K; // The system matrix,
        std::shared_ptr<matrix>  W; // D^-1 Kup, so that T = I - W.
        std::shared_ptr<vector>  y;
        std::shared_ptr<Precond> P;

        void init(std::shared_ptr<build_matrix> K, const backend_params &bprm) {
            precondition(prm.pmask.size() == n,
                    "pressure_transform: the size of pmask should be equal to the matrix size");

            pattern = detail::pattern_hash(*K);
            P = std::make_shared<Precond>(transform(K, bprm), prm.precond, bprm);
            y = backend_type::create_vector(n, bprm);
        }

        // Stores the system matrix and the transformation, and returns the
        // transformed matrix.
        std::shared_ptr<build_matrix> transform(
                std::shared_ptr<build_matrix> K, const backend_params &bprm)
        {
            const ptrdiff_t n = this->n;
            const std::vector<char> &p = prm.pmask;

            // W: D^-1 Kup.
            // L: the velocity columns of K without the diagonal of Kuu.
            // Q: K without Kup, which is canceled by the diagonal of Kuu.
            auto W = std::make_shared<build_matrix>();
            build_matrix L, Q;

            W->set_size(n, n, true);
            L.set_size(n, n, true);
            Q.set_size(n, n, true);

            ptrdiff_t bad = 0;

#pragma omp parallel for reduction(+:bad)
            for(ptrdiff_t i = 0; i < n; ++i) {
                ptrdiff_t up = 0, l = 0, dia = 0;
                for(ptrdiff_t j = K->ptr[i], e = K->ptr[i+1]; j < e; ++j) {
                    const ptrdiff_t c = K->col[j];
                    if (p[c]) {
                        if (!p[i]) ++up;
                    } else if (c == i) {
                        if (!math::is_zero(K->val[j])) ++dia;
                    } else {
                        ++l;
                    }
                }
                if (!p[i] && up && !dia) ++bad;

                W->ptr[i+1] = up;
                L.ptr[i+1]  = l;
                Q.ptr[i+1]  = K->ptr[i+1] - K->ptr[i] - up;
            }

            precondition(!bad, "pressure_transform: zero on the diagonal of the velocity block");

            W->set_nonzeros(W->scan_row_sizes());
            L.set_nonzeros(L.scan_row_sizes());
            Q.set_nonzeros(Q.scan_row_sizes());

#pragma omp parallel for
            for(ptrdiff_t i = 0; i < n; ++i) {
                ptrdiff_t w = W->ptr[i], l = L.ptr[i], q = Q.ptr[i];

                value_type d = math::zero<value_type>();
                if (!p[i]) {
                    for(ptrdiff_t j = K->ptr[i], e = K->ptr[i+1]; j < e; ++j)
                        if (static_cast<ptrdiff_t>(K->col[j]) == i) d += K->val[j];
                    if (!math::is_zero(d)) d = math::inverse(d);
                }

                for(ptrdiff_t j = K->ptr[i], e = K->ptr[i+1]; j < e; ++j) {
                    const ptrdiff_t  c = K->col[j];
                    const value_type v = K->val[j];
                    if (p[c] && !p[i]) {
                        W->col[w] = c;
                        W->val[w] = d * v;
                        ++w;
                        continue;
                    }
                    if (!p[c] && c != i) {
                        L.col[l] = c;
                        L.val[l] = v;
                        ++l;
                    }
                    Q.col[q] = c;
                    Q.val[q] = v;
                    ++q;
                }
            }

            auto KT = backend::sum(
                    math::identity<value_type>(), Q,
                   -math::identity<value_type>(), *backend::product(L, *W),
                   /*sort = */true);

            backend::detail::assign_matrix<backend_type>(this->W, W, bprm);
            backend::detail::assign_matrix<backend_type>(this->K, K, bprm);

            return KT;
        }

        friend std::ostream& operator<<(std::ostream &os, const pressure_transform &p) {
            os << "Pressure transform"
               << "\n  Unknowns: " << p.n
               << "\n  Nonzeros: " << backend::nonzeros(*p.K)
               << " (transformed: " << backend::nonzeros(p.P->system_matrix()) << ")"
               << "\n  Memory:   " << human_readable_memory(p.bytes())
               << "\n\n" << *p.P << std::endl;
            return os;
        }
};

} // namespace preconditioner
} // namespace amgcl

#endif
