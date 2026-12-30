#ifndef AMGCL_RELAXATION_FSAI_HPP
#define AMGCL_RELAXATION_FSAI_HPP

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
 * \file   amgcl/relaxation/fsai.hpp
 * \brief  Factorized sparse approximate inverse relaxation scheme.
 */

#include <algorithm>
#include <cmath>
#include <memory>
#include <utility>
#include <vector>

#include <amgcl/backend/interface.hpp>
#include <amgcl/backend/builtin.hpp>
#include <amgcl/value_type/interface.hpp>
#include <amgcl/util.hpp>

namespace amgcl {
namespace relaxation {
namespace detail {

/// Parameters of the FSAI relaxation.
struct fsai_params {
    typedef fsai_params params;

    /// Maximum number of off-diagonal elements in a row of each factor.
    /**
     * The pattern of the factors is the lower (upper) triangle of the matrix.
     * When a row of the triangle is longer than that, only the largest elements
     * are kept. This limits the cost of the setup, which is proportional to the
     * third power of the row length, on the coarse levels of the AMG hierarchy.
     */
    unsigned max_row;

    /// Damping factor.
    /**
     * Symmetric positive definite problems usually need fewer iterations with
     * the value of 1. With dominating convection that may diverge.
     */
    double damping;

    fsai_params() : max_row(10), damping(0.8) {}

#ifndef AMGCL_NO_BOOST
    fsai_params(const boost::property_tree::ptree &p)
        : AMGCL_PARAMS_IMPORT_VALUE(p, max_row),
          AMGCL_PARAMS_IMPORT_VALUE(p, damping)
    {
        check_params(p, {"max_row", "damping"});
    }

    void get(boost::property_tree::ptree &p, const std::string &path) const {
        AMGCL_PARAMS_EXPORT_VALUE(p, path, max_row);
        AMGCL_PARAMS_EXPORT_VALUE(p, path, damping);
    }
#endif
};

/// Computes a row of the lower factor and a column of the upper factor.
/**
 * Let S be the set of the kept columns from the row i of the lower triangle,
 * including the diagonal, and let Z be the inverse of the small dense matrix
 * A(S,S). The row i of the lower factor is then the last row of Z, and the
 * column i of the upper factor is the last column of Z multiplied by the
 * inverse of its last element. With these the matrix L A U differs from L only
 * by the elements outside of the pattern, and its diagonal is equal to that of
 * L.
 */
template <typename value_type>
class fsai_row {
    public:
        typedef typename math::scalar_of<value_type>::type scalar_type;

        std::vector<ptrdiff_t>  col; ///< Columns of the lower factor (rows of the upper one).
        std::vector<value_type> l;   ///< Row of the lower factor.
        std::vector<value_type> u;   ///< Column of the upper factor.

        /**
         * \param A Provides access to the matrix: A.for_each(i, f) calls f(c, v)
         *          for each element of the row i, and A.scale(c) returns norm of
         *          the diagonal element.
         */
        template <class Rows>
        void compute(const Rows &A, ptrdiff_t i, unsigned max_row) {
            col.clear();
            A.for_each(i, [&](ptrdiff_t c, const value_type&) { if (c < i) col.push_back(c); });

            if (col.size() > max_row) {
                strong.clear();
                A.for_each(i, [&](ptrdiff_t c, const value_type &v) {
                    if (c >= i) return;
                    const scalar_type a = math::norm(v);
                    const scalar_type d = A.scale(c);
                    strong.push_back(std::make_pair(d > 0 ? a * a / d : a * a, c));
                });
                // The column number makes the choice unique.
                std::nth_element(strong.begin(), strong.begin() + max_row, strong.end(),
                        [](const std::pair<scalar_type, ptrdiff_t> &a, const std::pair<scalar_type, ptrdiff_t> &b) {
                            return a.first > b.first || (a.first == b.first && a.second > b.second);
                        });
                col.clear();
                for(unsigned k = 0; k < max_row; ++k) col.push_back(strong[k].second);
            }

            std::sort(col.begin(), col.end());
            col.push_back(i);

            m = col.size();
            D.assign(m * m, math::zero<value_type>());
            for(size_t a = 0; a < m; ++a) {
                value_type *row = &D[a * m];
                size_t b = 0;
                A.for_each(col[a], [&](ptrdiff_t c, const value_type &v) {
                    if (c > i || c < col[0]) return;
                    // The columns are mostly sorted.
                    if (col[b] > c) b = 0;
                    while(col[b] < c) ++b;
                    if (col[b] == c) row[b] += v;
                });
            }

            solve();
        }

    private:
        size_t m;
        std::vector<value_type> D;
        std::vector<std::pair<scalar_type, ptrdiff_t>> strong;

        void solve() {
            const value_type one  = math::identity<value_type>();
            const value_type zero = math::zero<value_type>();

            l.assign(m, zero);
            u.assign(m, zero);
            u[m-1] = one;

            value_type *D = this->D.data();

            // LU decomposition with the unit lower factor. The diagonal is inverted.
            const value_type dia = D[m * m - 1];
            for(size_t k = 0; k < m; ++k) {
                if (math::is_zero(D[k * m + k])) {
                    // Not possible to solve, only use the diagonal.
                    l[m-1] = math::is_zero(dia) ? one : math::inverse(dia);
                    return;
                }

                D[k * m + k] = math::inverse(D[k * m + k]);
                for(size_t a = k + 1; a < m; ++a) {
                    if (math::is_zero(D[a * m + k])) continue;
                    const value_type f = D[a * m + k] = D[a * m + k] * D[k * m + k];
                    for(size_t b = k + 1; b < m; ++b) D[a * m + b] -= f * D[k * m + b];
                }
            }

            l[m-1] = D[m * m - 1];
            for(size_t k = m - 1; k-- > 0; ) {
                value_type x = zero, y = zero;
                for(size_t j = k + 1; j < m; ++j) {
                    x -= l[j] * D[j * m + k];
                    y -= D[k * m + j] * u[j];
                }
                l[k] = x;
                u[k] = D[k * m + k] * y;
            }
        }
};

/// Application of the approximate inverse, x = U L r.
template <class Backend, class Matrix = typename Backend::matrix>
class fsai_solve {
    public:
        typedef typename Backend::value_type value_type;
        typedef typename Backend::vector     vector;
        typedef typename math::scalar_of<value_type>::type scalar_type;

        /// \copydoc amgcl::relaxation::damped_jacobi::apply_pre
        template <class MatrixA, class VectorRHS, class VectorX, class VectorTMP>
        void apply_pre(const MatrixA &A, const VectorRHS &rhs, VectorX &x, VectorTMP &tmp) const {
            backend::residual(rhs, A, x, tmp);
            multiply(tmp, math::identity<scalar_type>(), x);
        }

        /// Same as apply_pre() with zero initial guess.
        template <class MatrixA, class VectorRHS, class VectorX, class VectorTMP>
        void apply_pre_zero(const MatrixA&, const VectorRHS &rhs, VectorX &x, VectorTMP&) const {
            multiply(rhs, math::zero<scalar_type>(), x);
        }

        /// \copydoc amgcl::relaxation::damped_jacobi::apply_post
        template <class MatrixA, class VectorRHS, class VectorX, class VectorTMP>
        void apply_post(const MatrixA &A, const VectorRHS &rhs, VectorX &x, VectorTMP &tmp) const {
            backend::residual(rhs, A, x, tmp);
            multiply(tmp, math::identity<scalar_type>(), x);
        }

        template <class MatrixA, class VectorRHS, class VectorX>
        void apply(const MatrixA&, const VectorRHS &rhs, VectorX &x) const {
            multiply(rhs, math::zero<scalar_type>(), x);
        }

    protected:
        std::shared_ptr<Matrix> L, U;
        std::shared_ptr<vector> t;
        scalar_type damping;

    private:
        template <class Vec1, class Vec2>
        void multiply(const Vec1 &r, scalar_type beta, Vec2 &x) const {
            backend::spmv(math::identity<scalar_type>(), *L, r, math::zero<scalar_type>(), *t);
            backend::spmv(damping, *U, *t, beta, x);
        }
};

} // namespace detail

/// Factorized sparse approximate inverse smoother.
/**
 * The inverse of the matrix is approximated with the product of an upper and a
 * lower triangular matrices with the pattern of the system matrix. Both are
 * found from small independent dense problems. The relaxation only consists of
 * matrix-vector products, so unlike the incomplete LU decomposition it does not
 * need to solve triangular systems.
 *
 * For symmetric matrices this is the method from
 * L. Yu. Kolotilina, A. Yu. Yeremin, Factorized sparse approximate inverse
 * preconditionings I. Theory, SIAM J. Matrix Anal. Appl. 14 (1993) 45-58.
 * The nonsymmetric version with the static pattern is used in
 * A. Mavliutov, A. Franceschini, C. Janna, Enhanced decoupling and CPR-FSAI
 * preconditioner for fully implicit reservoir simulations in OPM, Comput.
 * Geosci. 30 (2026) 80.
 *
 * \param Backend Backend for temporary structures allocation.
 * \ingroup relaxation
 */
template <class Backend>
class fsai : public detail::fsai_solve<Backend> {
    public:
        typedef detail::fsai_params params;
        typedef typename Backend::value_type value_type;
        typedef typename Backend::col_type   col_type;
        typedef typename Backend::ptr_type   ptr_type;
        typedef typename math::scalar_of<value_type>::type scalar_type;

        /// \copydoc amgcl::relaxation::damped_jacobi::damped_jacobi
        template <class Matrix>
        fsai(const Matrix &A, const params &prm, const typename Backend::params &bprm)
        {
            typedef typename backend::builtin<value_type, col_type, ptr_type>::matrix build_matrix;

            const ptrdiff_t n = backend::rows(A);
            const rows<Matrix> R(A);

            auto L = std::make_shared<build_matrix>();
            auto T = std::make_shared<build_matrix>();

            L->set_size(n, n, true);
            T->set_size(n, n);

#pragma omp parallel for
            for(ptrdiff_t i = 0; i < n; ++i) {
                size_t w = 0;
                for(auto a = backend::row_begin(A, i); a; ++a)
                    if (static_cast<ptrdiff_t>(a.col()) < i) ++w;
                L->ptr[i+1] = 1 + std::min<size_t>(w, prm.max_row);
            }

            L->set_nonzeros(L->scan_row_sizes());

#pragma omp parallel for
            for(ptrdiff_t i = 0; i <= n; ++i) T->ptr[i] = L->ptr[i];

            T->set_nonzeros(L->nnz);

#pragma omp parallel
            {
                detail::fsai_row<value_type> row;

#pragma omp for
                for(ptrdiff_t i = 0; i < n; ++i) {
                    row.compute(R, i, prm.max_row);

                    ptrdiff_t head = L->ptr[i];
                    for(size_t k = 0; k < row.col.size(); ++k, ++head) {
                        L->col[head] = T->col[head] = row.col[k];
                        L->val[head] = row.l[k];
                        // Will be transposed again together with the matrix.
                        T->val[head] = math::adjoint(row.u[k]);
                    }
                }
            }

            this->U = Backend::copy_matrix(backend::transpose(*T), bprm);
            this->L = Backend::copy_matrix(L, bprm);
            this->t = Backend::create_vector(n, bprm);
            this->damping = static_cast<scalar_type>(prm.damping);
        }

        size_t bytes() const {
            return backend::bytes(*this->L) + backend::bytes(*this->U) + backend::bytes(*this->t);
        }

    private:
        template <class Matrix>
        struct rows {
            const Matrix &A;
            std::vector<scalar_type> dia;

            rows(const Matrix &A) : A(A), dia(backend::rows(A)) {
#pragma omp parallel for
                for(ptrdiff_t i = 0; i < static_cast<ptrdiff_t>(dia.size()); ++i) {
                    dia[i] = math::zero<scalar_type>();
                    for(auto a = backend::row_begin(A, i); a; ++a)
                        if (static_cast<ptrdiff_t>(a.col()) == i) dia[i] += math::norm(a.value());
                }
            }

            template <class F>
            void for_each(ptrdiff_t i, F &&f) const {
                for(auto a = backend::row_begin(A, i); a; ++a)
                    f(static_cast<ptrdiff_t>(a.col()), a.value());
            }

            scalar_type scale(ptrdiff_t i) const { return dia[i]; }
        };
};

} // namespace relaxation
} // namespace amgcl

#endif
