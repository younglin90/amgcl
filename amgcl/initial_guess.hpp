#ifndef AMGCL_INITIAL_GUESS_HPP
#define AMGCL_INITIAL_GUESS_HPP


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
 * \file   amgcl/initial_guess.hpp
 * \brief  Initial guess for a sequence of linear systems.
 */

#ifdef _OPENMP
#  include <omp.h>
#endif

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <ostream>
#include <type_traits>
#include <vector>

#include <amgcl/backend/builtin.hpp>
#include <amgcl/backend/fused.hpp>
#include <amgcl/solver/detail/default_inner_product.hpp>
#include <amgcl/solver/detail/inner_products.hpp>
#include <amgcl/value_type/interface.hpp>
#include <amgcl/util.hpp>

namespace amgcl {
namespace detail {

/// Solves the projected problem G y = g.
/**
 * G is a Hermitian positive (or negative) semidefinite matrix of size k stored
 * by rows with the leading dimension ld. Uses the Cholesky decomposition with
 * diagonal pivoting of the matrix scaled to have the unit diagonal. The
 * decomposition stops when the remaining pivots are below eps, so that the
 * vectors that almost depend on the ones already chosen (as well as the zero and
 * the non-finite ones) get zero coefficients.
 *
 * A coefficient may only get huge when the product of the matrix with the
 * vector is dominated by the rounding errors. An example is a constant vector
 * and a matrix of a pure Neumann problem. Such vectors are not used either.
 *
 * Returns the number of the vectors used. That is zero, and so is y, if the
 * solution would not decrease the minimized functional y^H G y - 2 Re(y^H g).
 */
template <class T, class S>
unsigned solve_projection(unsigned k, const T *G, unsigned ld, const T *g, S eps, T *y) {
    const S inf = std::numeric_limits<S>::infinity();
    const S big = 1 / std::sqrt(std::numeric_limits<S>::epsilon());
    // A repeated solution gives a zero difference. Its diagonal says
    // nothing about the sign of the remaining semidefinite system.
    S sgn = 1;
    for(unsigned i = 0; i < k; ++i) {
        const S d = std::real(G[i * ld + i]);
        if (std::isfinite(d) && d != 0) {
            sgn = d < 0 ? -1 : 1;
            break;
        }
    }

    std::vector<S> scale(k), pivot(k);
    std::vector<T> L(k * k), z(k);
    std::vector<unsigned> p;

    for(unsigned i = 0; i < k; ++i) {
        const S d = sgn * std::real(G[i * ld + i]);
        scale[i] = (d > 0 && d < inf && math::norm(g[i]) < inf) ? 1 / std::sqrt(d) : 0;
    }

    while(true) {
        std::fill(y, y + k, math::zero<T>());

        for(unsigned i = 0; i < k; ++i) pivot[i] = scale[i] > 0 ? 1 : 0;
        p.clear();

        // Row i of L holds the decomposed row i of G, its columns are in the
        // order of the pivots.
        for(unsigned m = 0; m < k; ++m) {
            const unsigned q = static_cast<unsigned>(
                    std::max_element(pivot.begin(), pivot.end()) - pivot.begin());
            if (!(pivot[q] > eps)) break;

            const S d = std::sqrt(pivot[q]);
            T s = sgn * scale[q] * g[q];
            for(unsigned j = 0; j < m; ++j) s -= L[q * k + j] * z[j];
            z[m] = s / d;

            L[q * k + m] = d;
            pivot[q] = 0;
            p.push_back(q);

            for(unsigned i = 0; i < k; ++i) {
                if (!(pivot[i] > 0)) continue;

                T a = sgn * scale[i] * scale[q] * G[i * ld + q];
                for(unsigned j = 0; j < m; ++j)
                    a -= L[i * k + j] * math::adjoint(L[q * k + j]);
                a /= d;

                L[i * k + m] = a;
                pivot[i] -= std::real(a * math::adjoint(a));
            }
        }

        const unsigned m = static_cast<unsigned>(p.size());
        if (!m) return 0;

        for(unsigned i = m; i-- > 0; ) {
            T s = z[i];
            for(unsigned j = i + 1; j < m; ++j)
                s -= math::adjoint(L[p[j] * k + i]) * y[p[j]];
            y[p[i]] = s / std::real(L[p[i] * k + i]);
        }
        for(unsigned i : p) y[i] *= scale[i];

        // Drop the vector with the largest coefficient and try again if necessary.
        unsigned worst = p[0];
        for(unsigned i : p)
            if (!(math::norm(y[i]) <= math::norm(y[worst]))) worst = i;

        if (math::norm(y[worst]) <= big) break;
        scale[worst] = 0;
    }

    // Guards against the rounding errors and the wrong assumptions on the matrix.
    S f = 0;
    for(unsigned i : p) {
        T s = S(-2) * g[i];
        for(unsigned j : p) s += G[i * ld + j] * y[j];
        f += sgn * std::real(math::adjoint(y[i]) * s);
    }

    if (f <= 0) return static_cast<unsigned>(p.size());

    std::fill(y, y + k, math::zero<T>());
    return 0;
}

} // namespace detail

/// Initial guess for a sequence of linear systems.
/**
 * Consecutive systems of a non-stationary problem have similar solutions. This
 * keeps several of those, and combines them into the best possible initial
 * approximation for the next system [Fisc98]_, [GuKR24]_:
 *
 * \code
 * amgcl::initial_guess<Backend> guess(n);
 *
 * for(each time step) {
 *     // Update A and rhs, ...
 *     guess(A, rhs, x);
 *     std::tie(iters, error) = solve(A, rhs, x);
 *     guess.update(x);
 * }
 * \endcode
 *
 * The combination minimizes the residual norm by default, and the energy norm
 * of the error if the matrix is known to be symmetric positive definite. The
 * products of the previous solutions with the matrix are computed anew, so the
 * matrix may change arbitrarily between the systems.
 *
 * This only affects the initial approximation, and hence the number of
 * iterations. The accuracy of the solution is controlled by the solver.
 */
template <
    class Backend,
    class InnerProduct = solver::detail::default_inner_product
    >
class initial_guess {
    public:
        typedef Backend backend_type;

        typedef typename Backend::vector     vector;
        typedef typename Backend::value_type value_type;
        typedef typename Backend::params     backend_params;

        typedef typename math::scalar_of<value_type>::type scalar_type;
        typedef typename math::rhs_of<value_type>::type rhs_type;

        typedef typename math::inner_product_impl<rhs_type>::return_type coef_type;

        struct params {
            /// Maximum number of the solutions to keep.
            unsigned M;

            /// Use only differences as corrections to the most recent solution.
            bool affine;

            /// The matrix is symmetric (Hermitian) positive definite.
            /**
             * Minimizes the energy norm of the error instead of the norm of the
             * residual, and does not store the products with the matrix.
             */
            bool symmetric;

            /// The matrix stays the same.
            /**
             * Only needs two matrix-vector products per system instead of M.
             * matrix_changed() should be called if the matrix changes after all.
             */
            bool constant_matrix;

            /// Threshold for the almost linearly dependent solutions.
            /**
             * A vector is not used if the squared sine of the angle between
             * the vector and the span of the ones already used is below eps.
             */
            scalar_type eps;

            params()
                : M(8), affine(false), symmetric(false), constant_matrix(false),
                  eps(std::pow(std::numeric_limits<scalar_type>::epsilon(), scalar_type(0.75)))
            {}

#ifndef AMGCL_NO_BOOST
            params(const boost::property_tree::ptree &p)
                : AMGCL_PARAMS_IMPORT_VALUE(p, M),
                  AMGCL_PARAMS_IMPORT_VALUE(p, affine),
                  AMGCL_PARAMS_IMPORT_VALUE(p, symmetric),
                  AMGCL_PARAMS_IMPORT_VALUE(p, constant_matrix),
                  AMGCL_PARAMS_IMPORT_VALUE(p, eps)
            {
                check_params(p, {"M", "affine", "symmetric", "constant_matrix", "eps"});
            }

            void get(boost::property_tree::ptree &p, const std::string &path) const {
                AMGCL_PARAMS_EXPORT_VALUE(p, path, M);
                AMGCL_PARAMS_EXPORT_VALUE(p, path, affine);
                AMGCL_PARAMS_EXPORT_VALUE(p, path, symmetric);
                AMGCL_PARAMS_EXPORT_VALUE(p, path, constant_matrix);
                AMGCL_PARAMS_EXPORT_VALUE(p, path, eps);
            }
#endif
        } prm;

        /// The vectors have (local) size n, and are allocated when needed.
        initial_guess(
                size_t n,
                const params &prm = params(),
                const backend_params &bprm = backend_params(),
                const InnerProduct &inner_product = InnerProduct()
                )
            : prm(prm), n(n), k(0), bprm(bprm), inner_product(inner_product),
              V(checked_history(prm.M)), W(prm.M), known(prm.M, 0),
              G(prm.M * prm.M, math::zero<coef_type>()), g(prm.M), y(prm.M)
        {
            precondition(prm.eps >= 0 && prm.eps <= 1, "initial_guess requires 0 <= eps <= 1");
        }

        // The history is not shared between the instances.
        initial_guess(const initial_guess&) = delete;
        initial_guess& operator=(const initial_guess&) = delete;

        initial_guess(initial_guess&&) = default;
        initial_guess& operator=(initial_guess&&) = default;

        /// Computes the initial guess for the system A x = rhs.
        /**
         * Returns the number of the vectors used. That is zero when there are
         * no previous solutions; x is not changed in this case.
         */
        template <class Matrix, class Vec1, class Vec2>
        unsigned operator()(const Matrix &A, const Vec1 &rhs, Vec2 &&x) {
            if (!k) return 0;

            AMGCL_TIC("initial guess");

            // Solve min || rhs - A (x_1 + V y) || for y, where
            // V[0] = x_1 is the last solution, V[i] = x_i - x_{i+1}.
            // The differences are used to reduce the rounding errors.
            products(A, rhs);

            unsigned m = 0;
            if (std::isfinite(math::norm(G[0])) && std::isfinite(math::norm(g[0]))) {
                if (prm.affine) {
                    // Fix the coefficient of x_1 and solve the trailing system
                    // for the differences. Keep the original Gram matrix stride.
                    y[0] = math::identity<coef_type>();
                    m = 1;
                    if (k > 1)
                        m += detail::solve_projection(k - 1, G.data() + prm.M + 1,
                                prm.M, g.data() + 1, prm.eps, y.data() + 1);
                } else {
                    m = (std::max)(1u, detail::solve_projection(k, G.data(), prm.M,
                                g.data(), prm.eps, y.data()));
                    y[0] += math::identity<coef_type>();
                }
                combine(x);
            } else {
                // The last solve has failed.
                reset();
            }

            AMGCL_TOC("initial guess");

            return m;
        }

        /// Adds the solution of the last system to the history.
        template <class Vec>
        void update(const Vec &x) {
            const scalar_type one  = math::identity<scalar_type>();
            const scalar_type zero = math::zero<scalar_type>();

            if (!V[0]) V[0] = Backend::create_vector(n, bprm);

            if (k == 0 || prm.M == 1) {
                backend::copy(x, *V[0]);
                k = 1;
                return;
            }

            // Replace the oldest vector when there is no room left.
            const unsigned last = (std::min)(k, prm.M - 1);

            std::rotate(V.begin() + 1, V.begin() + last, V.begin() + last + 1);
            std::rotate(W.begin() + 1, W.begin() + last, W.begin() + last + 1);
            std::rotate(known.begin() + 1, known.begin() + last, known.begin() + last + 1);
            for(unsigned i = last; i > 1; --i)
                for(unsigned j = last; j > 1; --j)
                    G[i * prm.M + j] = G[(i - 1) * prm.M + j - 1];

            if (!V[1]) V[1] = Backend::create_vector(n, bprm);

            backend::fuse(
                    backend::fused::axpbypcz(one, x, -one, *V[0], zero, *V[1]),
                    backend::fused::axpby(one, x, zero, *V[0]));

            known[1] = 0;
            k = last + 1;
        }

        /// Forgets the previous solutions.
        void reset() {
            k = 0;
            matrix_changed();
        }

        /// Tells that the matrix has changed. Only matters with prm.constant_matrix.
        void matrix_changed() {
            std::fill(known.begin(), known.end(), 0);
        }

        /// The number of solutions in the history.
        unsigned size() const {
            return k;
        }

        size_t bytes() const {
            size_t b = backend::bytes(G) + backend::bytes(g) + backend::bytes(y);
            for(const auto &v : V) if (v) b += backend::bytes(*v);
            for(const auto &w : W) if (w) b += backend::bytes(*w);
            if (r) b += backend::bytes(*r);
            if (t) b += backend::bytes(*t);
            return b;
        }

        friend std::ostream& operator<<(std::ostream &os, const initial_guess &s) {
            return os
                << "Type:             Projection on " << s.prm.M << " solutions"
                << "\nUnknowns:         " << s.n
                << "\nMemory footprint: " << human_readable_memory(s.bytes())
                << std::endl;
        }

    private:
        size_t   n;
        // The dense work arrays use unsigned offsets, including i * M + j.
        static unsigned checked_history(unsigned m) {
            precondition(m && m <= (std::numeric_limits<unsigned>::max)() / m,
                    "initial_guess requires a positive M with M*M in unsigned range");
            return m;
        }

        unsigned k;

        backend_params bprm;
        InnerProduct   inner_product;

        // V[0] is the last solution, the rest are the differences between the
        // consecutive ones. W = A V.
        std::vector< std::shared_ptr<vector> > V, W;
        std::shared_ptr<vector> r, t;

        // Column i of W is known from the previous systems.
        std::vector<char> known;

        // G = U^H W, g = U^H r, where r = rhs - W[0], and U is either W or V.
        std::vector<coef_type> G, g, y;

        // Partial sums of the inner products are accumulated in double
        // precision for the real value types.
        typedef std::integral_constant<bool, std::is_floating_point<coef_type>::value> is_real;
        typedef typename std::conditional<is_real::value, double, coef_type>::type sum_type;

        // The vectors of the builtin backend are processed in blocks, so that
        // all of the operations share a single pass over the memory. This needs
        // the inner products provided by the library.
        typedef std::integral_constant<bool,
#if defined(AMGCL_DETERMINISTIC_REDUCTIONS) || defined(AMGCL_COMPENSATED_REDUCTIONS)
                false
#else
                backend::is_builtin_vector<vector>::value && (
                    std::is_same<InnerProduct, solver::detail::default_inner_product>::value ||
                    solver::detail::has_batched_sum<InnerProduct, coef_type>::type::value)
#endif
            > use_blocks;

        enum : ptrdiff_t { block_size = 512 };

        // c[i] += (x, v[i]) for the blocks of the vectors.
        static void block_dot(std::true_type, ptrdiff_t m, const rhs_type *x,
                unsigned nv, const rhs_type * const *v, sum_type *c)
        {
            const ptrdiff_t B = sizeof(rhs_type) / sizeof(coef_type);

            std::vector<const coef_type*> p(nv);
            for(unsigned i = 0; i < nv; ++i)
                p[i] = reinterpret_cast<const coef_type*>(v[i]);

            solver::detail::block_dot(m * B, reinterpret_cast<const coef_type*>(x), nv, p.data(), c);
        }

        static void block_dot(std::false_type, ptrdiff_t m, const rhs_type *x,
                unsigned nv, const rhs_type * const *v, sum_type *c)
        {
            for(unsigned i = 0; i < nv; ++i) {
                sum_type s = math::zero<sum_type>();
                for(ptrdiff_t j = 0; j < m; ++j)
                    s += math::inner_product(x[j], v[i][j]);
                c[i] += s;
            }
        }

        // The products of a vector with some of the vectors in U:
        // either column j of G, or g for j = k.
        struct product {
            unsigned j;
            std::vector<unsigned> i;
        };

        // The products missing from G and g.
        std::vector<product> missing() {
            known[0] = 0;

            std::vector<product> P;
            for(unsigned j = 0; j <= k; ++j) {
                if (j < k && known[j]) continue;

                P.push_back(product());
                P.back().j = j;
                for(unsigned i = 0; i < k; ++i)
                    if (j == k || known[i] || i <= j) P.back().i.push_back(i);
            }
            return P;
        }

        static size_t count(const std::vector<product> &P) {
            size_t m = 0;
            for(const auto &p : P) m += p.i.size();
            return m;
        }

        // Computes the products for the blocks of vectors provided by
        // get(beg, m, tmp, u, w), where u and w are filled with the pointers to
        // the blocks of U and W (w[k] is r), and tmp has room for k+1 blocks.
        template <class Get>
        void block_products(const std::vector<product> &P, coef_type *c, const Get &get) const {
            const ptrdiff_t size = static_cast<ptrdiff_t>(n);
            const ptrdiff_t nb   = (size + block_size - 1) / block_size;
            const size_t    np   = count(P);

            int nt = 1;
#ifdef _OPENMP
            nt = omp_get_max_threads();
#endif

            // Combined in the thread order to keep the result reproducible.
            std::vector< std::vector<sum_type> > sum(nt);

#pragma omp parallel
            {
                int tid = 0;
#ifdef _OPENMP
                tid = omp_get_thread_num();
#endif
                std::vector<sum_type> s(np, math::zero<sum_type>());
                std::vector<rhs_type> tmp(block_size * (k + 1));
                std::vector<const rhs_type*> u(k + 1), w(k + 1), v(k + 1);

#pragma omp for schedule(static)
                for(ptrdiff_t b = 0; b < nb; ++b) {
                    const ptrdiff_t beg = b * block_size;
                    const ptrdiff_t m   = (std::min<ptrdiff_t>)(block_size, size - beg);

                    get(beg, m, tmp.data(), u.data(), w.data());

                    sum_type *q = s.data();
                    for(const auto &p : P) {
                        const unsigned nv = static_cast<unsigned>(p.i.size());
                        for(unsigned i = 0; i < nv; ++i) v[i] = u[p.i[i]];
                        block_dot(is_real(), m, w[p.j], nv, v.data(), q);
                        q += nv;
                    }
                }

                sum[tid].swap(s);
            }

            for(size_t i = 0; i < np; ++i) {
                sum_type s = math::zero<sum_type>();
                for(const auto &t : sum) if (!t.empty()) s += t[i];
                c[i] = static_cast<coef_type>(s);
            }
        }

        // Puts the products in their places.
        void store(const std::vector<product> &P, const std::vector<coef_type> &c) {
            size_t q = 0;
            for(const auto &p : P) {
                for(unsigned i : p.i) {
                    if (p.j == k) {
                        g[i] = c[q++];
                    } else {
                        G[i * prm.M + p.j] = c[q];
                        G[p.j * prm.M + i] = math::adjoint(c[q++]);
                    }
                }
            }

            std::fill(known.begin(), known.begin() + k, prm.constant_matrix);
        }

        static vector& allocated(std::shared_ptr<vector> &v, size_t n, const backend_params &bprm) {
            if (!v) v = Backend::create_vector(n, bprm);
            return *v;
        }

        // Both the vectors and the matrix are in the host memory. The products
        // with the matrix are only stored if those are used for several systems.
        template <class Matrix, class Vec>
        void products(std::true_type, const Matrix &A, const Vec &rhs) {
            const std::vector<product> P = missing();
            std::vector<coef_type> c(count(P));

            const bool sym  = prm.symmetric;
            const bool keep = !sym && prm.constant_matrix;

            if (keep) for(unsigned j = 1; j < k; ++j) allocated(W[j], n, bprm);

            block_products(P, c.data(), [&](
                        ptrdiff_t beg, ptrdiff_t m, rhs_type *tmp,
                        const rhs_type **u, const rhs_type **w)
                {
                    for(unsigned j = 0; j < k; ++j) {
                        rhs_type *y = (keep && j) ? &(*W[j])[beg] : tmp + j * block_size;

                        if (!known[j]) {
                            const rhs_type *x = &(*V[j])[0];
                            for(ptrdiff_t i = 0; i < m; ++i) {
                                rhs_type s = math::zero<rhs_type>();
                                for(auto a = backend::row_begin(A, beg + i); a; ++a)
                                    s += a.value() * x[a.col()];
                                y[i] = s;
                            }
                        }

                        w[j] = y;
                        u[j] = sym ? &(*V[j])[beg] : y;
                    }

                    rhs_type *r = tmp + k * block_size;
                    for(ptrdiff_t i = 0; i < m; ++i) r[i] = rhs[beg + i] - w[0][i];
                    w[k] = r;
                });

            store(P, c);
        }

        // Works for any backend, and for the distributed matrices.
        template <class Matrix, class Vec>
        void products(std::false_type, const Matrix &A, const Vec &rhs) {
            const scalar_type one  = math::identity<scalar_type>();
            const scalar_type zero = math::zero<scalar_type>();

            const std::vector<product> P = missing();
            std::vector<coef_type> c(count(P));

            allocated(r, n, bprm);

            coef_type *q = c.data();
            for(const auto &p : P) {
                if (p.j < k) {
                    // Column 0 is always the first one here.
                    vector &w = allocated(prm.symmetric ? t : W[p.j], n, bprm);
                    backend::spmv(one, A, *V[p.j], zero, w);
                    if (p.j == 0) backend::axpbypcz(one, rhs, -one, w, zero, *r);
                }

                if (prm.symmetric) {
                    local_products(use_blocks(), std::vector<product>(1, p), V, p.j < k ? t : r, q);
                    q += p.i.size();
                }
            }

            if (!prm.symmetric)
                local_products(use_blocks(), P, W, r, q);

            // The only global reduction.
            solver::detail::sum_products(inner_product, c.data(), static_cast<int>(c.size()));

            store(P, c);
        }

        template <class Matrix, class Vec>
        void products(const Matrix &A, const Vec &rhs) {
            products(std::integral_constant<bool,
                    use_blocks::value && backend::fused::host_matrix<Matrix, vector, Vec>::value
                    >(), A, rhs);
        }

        // Uses W[j] for each of the products, or the given vector when U is V.
        void local_products(std::true_type, const std::vector<product> &P,
                const std::vector< std::shared_ptr<vector> > &U,
                const std::shared_ptr<vector> &last, coef_type *c) const
        {
            block_products(P, c, [&](
                        ptrdiff_t beg, ptrdiff_t, rhs_type*,
                        const rhs_type **u, const rhs_type **w)
                {
                    for(unsigned j = 0; j < k; ++j) {
                        u[j] = &(*U[j])[beg];
                        w[j] = prm.symmetric ? &(*last)[beg] : u[j];
                    }
                    w[k] = &(*last)[beg];
                });
        }

        void local_products(std::false_type, const std::vector<product> &P,
                const std::vector< std::shared_ptr<vector> > &U,
                const std::shared_ptr<vector> &last, coef_type *c) const
        {
            for(const auto &p : P) {
                const vector &w = (prm.symmetric || p.j == k) ? *last : *W[p.j];
                for(unsigned i : p.i)
                    *c++ = solver::detail::local_product<coef_type>(inner_product, w, *U[i]);
            }
        }

        // x = sum(y[i] * V[i])
        template <class Vec>
        void combine(Vec &x) const {
            std::vector<coef_type> c;
            std::vector< std::shared_ptr<vector> > v;
            for(unsigned i = 0; i < k; ++i) {
                if (i && math::is_zero(y[i])) continue;
                c.push_back(y[i]);
                v.push_back(V[i]);
            }

            combine(std::integral_constant<bool,
                    backend::fused::host_vectors<vector, Vec>::value &&
                    backend::fused::same_rows<vector, Vec>::value
                    >(), c, v, x);
        }

        template <class Vec>
        void combine(std::true_type, const std::vector<coef_type> &c,
                const std::vector< std::shared_ptr<vector> > &v, Vec &x) const
        {
            const ptrdiff_t size = static_cast<ptrdiff_t>(n);
            const ptrdiff_t nb   = (size + block_size - 1) / block_size;

#pragma omp parallel for schedule(static)
            for(ptrdiff_t b = 0; b < nb; ++b) {
                const ptrdiff_t beg = b * block_size;
                const ptrdiff_t end = (std::min<ptrdiff_t>)(beg + block_size, size);

                for(ptrdiff_t i = beg; i < end; ++i) x[i] = c[0] * (*v[0])[i];
                for(size_t j = 1; j < c.size(); ++j)
                    for(ptrdiff_t i = beg; i < end; ++i) x[i] += c[j] * (*v[j])[i];
            }
        }

        template <class Vec>
        void combine(std::false_type, const std::vector<coef_type> &c,
                const std::vector< std::shared_ptr<vector> > &v, Vec &x) const
        {
            backend::lin_comb(c.size(), c, v, math::zero<coef_type>(), x);
        }
};

} // namespace amgcl

#endif
