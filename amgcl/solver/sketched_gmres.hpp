#ifndef AMGCL_SOLVER_SKETCHED_GMRES_HPP
#define AMGCL_SOLVER_SKETCHED_GMRES_HPP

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
 * \file   amgcl/solver/sketched_gmres.hpp
 * \brief  Flexible GMRES that solves a sketched least squares problem.
 */

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <memory>
#include <random>
#include <stdexcept>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#ifdef _OPENMP
#  include <omp.h>
#endif

#include <amgcl/backend/builtin.hpp>
#include <amgcl/backend/interface.hpp>
#include <amgcl/solver/detail/default_inner_product.hpp>
#include <amgcl/solver/detail/inner_products.hpp>
#include <amgcl/value_type/interface.hpp>
#include <amgcl/util.hpp>

namespace amgcl {
namespace solver {
namespace detail {

/// The elements of the vector are in a contiguous array in the host memory.
template <class Vector, class T, class Enable = void>
struct is_host_vector : backend::is_builtin_vector<Vector> {};

template <class Vector, class T>
struct is_host_vector<Vector, T,
    typename std::enable_if<
        !backend::is_builtin_vector<Vector>::value &&
        std::is_convertible<decltype(std::declval<const Vector&>().data()), const T*>::value
        >::type
    > : std::true_type {};

/// Random projection of the vectors to a small space (count sketch).
/**
 * Each element of the vector is added to a single random element of the sketch
 * with a random sign, so this costs less than a single inner product with each
 * of the basis vectors, and preserves the norms of the vectors from a subspace
 * with a small relative error when the sketch is several times larger than the
 * dimension of the subspace.
 *
 * The components of the vectors with block values are treated in the same way.
 */
template <class Vector, class rhs_type, class Enable = void>
struct count_sketch {
    static const bool supported = false;

    typedef typename math::inner_product_impl<rhs_type>::return_type scalar;

    count_sketch(size_t, unsigned, int) {}

    size_t   size()  const { return 0; }
    size_t   bytes() const { return 0; }
    void     next()        {}

    template <class T>
    void operator()(const Vector&, T*) const {}
};

template <class Vector, class rhs_type>
struct count_sketch<Vector, rhs_type,
    typename std::enable_if<is_host_vector<Vector, rhs_type>::value>::type>
{
    static const bool supported = true;

    // The elements of the vectors are stored as arrays of scalars.
    typedef typename math::inner_product_impl<rhs_type>::return_type scalar;

    static const int width = sizeof(rhs_type) / sizeof(scalar);
    static_assert(sizeof(rhs_type) == width * sizeof(scalar), "Unsupported value type");

    /// Vectors of size n are reduced to s rows. The seed should be unique for the process.
    count_sketch(size_t n, unsigned s, int seed) : n(n), s(s), shift(0), code(n + max_shift, false)
    {
        const ptrdiff_t m = n + max_shift;
#pragma omp parallel for
        for(ptrdiff_t i = 0; i < m; ++i) {
            const uint64_t h = hash((static_cast<uint64_t>(seed) << 40) + i);
            code[i] = static_cast<uint32_t>(2 * ((h >> 32) * s >> 32) + (h & 1));
        }
    }

    /// The number of scalars in the sketch.
    size_t size() const { return static_cast<size_t>(s) * width; }

    size_t bytes() const { return backend::bytes(code); }

    /// Switches to another projection.
    void next() { shift = (shift + 61) % max_shift; }

    /// Contribution of the local part of the vector to its sketch.
    void operator()(const Vector &x, scalar *y) const {
        const size_t size = this->size();

#ifdef _OPENMP
        const int nt = omp_get_max_threads();
#else
        const int nt = 1;
#endif
        // Combined in the thread order to keep the result reproducible.
        std::vector< std::vector<scalar> > sum(nt);

#pragma omp parallel for schedule(static,1) num_threads(nt)
        for(int t = 0; t < nt; ++t) {
            // Plus and minus are summed up separately, so that the random sign
            // does not need a branch.
            std::vector<scalar> b(2 * size, math::zero<scalar>());

            const uint32_t *c = code.data() + shift;
            const ptrdiff_t end = n * (t + 1) / nt;

            for(ptrdiff_t i = n * t / nt; i < end; ++i) {
                const scalar *v = reinterpret_cast<const scalar*>(&x[i]);
                scalar *p = b.data() + static_cast<ptrdiff_t>(c[i]) * width;
                for(int k = 0; k < width; ++k) p[k] += v[k];
            }

            for(size_t i = 0; i < s; ++i)
                for(int k = 0; k < width; ++k)
                    b[i * width + k] = b[2 * i * width + k] - b[(2 * i + 1) * width + k];

            sum[t].swap(b);
        }

        std::copy(sum[0].begin(), sum[0].begin() + size, y);
        for(int t = 1; t < nt; ++t)
            for(size_t i = 0; i < size; ++i) y[i] += sum[t][i];
    }

    private:
        static const ptrdiff_t max_shift = 1024;

        ptrdiff_t n;
        uint64_t  s;
        ptrdiff_t shift;
        backend::numa_vector<uint32_t> code;

        static uint64_t hash(uint64_t i) {
            i += UINT64_C(0x9e3779b97f4a7c15);
            i = (i ^ (i >> 30)) * UINT64_C(0xbf58476d1ce4e5b9);
            i = (i ^ (i >> 27)) * UINT64_C(0x94d049bb133111eb);
            return i ^ (i >> 31);
        }
};

} // namespace detail

/** Sketched GMRES method.
 * \rst
 * Flexible GMRES that does not orthogonalize the basis completely. Each new
 * basis vector is only made orthogonal to the ``k`` previous ones, and the
 * coefficients of the solution come from a small least squares problem for the
 * random sketches of the vectors [NaTr24]_, [GuPe25]_. The convergence is close
 * to the one of FGMRES with the same ``M``, but
 *
 * - the cost of an iteration does not grow with the size of the basis,
 * - an iteration needs a single global reduction (of ``sketch`` numbers), or
 *   ``s_step`` iterations share one,
 * - the memory for the basis is about a half of what FGMRES needs.
 *
 * Works with the backends that keep the vectors in the host memory.
 * \endrst
 */
template <
    class Backend,
    class InnerProduct = detail::default_inner_product
    >
class sketched_gmres {
    public:
        typedef Backend backend_type;

        typedef typename Backend::vector     vector;
        typedef typename Backend::value_type value_type;
        typedef typename Backend::params     backend_params;

        typedef typename math::scalar_of<value_type>::type scalar_type;
        typedef typename math::rhs_of<value_type>::type rhs_type;
        typedef typename math::inner_product_impl<rhs_type>::return_type coef_type;

        /// Solver parameters.
        struct params {
            /// Number of iterations before restart.
            /** The iterations do not get slower as the basis grows. The memory
             * for the basis is only allocated when it is needed.
             */
            unsigned M;

            /// Number of the previous basis vectors to orthogonalize against.
            unsigned k;

            /// Number of rows in the sketch, 4 * (M + 1) when zero.
            unsigned sketch;

            /// Number of iterations that share a global reduction.
            /** The convergence is only checked after the reductions, and the
             * basis is not as good, so this may add a few iterations. It is
             * worth trying when the reductions take a large part of the time,
             * that is, with cheap preconditioners on many processes.
             */
            unsigned s_step;

            /// Shift of the operator for the basis with s_step > 1.
            /** The center of the spectrum of the preconditioned matrix. */
            scalar_type shift;

            /// Maximum number of iterations.
            unsigned maxiter;

            /// Target relative residual error.
            scalar_type tol;

            /// Target absolute residual error.
            scalar_type abstol;

            /// Ignore the trivial solution x=0 when rhs is zero.
            //** Useful for searching for the null-space vectors of the system */
            bool ns_search;

            /// Verbose output (show iterations and error)
            bool verbose;

            params()
                : M(50), k(2), sketch(0), s_step(1), shift(1), maxiter(100), tol(1e-8),
                  abstol(std::numeric_limits<scalar_type>::min()),
                  ns_search(false), verbose(false)
            { }

#ifndef AMGCL_NO_BOOST
            params(const boost::property_tree::ptree &p)
                : AMGCL_PARAMS_IMPORT_VALUE(p, M),
                  AMGCL_PARAMS_IMPORT_VALUE(p, k),
                  AMGCL_PARAMS_IMPORT_VALUE(p, sketch),
                  AMGCL_PARAMS_IMPORT_VALUE(p, s_step),
                  AMGCL_PARAMS_IMPORT_VALUE(p, shift),
                  AMGCL_PARAMS_IMPORT_VALUE(p, maxiter),
                  AMGCL_PARAMS_IMPORT_VALUE(p, tol),
                  AMGCL_PARAMS_IMPORT_VALUE(p, abstol),
                  AMGCL_PARAMS_IMPORT_VALUE(p, ns_search),
                  AMGCL_PARAMS_IMPORT_VALUE(p, verbose)
            {
                check_params(p, {"M", "k", "sketch", "s_step", "shift", "maxiter", "tol", "abstol", "ns_search", "verbose"});
            }

            void get(boost::property_tree::ptree &p, const std::string &path) const {
                AMGCL_PARAMS_EXPORT_VALUE(p, path, M);
                AMGCL_PARAMS_EXPORT_VALUE(p, path, k);
                AMGCL_PARAMS_EXPORT_VALUE(p, path, sketch);
                AMGCL_PARAMS_EXPORT_VALUE(p, path, s_step);
                AMGCL_PARAMS_EXPORT_VALUE(p, path, shift);
                AMGCL_PARAMS_EXPORT_VALUE(p, path, maxiter);
                AMGCL_PARAMS_EXPORT_VALUE(p, path, tol);
                AMGCL_PARAMS_EXPORT_VALUE(p, path, abstol);
                AMGCL_PARAMS_EXPORT_VALUE(p, path, ns_search);
                AMGCL_PARAMS_EXPORT_VALUE(p, path, verbose);
            }
#endif
        } prm;

        /// Preallocates necessary data structures for the system of size \p n.
        sketched_gmres(
                size_t n,
                const params &prm = params(),
                const backend_params &bprm = backend_params(),
                const InnerProduct &inner_product = InnerProduct()
             )
            : prm(prm), n(n), bprm(bprm),
              S(n, prm.sketch ? prm.sketch : 4 * (prm.M + 1), inner_product.rank()),
              inner_product(inner_product)
        {
            if (!supported)
                throw std::logic_error(
                        "sketched_gmres needs a backend with the vectors in the host memory, "
                        "and an inner product that is able to sum several values");
            precondition(prm.M > 0 && prm.k > 0 && prm.s_step > 0, "M, k, and s_step should be positive in sketched_gmres");
            precondition(S.size() > prm.M, "The sketch should have more rows than the basis has vectors");

            for(unsigned i = 0; i <= prm.k; ++i)
                v.push_back(Backend::create_vector(n, bprm));
        }

        /* Computes the solution for the given system matrix \p A and the
         * right-hand side \p rhs.  Returns the number of iterations made and
         * the achieved residual as a ``std::tuple``. The solution vector
         * \p x provides initial approximation in input and holds the computed
         * solution on output.
         *
         * The system matrix may differ from the matrix used during
         * initialization. This may be used for the solution of non-stationary
         * problems with slowly changing coefficients. There is a strong chance
         * that a preconditioner built for a time step will act as a reasonably
         * good preconditioner for several subsequent time steps [DeSh12]_.
         */
        template <class Matrix, class Precond, class Vec1, class Vec2>
        std::tuple<size_t, scalar_type> operator()(
                Matrix  const &A,
                Precond const &P,
                Vec1    const &rhs,
                Vec2          &x
                ) const
        {
            ios_saver ss(std::cout);

            const scalar_type one  = math::identity<scalar_type>();
            const scalar_type zero = math::zero<scalar_type>();
            const scalar_type tiny = std::numeric_limits<scalar_type>::epsilon();

            scalar_type norm_rhs = std::abs(sqrt(inner_product(rhs, rhs)));
            if (norm_rhs < amgcl::detail::eps<scalar_type>(1)) {
                if (prm.ns_search) {
                    norm_rhs = one;
                } else {
                    backend::clear(x);
                    return std::make_tuple(0, norm_rhs);
                }
            }

            const scalar_type eps = std::max(prm.tol * norm_rhs, prm.abstol);
            const size_t size = S.size();

            // Only the last basis vectors are stored.
            const unsigned ring = prm.k + 1;
            std::vector<sketch> sv(ring);
            auto basis = [&](unsigned i) -> sketch& { return sv[i % ring]; };

            // Sketches of the residual, and of a block of vectors.
            sketch g, w;

            // QR decomposition of the sketches of A * z.
            std::vector<sketch> Q;
            std::vector< std::vector<coef_type> > R;
            std::vector<coef_type> y, h;

            scalar_type norm_r = zero;
            scalar_type rate = zero; // Reduction of the residual per iteration.
            size_t iter = 0;

            for(;; S.next()) {
                backend::residual(rhs, A, x, *v[0]);

                // -- The norm of the residual shares a reduction with its sketch.
                norm_r = project(*v[0], g);

                // -- Check stopping condition
                if (norm_r < eps || iter >= prm.maxiter || !(norm_r == norm_r))
                    break;

                Q.clear(); R.clear(); y.clear();

                scalar_type a = norm(g);
                if (!(a > zero)) break;
                a = 1 / a;

                basis(0) = g;
                for(scalar &c : basis(0)) c *= a;
                backend::axpby(a, *v[0], zero, *v[0]);

                scalar_type res = norm_r; // The estimate of the residual.

                unsigned j = 0;
                for(bool done = false; !done; ) {
                    // -- Extend the basis with a block of vectors. There is no
                    // need in more of those than the convergence requires.
                    unsigned nb = static_cast<unsigned>(std::min<size_t>(
                                std::min(prm.s_step, prm.M - j), prm.maxiter - iter));

                    if (nb > 1 && rate > zero && rate < one) {
                        const scalar_type left = std::ceil(std::log(eps * safety / res) / std::log(rate));
                        if (left < nb) nb = left > one ? static_cast<unsigned>(left) : 1;
                    }

                    w.resize(nb * size);
                    for(unsigned b = 0; b < nb; ++b) {
                        if (z.size() <= j + b) z.push_back(Backend::create_vector(n, bprm));

                        const vector &v_old = *v[(j + b)     % ring];
                        vector       &v_new = *v[(j + b + 1) % ring];

                        P.apply(v_old, *z[j + b]);
                        backend::spmv(one, A, *z[j + b], zero, v_new);
                        S(v_new, &w[b * size]);

                        // The norm of the vector does not matter here.
                        if (b + 1 < nb) backend::axpby(-prm.shift, v_old, one, v_new);
                    }
                    detail::sum_products(inner_product, w.data(), static_cast<int>(w.size()));

                    iter += nb;

                    const scalar_type res_old = res;

                    for(unsigned b = 0; b < nb; ++b) {
                        const scalar *sw = &w[b * size];
                        const scalar_type norm_w = norm(sw, size);

                        // -- Add a column to the least squares problem.
                        sketch q(sw, sw + size);
                        std::vector<coef_type> r(j + 1, math::zero<coef_type>());
                        for(int pass = 0; pass < 2; ++pass) {
                            for(unsigned i = 0; i < j; ++i) {
                                const coef_type c = dot(q.data(), Q[i].data(), size);
                                r[i] += c;
                                for(size_t m = 0; m < size; ++m) q[m] -= c * Q[i][m];
                            }
                        }

                        const scalar_type norm_q = norm(q);

                        // The columns are close to linearly dependent.
                        if (!(norm_q > 10 * tiny * norm_w)) {
                            done = true;
                            break;
                        }

                        r[j] = norm_q;
                        for(scalar &c : q) c *= 1 / norm_q;

                        const coef_type c = dot(g.data(), q.data(), size);
                        for(size_t m = 0; m < size; ++m) g[m] -= c * q[m];

                        y.push_back(c);
                        R.push_back(std::move(r));
                        Q.push_back(std::move(q));

                        // The minimum in the space of the sketches is less than
                        // the norm of the residual, since the coefficients are
                        // adjusted to the sketch itself.
                        res = norm(g) * std::sqrt(static_cast<scalar_type>(size)
                                / static_cast<scalar_type>(size - j - 1));

                        // -- The next basis vector. The products of the
                        // sketches replace the ones of the vectors.
                        sketch &s_new = basis(j + 1);
                        s_new.assign(sw, sw + size);

                        if (b + 1 < nb) {
                            const sketch &s_old = basis(j);
                            for(size_t m = 0; m < size; ++m) s_new[m] -= prm.shift * s_old[m];
                        }

                        ++j;

                        // Check for termination
                        if (!(res > eps * safety)) {
                            done = true;
                            break;
                        }
                    }

                    if (prm.verbose)
                        std::cout << iter << "\t" << std::scientific << res / norm_rhs << std::endl;

                    if (iter >= prm.maxiter || j >= prm.M) done = true;
                    if (done) break;

                    rate = std::pow(res / res_old, one / nb);

                    // -- Orthogonalize the last vector of the block.
                    sketch &s_new = basis(j);
                    const scalar_type norm_w = norm(s_new);
                    const unsigned nk = std::min(j, prm.k);

                    // The old vectors are not orthogonal to each other when
                    // those are from the same block, so h is the solution of a
                    // least squares problem.
                    h.assign(nk, math::zero<coef_type>());
                    std::vector<sketch> q(nk);
                    std::vector<coef_type> T(nk * nk, math::zero<coef_type>());
                    for(unsigned i = 0; i < nk; ++i) {
                        q[i] = basis(j - 1 - i);
                        const scalar_type d = norm(q[i]);
                        for(int pass = 0; pass < 2; ++pass) {
                            for(unsigned l = 0; l < i; ++l) {
                                const coef_type c = dot(q[i].data(), q[l].data(), size);
                                T[l * nk + i] += c;
                                for(size_t m = 0; m < size; ++m) q[i][m] -= c * q[l][m];
                            }
                        }

                        const scalar_type t = norm(q[i]);
                        if (t > 10 * tiny * d) {
                            T[i * nk + i] = t;
                            for(scalar &c : q[i]) c *= 1 / t;
                        } else {
                            // Skip the vector.
                            T[i * nk + i] = math::identity<coef_type>();
                            q[i].assign(size, math::zero<scalar>());
                        }

                        h[i] = dot(s_new.data(), q[i].data(), size);
                        for(size_t m = 0; m < size; ++m) s_new[m] -= h[i] * q[i][m];
                    }
                    for(unsigned i = nk; i --> 0; ) {
                        h[i] /= T[i * nk + i];
                        for(unsigned l = 0; l < i; ++l) h[l] -= T[l * nk + i] * h[i];
                    }

                    a = norm(s_new);
                    if (!(a > tiny * norm_w)) break;
                    a = 1 / a;

                    for(scalar &c : s_new) c *= a;

                    vector &v_new = *v[j % ring];
                    coef_type d = static_cast<coef_type>(a);
                    unsigned i = 0;
                    for(; i + 1 < nk; i += 2) {
                        backend::axpbypcz(
                                -a * h[i],     *v[(j - 1 - i) % ring],
                                -a * h[i + 1], *v[(j - 2 - i) % ring],
                                d, v_new);
                        d = math::identity<coef_type>();
                    }
                    if (i < nk)
                        backend::axpby(-a * h[i], *v[(j - 1 - i) % ring], d, v_new);
                }

                if (j == 0) break;

                // -- Update the solution
                for(unsigned i = j; i --> 0; ) {
                    y[i] /= R[i][i];
                    for(unsigned l = 0; l < i; ++l) y[l] -= R[i][l] * y[i];
                }

                backend::lin_comb(j, y, z, math::identity<scalar_type>(), x);
            }

            return std::make_tuple(iter, norm_r / norm_rhs);
        }

        /* Computes the solution for the given right-hand side \p rhs. The
         * system matrix is the same that was used for the setup of the
         * preconditioner \p P.  Returns the number of iterations made and the
         * achieved residual as a ``std::tuple``. The solution vector \p x
         * provides initial approximation in input and holds the computed
         * solution on output.
         */
        template <class Precond, class Vec1, class Vec2>
        std::tuple<size_t, scalar_type> operator()(
                Precond const &P,
                Vec1    const &rhs,
                Vec2          &x
                ) const
        {
            return (*this)(P.system_matrix(), P, rhs, x);
        }

        size_t bytes() const {
            size_t b = S.bytes();

            for(const auto &x : v) b += backend::bytes(*x);
            for(const auto &x : z) b += backend::bytes(*x);

            return b;
        }

        friend std::ostream& operator<<(std::ostream &os, const sketched_gmres &s) {
            return os
                << "Type:             Sketched GMRES(" << s.prm.M << "," << s.prm.k << ")"
                << "\nUnknowns:         " << s.n
                << "\nMemory footprint: " << human_readable_memory(s.bytes())
                << std::endl;
        }
    private:
        typedef detail::count_sketch<vector, rhs_type> count_sketch;
        typedef typename count_sketch::scalar scalar;
        typedef std::vector<scalar> sketch;

        // The products of the sketches replace the ones of the vectors, so
        // the inner product has to be a sum over the processes.
        static const bool supported = count_sketch::supported && (
                std::is_same<InnerProduct, detail::default_inner_product>::value ||
                detail::has_batched_sum<InnerProduct, scalar>::type::value);

        // The iterations stop when the estimated residual is below the target
        // with this margin, so that the true one rarely needs a restart.
        static constexpr double safety = 0.9;

        size_t n;
        backend_params bprm;

        mutable count_sketch S;
        std::vector< std::shared_ptr<vector> > v;
        mutable std::vector< std::shared_ptr<vector> > z;

        InnerProduct inner_product;

        // Finds the sketch of the vector and returns its norm.
        scalar_type project(const vector &x, sketch &s) const {
            const size_t size = S.size();
            s.resize(size + 1);
            S(x, s.data());
            s[size] = detail::local_product<coef_type>(inner_product, x, x);
            detail::sum_products(inner_product, s.data(), static_cast<int>(size + 1));
            const scalar_type r = std::abs(sqrt(s[size]));
            s.resize(size);
            return r;
        }

        static coef_type dot(const scalar *a, const scalar *b, size_t n) {
            coef_type s = math::zero<coef_type>();
            for(size_t i = 0; i < n; ++i) s += math::inner_product(a[i], b[i]);
            return s;
        }

        static scalar_type norm(const scalar *a, size_t n) {
            return std::abs(sqrt(dot(a, a, n)));
        }

        static scalar_type norm(const sketch &a) {
            return norm(a.data(), a.size());
        }
};

} // namespace solver
} // namespace amgcl

#endif
