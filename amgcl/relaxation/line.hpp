#ifndef AMGCL_RELAXATION_LINE_HPP
#define AMGCL_RELAXATION_LINE_HPP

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
 * \file   amgcl/relaxation/line.hpp
 * \brief  Damped line Jacobi relaxation for anisotropic problems.
 */

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <type_traits>
#include <utility>
#include <vector>

#include <amgcl/backend/interface.hpp>
#include <amgcl/coarsening/detail/lines.hpp>
#include <amgcl/relaxation/spai0.hpp>
#include <amgcl/util.hpp>

// The clause is a part of OpenMP 4.
#if defined(_OPENMP) && _OPENMP >= 201307
#  define AMGCL_LINE_SIMD _Pragma("omp simd")
#else
#  define AMGCL_LINE_SIMD
#endif

namespace amgcl {
namespace relaxation {

/// Damped line Jacobi relaxation.
/**
 * The variables are joined into lines along the strongest connections of the
 * matrix (see coarsening::detail::matrix_lines), and the tridiagonal system is
 * solved for each of the lines. The other variables are relaxed with SPAI-0.
 * When there are no lines in the matrix, the method is the same as spai0.
 *
 * The damping is reduced automatically for the lines with large positive
 * elements outside of them, which the coarse matrices may have.
 *
 * This is for the matrices from meshes with strongly stretched cells, together
 * with coarsening::line_aggregation.
 *
 * The lines are independent of each other. They are solved in parallel, and in
 * groups that allow for the vectorization.
 *
 * \tparam Backend Backend for temporary structures allocation.
 * \ingroup relaxation
 */
template <class Backend>
struct line {
    typedef typename Backend::value_type      value_type;
    typedef typename Backend::matrix_diagonal matrix_diagonal;

    typedef typename math::scalar_of<value_type>::type scalar_type;
    typedef typename math::rhs_of<value_type>::type    rhs_type;

    /// Relaxation parameters.
    struct params {
        /// Damping factor for the lines.
        scalar_type damping;

        /// How much stronger the connections in a line are than the others.
        float strength;

        params() : damping(0.8f), strength(2) {}

#ifndef AMGCL_NO_BOOST
        params(const boost::property_tree::ptree &p)
            : AMGCL_PARAMS_IMPORT_VALUE(p, damping),
              AMGCL_PARAMS_IMPORT_VALUE(p, strength)
        {
            check_params(p, {"damping", "strength"});
        }

        void get(boost::property_tree::ptree &p, const std::string &path) const {
            AMGCL_PARAMS_EXPORT_VALUE(p, path, damping);
            AMGCL_PARAMS_EXPORT_VALUE(p, path, strength);
        }
#endif
    };

    /// \copydoc amgcl::relaxation::damped_jacobi::damped_jacobi
    template <class Matrix>
    line(const Matrix &A, const params &prm, const typename Backend::params &backend_prm)
    {
        auto m = spai0_diagonal(A, typename spai0<Backend>::params().l1_limit);

        coarsening::detail::matrix_lines lines(A, prm.strength);
        const std::vector<scalar_type> scale = line_scale(A, lines);
        create_groups(A, lines, scale, prm.damping);

        // The lines go after the diagonal, and replace its contribution.
#pragma omp parallel for
        for(ptrdiff_t k = 0; k < static_cast<ptrdiff_t>(scale.size()); ++k) {
            if (!scale[k]) continue;
            for(ptrdiff_t i = lines.ptr[k]; i < lines.ptr[k+1]; ++i)
                (*m)[lines.idx[i]] = math::zero<value_type>();
        }

        M = Backend::copy_vector(m, backend_prm);
    }

    /// \copydoc amgcl::relaxation::damped_jacobi::apply_pre
    template <class Matrix, class VectorRHS, class VectorX, class VectorTMP>
    void apply_pre(
            const Matrix &A, const VectorRHS &rhs, VectorX &x, VectorTMP &tmp
            ) const
    {
        static const scalar_type one = math::identity<scalar_type>();
        backend::residual(rhs, A, x, tmp);
        backend::vmul(one, *M, tmp, one, x);
        solve(tmp, x);
    }

    /// Same as apply_pre() with zero initial guess.
    template <class Matrix, class VectorRHS, class VectorX, class VectorTMP>
    void apply_pre_zero(
            const Matrix &A, const VectorRHS &rhs, VectorX &x, VectorTMP &
            ) const
    {
        apply(A, rhs, x);
    }

    /// \copydoc amgcl::relaxation::damped_jacobi::apply_post
    template <class Matrix, class VectorRHS, class VectorX, class VectorTMP>
    void apply_post(
            const Matrix &A, const VectorRHS &rhs, VectorX &x, VectorTMP &tmp
            ) const
    {
        apply_pre(A, rhs, x, tmp);
    }

    template <class Matrix, class VectorRHS, class VectorX>
    void apply(const Matrix&, const VectorRHS &rhs, VectorX &x) const
    {
        backend::vmul(math::identity<scalar_type>(), *M, rhs, math::zero<scalar_type>(), x);
        solve(rhs, x);
    }

    /// Number of variables in the lines.
    size_t line_points() const { return points; }

    size_t bytes() const {
        return backend::bytes(*M) + groups.size() * sizeof(group)
            + idx.size() * sizeof(int) + coef.size() * sizeof(step);
    }

    private:
        // The lines in a group are solved at the same time. For the block values
        // there is nothing to vectorize over the lines.
        static const int width = std::is_arithmetic<value_type>::value ? 16 : 1;

        // Limit for the ratio in line_scale().
        static const int max_ratio = 4;

        // One step of the solution for each of the lines in a group:
        // y_i = d r_i - l y_{i-1},  x_i = y_i - u x_{i+1}.
        struct step {
            value_type d[width], l[width], u[width];
        };

        struct group {
            ptrdiff_t start;       // the first step
            int       steps;       // length of the longest line
            int       size[width]; // length of each line, does not increase
        };

        std::shared_ptr<matrix_diagonal> M;
        std::vector<group> groups;
        std::vector<int>   idx;
        std::vector<step>  coef;
        size_t             points = 0;

        // Factors for the damping of each line.
        /*
         * T is the tridiagonal matrix of the line. The spectral radius of T^-1 A
         * is at most 2 when all of the elements outside of the line are negative
         * (the diagonal is positive), since this is a regular splitting then. The
         * coarse matrices may have positive elements as well. When s- and s+ are
         * the sums of the magnitudes for both signs, and the diagonal has no
         * excess, the bound is 1 + max((s- + s+) / (s- - s+)), so a smaller damping
         * factor is needed. The bound is pessimistic, so it is limited. The lines
         * where it makes no sense are left to SPAI-0, which is what zero means.
         */
        template <class Matrix>
        static std::vector<scalar_type> line_scale(
                const Matrix &A, const coarsening::detail::matrix_lines &lines)
        {
            using coarsening::detail::signed_value;

            const ptrdiff_t m = lines.count();
            std::vector<scalar_type> scale(m);

#pragma omp parallel for
            for(ptrdiff_t k = 0; k < m; ++k) {
                const ptrdiff_t beg = lines.ptr[k], end = lines.ptr[k+1];
                scalar_type bound = 1;

                for(ptrdiff_t p = beg; p < end; ++p) {
                    const ptrdiff_t i = lines.idx[p];
                    const ptrdiff_t prev = p > beg     ? lines.idx[p-1] : i;
                    const ptrdiff_t next = p + 1 < end ? lines.idx[p+1] : i;

                    scalar_type dia = 0, inner = 0, neg = 0, pos = 0;
                    for(auto a = backend::row_begin(A, i); a; ++a) {
                        const ptrdiff_t   c = a.col();
                        const scalar_type v = signed_value(static_cast<value_type>(a.value()));
                        if (c == i)                      dia   += v;
                        else if (c == prev || c == next) inner += std::abs(v);
                        else if (v < 0)                  neg   -= v;
                        else                             pos   += v;
                    }
                    if (dia < 0) std::swap(neg, pos);

                    const scalar_type s = neg + pos;
                    const scalar_type d = std::max(neg - pos, std::abs(dia) - inner);

                    if (!(d > 0) && s > 0) { bound = 0; break; }
                    if (s > bound * d) bound = (s < max_ratio * d) ? s / d : scalar_type(max_ratio);
                }

                scale[k] = bound ? 2 / (1 + bound) : 0;
            }

            return scale;
        }

        template <class Matrix>
        void create_groups(const Matrix &A,
                const coarsening::detail::matrix_lines &lines,
                const std::vector<scalar_type> &scale, scalar_type damping)
        {
            // The lines that are in use.
            std::vector<ptrdiff_t> order;
            order.reserve(lines.count());
            for(ptrdiff_t k = 0; k < static_cast<ptrdiff_t>(lines.count()); ++k) {
                if (!scale[k]) continue;
                order.push_back(k);
                points += lines.ptr[k+1] - lines.ptr[k];
            }

            const ptrdiff_t m = order.size();
            if (!m) return;

            precondition(backend::rows(A) <= static_cast<size_t>(std::numeric_limits<int>::max()),
                    "The matrix is too big for the line relaxation");

            // The lines of the similar length go to the same group. The
            // neighbor lines stay close to each other.
            auto len = [&](ptrdiff_t k) { return lines.ptr[k+1] - lines.ptr[k]; };

            const ptrdiff_t window = 32 * width;
#pragma omp parallel for
            for(ptrdiff_t b = 0; b < m; b += window)
                std::stable_sort(order.begin() + b, order.begin() + std::min(m, b + window),
                        [&](ptrdiff_t p, ptrdiff_t q) { return len(p) > len(q); });

            const ptrdiff_t ng = (m + width - 1) / width;
            groups.resize(ng);

            ptrdiff_t steps = 0;
            for(ptrdiff_t g = 0; g < ng; ++g) {
                groups[g].start = steps;
                groups[g].steps = static_cast<int>(len(order[g * width]));
                for(int j = 0; j < width; ++j)
                    groups[g].size[j] = (g * width + j < m) ? static_cast<int>(len(order[g * width + j])) : 0;
                steps += groups[g].steps;
            }

            coef.resize(steps);
            idx.resize(steps * width);

#pragma omp parallel for
            for(ptrdiff_t g = 0; g < ng; ++g) {
                for(int j = 0; j < width; ++j) {
                    const int s = groups[g].size[j];
                    const scalar_type omega = s ? damping * scale[order[g * width + j]] : 0;
                    const ptrdiff_t *p = s ? &lines.idx[lines.ptr[order[g * width + j]]] : nullptr;

                    value_type u = math::zero<value_type>();

                    for(int k = 0; k < groups[g].steps; ++k) {
                        step &c = coef[groups[g].start + k];
                        int  &i = idx[(groups[g].start + k) * width + j];

                        i = 0;
                        c.d[j] = c.l[j] = c.u[j] = math::zero<value_type>();

                        if (k >= s) continue;

                        i = static_cast<int>(p[k]);

                        const value_type l = k ? value(A, i, p[k-1]) : math::zero<value_type>();
                        value_type d = value(A, i, i);
                        d -= l * u;
                        d  = math::inverse(d);

                        u = (k + 1 < s)
                            ? static_cast<value_type>(d * value(A, i, p[k+1]))
                            : math::zero<value_type>();

                        c.d[j] = omega * d;
                        c.l[j] = d * l;
                        c.u[j] = u;
                    }
                }
            }
        }

        template <class Matrix>
        static value_type value(const Matrix &A, ptrdiff_t i, ptrdiff_t j) {
            const ptrdiff_t k = coarsening::detail::find_element(A, i, j);
            return k < 0 ? math::zero<value_type>() : static_cast<value_type>(A.val[k]);
        }

        // The precision of the coefficients is enough for the solution. The vector
        // elements are kept when those hold several right-hand sides.
        template <class Vector>
        struct element {
            typedef typename std::decay<decltype(std::declval<Vector>()[0])>::type type;
            typedef typename std::conditional<
                std::is_arithmetic<type>::value, rhs_type, type
                >::type buffer;
        };

        // x += T^-1 r
        template <class VectorRHS, class VectorX>
        void solve(const VectorRHS &r, VectorX &x) const {
            typedef typename element<VectorRHS>::buffer buffer_type;
            const ptrdiff_t ng = groups.size();
            if (!ng) return;

#pragma omp parallel
            {
                std::vector<buffer_type> buf;

#pragma omp for schedule(static)
                for(ptrdiff_t g = 0; g < ng; ++g) {
                    const group &G = groups[g];
                    if (buf.size() < static_cast<size_t>(G.steps * width)) buf.resize(G.steps * width);
                    solve(G, r, x, buf.data());
                }
            }
        }

        template <class VectorRHS, class VectorX, class T>
        void solve(const group &G, const VectorRHS &r, VectorX &x, T *y) const {
            const step *c = &coef[G.start];
            const int  *p = &idx[G.start * width];

            int m = width;

            for(int k = 0; k < G.steps; ++k) {
                while(G.size[m-1] <= k) --m;

                T f[width];
                for(int j = m; j < width; ++j) f[j] = math::zero<T>();
                gather(r, p + k * width, f, m);

                T *yk = y + k * width;
                if (k) {
                    const T *yp = yk - width;
AMGCL_LINE_SIMD
                    for(int j = 0; j < width; ++j) yk[j] = c[k].d[j] * f[j] - c[k].l[j] * yp[j];
                } else {
AMGCL_LINE_SIMD
                    for(int j = 0; j < width; ++j) yk[j] = c[k].d[j] * f[j];
                }
            }

            for(int k = G.steps - 1; k >= 0; --k) {
                while(m < width && G.size[m] > k) ++m;

                T *yk = y + k * width;
                if (k + 1 < G.steps) {
                    const T *yn = yk + width;
AMGCL_LINE_SIMD
                    for(int j = 0; j < width; ++j) yk[j] -= c[k].u[j] * yn[j];
                }

                const int *i = p + k * width;
                for(int j = 0; j < m; ++j) x[i[j]] += yk[j];
            }
        }

        template <class Vector, class T>
        static void gather(const Vector &r, const int *i, T *f, int m) {
            if (m == width) {
                for(int j = 0; j < width; ++j) f[j] = r[i[j]];
            } else {
                for(int j = 0; j < m; ++j) f[j] = r[i[j]];
            }
        }
};

} // namespace relaxation

namespace backend {

template <class Backend>
struct relaxation_is_supported<
    Backend,
    relaxation::line,
    typename std::enable_if<
        !Backend::provides_row_iterator::value
        >::type
    > : std::false_type
{};

} // namespace backend
} // namespace amgcl

#undef AMGCL_LINE_SIMD

#endif
