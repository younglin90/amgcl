#ifndef AMGCL_SOLVER_SKYLINE_LU_HPP
#define AMGCL_SOLVER_SKYLINE_LU_HPP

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
\file   amgcl/solver/skyline_lu.hpp
\author Denis Demidov <dennis.demidov@gmail.com>
\brief  Skyline LU factorization solver.

The code is adopted from Kratos project http://www.cimne.com/kratos. The
original code came with the following copyright notice:
\verbatim
Kratos Multi-Physics

Copyright (c) 2012, Pooyan Dadvand, Riccardo Rossi, CIMNE (International Center for Numerical Methods in Engineering)
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

    Redistributions of source code must retain the above copyright notice, this
    list of conditions and the following disclaimer.
    Redistributions in binary form must reproduce the above copyright notice,
    this list of conditions and the following disclaimer in the documentation
    and/or other materials provided with the distribution.
    All advertising materials mentioning features or use of this software must
    display the following acknowledgement:
    This product includes Kratos Multi-Physics technology.
    Neither the name of the CIMNE nor the names of its contributors may be used
    to endorse or promote products derived from this software without specific
    prior written permission.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS ''AS IS'' AND ANY EXPRESS OR
IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF
MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO
EVENT SHALL THE COPYRIGHT HOLDERS BE LIABLE FOR ANY DIRECT, INDIRECT,
INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT
LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR
PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED ANDON ANY THEORY OF
LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT(INCLUDING NEGLIGENCE
OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THISSOFTWARE, EVEN IF
ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.
\endverbatim
*/

#include <vector>
#include <algorithm>
#include <numeric>
#include <type_traits>

#include <amgcl/backend/interface.hpp>
#include <amgcl/value_type/interface.hpp>
#include <amgcl/reorder/cuthill_mckee.hpp>
#include <amgcl/util.hpp>

namespace amgcl {
namespace solver {

/// Direct solver that uses skyline LU factorization.
template <
    typename ValueType,
    class ordering = reorder::cuthill_mckee<false>
    >
class skyline_lu {
    public:
        typedef ValueType value_type;
        typedef typename math::scalar_of<value_type>::type scalar_type;
        typedef typename math::rhs_of<value_type>::type    rhs_type;

        typedef amgcl::detail::empty_params params;

        /// The solution is overwritten.
        static const bool uses_initial_guess = false;

        static size_t coarse_enough() {
            return 3000 / math::static_rows<value_type>::value;
        }

        /// The factorization is computed by a single process.
        struct single_process {
            int rank() const { return 0; }
            int size() const { return 1; }
            void gather(value_type*, const std::vector<int>&, const std::vector<int>&) const {}
        };

        template <class Matrix>
        skyline_lu(const Matrix &A, const params &prm = params())
            : skyline_lu(A, prm, single_process()) {}

        /// Splits the work on the factorization between several processes.
        /**
         * Each of the processes provides the same matrix and gets the complete
         * set of factors. Team should have the following methods:
         *
         *   int rank() const;
         *   int size() const;
         *   // Collects the parts of buf from all processes on each of those.
         *   void gather(value_type *buf,
         *          const std::vector<int> &count,
         *          const std::vector<int> &displ) const;
         */
        template <class Matrix, class Team>
        skyline_lu(const Matrix &A, const params&, const Team &team)
            : n( backend::rows(A) ), perm(n), ptr(n + 1, 0), D(n, math::zero<value_type>()), y(n)
        {
            // Find the permutation for the ordering.
            ordering::get(A, perm);

            // Get inverse permutation
            std::vector<int> invperm(n);
            for(int i = 0; i < n; ++i) invperm[perm[i]] = i;

            /* Let us find how large the rows of L and the columns of U should
             * be.  Provisionally, we will store in ptr[i] the minimum required
             * height of column i over the diagonal, and length of row i below
             * the diagonal.  The value(i,j) in the reordered matrix will be
             * the same as the value(perm[i],perm[j]) in the original matrix;
             * or, the value(i,j) in the original matrix will be the same as
             * value(invperm[i],invperm[j]) in the reordered matrix.
             */

            // Traverse the matrix finding nonzero elements
            for(int i = 0; i < n; ++i) {
                for(auto a = backend::row_begin(A, i); a; ++a) {
                    int  j = a.col();
                    value_type v = a.value();

                    int newi = invperm[i];
                    int newj = invperm[j];

                    if (!math::is_zero(v)) {
                        if (newi > newj) {
                            // row newi needs length at least newi - newj
                            if (ptr[newi] < newi - newj) ptr[newi]= newi - newj;
                        } else if (newi < newj) {
                            // column newj needs height at least newj - newi
                            if (ptr[newj] < newj - newi) ptr[newj]= newj - newi;
                        }
                    }
                }
            }

            // Transform ptr so that it doesn't contain the required lengths
            // and heights, but the indexes to the entries
            {
                int last = 0;
                for(int i = 1; i <= n; ++i) {
                    int tmp = ptr[i];
                    ptr[i] = ptr[i-1] + last;
                    last = tmp;
                }
            }

            // Allocate variables for skyline format entries
            // (never empty, so that row() and col() have something to point at)
            L.resize(std::max(ptr.back(), 1), math::zero<value_type>());
            U.resize(std::max(ptr.back(), 1), math::zero<value_type>());

            // And finally traverse again the CSR matrix, copying its entries
            // into the correct places in the skyline format
            for(int i = 0; i < n; ++i) {
                for(auto a = backend::row_begin(A, i); a; ++a) {
                    int  j = a.col();
                    value_type v = a.value();

                    int newi = invperm[i];
                    int newj = invperm[j];

                    if (!math::is_zero(v)) {
                        if (newi < newj) {
                            U[ ptr[newj + 1] + newi - newj ] = v;
                        } else if (newi == newj) {
                            D[newi] = v;
                        } else /* newi > newj */ {
                            L[ ptr[newi + 1] + newj - newi ] = v;
                        }
                    }
                }
            }

            factorize(team);
        }

        template <class Vec1, class Vec2>
        void operator()(const Vec1 &rhs, Vec2 &x) const {
            // y = L^-1 * perm[rhs] ;
            // y = U^-1 * y ;
            // x = invperm[y];

            for(int i = 0; i < n; ++i) {
                const int k = ptr[i], m = ptr[i+1] - k;

                rhs_type sum;
                sum = rhs[perm[i]];
                sum -= dot(m, L.data() + k, y.data() + i - m);

                y[i] = D[i] * sum;
            }

            for(int j = n - 1; j >= 0; --j) {
                const int k = ptr[j], m = ptr[j+1] - k;

                const rhs_type    yj = y[j];
                const value_type *u  = U.data() + k;
                rhs_type         *z  = y.data() + j - m;

#if defined(_OPENMP) && _OPENMP >= 201307
#pragma omp simd
#endif
                for(int i = 0; i < m; ++i) z[i] -= u[i] * yj;
            }

            for(int i = 0; i < n; ++i) x[perm[i]] = y[i];
        }

        /// Number of values stored in the factors.
        size_t nonzeros() const {
            return n + L.size() + U.size();
        }

        /// Explicitly computes the rows [beg, end) of the inverse matrix.
        /**
         * The result is a dense (end - beg) x n matrix in the row-major order.
         */
        std::vector<value_type> inverse_rows(int beg, int end) const {
            const int m = end - beg;
            std::vector<value_type> inv(static_cast<size_t>(m) * n);
            if (m <= 0) return inv;

            // The rows that are close to each other in the reordered matrix are
            // processed together, so that most of leading zeros are skipped.
            std::vector<int> pos;
            pos.reserve(m);
            for(int i = 0; i < n; ++i)
                if (perm[i] >= beg && perm[i] < end) pos.push_back(i);

#pragma omp parallel if (static_cast<size_t>(m) * L.size() > 100000)
            {
                const int w = 8;
                std::vector<value_type> z(static_cast<size_t>(n) * w);

#pragma omp for schedule(dynamic, 1)
                for(int g = 0; g < m; g += w) {
                    const int k     = std::min(w, m - g);
                    const int start = pos[g];

                    std::fill(z.begin(), z.end(), math::zero<value_type>());
                    for(int r = 0; r < k; ++r)
                        z[pos[g + r] * w + r] = math::identity<value_type>();

                    // z' = z' * U^-1
                    for(int j = start + 1; j < n; ++j) {
                        value_type *zj = &z[j * w];
                        for(int i = std::max(start, first(j)); i < j; ++i) {
                            const value_type  u  = U[ptr[j + 1] - j + i];
                            const value_type *zi = &z[i * w];
                            for(int r = 0; r < w; ++r) zj[r] -= zi[r] * u;
                        }
                    }

                    // z' = z' * L^-1
                    for(int j = n - 1; j >= 0; --j) {
                        value_type *zj = &z[j * w];
                        for(int r = 0; r < w; ++r) zj[r] = zj[r] * D[j];
                        for(int i = first(j); i < j; ++i) {
                            const value_type l   = L[ptr[j + 1] - j + i];
                            value_type      *zi = &z[i * w];
                            for(int r = 0; r < w; ++r) zi[r] -= zj[r] * l;
                        }
                    }

                    for(int r = 0; r < k; ++r) {
                        value_type *row = &inv[static_cast<size_t>(perm[pos[g + r]] - beg) * n];
                        for(int j = 0; j < n; ++j) row[perm[j]] = z[j * w + r];
                    }
                }
            }

            return inv;
        }

        /// Dot product of a row of values and a vector.
        static rhs_type dot(int m, const value_type *l, const rhs_type *v) {
            return dot(m, l, v, vectorizable());
        }

        size_t bytes() const {
            return
                backend::bytes(perm) +
                backend::bytes(ptr) +
                backend::bytes(L) +
                backend::bytes(U) +
                backend::bytes(D);
        }
    protected:
        // Also used by multi_skyline_lu.
        int n;
        std::vector<int> perm;
        std::vector<int> ptr;
        std::vector<value_type> L;
        std::vector<value_type> U;
        std::vector<value_type> D;

    private:
        mutable std::vector<rhs_type> y;

        typedef std::integral_constant<bool,
                std::is_floating_point<value_type>::value> vectorizable;

        static rhs_type dot(int m, const value_type *l, const rhs_type *v, std::true_type) {
            rhs_type s = 0;
#if defined(_OPENMP) && _OPENMP >= 201307
#pragma omp simd reduction(+:s)
#endif
            for(int i = 0; i < m; ++i) s += l[i] * v[i];
            return s;
        }

        static rhs_type dot(int m, const value_type *l, const rhs_type *v, std::false_type) {
            rhs_type s = math::zero<rhs_type>();
            for(int i = 0; i < m; ++i) s += l[i] * v[i];
            return s;
        }

        // Size of the diagonal blocks, and of the tiles the blocks are
        // updated with.
        static const int block = 32;
        static const int nr = 4;
        static const int nc = 2;

        // The first nonzero in the i-th row of L and in the i-th column of U.
        int first(int i) const {
            return i - ptr[i + 1] + ptr[i];
        }

        // Row i of L and column i of U, addressed by the global index.
        value_type* row(int i) { return L.data() + (ptr[i + 1] - i); }
        value_type* col(int i) { return U.data() + (ptr[i + 1] - i); }

        // s[r][c] += sum(l[r][j] * u[c][j], beg <= j < end)
        static void tile(int beg, int end,
                value_type const * const *l, value_type const * const *u,
                value_type (&s)[nr][nc], std::true_type)
        {
            const value_type *l0 = l[0], *l1 = l[1], *l2 = l[2], *l3 = l[3];
            const value_type *u0 = u[0], *u1 = u[1];

            value_type s00 = 0, s10 = 0, s20 = 0, s30 = 0;
            value_type s01 = 0, s11 = 0, s21 = 0, s31 = 0;

#if defined(_OPENMP) && _OPENMP >= 201307
#pragma omp simd reduction(+:s00,s10,s20,s30,s01,s11,s21,s31)
#endif
            for(int j = beg; j < end; ++j) {
                s00 += l0[j] * u0[j]; s01 += l0[j] * u1[j];
                s10 += l1[j] * u0[j]; s11 += l1[j] * u1[j];
                s20 += l2[j] * u0[j]; s21 += l2[j] * u1[j];
                s30 += l3[j] * u0[j]; s31 += l3[j] * u1[j];
            }

            s[0][0] += s00; s[1][0] += s10; s[2][0] += s20; s[3][0] += s30;
            s[0][1] += s01; s[1][1] += s11; s[2][1] += s21; s[3][1] += s31;
        }

        static void tile(int beg, int end,
                value_type const * const *l, value_type const * const *u,
                value_type (&s)[nr][nc], std::false_type)
        {
            for(int r = 0; r < nr; ++r) {
                for(int c = 0; c < nc; ++c) {
                    value_type t = math::zero<value_type>();
                    for(int j = beg; j < end; ++j) t += l[r][j] * u[c][j];
                    s[r][c] += t;
                }
            }
        }

        // s[r][c] = sum(L(r0+r, j) * U(j, c0+c), j < end)
        // The sums are only valid for the entries inside of the skyline.
        void product(int r0, int r1, int c0, int c1, int end, value_type (&s)[nr][nc]) {
            const value_type *l[nr], *u[nc];
            int fr[nr], fc[nc], beg = 0;

            // An incomplete tile repeats its last row or column.
            for(int r = 0; r < nr; ++r) {
                const int i = std::min(r0 + r, r1 - 1);
                l[r] = row(i); fr[r] = first(i);
                beg = std::max(beg, fr[r]);
            }

            for(int c = 0; c < nc; ++c) {
                const int i = std::min(c0 + c, c1 - 1);
                u[c] = col(i); fc[c] = first(i);
                beg = std::max(beg, fc[c]);
            }

            beg = std::min(beg, end);

            // The part where not all of the rows and columns are present.
            for(int r = 0; r < nr; ++r) {
                for(int c = 0; c < nc; ++c) {
                    value_type t = math::zero<value_type>();
                    for(int j = std::max(fr[r], fc[c]); j < beg; ++j)
                        t += l[r][j] * u[c][j];
                    s[r][c] = t;
                }
            }

            tile(beg, end, l, u, s, vectorizable());
        }

        // Compute the rows [0, k) of the columns [c0, c1) of U.
        void solve_columns(int k, int c0, int c1) {
            int beg = k;
            for(int c = c0; c < c1; ++c) beg = std::min(beg, first(c));

            value_type s[nr][nc];
            for(int r0 = beg; r0 < k; r0 += nr) {
                const int r1 = std::min(r0 + nr, k);
                product(r0, r1, c0, c1, r0, s);

                for(int c = c0; c < c1; ++c) {
                    value_type *u = col(c);
                    for(int r = std::max(r0, first(c)); r < r1; ++r) {
                        const value_type *l = row(r);
                        value_type sum = u[r] - s[r - r0][c - c0];
                        for(int j = std::max(r0, std::max(first(r), first(c))); j < r; ++j)
                            sum -= l[j] * u[j];
                        u[r] = D[r] * sum;
                    }
                }
            }
        }

        // Compute the columns [0, k) of the rows [r0, r1) of L.
        void solve_rows(int k, int r0, int r1) {
            int beg = k;
            for(int r = r0; r < r1; ++r) beg = std::min(beg, first(r));

            value_type s[nr][nc];
            for(int c0 = beg; c0 < k; c0 += nc) {
                const int c1 = std::min(c0 + nc, k);
                product(r0, r1, c0, c1, c0, s);

                for(int r = r0; r < r1; ++r) {
                    value_type *l = row(r);
                    for(int c = std::max(c0, first(r)); c < c1; ++c) {
                        const value_type *u = col(c);
                        value_type sum = l[c] - s[r - r0][c - c0];
                        for(int j = std::max(c0, std::max(first(r), first(c))); j < c; ++j)
                            sum -= l[j] * u[j];
                        l[c] = sum;
                    }
                }
            }
        }

        // Contribution of the already computed part of the factorization to the
        // rows [r0, r1) of the dense diagonal block [k0, k1).
        void update_diagonal(int k0, int k1, int r0, int r1, value_type *d) {
            value_type s[nr][nc];
            for(int c0 = k0; c0 < k1; c0 += nc) {
                const int c1 = std::min(c0 + nc, k1);
                product(r0, r1, c0, c1, k0, s);

                for(int r = r0; r < r1; ++r)
                    for(int c = c0; c < c1; ++c)
                        d[(r - k0) * (k1 - k0) + c - k0] = s[r - r0][c - c0];
            }
        }

        // Splits a sequence of tasks between the processes of the team.
        template <class Team>
        struct shared_work {
            const Team &team;
            std::vector<int>    size, first, count, displ;
            std::vector<double> cost;
            std::vector<value_type> buf;
            bool active;

            shared_work(const Team &team)
                : team(team), first(team.size() + 1), count(team.size()), displ(team.size()), active(false) {}

            void start(int n) {
                size.assign(n, 0);
                cost.assign(n, 0);
            }

            void add(int i, int values, double multiplications) {
                size[i] = values;
                cost[i] = multiplications;
            }

            // Contiguous chunks with about the same cost. The split only
            // depends on the matrix structure, and is the same everywhere.
            void split() {
                const int n = static_cast<int>(size.size()), np = team.size();
                const int m = math::static_rows<value_type>::value;

                const double total = std::accumulate(cost.begin(), cost.end(), 0.0);

                // It is faster to repeat a small amount of work than to
                // exchange the results.
                active = np > 1 && total * m * m * m > 1e5;

                if (!active) {
                    std::fill(first.begin(), first.end(), n);
                    std::fill(first.begin(), first.begin() + team.rank() + 1, 0);
                    return;
                }

                double sum = 0;
                first[0] = 0;
                for(int p = 1, i = 0; p <= np; ++p) {
                    // A task goes to the process that owns its middle.
                    while(i < n && (p == np || (sum + 0.5 * cost[i]) * np < p * total)) sum += cost[i++];
                    first[p] = i;
                }
            }

            int begin() const { return first[team.rank()]; }
            int end()   const { return first[team.rank() + 1]; }

            // data(i) points at the values computed by the i-th task.
            template <class Data>
            void exchange(Data data) {
                if (!active) return;

                int sum = 0;
                for(int p = 0; p < team.size(); ++p) {
                    displ[p] = sum;
                    for(int i = first[p]; i < first[p + 1]; ++i) sum += size[i];
                    count[p] = sum - displ[p];
                }
                buf.resize(sum);

                value_type *b = buf.data() + displ[team.rank()];
                for(int i = begin(); i < end(); ++i) b = std::copy_n(data(i), size[i], b);

                team.gather(buf.data(), count, displ);

                b = buf.data();
                for(int i = 0; i < static_cast<int>(size.size()); b += size[i++])
                    if (i < begin() || i >= end()) std::copy_n(b, size[i], data(i));
            }
        };

        // Factorize the diagonal block [k0, k1).
        void factorize_diagonal(int k0, int k1) {
            for(int k = k0; k < k1; ++k) {
                value_type *l = row(k);
                value_type *u = col(k);

                const int beg = std::max(k0, first(k));

                for(int i = beg; i < k; ++i) {
                    const value_type *li = row(i);
                    const value_type *ui = col(i);

                    value_type su = u[i];
                    value_type sl = l[i];

                    for(int j = std::max(beg, first(i)); j < i; ++j) {
                        su -= li[j] * u[j];
                        sl -= l[j] * ui[j];
                    }

                    u[i] = D[i] * su;
                    l[i] = sl;
                }

                value_type sum = D[k];
                for(int j = beg; j < k; ++j) sum -= l[j] * u[j];

                precondition(!math::is_zero(sum),
                        "Zero sum in skyline_lu factorization");

                D[k] = math::inverse(sum);
            }
        }

        /*
         * Perform an in-place LU factorization of a skyline matrix by Crout's
         * algorithm. The diagonal of U contains the 1's, D holds the inverted
         * diagonal of L.
         *
         * This is a left-looking blocked version. For each of the diagonal
         * blocks K the already computed part of the factorization is used to
         *   1. solve for the columns K of U and for the rows K of L (the
         *      columns and the rows are independent of each other),
         *   2. update the diagonal block, and
         *   3. factorize the diagonal block.
         * The dot products are computed for several rows and columns at once,
         * so that each element loaded from memory is used more than once.
         *
         * When there are several processes, those share the first two steps,
         * and exchange the results after each step.
         */
        template <class Team>
        void factorize(const Team &team) {
#ifdef _OPENMP
            const size_t m = math::static_rows<value_type>::value;
            const bool parallel = L.size() * m * m * m > 100000;
#endif
            shared_work<Team> work(team);
            std::vector<value_type> diag;

            for(int k0 = 0; k0 < n; k0 += block) {
                const int k1 = std::min(k0 + block, n);
                const int nu = (k1 - k0 + nc - 1) / nc;
                const int nl = (k1 - k0 + nr - 1) / nr;

                // Values to compute at the first step and the cost of those.
                work.start(nu + nl);
                for(int i = 0; i < nu + nl; ++i) {
                    const int w = i < nu ? nc : nr;
                    const int beg = k0 + (i < nu ? i : i - nu) * w;
                    const int end = std::min(beg + w, k1);

                    double cost = 0;
                    for(int k = beg; k < end; ++k) {
                        const double len = std::max(0, k0 - first(k));
                        cost += len * len;
                    }
                    work.add(i, ptr[end] - ptr[beg], cost);
                }
                work.split();

#pragma omp parallel for schedule(dynamic, 1) if (parallel)
                for(int i = work.begin(); i < work.end(); ++i) {
                    if (i < nu) {
                        const int c = k0 + i * nc;
                        solve_columns(k0, c, std::min(c + nc, k1));
                    } else {
                        const int r = k0 + (i - nu) * nr;
                        solve_rows(k0, r, std::min(r + nr, k1));
                    }
                }

                // The rows of L and the columns of U are stored contiguously.
                work.exchange([&](int i) {
                        return i < nu
                            ? U.data() + ptr[k0 + i * nc]
                            : L.data() + ptr[k0 + (i - nu) * nr];
                        });

                // The diagonal block is updated row by row in a dense storage.
                const int kb = k1 - k0;
                diag.assign(kb * kb, math::zero<value_type>());

                work.start(nl);
                for(int i = 0; i < nl; ++i) {
                    const int beg = k0 + i * nr, end = std::min(beg + nr, k1);

                    double cost = 0;
                    for(int k = beg; k < end; ++k)
                        cost += 2.0 * kb * std::max(0, k0 - first(k));
                    work.add(i, (end - beg) * kb, cost);
                }
                work.split();

#pragma omp parallel for schedule(dynamic, 1) if (parallel)
                for(int i = work.begin(); i < work.end(); ++i) {
                    const int r = k0 + i * nr;
                    update_diagonal(k0, k1, r, std::min(r + nr, k1), diag.data());
                }

                work.exchange([&](int i) { return diag.data() + i * nr * kb; });

                for(int r = k0; r < k1; ++r) {
                    const value_type *s = &diag[(r - k0) * kb];
                    D[r] -= s[r - k0];
                    for(int c = std::max(k0, first(r)); c < r; ++c) row(r)[c] -= s[c - k0];
                    for(int c = r + 1; c < k1; ++c)
                        if (r >= first(c)) col(c)[r] -= s[c - k0];
                }

                factorize_diagonal(k0, k1);
            }
        }
};

} // namespace solver
} // namespace amgcl


#endif
