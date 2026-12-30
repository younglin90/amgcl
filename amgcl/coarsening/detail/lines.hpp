#ifndef AMGCL_COARSENING_DETAIL_LINES_HPP
#define AMGCL_COARSENING_DETAIL_LINES_HPP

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
 * \file   amgcl/coarsening/detail/lines.hpp
 * \brief  Lines of strongly connected variables in anisotropic matrices.
 */

#include <vector>
#include <algorithm>
#include <cstddef>

#include <amgcl/util.hpp>
#include <amgcl/backend/interface.hpp>
#include <amgcl/coarsening/detail/strength.hpp>
#include <amgcl/value_type/interface.hpp>

#ifdef _OPENMP
#  include <omp.h>
#endif

namespace amgcl {
namespace coarsening {
namespace detail {

/// Lines of strongly connected variables.
/**
 * The line k consists of the variables idx[ptr[k]], ..., idx[ptr[k+1]-1], and
 * each variable belongs to a single line at most. Lines have at least two
 * variables. A line goes from i to j when
 *  - the connection is among the two strongest ones for both i and j, and
 *  - it is at least strength times stronger than any other connection of i or j,
 *    except for the second connection of the line.
 *
 * The strength of the connection in the row i is -a_ij (or the trace of the
 * block), so the positive off-diagonal elements are not considered. The lines
 * follow the direction normal to the wall in a mesh with flat cells, and there
 * are no lines where the cells are nearly isotropic.
 *
 * This is close to how the lines are found in
 *  - T. Okusanya, D. L. Darmofal, J. Peraire, Algebraic multigrid for stabilized
 *    finite element discretizations of the Navier-Stokes equations, Comput.
 *    Methods Appl. Mech. Engrg. 193 (2004), and
 *  - the algebraic linelet preconditioners for incompressible flow, J. Comput.
 *    Phys. 514 (2024) 113237.
 * Here each connection is decided on independently, so the lines do not depend
 * on the order the variables are visited in, or on the number of threads.
 */
struct matrix_lines {
    std::vector<ptrdiff_t> ptr;
    std::vector<ptrdiff_t> idx;

    /// Strength of the connection between idx[i] and idx[i+1].
    std::vector<float> link;

    /// Strength of the strongest connection of idx[i] outside of the line.
    std::vector<float> side;

    /// Variables next to the first and to the last variable of each line.
    /**
     * The connection with those is strong for the end of the line only, for
     * example when the coefficient jumps to a larger value. Equal to -1 if there
     * is no such variable. outer_link is the strength of the connection.
     */
    std::vector<ptrdiff_t> outer;
    std::vector<float>     outer_link;

    size_t count() const { return ptr.size() - 1; }

    /// Finds the lines in the matrix with sorted rows.
    /**
     * The matrix may have columns with numbers above the number of rows (those
     * are the variables of the other processes). The lines never go there.
     */
    template <class Matrix>
    matrix_lines(const Matrix &A, float strength) : ptr(1, 0) {
        const ptrdiff_t n = backend::rows(A);

        std::vector<neighbors> node(n);

#pragma omp parallel for
        for(ptrdiff_t i = 0; i < n; ++i) node[i].find(A, i, strength);

        // Only leave the connections that are accepted from the both sides.
        std::vector<ptrdiff_t> next(2 * n);
        ptrdiff_t covered = 0;

#pragma omp parallel for reduction(+:covered)
        for(ptrdiff_t i = 0; i < n; ++i) {
            ptrdiff_t *nxt = &next[2 * i];
            nxt[0] = nxt[1] = -1;

            for(int k = 0, m = 0; k < node[i].strong; ++k) {
                const ptrdiff_t j = node[i].col[k];
                if (j < n && node[j].follows(i)) nxt[m++] = j;
            }

            if (nxt[0] >= 0) ++covered;
        }

        if (!covered) return;

        std::vector<char> done(n, 0);

#ifdef _OPENMP
        const int nt = omp_get_max_threads();
#else
        const int nt = 1;
#endif
        std::vector<part> parts(nt);

#pragma omp parallel num_threads(nt)
        {
#ifdef _OPENMP
            part &p = parts[omp_get_thread_num()];
#else
            part &p = parts[0];
#endif

            // Each of the lines is found from the both ends, and is stored by
            // the one with the strongest connection.
#pragma omp for schedule(static)
            for(ptrdiff_t i = 0; i < n; ++i) {
                if (next[2*i] < 0 || next[2*i+1] >= 0) continue;

                const size_t beg = p.idx.size();
                p.walk(next, i);

                const ptrdiff_t e = p.idx.back();
                const float wi = node[i].strength(p.idx[beg + 1]);
                const float we = node[e].strength(p.idx[p.idx.size() - 2]);

                if (wi > we || (wi == we && i < e)) {
                    p.close(node, beg, done);
                } else {
                    p.idx.resize(beg);
                }
            }
        }

        ptrdiff_t total = 0;
        for(const part &p : parts) total += p.idx.size();

        if (total < covered) {
            // The rest are the closed lines. Cut those.
            part &p = parts.back();
            for(ptrdiff_t i = 0; i < n; ++i) {
                if (done[i] || next[2*i] < 0) continue;
                const size_t beg = p.idx.size();
                p.walk(next, i);
                p.close(node, beg, done);
            }
        }

        idx.reserve(covered);
        link.reserve(covered);
        side.reserve(covered);

        for(const part &p : parts) {
            const ptrdiff_t shift = idx.size();
            idx.insert(idx.end(), p.idx.begin(), p.idx.end());
            link.insert(link.end(), p.link.begin(), p.link.end());
            side.insert(side.end(), p.side.begin(), p.side.end());
            outer.insert(outer.end(), p.outer.begin(), p.outer.end());
            outer_link.insert(outer_link.end(), p.outer_link.begin(), p.outer_link.end());
            for(ptrdiff_t e : p.ptr) ptr.push_back(shift + e);
        }
    }

    private:
        // Two strongest connections of a variable.
        struct neighbors {
            ptrdiff_t col[2];
            float     val[2];
            float     third;  // the strongest one of the rest
            int       strong; // number of the connections suitable for a line

            template <class Matrix>
            void find(const Matrix &A, ptrdiff_t i, float strength) {
                typedef typename std::decay<decltype(signed_value(
                            std::declval<typename backend::value_type<Matrix>::type>()
                            ))>::type scalar;

                col[0] = col[1] = -1;
                val[0] = val[1] = third = 0;

                const ptrdiff_t d = find_element(A, i, i);
                const scalar sign = (d >= 0 && signed_value(A.val[d]) < 0) ? 1 : -1;

                for(ptrdiff_t j = A.ptr[i], e = A.ptr[i+1]; j < e; ++j) {
                    if (j == d) continue;

                    const float v = static_cast<float>(sign * signed_value(A.val[j]));
                    if (!(v > third)) continue;

                    if (v > val[0]) {
                        third  = val[1];
                        val[1] = val[0]; col[1] = col[0];
                        val[0] = v;      col[0] = A.col[j];
                    } else if (v > val[1]) {
                        third  = val[1];
                        val[1] = v;      col[1] = A.col[j];
                    } else {
                        third  = v;
                    }
                }

                strong = 0;
                while(strong < 2 && val[strong] > 0 && val[strong] >= strength * third) ++strong;

                // The second connection counts as the outer one if it is weak.
                if (strong == 1) {
                    if (val[0] < strength * val[1]) strong = 0;
                }
            }

            bool follows(ptrdiff_t j) const {
                for(int k = 0; k < strong; ++k) if (col[k] == j) return true;
                return false;
            }

            float strength(ptrdiff_t j) const {
                return col[0] == j ? val[0] : col[1] == j ? val[1] : 0;
            }
        };

        // Lines found by one of the threads.
        struct part {
            std::vector<ptrdiff_t> idx, ptr, outer;
            std::vector<float> link, side, outer_link;

            // Follows the line starting from the variable i.
            void walk(const std::vector<ptrdiff_t> &next, ptrdiff_t i) {
                for(ptrdiff_t prev = -1, c = i;;) {
                    idx.push_back(c);
                    const ptrdiff_t *nxt = &next[2 * c];
                    const ptrdiff_t  to  = (nxt[0] != prev) ? nxt[0] : nxt[1];
                    if (to < 0 || to == i) break;
                    prev = c;
                    c    = to;
                }
            }

            // Saves the line starting at the position beg.
            void close(const std::vector<neighbors> &node, size_t beg, std::vector<char> &done) {
                const size_t end = idx.size();
                for(size_t k = beg; k < end; ++k) {
                    const ptrdiff_t  i = idx[k];
                    const neighbors &a = node[i];
                    float out = a.third;

                    for(int m = 0; m < 2; ++m) {
                        const bool inside = a.col[m] >= 0 && (
                                (k > beg     && a.col[m] == idx[k-1]) ||
                                (k + 1 < end && a.col[m] == idx[k+1]));
                        if (!inside) out = std::max(out, a.val[m]);
                    }

                    side.push_back(out);
                    link.push_back(k + 1 < end
                            ? (a.strength(idx[k+1]) + node[idx[k+1]].strength(i)) / 2
                            : 0.0f);
                    done[i] = 1;
                }
                ptr.push_back(end);

                add_outer(node[idx[beg]],     idx[beg + 1]);
                add_outer(node[idx[end - 1]], idx[end - 2]);
            }

            void add_outer(const neighbors &a, ptrdiff_t inner) {
                ptrdiff_t c = -1;
                float     v = 0;
                for(int m = a.strong; m-- > 0; )
                    if (a.col[m] != inner) { c = a.col[m]; v = a.val[m]; }
                outer.push_back(c);
                outer_link.push_back(v);
            }
        };
};

} // namespace detail
} // namespace coarsening
} // namespace amgcl

#endif
