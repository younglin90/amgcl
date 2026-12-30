#ifndef AMGCL_DETAIL_SPGEMM_REPLAY_HPP
#define AMGCL_DETAIL_SPGEMM_REPLAY_HPP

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
 * \file   amgcl/detail/spgemm_replay.hpp
 * \brief  Numeric sparse matrix product with the saved positions of the terms.
 */

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include <amgcl/backend/interface.hpp>
#include <amgcl/value_type/interface.hpp>

namespace amgcl {
namespace backend {

/// Hash of the sparsity pattern of the rows [beg, end) of a matrix.
/** Depends on the order of the nonzeros. */
template <class Matrix>
std::uint64_t rows_hash(const Matrix &A, ptrdiff_t beg, ptrdiff_t end) {
    // The terms are independent, so that the loops may be vectorized.
    struct term {
        static std::uint64_t get(std::uint64_t v, std::uint64_t i) {
            v = (v ^ (i * UINT64_C(0x9e3779b97f4a7c15))) * UINT64_C(0xbf58476d1ce4e5b9);
            return (v ^ (v >> 32)) * UINT64_C(0x94d049bb133111eb);
        }
    };

    const ptrdiff_t p = A.ptr[beg], n = A.ptr[end] - p;
    std::uint64_t h = 0, g = 0;

    for(ptrdiff_t i = beg; i < end; ++i)
        h += term::get(static_cast<std::uint64_t>(A.ptr[i+1] - p), static_cast<std::uint64_t>(i + 1));

    const auto *col = A.col + p;
    for(ptrdiff_t j = 0; j < n; ++j)
        g += term::get(static_cast<std::uint64_t>(col[j]), static_cast<std::uint64_t>(j + 1));

    h ^= g >> 29;
    return h * UINT64_C(0xff51afd7ed558ccd) + g;
}

/// Computes the values of C = A * B many times for the same sparsity patterns.
/**
 * The position in the row of C is saved for each of the products a_ij * b_jk.
 * After that there is no need to look for the columns, or to load those of B
 * and of C. This takes one byte per product for the rows of C that are not
 * longer than 256, and two bytes otherwise.
 *
 * The terms are added in the same order as in spgemm_numeric(), so the result
 * is the same as well.
 */
class spgemm_replay {
    public:
        spgemm_replay() : m_rows(0), m_bytes(0), b_hash(0) {}

        /// The positions are known.
        explicit operator bool() const { return static_cast<bool>(pos); }

        size_t bytes() const {
            return pos ? m_bytes + chunks.size() * sizeof(chunk) : 0;
        }

        void clear() {
            pos.reset();
            chunks.clear();
            m_bytes = 0;
        }

        /// Computes the values of C and saves the positions.
        /**
         * C already has the sparsity pattern of the product. Returns false when
         * that is not so, and the values of C are not usable then. When the
         * positions would take more than max_bytes, those are not saved, and
         * the values are not computed.
         */
        template <class AMatrix, class BMatrix, class CMatrix>
        bool record(const AMatrix &A, const BMatrix &B, CMatrix &C, size_t max_bytes) {
            clear();
            if (!compatible(A, B, C)) return false;

            const ptrdiff_t n = A.nrows;
            const ptrdiff_t m = (n + chunk_rows - 1) / chunk_rows;
            std::vector<chunk> ch(m);

            int too_wide = 0;
#pragma omp parallel for schedule(static) reduction(+:too_wide)
            for(ptrdiff_t c = 0; c < m; ++c) {
                const ptrdiff_t beg = c * chunk_rows, end = std::min(n, beg + chunk_rows);
                ptrdiff_t width = 0, terms = 0;
                for(ptrdiff_t i = beg; i < end; ++i)
                    width = std::max<ptrdiff_t>(width, C.ptr[i+1] - C.ptr[i]);
                for(ptrdiff_t j = A.ptr[beg], e = A.ptr[end]; j < e; ++j)
                    terms += B.ptr[A.col[j]+1] - B.ptr[A.col[j]];

                ch[c].wide = width > 256;
                ch[c].beg  = (terms * (ch[c].wide ? 2 : 1) + 63) / 64 * 64;
                ch[c].hash = rows_hash(A, beg, end);
                if (width > 65536) too_wide = 1;
            }

            size_t total = 0;
            for(auto &c : ch) {
                const size_t s = c.beg;
                c.beg = total;
                total += s;
            }
            if (too_wide || total > max_bytes) return false;

            // Is touched for the first time by the threads that will read it.
            std::unique_ptr<std::uint16_t[]> buf(new std::uint16_t[total / 2 + 1]);

            int mismatch = 0;
#pragma omp parallel reduction(+:mismatch)
            {
                std::vector<ptrdiff_t> marker(B.ncols, -1);

#pragma omp for schedule(static)
                for(ptrdiff_t c = 0; c < m; ++c) {
                    if (mismatch) continue;
                    const ptrdiff_t beg = c * chunk_rows, end = std::min(n, beg + chunk_rows);
                    std::uint16_t *p = buf.get() + ch[c].beg / 2;
                    const bool ok = ch[c].wide
                        ? find(A, B, C, beg, end, marker, p)
                        : find(A, B, C, beg, end, marker, reinterpret_cast<std::uint8_t*>(p));
                    if (!ok) mismatch = 1;
                }
            }
            if (mismatch) return false;

            m_rows  = n;
            m_bytes = total;
            b_hash  = matrix_hash(B);
            chunks.swap(ch);
            pos.swap(buf);

            return replay(A, B, C, false);
        }

        /// Computes the values of C.
        /**
         * Returns false when the pattern of A or B has changed. The values of C
         * are not usable then. The columns of C are not used. Those of B are
         * only used to check the pattern, which is left out unless check_b is
         * set. The caller should then know that the pattern is the same.
         */
        template <class AMatrix, class BMatrix, class CMatrix>
        bool replay(const AMatrix &A, const BMatrix &B, CMatrix &C, bool check_b = true) const {
            if (!pos || !compatible(A, B, C) || static_cast<ptrdiff_t>(A.nrows) != m_rows) return false;
            if (check_b && matrix_hash(B) != b_hash) return false;

            const ptrdiff_t n = m_rows, m = chunks.size();
            int mismatch = 0;

#pragma omp parallel for schedule(static) reduction(+:mismatch)
            for(ptrdiff_t c = 0; c < m; ++c) {
                if (mismatch) continue;
                const ptrdiff_t beg = c * chunk_rows, end = std::min(n, beg + chunk_rows);

                // This goes first, since the positions are read without checks.
                if (rows_hash(A, beg, end) != chunks[c].hash) {
                    mismatch = 1;
                    continue;
                }

                const std::uint16_t *p = pos.get() + chunks[c].beg / 2;
                if (chunks[c].wide)
                    multiply(A, B, C, beg, end, p);
                else
                    multiply(A, B, C, beg, end, reinterpret_cast<const std::uint8_t*>(p));
            }

            return mismatch == 0;
        }

    private:
        static const ptrdiff_t chunk_rows = 512;

        struct chunk {
            size_t        beg;
            std::uint64_t hash;
            bool          wide;
        };

        ptrdiff_t          m_rows;
        size_t             m_bytes;
        std::uint64_t      b_hash;
        std::vector<chunk> chunks;
        std::unique_ptr<std::uint16_t[]> pos;

        template <class AMatrix, class BMatrix, class CMatrix>
        static bool compatible(const AMatrix &A, const BMatrix &B, const CMatrix &C) {
            return A.ncols == B.nrows && C.nrows == A.nrows && C.ncols == B.ncols;
        }

        template <class Matrix>
        static std::uint64_t matrix_hash(const Matrix &B) {
            const ptrdiff_t n = B.nrows, m = (n + chunk_rows - 1) / chunk_rows;
            std::uint64_t h = 0;
#pragma omp parallel for schedule(static) reduction(+:h)
            for(ptrdiff_t c = 0; c < m; ++c) {
                const std::uint64_t v = rows_hash(B, c * chunk_rows, std::min(n, (c + 1) * chunk_rows));
                h += (v ^ (v >> 31)) * UINT64_C(0xbf58476d1ce4e5b9);
            }
            return h;
        }

        template <class AMatrix, class BMatrix, class CMatrix, class Pos>
        static bool find(const AMatrix &A, const BMatrix &B, const CMatrix &C,
                ptrdiff_t beg, ptrdiff_t end, std::vector<ptrdiff_t> &marker, Pos *p)
        {
            for(ptrdiff_t i = beg; i < end; ++i) {
                const ptrdiff_t c0 = C.ptr[i], c1 = C.ptr[i+1];

                // As in spgemm_numeric(): -(j + 2) before the first term.
                for(ptrdiff_t j = c0; j < c1; ++j) marker[C.col[j]] = -(j + 2);

                ptrdiff_t found = 0;
                for(ptrdiff_t ja = A.ptr[i], ea = A.ptr[i+1]; ja < ea; ++ja) {
                    const ptrdiff_t ca = A.col[ja];
                    for(ptrdiff_t jb = B.ptr[ca], eb = B.ptr[ca+1]; jb < eb; ++jb) {
                        ptrdiff_t &k = marker[B.col[jb]];
                        if (k < -1) {
                            k = -(k + 2);
                            ++found;
                        }
                        if (k < c0 || k >= c1) return false;
                        *p++ = static_cast<Pos>(k - c0);
                    }
                }
                if (found != c1 - c0) return false;
            }
            return true;
        }

        template <class AMatrix, class BMatrix, class CMatrix, class Pos>
        static void multiply(const AMatrix &A, const BMatrix &B, CMatrix &C,
                ptrdiff_t beg, ptrdiff_t end, const Pos *p)
        {
            typedef typename backend::value_type<CMatrix>::type Val;

            for(ptrdiff_t i = beg; i < end; ++i) {
                Val *c = C.val + C.ptr[i];
                std::fill(c, C.val + C.ptr[i+1], math::zero<Val>());

                for(ptrdiff_t ja = A.ptr[i], ea = A.ptr[i+1]; ja < ea; ++ja) {
                    const ptrdiff_t ca = A.col[ja];
                    const Val       va = A.val[ja];

                    const auto *b = B.val + B.ptr[ca];
                    const ptrdiff_t w = B.ptr[ca+1] - B.ptr[ca];
                    for(ptrdiff_t k = 0; k < w; ++k) c[p[k]] += va * b[k];
                    p += w;
                }
            }
        }
};

} // namespace backend
} // namespace amgcl

#endif
