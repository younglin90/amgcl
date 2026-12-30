#ifndef AMGCL_DETAIL_PRESSURE_ROWS_HPP
#define AMGCL_DETAIL_PRESSURE_ROWS_HPP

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
 * \file   amgcl/detail/pressure_rows.hpp
 * \brief  Rows of the pressure equation for the preconditioners of the CPR type.
 */

#include <algorithm>
#include <memory>
#include <type_traits>
#include <utility>
#include <vector>

#include <amgcl/backend/builtin.hpp>
#include <amgcl/value_type/interface.hpp>

namespace amgcl {
namespace detail {

/// Computes the product of the scalar matrix W and the scalar matrix K.
/** The columns are sorted, and the zeros are kept, so that the pattern of the
 * result only depends on the patterns of W and K. */
template <class MatrixP, class Matrix>
typename std::enable_if<
    math::static_rows<typename Matrix::value_type>::value == 1,
    std::shared_ptr<MatrixP> >::type
pressure_rows(const MatrixP &W, const Matrix &K) {
    typedef typename MatrixP::value_type V;

    const ptrdiff_t np = W.nrows;

    auto Kp = std::make_shared<MatrixP>();
    Kp->set_size(np, K.ncols, true);

#pragma omp parallel
    {
        std::vector<ptrdiff_t> marker(K.ncols, -1);

#pragma omp for
        for(ptrdiff_t i = 0; i < np; ++i) {
            ptrdiff_t width = 0;
            for(ptrdiff_t j = W.ptr[i], e = W.ptr[i+1]; j < e; ++j)
                for(ptrdiff_t k = K.ptr[W.col[j]], h = K.ptr[W.col[j]+1]; k < h; ++k)
                    if (marker[K.col[k]] != i) {
                        marker[K.col[k]] = i;
                        ++width;
                    }
            Kp->ptr[i+1] = width;
        }

#pragma omp single
        Kp->set_nonzeros(Kp->scan_row_sizes());

        std::fill(marker.begin(), marker.end(), -1);
        std::vector< std::pair<ptrdiff_t, V> > row;

#pragma omp for
        for(ptrdiff_t i = 0; i < np; ++i) {
            row.clear();

            // Positions in the row are only valid for the columns that are there.
            for(ptrdiff_t j = W.ptr[i], e = W.ptr[i+1]; j < e; ++j) {
                for(ptrdiff_t k = K.ptr[W.col[j]], h = K.ptr[W.col[j]+1]; k < h; ++k) {
                    const ptrdiff_t c = K.col[k];
                    const V         v = static_cast<V>(W.val[j] * K.val[k]);
                    const ptrdiff_t p = marker[c];

                    if (p >= 0 && p < static_cast<ptrdiff_t>(row.size()) && row[p].first == c) {
                        row[p].second += v;
                    } else {
                        marker[c] = row.size();
                        row.push_back(std::make_pair(c, v));
                    }
                }
            }

            std::sort(row.begin(), row.end(),
                    [](const std::pair<ptrdiff_t, V> &a, const std::pair<ptrdiff_t, V> &b) {
                        return a.first < b.first; });

            ptrdiff_t head = Kp->ptr[i];
            for(const auto &r : row) {
                Kp->col[head] = r.first;
                Kp->val[head] = r.second;
                ++head;
            }
        }
    }

    return Kp;
}

/// Computes the product of the scalar matrix W and the block matrix K.
/** The result is a scalar matrix. The nonzeros in the row i of W belong to the
 * unknowns of the cell i, as in the transfer operators of CPR. */
template <class MatrixP, class Matrix>
typename std::enable_if<
    (math::static_rows<typename Matrix::value_type>::value > 1),
    std::shared_ptr<MatrixP> >::type
pressure_rows(const MatrixP &W, const Matrix &K) {
    typedef typename MatrixP::value_type V;

    const int       B  = math::static_rows<typename Matrix::value_type>::value;
    const ptrdiff_t np = W.nrows;

    auto Kp = std::make_shared<MatrixP>();
    Kp->set_size(np, K.ncols * B);
    Kp->ptr[0] = 0;
    for(ptrdiff_t i = 0; i < np; ++i) Kp->ptr[i+1] = K.ptr[i+1] * B;
    Kp->set_nonzeros(Kp->ptr[np]);

#pragma omp parallel for
    for(ptrdiff_t i = 0; i < np; ++i) {
        const auto *w = W.val + W.ptr[i];

        for(ptrdiff_t j = K.ptr[i], e = K.ptr[i+1]; j < e; ++j) {
            for(int l = 0; l < B; ++l) {
                V v = math::zero<V>();
                for(int k = 0; k < B; ++k) v += static_cast<V>(w[k] * K.val[j](k, l));

                Kp->col[j * B + l] = static_cast<ptrdiff_t>(K.col[j]) * B + l;
                Kp->val[j * B + l] = v;
            }
        }
    }

    return Kp;
}

} // namespace detail
} // namespace amgcl

#endif
