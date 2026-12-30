#ifndef AMGCL_BACKEND_BUILTIN_MULTI_HPP
#define AMGCL_BACKEND_BUILTIN_MULTI_HPP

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
 * \file   amgcl/backend/builtin_multi.hpp
 * \brief  Builtin backend for several right-hand sides.
 */

#include <memory>
#include <string>
#include <type_traits>
#include <vector>

#include <amgcl/backend/builtin.hpp>
#include <amgcl/solver/skyline_lu.hpp>
#include <amgcl/value_type/interface.hpp>
#include <amgcl/value_type/static_matrix.hpp>

namespace amgcl {
namespace solver {

/// Direct solver for K right-hand sides.
template <class T, int K>
class multi_skyline_lu : public skyline_lu<T> {
    typedef skyline_lu<T> Base;

    public:
        typedef typename Base::params   params;
        typedef static_matrix<T, 1, K>  rhs_type;

        template <class Matrix>
        multi_skyline_lu(const Matrix &A, const params &prm = params())
            : Base(A, prm), y(backend::rows(A)) {}

        template <class Matrix, class Team>
        multi_skyline_lu(const Matrix &A, const params &prm, const Team &team)
            : Base(A, prm, team), y(backend::rows(A)) {}

        /// Same as in the base class, but the factors are only read once.
        template <class Vec1, class Vec2>
        void operator()(const Vec1 &rhs, Vec2 &x) const {
            const int n = this->n;

            for(int i = 0; i < n; ++i) {
                const int k = this->ptr[i], m = this->ptr[i+1] - k;
                const T        *l = this->L.data() + k;
                const rhs_type *z = y.data() + i - m;

                rhs_type s;
                s = rhs[this->perm[i]];
                for(int j = 0; j < m; ++j) subtract(s, l[j], z[j]);

                y[i] = this->D[i] * s;
            }

            for(int j = n - 1; j >= 0; --j) {
                const int k = this->ptr[j], m = this->ptr[j+1] - k;

                const rhs_type yj = y[j];
                const T       *u  = this->U.data() + k;
                rhs_type      *z  = y.data() + j - m;

                for(int i = 0; i < m; ++i) subtract(z[i], u[i], yj);
            }

            for(int i = 0; i < n; ++i) x[this->perm[i]] = y[i];
        }

        /// Dot product of a row of values and each of the right-hand sides.
        static rhs_type dot(int m, const T *l, const rhs_type *v) {
            rhs_type s = math::zero<rhs_type>();
            for(int i = 0; i < m; ++i) subtract(s, -l[i], v[i]);
            return s;
        }

        size_t bytes() const {
            return Base::bytes() + y.size() * sizeof(rhs_type);
        }

    private:
        mutable std::vector<rhs_type> y;

        static void subtract(rhs_type &s, T a, const rhs_type &v) {
#if defined(_OPENMP) && _OPENMP >= 201307
#pragma omp simd
#endif
            for(int k = 0; k < K; ++k) s.buf[k] -= a * v.buf[k];
        }
};

} // namespace solver

namespace backend {

/// Builtin backend for solving with K right-hand sides at once.
/**
 * The matrices are the same as in the builtin backend. An element of a vector
 * holds the values for each of the right-hand sides, so a matrix is only read
 * once for all of them, and the products are vectorized over the right-hand
 * sides. The hierarchy is the same as well, so that the preconditioner does with
 * each of the right-hand sides exactly what it would do with the builtin backend.
 *
 * The operations with K = 4 or K = 8 are vectorized best.
 */
template <typename ValueType, int K, typename ColumnType = ptrdiff_t, typename PointerType = ColumnType>
struct builtin_multi : public builtin<ValueType, ColumnType, PointerType> {
    static_assert(K > 1, "Use the builtin backend for a single right-hand side");
    static_assert(math::static_rows<ValueType>::value == 1, "Block values are not supported");

    typedef builtin<ValueType, ColumnType, PointerType> Base;
    typedef typename Base::matrix matrix;
    typedef typename Base::params params;

    /// Number of the right-hand sides.
    static const int width = K;

    typedef static_matrix<ValueType, 1, K>         rhs_type;
    typedef numa_vector<rhs_type>                  vector;
    typedef solver::multi_skyline_lu<ValueType, K> direct_solver;

    static std::string name() { return "builtin_multi"; }

    static std::shared_ptr<vector> create_vector(size_t size, const params&) {
        return std::make_shared<vector>(size);
    }

    static std::shared_ptr<direct_solver> create_solver(std::shared_ptr<matrix> A, const params&) {
        return std::make_shared<direct_solver>(*A);
    }
};

template <typename T, int K, typename C, typename P>
struct rhs_of< builtin_multi<T, K, C, P> > {
    typedef static_matrix<T, 1, K> type;
};

template <typename T1, typename T2, int K, typename C, typename P>
struct backends_compatible< builtin_multi<T1, K, C, P>, builtin_multi<T2, K, C, P> > : std::true_type {};

} // namespace backend
} // namespace amgcl

#endif
