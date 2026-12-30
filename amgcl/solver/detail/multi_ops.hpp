#ifndef AMGCL_SOLVER_DETAIL_MULTI_OPS_HPP
#define AMGCL_SOLVER_DETAIL_MULTI_OPS_HPP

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
 * \file   amgcl/solver/detail/multi_ops.hpp
 * \brief  Vector operations with own coefficients for each right-hand side.
 *
 * The operations may be passed to backend::fuse() together with the ones from
 * backend::fused. Those with a scalar coefficient do the same thing with all of
 * the right-hand sides.
 */

#include <algorithm>
#include <cmath>
#include <type_traits>
#include <vector>

#include <amgcl/backend/builtin.hpp>
#include <amgcl/backend/fused.hpp>
#include <amgcl/solver/detail/default_inner_product.hpp>
#include <amgcl/solver/detail/inner_products.hpp>
#include <amgcl/util.hpp>
#include <amgcl/value_type/static_matrix.hpp>

#if defined(_OPENMP) && _OPENMP >= 201307
#  define AMGCL_MULTI_LOOP _Pragma("omp simd")
#else
#  define AMGCL_MULTI_LOOP
#endif

namespace amgcl {
namespace solver {
namespace detail {

template <class Op>
void run_single(Op &op) {
    backend::fused::detail::run_blocks(static_cast<ptrdiff_t>(op.size()), op);
}

/// y[k] = a[k] * x[k] + b[k] * y[k]
template <class T, int K, class Vec1, class Vec2>
struct multi_axpby_op : backend::fused::stateless_op {
    static const bool fusable = true;
    typedef static_matrix<T, 1, K> coefs;

    coefs a; const Vec1 &x; coefs b; Vec2 &y;

    multi_axpby_op(const coefs &a, const Vec1 &x, const coefs &b, Vec2 &y)
        : a(a), x(x), b(b), y(y) {}

    size_t size() const { return y.size(); }
    void apply() { run_single(*this); }

    void run(local&, ptrdiff_t beg, ptrdiff_t end) {
        const coefs a = this->a, b = this->b;
        for(ptrdiff_t i = beg; i < end; ++i) {
            AMGCL_MULTI_LOOP
            for(int k = 0; k < K; ++k)
                y[i].buf[k] = a.buf[k] * x[i].buf[k] + b.buf[k] * y[i].buf[k];
        }
    }
};

/// z[k] = x[k] + b[k] * y[k] + c[k] * z[k]
template <class T, int K, class Vec1, class Vec2, class Vec3>
struct multi_xpbypcz_op : backend::fused::stateless_op {
    static const bool fusable = true;
    typedef static_matrix<T, 1, K> coefs;

    const Vec1 &x; coefs b; const Vec2 &y; coefs c; Vec3 &z;

    multi_xpbypcz_op(const Vec1 &x, const coefs &b, const Vec2 &y, const coefs &c, Vec3 &z)
        : x(x), b(b), y(y), c(c), z(z) {}

    size_t size() const { return z.size(); }
    void apply() { run_single(*this); }

    void run(local&, ptrdiff_t beg, ptrdiff_t end) {
        const coefs b = this->b, c = this->c;
        for(ptrdiff_t i = beg; i < end; ++i) {
            AMGCL_MULTI_LOOP
            for(int k = 0; k < K; ++k)
                z[i].buf[k] = x[i].buf[k] + b.buf[k] * y[i].buf[k] + c.buf[k] * z[i].buf[k];
        }
    }
};

/// v[k] = (x[k], y[k]). The sums are accumulated in double precision.
template <class T, int K, class Vec1, class Vec2>
struct multi_dot_op {
    static const bool fusable = true;
    typedef static_matrix<T, 1, K> coefs;

    struct local {
        double s[K];
        local() { for(int k = 0; k < K; ++k) s[k] = 0; }
    };

    coefs &v; const Vec1 &x; const Vec2 &y;
    std::vector<local> sum;

    multi_dot_op(coefs &v, const Vec1 &x, const Vec2 &y) : v(v), x(x), y(y) {}

    size_t size() const { return x.size(); }
    void apply() { run_single(*this); }

    void start(int nt) { sum.assign(nt, local()); }

    void run(local &l, ptrdiff_t beg, ptrdiff_t end) {
        double s[K];
        for(int k = 0; k < K; ++k) s[k] = l.s[k];
        for(ptrdiff_t i = beg; i < end; ++i) {
            AMGCL_MULTI_LOOP
            for(int k = 0; k < K; ++k)
                s[k] += static_cast<double>(x[i].buf[k]) * y[i].buf[k];
        }
        for(int k = 0; k < K; ++k) l.s[k] = s[k];
    }

    void finish(int tid, local &l) { sum[tid] = l; }

    void finish() {
        local t;
        for(const local &l : sum)
            for(int k = 0; k < K; ++k) t.s[k] += l.s[k];
        for(int k = 0; k < K; ++k) v(k) = static_cast<T>(t.s[k]);
    }
};

template <class T, int K, class Vec1, class Vec2>
multi_axpby_op<T, K, Vec1, Vec2>
multi_axpby(const static_matrix<T, 1, K> &a, const Vec1 &x, const static_matrix<T, 1, K> &b, Vec2 &y) {
    return multi_axpby_op<T, K, Vec1, Vec2>(a, x, b, y);
}

template <class T, int K, class Vec1, class Vec2, class Vec3>
multi_xpbypcz_op<T, K, Vec1, Vec2, Vec3>
multi_xpbypcz(const Vec1 &x, const static_matrix<T, 1, K> &b, const Vec2 &y, const static_matrix<T, 1, K> &c, Vec3 &z) {
    return multi_xpbypcz_op<T, K, Vec1, Vec2, Vec3>(x, b, y, c, z);
}

template <class T, int K, class Vec1, class Vec2>
multi_dot_op<T, K, Vec1, Vec2>
multi_dot(static_matrix<T, 1, K> &v, const Vec1 &x, const Vec2 &y) {
    return multi_dot_op<T, K, Vec1, Vec2>(v, x, y);
}

/// Replaces n sets of the local inner products with the global ones.
template <class T, int K>
void multi_sum(const default_inner_product&, static_matrix<T, 1, K>*, int) {}

template <class InnerProduct, class T, int K>
void multi_sum(const InnerProduct &ip, static_matrix<T, 1, K> *v, int n) {
    static_assert(has_batched_sum<InnerProduct, T>::type::value,
            "The inner product should provide sum() to be used with several right-hand sides");
    ip.sum(v[0].data(), n * K);
}

/// Tells which of the systems are not solved yet.
template <class T, int K>
struct multi_convergence {
    typedef static_matrix<T, 1, K> coefs;

    coefs norm_rhs, eps, res;
    bool active[K];

    /// rr holds the squared norms of the right-hand sides.
    multi_convergence(const coefs &rr, T tol, T abstol) {
        for(int k = 0; k < K; ++k) {
            norm_rhs(k) = std::sqrt(rr(k));
            eps(k) = (std::max)(tol * norm_rhs(k), abstol);
            // The solution is zero, see trivial().
            res(k) = 0;
            active[k] = !trivial(k);
        }
    }

    bool trivial(int k) const {
        return norm_rhs(k) < amgcl::detail::eps<T>(1);
    }

    /// Updates the squared norms of the residuals. Stops on NaN.
    void update(const coefs &rr) {
        for(int k = 0; k < K; ++k) if (active[k]) {
            res(k) = std::sqrt(rr(k));
            active[k] = res(k) > eps(k) && std::isfinite(res(k));
        }
    }

    bool any() const {
        for(int k = 0; k < K; ++k) if (active[k]) return true;
        return false;
    }

    /// Relative error.
    T error(int k) const {
        return trivial(k) ? norm_rhs(k) : res(k) / norm_rhs(k);
    }

    /// The largest relative error, or NaN if there is one.
    T error() const {
        T e = 0;
        for(int k = 0; k < K; ++k) {
            const T v = error(k);
            if (!(v <= e)) e = v;
            if (!(e == e)) break;
        }
        return e;
    }
};

} // namespace detail
} // namespace solver
} // namespace amgcl

#endif
