#ifndef AMGCL_BACKEND_FUSED_HPP
#define AMGCL_BACKEND_FUSED_HPP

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
 * \file   amgcl/backend/fused.hpp
 * \brief  Several vector and matrix operations in a single pass over memory.
 *
 * fuse(op1, op2, ...) is equivalent to op1.apply(); op2.apply(); ...
 *
 * With the builtin backend the rows are processed in small blocks, and all
 * operations are applied to a block before moving on to the next one. A vector
 * used by several of the operations is then loaded from the main memory once.
 * The results are the same as those of the separate operations, up to rounding
 * when the compiler generates FMA instructions. With the other backends the
 * operations are just executed one after another.
 *
 * Row i of an operation may only depend on row i of the vectors changed by the
 * preceding operations. In particular, the vector that is multiplied by a
 * matrix should not be changed by any operation in the same call.
 */

#ifdef _OPENMP
#  include <omp.h>
#endif

#include <algorithm>
#include <numeric>
#include <type_traits>
#include <vector>

#include <amgcl/backend/builtin.hpp>
#include <amgcl/value_type/interface.hpp>

namespace amgcl {
namespace backend {
namespace fused {

/// Checks that all of the vectors are stored in the host memory.
template <class... V>
struct host_vectors : std::true_type {};

template <class V, class... Tail>
struct host_vectors<V, Tail...>
    : std::integral_constant<bool,
        is_builtin_vector<V>::value && host_vectors<Tail...>::value>
{};

/// Checks that all types have the same number of rows.
template <class T, class... Tail>
struct same_rows : std::true_type {};

template <class T, class U, class... Tail>
struct same_rows<T, U, Tail...>
    : std::integral_constant<bool,
        math::static_rows<typename value_type<T>::type>::value ==
        math::static_rows<typename value_type<U>::type>::value &&
        same_rows<T, Tail...>::value>
{};

template <class Matrix, class... V>
struct host_matrix
    : std::integral_constant<bool,
        backend::detail::use_builtin_matrix_ops<Matrix>::value &&
        host_vectors<V...>::value && same_rows<Matrix, V...>::value>
{};

// Each operation provides
//   fusable                 -- may be applied to a range of rows;
//   size()                  -- number of rows;
//   apply()                 -- apply to all rows, works with any backend;
//   start(nt)               -- called once before the parallel region;
//   local                   -- data private for a thread;
//   run(local, beg, end)    -- apply to a range of rows;
//   finish(tid, local)      -- called by each thread after its last range;
//   finish()                -- called once after the parallel region.
struct stateless_op {
    struct local {};
    void start(int) {}
    void finish(int, local&) {}
    void finish() {}
};

template <class Alpha, class Matrix, class Vec1, class Beta, class Vec2>
struct spmv_op : stateless_op {
    static const bool fusable = host_matrix<Matrix, Vec1, Vec2>::value;

    Alpha alpha; const Matrix &A; const Vec1 &x; Beta beta; Vec2 &y;

    spmv_op(Alpha alpha, const Matrix &A, const Vec1 &x, Beta beta, Vec2 &y)
        : alpha(alpha), A(A), x(x), beta(beta), y(y) {}

    size_t size() const { return backend::rows(A); }

    void apply() { backend::spmv(alpha, A, x, beta, y); }

    void run(local&, ptrdiff_t beg, ptrdiff_t end) {
        typedef typename value_type<Vec2>::type V;

        const bool update = !math::is_zero(beta);
        for(ptrdiff_t i = beg; i < end; ++i) {
            V sum = math::zero<V>();
            for(typename row_iterator<Matrix>::type a = backend::row_begin(A, i); a; ++a)
                sum += a.value() * x[a.col()];
            if (update)
                y[i] = alpha * sum + beta * y[i];
            else
                y[i] = alpha * sum;
        }
    }
};

template <class Vec1, class Matrix, class Vec2, class Vec3>
struct residual_op : stateless_op {
    static const bool fusable = host_matrix<Matrix, Vec1, Vec2, Vec3>::value;

    const Vec1 &rhs; const Matrix &A; const Vec2 &x; Vec3 &r;

    residual_op(const Vec1 &rhs, const Matrix &A, const Vec2 &x, Vec3 &r)
        : rhs(rhs), A(A), x(x), r(r) {}

    size_t size() const { return backend::rows(A); }

    void apply() { backend::residual(rhs, A, x, r); }

    void run(local&, ptrdiff_t beg, ptrdiff_t end) {
        typedef typename value_type<Vec3>::type V;

        for(ptrdiff_t i = beg; i < end; ++i) {
            V sum = math::zero<V>();
            for(typename row_iterator<Matrix>::type a = backend::row_begin(A, i); a; ++a)
                sum += a.value() * x[a.col()];
            r[i] = rhs[i] - sum;
        }
    }
};

template <class A, class Vec1, class B, class Vec2>
struct axpby_op : stateless_op {
    static const bool fusable = host_vectors<Vec1, Vec2>::value;

    A a; const Vec1 &x; B b; Vec2 &y;

    axpby_op(A a, const Vec1 &x, B b, Vec2 &y) : a(a), x(x), b(b), y(y) {}

    size_t size() const { return x.size(); }

    void apply() { backend::axpby(a, x, b, y); }

    void run(local&, ptrdiff_t beg, ptrdiff_t end) {
        if (!math::is_zero(b)) {
            for(ptrdiff_t i = beg; i < end; ++i) y[i] = a * x[i] + b * y[i];
        } else {
            for(ptrdiff_t i = beg; i < end; ++i) y[i] = a * x[i];
        }
    }
};

template <class A, class Vec1, class B, class Vec2, class C, class Vec3>
struct axpbypcz_op : stateless_op {
    static const bool fusable = host_vectors<Vec1, Vec2, Vec3>::value;

    A a; const Vec1 &x; B b; const Vec2 &y; C c; Vec3 &z;

    axpbypcz_op(A a, const Vec1 &x, B b, const Vec2 &y, C c, Vec3 &z)
        : a(a), x(x), b(b), y(y), c(c), z(z) {}

    size_t size() const { return x.size(); }

    void apply() { backend::axpbypcz(a, x, b, y, c, z); }

    void run(local&, ptrdiff_t beg, ptrdiff_t end) {
        if (!math::is_zero(c)) {
            for(ptrdiff_t i = beg; i < end; ++i) z[i] = a * x[i] + b * y[i] + c * z[i];
        } else {
            for(ptrdiff_t i = beg; i < end; ++i) z[i] = a * x[i] + b * y[i];
        }
    }
};

template <class Alpha, class Vec1, class Vec2, class Beta, class Vec3>
struct vmul_op : stateless_op {
    static const bool fusable =
        host_vectors<Vec1, Vec2, Vec3>::value && same_rows<Vec1, Vec2, Vec3>::value;

    Alpha a; const Vec1 &x; const Vec2 &y; Beta b; Vec3 &z;

    vmul_op(Alpha a, const Vec1 &x, const Vec2 &y, Beta b, Vec3 &z)
        : a(a), x(x), y(y), b(b), z(z) {}

    size_t size() const { return x.size(); }

    void apply() { backend::vmul(a, x, y, b, z); }

    void run(local&, ptrdiff_t beg, ptrdiff_t end) {
        if (!math::is_zero(b)) {
            for(ptrdiff_t i = beg; i < end; ++i) z[i] = a * x[i] * y[i] + b * z[i];
        } else {
            for(ptrdiff_t i = beg; i < end; ++i) z[i] = a * x[i] * y[i];
        }
    }
};

// Accumulates an inner product in the same order as backend::inner_product().
template <class Vec1, class Vec2, class Enable = void>
struct dot_accumulator {
    typedef typename math::inner_product_impl<
        typename value_type<Vec1>::type
        >::return_type return_type;

    typedef return_type partial_type;

    return_type s, c;

    dot_accumulator() : s(math::zero<return_type>()), c(math::zero<return_type>()) {}

    void add(const Vec1 &x, const Vec2 &y, ptrdiff_t beg, ptrdiff_t end) {
        for(ptrdiff_t i = beg; i < end; ++i) {
            return_type d = math::inner_product(x[i], y[i]) - c;
            return_type t = s + d;
            c = (t - s) - d;
            s = t;
        }
    }

    partial_type get() { return s; }
};

#ifndef AMGCL_COMPENSATED_REDUCTIONS
template <class Vec1, class Vec2>
struct dot_accumulator<Vec1, Vec2,
    typename std::enable_if<inner_product_impl<Vec1, Vec2>::use_simd::value>::type
    >
{
    typedef inner_product_impl<Vec1, Vec2> impl;
    typedef double partial_type;

    double s[impl::simd_lanes];

    dot_accumulator() { std::fill(s, s + impl::simd_lanes, 0.0); }

    void add(const Vec1 &x, const Vec2 &y, ptrdiff_t beg, ptrdiff_t end) {
        if (beg < end) impl::simd_accumulate(&x[beg], &y[beg], end - beg, s);
    }

    partial_type get() { return impl::simd_reduce(s); }
};
#endif

template <class Vec1, class Vec2, bool host>
struct dot_state {
    struct local {};
    void start(int) {}
    void run(const Vec1&, const Vec2&, local&, ptrdiff_t, ptrdiff_t) {}
    void finish(int, local&) {}
    template <class T> void finish(T&) {}
};

template <class Vec1, class Vec2>
struct dot_state<Vec1, Vec2, true> {
    typedef dot_accumulator<Vec1, Vec2> local;
    typedef typename local::partial_type partial_type;

    std::vector<partial_type> sum;

    void start(int nt) { sum.assign(nt, math::zero<partial_type>()); }

    void run(const Vec1 &x, const Vec2 &y, local &l, ptrdiff_t beg, ptrdiff_t end) {
        l.add(x, y, beg, end);
    }

    void finish(int tid, local &l) { sum[tid] = l.get(); }

    template <class T>
    void finish(T &v) {
        typedef typename math::inner_product_impl<
            typename value_type<Vec1>::type
            >::return_type return_type;

        v = static_cast<return_type>(
                std::accumulate(sum.begin(), sum.end(), math::zero<partial_type>()));
    }
};

struct dot_op_tag {};

template <class T, class Vec1, class Vec2>
struct dot_op : dot_op_tag {
#ifdef AMGCL_DETERMINISTIC_REDUCTIONS
    // The order of summation should not depend on the number of threads.
    static const bool fusable = false;
#else
    static const bool fusable = host_vectors<Vec1, Vec2>::value;
#endif

    typedef dot_state<Vec1, Vec2, fusable> state_type;
    typedef typename state_type::local local;
    typedef T result_type;

    T &v; const Vec1 &x; const Vec2 &y;
    state_type state;

    dot_op(T &v, const Vec1 &x, const Vec2 &y) : v(v), x(x), y(y) {}

    size_t size() const { return x.size(); }

    void apply() { v = backend::inner_product(x, y); }

    void start(int nt) { state.start(nt); }
    void run(local &l, ptrdiff_t beg, ptrdiff_t end) { state.run(x, y, l, beg, end); }
    void finish(int tid, local &l) { state.finish(tid, l); }
    void finish() { state.finish(v); }
};

/// y = alpha * A * x + beta * y
template <class Alpha, class Matrix, class Vec1, class Beta, class Vec2>
spmv_op<Alpha, Matrix, Vec1, Beta, Vec2>
spmv(Alpha alpha, const Matrix &A, const Vec1 &x, Beta beta, Vec2 &y) {
    return spmv_op<Alpha, Matrix, Vec1, Beta, Vec2>(alpha, A, x, beta, y);
}

/// r = rhs - A * x
template <class Vec1, class Matrix, class Vec2, class Vec3>
residual_op<Vec1, Matrix, Vec2, Vec3>
residual(const Vec1 &rhs, const Matrix &A, const Vec2 &x, Vec3 &r) {
    return residual_op<Vec1, Matrix, Vec2, Vec3>(rhs, A, x, r);
}

/// y = a * x + b * y
template <class A, class Vec1, class B, class Vec2>
axpby_op<A, Vec1, B, Vec2>
axpby(A a, const Vec1 &x, B b, Vec2 &y) {
    return axpby_op<A, Vec1, B, Vec2>(a, x, b, y);
}

/// z = a * x + b * y + c * z
template <class A, class Vec1, class B, class Vec2, class C, class Vec3>
axpbypcz_op<A, Vec1, B, Vec2, C, Vec3>
axpbypcz(A a, const Vec1 &x, B b, const Vec2 &y, C c, Vec3 &z) {
    return axpbypcz_op<A, Vec1, B, Vec2, C, Vec3>(a, x, b, y, c, z);
}

/// z = alpha * x * y + beta * z
template <class Alpha, class Vec1, class Vec2, class Beta, class Vec3>
vmul_op<Alpha, Vec1, Vec2, Beta, Vec3>
vmul(Alpha alpha, const Vec1 &x, const Vec2 &y, Beta beta, Vec3 &z) {
    return vmul_op<Alpha, Vec1, Vec2, Beta, Vec3>(alpha, x, y, beta, z);
}

/// v = (x, y)
template <class T, class Vec1, class Vec2>
dot_op<T, Vec1, Vec2>
dot(T &v, const Vec1 &x, const Vec2 &y) {
    return dot_op<T, Vec1, Vec2>(v, x, y);
}

namespace detail {

template <class... Ops>
struct all_fusable : std::true_type {};

template <class Op, class... Tail>
struct all_fusable<Op, Tail...>
    : std::integral_constant<bool, Op::fusable && all_fusable<Tail...>::value>
{};

inline void start(int) {}

template <class Op, class... Tail>
void start(int nt, Op &op, Tail&... tail) {
    op.start(nt);
    start(nt, tail...);
}

inline void finish() {}

template <class Op, class... Tail>
void finish(Op &op, Tail&... tail) {
    op.finish();
    finish(tail...);
}

// Thread-private data of the operations.
template <class... Ops>
struct worker {
    worker(Ops&...) {}
    void run(ptrdiff_t, ptrdiff_t) {}
    void finish(int) {}
};

template <class Op, class... Tail>
struct worker<Op, Tail...> {
    Op &op;
    typename Op::local data;
    worker<Tail...> tail;

    worker(Op &op, Tail&... tail) : op(op), data(), tail(tail...) {}

    void run(ptrdiff_t beg, ptrdiff_t end) {
        op.run(data, beg, end);
        tail.run(beg, end);
    }

    void finish(int tid) {
        op.finish(tid, data);
        tail.finish(tid);
    }
};

// The rows are split between the threads in the same way as with the static
// schedule used by the separate operations.
template <class Worker>
void run_range(int tid, int team, ptrdiff_t n, Worker w) {
    // Several vectors should fit into L1 cache.
    // Should be a multiple of the number of lanes in the inner product.
    const ptrdiff_t block = 512;

    const ptrdiff_t chunk = n / team;
    const ptrdiff_t extra = n % team;
    const ptrdiff_t beg   = tid * chunk + (std::min<ptrdiff_t>)(tid, extra);
    const ptrdiff_t end   = beg + chunk + (tid < extra ? 1 : 0);

    for(ptrdiff_t i = beg; i < end; i += block)
        w.run(i, (std::min<ptrdiff_t>)(i + block, end));
    w.finish(tid);
}

// Each thread gets its own copy of the worker.
template <class Worker>
void run_parallel(int nt, ptrdiff_t n, const Worker &w) {
#ifdef _OPENMP
    if (nt > 1) {
#pragma omp parallel
        run_range(omp_get_thread_num(), omp_get_num_threads(), n, w);
        return;
    }
#endif
    (void)nt;
    run_range(0, 1, n, w);
}

template <class... Ops>
void run_blocks(ptrdiff_t n, Ops&... ops) {
#ifdef _OPENMP
    const int nt = omp_get_max_threads();
#else
    const int nt = 1;
#endif
    start(nt, ops...);
    run_parallel(nt, n, worker<Ops...>(ops...));
    finish(ops...);
}

inline void fuse() {}

template <class Op>
void fuse(Op &op) { op.apply(); }

template <class Op1, class Op2, class... Tail>
void fuse(Op1 &op1, Op2 &op2, Tail&... tail);

template <class... Ops>
void dispatch(std::true_type, Ops&... ops) {
    const size_t size[] = {ops.size()...};

    AMGCL_TIC("fused");
    run_blocks(static_cast<ptrdiff_t>(size[0]), ops...);
    AMGCL_TOC("fused");
}

// Device backends may process the entire remaining sequence at once.
template <class... Ops>
struct device_batch {
    static bool run(Ops&...) { return false; }
};

template <class Op, class... Tail>
void dispatch(std::false_type, Op &op, Tail&... tail) {
    if (device_batch<Op, Tail...>::run(op, tail...)) return;
    op.apply();
    fuse(tail...);
}

template <class Op1, class Op2, class... Tail>
void fuse(Op1 &op1, Op2 &op2, Tail&... tail) {
    dispatch(
            std::integral_constant<bool, all_fusable<Op1, Op2, Tail...>::value>(),
            op1, op2, tail...);
}

} // namespace detail
} // namespace fused

/// Applies the operations in the given order.
template <class... Ops>
void fuse(Ops... ops) {
    fused::detail::fuse(ops...);
}

} // namespace backend
} // namespace amgcl

#endif
