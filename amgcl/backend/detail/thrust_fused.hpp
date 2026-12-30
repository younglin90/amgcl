#ifndef AMGCL_BACKEND_DETAIL_THRUST_FUSED_HPP
#define AMGCL_BACKEND_DETAIL_THRUST_FUSED_HPP
#include <amgcl/backend/fused.hpp>
#include <amgcl/backend/detail/thrust_exec.hpp>
#include <tuple>
#include <thrust/device_vector.h>
#include <thrust/transform_reduce.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/execution_policy.h>
#include <thrust/for_each.h>

namespace amgcl { namespace backend { namespace fused { namespace detail {

template<class T> using device_vec = thrust::device_vector<T>;
template<class T> using device_dot = dot_op<T,device_vec<T>,device_vec<T>>;

template<class T, int N>
struct dot_pack {
    T a[N];
    struct sum {
        __host__ __device__ dot_pack operator()(dot_pack x, const dot_pack &y) const {
            for(int i=0;i<N;++i) x.a[i] += y.a[i];
            return x;
        }
    };
    struct products {
        const T *x[N], *y[N];
        __host__ __device__ dot_pack operator()(size_t j) const {
            dot_pack v;
            for(int i=0;i<N;++i) v.a[i] = x[i][j]*y[i][j];
            return v;
        }
    };
};

template<class T, class... Tail>
struct device_batch<device_dot<T>,device_dot<T>,Tail...> {
    template<class... Ops>
    static bool reduce(std::true_type, Ops&... ops) {
        const int N = sizeof...(Ops);
        typedef dot_pack<T,N> pack;
        const size_t sizes[] = {ops.size()...};
        for(int i=1;i<N;++i) if (sizes[i]!=sizes[0]) return false;
        typename pack::products f = {{thrust::raw_pointer_cast(ops.x.data())...},
                                     {thrust::raw_pointer_cast(ops.y.data())...}};
        auto begin = thrust::make_counting_iterator<size_t>(0);
        const pack result = thrust::transform_reduce(backend::detail::reduction_policy(),begin,begin+sizes[0],
                f,pack{},typename pack::sum());
        T *out[] = {&ops.v...};
        for(int i=0;i<N;++i) *out[i] = result.a[i];
        return true;
    }

    template<class... Ops> static bool reduce(std::false_type, Ops&...) { return false; }

    static bool run(device_dot<T> &a, device_dot<T> &b, Tail&... tail) {
        typedef std::integral_constant<bool, std::is_floating_point<T>::value &&
            sizeof...(Tail)<=3 && std::is_same<std::tuple<Tail...>,
            std::tuple<typename std::conditional<true,device_dot<T>,Tail>::type...>>::value> ok;
        return reduce(ok(),a,b,tail...);
    }
};

// Consecutive BiCGStab solution and residual updates, in program order.
template<class T>
struct device_batch<axpby_op<T,device_vec<T>,T,device_vec<T>>,
        axpbypcz_op<T,device_vec<T>,T,device_vec<T>,T,device_vec<T>>> {
    struct update {
        T a,b,c,d,e;
        const T *x,*u,*v;
        T *y,*z;
        __host__ __device__ void operator()(size_t i) const {
            y[i] = a*x[i] + (b == 0 ? T(0) : b*y[i]);
            z[i] = c*u[i]+d*v[i]+(e == 0 ? T(0) : e*z[i]);
        }
    };
    template<class A, class B>
    static bool run(A &a, B &b) {
        if (a.size()!=b.size()) return false;
        update f = {a.a,a.b,b.a,b.b,b.c,thrust::raw_pointer_cast(a.x.data()),
            thrust::raw_pointer_cast(b.x.data()),thrust::raw_pointer_cast(b.y.data()),
            thrust::raw_pointer_cast(a.y.data()),thrust::raw_pointer_cast(b.z.data())};
        auto first = thrust::make_counting_iterator<size_t>(0);
        thrust::for_each(backend::detail::kernel_policy(),first,first+a.size(),f);
        return true;
    }
};

// Standard BiCGStab issues the pair followed by one or two dot products.
// Fuse the updates before dispatching the reductions. Keep writes out of
// transform_reduce: a reduction implementation may revisit an element.
template<class T, class... Tail>
struct device_batch<axpby_op<T,device_vec<T>,T,device_vec<T>>,
        axpbypcz_op<T,device_vec<T>,T,device_vec<T>,T,device_vec<T>>,
        device_dot<T>,Tail...> {
    template<class A, class B>
    static bool run(A &a,B &b,device_dot<T> &dot,Tail&... tail) {
        if (!device_batch<A,B>::run(a,b)) return false;
        backend::fuse(dot,tail...);
        return true;
    }
};
}}

// Up to this many vectors are processed by a single kernel.
static const int gpu_batch_size = 8;

template<class T>
struct device_projection {
    typedef fused::detail::dot_pack<T,gpu_batch_size> pack;
    const T *x,*v[gpu_batch_size];
    int n;
    __host__ __device__ pack operator()(size_t j) const {
        pack p;
        for(int i=0;i<gpu_batch_size;++i) p.a[i] = i<n ? x[j]*v[i][j] : T(0);
        return p;
    }
};

// c[k] = (x, v[k]) with a reduction per gpu_batch_size vectors.
template<class T>
struct project_impl<thrust::device_vector<T>,thrust::device_vector<T>,T,
        typename std::enable_if<std::is_floating_point<T>::value>::type> {
    template<class Vecs>
    static void apply(const thrust::device_vector<T> &x,size_t n,const Vecs &v,T *c,bool norm) {
        typedef device_projection<T> kernel;
        typedef typename kernel::pack pack;
        const size_t total = n+(norm ? 1 : 0);
        for(size_t beg=0;beg<total;beg+=gpu_batch_size) {
            kernel f;
            f.x = thrust::raw_pointer_cast(x.data());
            f.n = static_cast<int>(total-beg<gpu_batch_size ? total-beg : gpu_batch_size);
            for(int i=0;i<gpu_batch_size;++i)
                f.v[i] = i<f.n && beg+i<n ? thrust::raw_pointer_cast((*v[beg+i]).data()) : f.x;
            auto begin = thrust::make_counting_iterator<size_t>(0);
            const pack p = thrust::transform_reduce(detail::reduction_policy(),
                    begin,begin+x.size(),f,pack{},typename pack::sum());
            for(int i=0;i<f.n;++i) c[beg+i] = p.a[i];
        }
    }
};

template<class T>
struct device_combination {
    const T *v[gpu_batch_size];
    T c[gpu_batch_size],alpha;
    T *y;
    int n;
    __host__ __device__ void operator()(size_t j) const {
        // Do not touch the (possibly uninitialized) vector when alpha is zero.
        T s = alpha==T(0) ? T(0) : alpha*y[j];
        for(int i=0;i<n;++i) s += c[i]*v[i][j];
        y[j] = s;
    }
};

// y = alpha*y+sum(c[k]*v[k]) with a kernel per gpu_batch_size vectors.
template<class T>
struct lin_comb_impl<thrust::device_vector<T>,thrust::device_vector<T>,
        typename std::enable_if<std::is_floating_point<T>::value>::type> {
    template<class Coefs,class Vecs,class Coef>
    static void apply(size_t n,const Coefs &c,const Vecs &v,const Coef &alpha,thrust::device_vector<T> &y) {
        device_combination<T> f;
        f.y = thrust::raw_pointer_cast(y.data());
        for(size_t beg=0;beg<n;beg+=gpu_batch_size) {
            f.alpha = beg ? T(1) : static_cast<T>(alpha);
            f.n = static_cast<int>(n-beg<gpu_batch_size ? n-beg : gpu_batch_size);
            for(int i=0;i<f.n;++i) {
                f.c[i] = static_cast<T>(c[beg+i]);
                f.v[i] = thrust::raw_pointer_cast((*v[beg+i]).data());
            }
            auto first = thrust::make_counting_iterator<size_t>(0);
            thrust::for_each(detail::kernel_policy(),first,first+y.size(),f);
        }
    }
};
}}
#endif
