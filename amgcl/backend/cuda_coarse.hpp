#ifndef AMGCL_BACKEND_CUDA_COARSE_HPP
#define AMGCL_BACKEND_CUDA_COARSE_HPP
#include <amgcl/backend/cuda.hpp>
#include <amgcl/backend/device_setup.hpp>
#include <amgcl/relaxation/cusparse_ilu0.hpp>

namespace amgcl { namespace backend {
namespace detail {
template<class D>
struct relaxation_has_device_setup<relaxation::ilu0<cuda<double,D,int,int>>> : std::true_type {};
template<class D>
struct relaxation_has_device_setup<relaxation::ilu0<cuda<float,D,int,int>>> : std::true_type {};

// Small SPD coarse grid. Each lane owns one row. Keep all pivots on device.
template<class T>
__global__ void coarse_factor(int n,const int *p,const int *c,const T *v,T *L,int *bad) {
    const int i=threadIdx.x;
    if(i<n) for(int j=p[i];j<p[i+1];++j) L[i*n+c[j]]+=v[j];
    __syncthreads();
    for(int k=0;k<n;++k) {
        if(i==k) {
            T pivot=L[k*n+k];
            if(!(pivot>0) || !isfinite(pivot)) { *bad=1; pivot=1; }
            L[k*n+k]=sqrt(pivot);
        }
        __syncthreads();
        if(i>k && i<n) L[i*n+k]/=L[k*n+k];
        __syncthreads();
        if(i>k && i<n) for(int j=k+1;j<=i;++j) L[i*n+j]-=L[i*n+k]*L[j*n+k];
        __syncthreads();
    }
}
template<class T>
__global__ void coarse_apply(int n,const T *L,const T *b,T *x) {
    const int i=threadIdx.x;
    if(i<n) x[i]=b[i];
    __syncthreads();
    for(int k=0;k<n;++k) {
        if(i==k) x[i]/=L[k*n+k];
        __syncthreads();
        if(i>k && i<n) x[i]-=L[i*n+k]*x[k];
        __syncthreads();
    }
    for(int k=n-1;k>=0;--k) {
        if(i==k) x[i]/=L[k*n+k];
        __syncthreads();
        if(i<k) x[i]-=L[k*n+i]*x[k];
        __syncthreads();
    }
}
}
template<class T>
class cuda_coarse_cholesky {
    int n;
    thrust::device_vector<T> L;
    template<class V> static auto data(V &v) -> decltype(thrust::raw_pointer_cast(v.data())) {
        return thrust::raw_pointer_cast(v.data());
    }
public:
    static unsigned coarse_enough(){return 128;}
    static std::shared_ptr<cuda_coarse_cholesky> from_device(
            const std::shared_ptr<device_csr<T>> &A,const cuda_params&) {
        return std::make_shared<cuda_coarse_cholesky>(*A);
    }
    explicit cuda_coarse_cholesky(const device_csr<T> &A):n(A.nrows) {
        precondition(A.nrows && A.nrows==A.ncols && A.nrows<=256,"expected small SPD coarse matrix");
        L.resize(n*n,T(0));
        thrust::device_vector<int> bad(1,0);
        detail::coarse_factor<<<1,256>>>(n,data(A.ptr),data(A.col),data(A.val),data(L),data(bad));
        precondition(cudaGetLastError()==cudaSuccess && int(bad[0])==0,"CUDA coarse factor failed");
    }
    void operator()(const thrust::device_vector<T> &b,thrust::device_vector<T> &x) const {
        precondition(b.size()==size_t(n) && x.size()==size_t(n),"invalid coarse RHS");
        detail::coarse_apply<<<1,256>>>(n,data(L),data(b),data(x));
        precondition(cudaGetLastError()==cudaSuccess,"CUDA coarse solve failed");
    }
    size_t bytes() const {return L.size()*sizeof(T);}
};
}}
#endif
