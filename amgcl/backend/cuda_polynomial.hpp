#ifndef AMGCL_BACKEND_CUDA_POLYNOMIAL_HPP
#define AMGCL_BACKEND_CUDA_POLYNOMIAL_HPP
#include <amgcl/backend/cuda.hpp>
#include <cuda_runtime.h>
#include <type_traits>

namespace amgcl { namespace backend {
namespace cuda_poly_detail {
inline void check(cudaError_t code) {
    if(code!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(code));
}
template<class T>
__global__ void diagonal(int n,const int *ptr,const int *col,const T *val,T *d,int *invalid) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    T a=0;
    for(int j=ptr[i];j<ptr[i+1];++j) {
        if (col[j]==i) a+=val[j];
        if (!isfinite(val[j]) || col[j]<0 || col[j]>=n) atomicExch(invalid,1);
    }
    if (!a || !isfinite(T(1)/a)) atomicExch(invalid,1);
    else d[i]=T(1)/a;
}
template<class T>
__global__ void sweep(int n,const int *ptr,const int *col,const T *val,
        const T *d,const double *b,const T *x,T *y,double *out,const T *weight) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n) return;
    T sum=0;
    if (x) for(int j=ptr[i];j<ptr[i+1];++j) sum+=val[j]*x[col[j]];
    T z=(x ? x[i] : T(0))+(*weight)*d[i]*(T(b[i])-sum);
    if(out) out[i]=double(z);
    else y[i]=z;
}
struct resources {
    cudaStream_t stream=nullptr;
    cudaGraph_t graph=nullptr;
    cudaGraphExec_t exec=nullptr;
    ~resources() {
        if(exec) cudaGraphExecDestroy(exec);
        if(graph) cudaGraphDestroy(graph);
        if(stream) cudaStreamDestroy(stream);
    }
};
}

/// Fixed polynomial approximate inverse for real CSR with a nonzero diagonal.
/// All calls use the same device. The matrix is copied once. External vectors
/// are FP64; T determines storage and arithmetic inside the preconditioner.
/// Use only on operators for which the selected Jacobi polynomial is stable.
template<class T>
class cuda_polynomial {
    cuda_polynomial(const cuda_polynomial&) = delete;
    cuda_polynomial& operator=(const cuda_polynomial&) = delete;
    static_assert(std::is_same<T,float>::value || std::is_same<T,double>::value,
            "real CUDA arithmetic required");
    device_csr<T> A;
    mutable thrust::device_vector<T> work;
    mutable thrust::device_vector<double> io;
    int n,blocks;
    unsigned degree;
    thrust::device_vector<T> omega;
    cuda_poly_detail::resources gpu;
    template<class V> static auto data(V &x) -> decltype(thrust::raw_pointer_cast(x.data())) {
        return thrust::raw_pointer_cast(x.data());
    }
    void launch() const {
        T *base=data(work);
        double *rhs=data(io);
        for(unsigned j=0;j<degree;++j)
            cuda_poly_detail::sweep<T><<<blocks,128,0,gpu.stream>>>(n,data(A.ptr),data(A.col),
                    data(A.val),base,rhs,j ? base+(1+(j-1)%2)*size_t(n) : nullptr,
                    base+(1+j%2)*size_t(n),j==degree-1 ? rhs+n : nullptr,data(omega));
    }
public:
    cuda_polynomial(const device_csr<T> &matrix,unsigned steps,T weight,bool graph=false)
      : A(matrix),work(3*A.nrows),io(2*A.nrows),n(A.nrows),
        blocks((A.nrows+127)/128),degree(steps),omega(1,weight) {
        using cuda_poly_detail::check;
        precondition(A.nrows && A.ncols==A.nrows && degree && weight>0 &&
                std::isfinite(weight),"invalid polynomial setup");
        check(cudaStreamCreateWithFlags(&gpu.stream,cudaStreamNonBlocking));
        thrust::device_vector<int> bad(1,0);
        check(cudaStreamSynchronize(0));
        cuda_poly_detail::diagonal<T><<<blocks,128,0,gpu.stream>>>(n,data(A.ptr),
                data(A.col),data(A.val),data(work),data(bad));
        check(cudaGetLastError());
        check(cudaStreamSynchronize(gpu.stream));
        precondition(int(bad[0])==0,"missing diagonal or invalid matrix");
        if(graph) {
            check(cudaStreamBeginCapture(gpu.stream,cudaStreamCaptureModeThreadLocal));
            launch();
            check(cudaStreamEndCapture(gpu.stream,&gpu.graph));
            check(cudaGraphInstantiate(&gpu.exec,gpu.graph,nullptr,nullptr,0));
        }
    }
    void apply(const thrust::device_vector<double> &b,thrust::device_vector<double> &x) const {
        using cuda_poly_detail::check;
        precondition(b.size()==A.nrows && x.size()==A.nrows,"polynomial vector size mismatch");
        check(cudaStreamSynchronize(0));
        double *buf=data(io);
        check(cudaMemcpyAsync(buf,data(b),n*sizeof(double),cudaMemcpyDeviceToDevice,gpu.stream));
        if(gpu.exec) check(cudaGraphLaunch(gpu.exec,gpu.stream));
        else { launch(); check(cudaGetLastError()); }
        check(cudaMemcpyAsync(data(x),buf+n,n*sizeof(double),cudaMemcpyDeviceToDevice,gpu.stream));
        check(cudaStreamSynchronize(gpu.stream));
    }
    // The captured kernel reads the same allocation on every replay.
    // Synchronize producers on non-default streams before copying a device weight.
    void set_device_weight(const thrust::device_vector<T> &weight) {
        precondition(weight.size()==1,"expected one device weight");
        cuda_poly_detail::check(cudaMemcpy(data(omega),data(weight),sizeof(T),cudaMemcpyDeviceToDevice));
    }
    size_t workspace_bytes() const { return (work.size()+omega.size())*sizeof(T)+io.size()*sizeof(double); }
};
}}
#endif
