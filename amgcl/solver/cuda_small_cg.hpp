#ifndef AMGCL_SOLVER_CUDA_SMALL_CG_HPP
#define AMGCL_SOLVER_CUDA_SMALL_CG_HPP
#include <cuda_runtime.h>
#include <cmath>
#include <stdexcept>

namespace amgcl { namespace solver {
namespace small_cg_detail {
template<bool maximum>
__device__ inline double reduce(double *buf,double value) {
    int i=threadIdx.x;
    buf[i]=value;
    __syncthreads();
    for(int d=128;d;d/=2) {
        if(i<d) buf[i]=maximum ? fmax(buf[i],buf[i+d]) : buf[i]+buf[i+d];
        __syncthreads();
    }
    double result=buf[0];
    __syncthreads();
    return result;
}
template<class Index>
__global__ void solve(int n,const Index *ptr,const Index *col,const double *val,
        const double *b,double *x,int *status,int limit,double tol) {
    __shared__ double p[256],sum[256],y[256];
    int i=threadIdx.x;
    double f=i<n ? b[i] : 0.;
    double scale=reduce<true>(sum,fabs(f));
    if(scale==0) scale=1;
    f/=scale;
    double r=f;
    p[i]=r; y[i]=0;
    double rr=reduce<false>(sum,r*r),target=rr*tol*tol;
    int code=-1;
    for(int it=0;it<=limit;++it) {
        if(rr<=target || it==limit) {
            double check=f;
            if(i<n) for(int j=ptr[i];j<ptr[i+1];++j) check-=val[j]*y[col[j]];
            rr=reduce<false>(sum,check*check);
            if(rr<=target) {code=it;break;}
            if(it==limit) break;
            p[i]=r=check;
            __syncthreads();
        }
        double ap=0;
        if(i<n) for(int j=ptr[i];j<ptr[i+1];++j) ap+=val[j]*p[col[j]];
        double curvature=reduce<false>(sum,ap*p[i]);
        if(!(curvature>0) || !isfinite(curvature)) {code=-2;break;}
        double alpha=rr/curvature;
        y[i]+=alpha*p[i];
        r-=alpha*ap;
        double next=reduce<false>(sum,r*r);
        p[i]=r+(next/rr)*p[i];
        rr=next;
        __syncthreads();
    }
    if(i<n) x[i]=scale*y[i];
    if(!i) *status=code;
}
}
// One small SPD system, valid device CSR and disjoint device arrays.
// Device status is the iteration count, -1 at limit or -2 on breakdown.
// The caller controls the stream and checks status before consuming x.
inline void cuda_small_cg(int n,const int *ptr,const int *col,const double *val,
        const double *b,double *x,int *status,int limit=256,double tol=1e-8,
        cudaStream_t stream=nullptr) {
    if(n<1 || n>256 || !ptr || !col || !val || !b || !x || !status ||
            limit<1 || !(tol>0 && tol<1)) throw std::invalid_argument("invalid small CUDA CG arguments");
    small_cg_detail::solve<<<1,256,0,stream>>>(n,ptr,col,val,b,x,status,limit,tol);
    auto err=cudaGetLastError();
    if(err!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
}
}}
#endif
