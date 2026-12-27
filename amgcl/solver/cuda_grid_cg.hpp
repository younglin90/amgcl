#ifndef AMGCL_SOLVER_CUDA_GRID_CG_HPP
#define AMGCL_SOLVER_CUDA_GRID_CG_HPP
#include <amgcl/solver/cuda_small_cg.hpp>
#include <algorithm>
#include <limits>

namespace amgcl { namespace solver {
namespace grid_cg_detail {
struct state {
    double scale,rr,target,alpha,beta;
    int code,steps;
};
enum phase { magnitude, init, product, update, verify, direction, finish };

// All lanes in a block observe the same state. Only commit updates it.
template<phase op>
__global__ void pass(int n,const int *ptr,const int *col,const double *a,
        const double *b,double *x,double *w,const state *s) {
    if(op!=finish && s->code) return;
    double *r=w,*p=r+n,*ap=p+n,*partial=ap+n;
    __shared__ double buf[256];
    double sum=0;
    for(size_t i=blockIdx.x*256u+threadIdx.x;i<size_t(n);i+=gridDim.x*256u) {
        double z=0;
        if(op==magnitude) sum=fmax(sum,isfinite(b[i])?fabs(b[i]):INFINITY);
        if(op==init) {
            x[i]=0;
            z=r[i]=p[i]=b[i]/s->scale;
        }
        if(op==product || op==verify) {
            const double *u=op==product?p:x;
            for(int j=ptr[i];j<ptr[i+1];++j) z+=a[j]*u[col[j]];
            if(op==product) { ap[i]=z; sum+=p[i]*z; }
            else z=r[i]=b[i]/s->scale-z;
        }
        if(op==update) {
            x[i]+=s->alpha*p[i];
            z=r[i]-=s->alpha*ap[i];
        }
        if(op==direction) p[i]=r[i]+s->beta*p[i];
        if(op==finish) x[i]=s->code==-2 ? 0. : x[i]*s->scale;
        if(op==init || op==update || op==verify) sum+=z*z;
    }
    if(op!=direction && op!=finish) {
        double v=small_cg_detail::reduce<op==magnitude>(buf,sum);
        if(!threadIdx.x) partial[blockIdx.x]=v;
    }
}
template<phase op>
__global__ void commit(int blocks,double *partial,state *s,double tol) {
    if(s->code) return;
    __shared__ double buf[256];
    double v=0;
    for(int i=threadIdx.x;i<blocks;i+=256)
        v=op==magnitude ? fmax(v,partial[i]) : v+partial[i];
    v=small_cg_detail::reduce<op==magnitude>(buf,v);
    if(threadIdx.x) return;
    if(!isfinite(v)) { s->code=-2; return; }
    if(op==magnitude) s->scale=v?v:1.;
    if(op==init) {
        s->rr=v; s->target=tol*tol*v;
        if(!v) s->code=1;
    }
    if(op==product) {
        if(!(v>0)) s->code=-2;
        else s->alpha=s->rr/v;
    }
    if(op==update) {
        ++s->steps;
        s->beta=v/s->rr;
        s->rr=v;
        if(v<=s->target) s->code=2;
    }
    if(op==verify) {
        s->rr=v; s->beta=0;
        if(v<=s->target) s->code=1;
    }
}
static __global__ void resume(state *s) {
    if(s->code==2) s->code=0;
}
inline void check(cudaError_t e) {
    if(e!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
}

// FP64 SPD, zero guess. Supply valid 32-bit device CSR and disjoint vectors.
// One workspace per stream in use. Synchronizes at candidate-check batches.
class cuda_grid_cg {
    using state=grid_cg_detail::state;
    int n,blocks;
    double *w=nullptr;
    state *s=nullptr;
public:
    struct result {int steps; int code;}; // 1 converged, 0 limit, -2 breakdown
    cuda_grid_cg(const cuda_grid_cg&)=delete;
    cuda_grid_cg& operator=(const cuda_grid_cg&)=delete;
    explicit cuda_grid_cg(int rows):n(rows),blocks(rows>0?std::min(4096,1+(rows-1)/256):0){
        if(n<1) throw std::invalid_argument("invalid grid size");
        grid_cg_detail::check(cudaMalloc(&w,bytes()));
        s=reinterpret_cast<state*>(w+size_t(n)*3+blocks);
    }
    size_t bytes() const {return (size_t(n)*3+blocks)*sizeof(double)+sizeof(state);}
    ~cuda_grid_cg(){cudaFree(w);}
    result solve(const int *ptr,const int *col,const double *a,const double *b,
            double *x,int limit=300,double tol=1e-8,cudaStream_t stream=nullptr) {
        using namespace grid_cg_detail;
        if(!ptr || !col || !a || !b || !x || limit<1 || !(tol>0 && tol<1))
            throw std::invalid_argument("invalid CG parameters");
        check(cudaMemsetAsync(s,0,sizeof(state),stream));
#define AMGCL_GRID_PASS(op) pass<op><<<blocks,256,0,stream>>>(n,ptr,col,a,b,x,w,s)
#define AMGCL_GRID_DOT(op) AMGCL_GRID_PASS(op); commit<op><<<1,256,0,stream>>>(blocks,w+size_t(n)*3,s,tol)
        AMGCL_GRID_DOT(magnitude);
        AMGCL_GRID_DOT(init);
        state host{};
        auto read=[&](){
            check(cudaGetLastError());
            check(cudaMemcpyAsync(&host,s,sizeof(host),cudaMemcpyDeviceToHost,stream));
            check(cudaStreamSynchronize(stream));
        };
        do {
            int count=std::min(8,limit-host.steps);
            for(int j=0;j<count;++j) {
                AMGCL_GRID_DOT(product);
                AMGCL_GRID_DOT(update);
                AMGCL_GRID_PASS(direction);
            }
            read();
            if(host.code==2 || (!host.code && host.steps==limit)) {
                resume<<<1,1,0,stream>>>(s);
                AMGCL_GRID_DOT(verify);
                AMGCL_GRID_PASS(direction);
                read();
            }
        } while(!host.code && host.steps<limit);
        AMGCL_GRID_PASS(finish);
        check(cudaGetLastError());
        check(cudaStreamSynchronize(stream));
#undef AMGCL_GRID_DOT
#undef AMGCL_GRID_PASS
        return {host.steps,host.code};
    }
};
}}
#endif
