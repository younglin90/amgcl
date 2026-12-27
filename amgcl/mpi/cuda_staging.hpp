#ifndef AMGCL_MPI_CUDA_STAGING_HPP
#define AMGCL_MPI_CUDA_STAGING_HPP
#include <amgcl/backend/cuda.hpp>
#include <amgcl/mpi/distributed_matrix.hpp>
#include <cuda_runtime.h>

namespace amgcl { namespace mpi {

/// Collective node-local rank assignment, before creating any CUDA objects.
/// Pass the desired visible GPU order, for example from the job's affinity
/// policy. An empty order follows CUDA_VISIBLE_DEVICES.
inline int bind_cuda_device(communicator world,const std::vector<int> &order={}) {
    MPI_Comm node;
    MPI_Comm_split_type(world,MPI_COMM_TYPE_SHARED,world.rank,MPI_INFO_NULL,&node);
    int rank=0,num=0;
    MPI_Comm_rank(node,&rank);
    MPI_Comm_free(&node);
    int gpu=-1;
    if(cudaGetDeviceCount(&num)==cudaSuccess && num>0)
        gpu=order.empty() ? rank%num : order[rank%order.size()];
    world.check(gpu>=0 && gpu<num && cudaSetDevice(gpu)==cudaSuccess,
            "invalid CUDA device assignment");
    return gpu;
}

#ifndef AMGCL_GPU_AWARE_MPI
namespace detail {
// Use pinned host buffers only for scalar CUDA vectors, preserving the
// existing block-vector and GPU-aware paths.
template<class T>
struct halo_buffers<thrust::device_vector<T>,T,void> {
    typedef thrust::device_vector<T> vector;
    std::shared_ptr<vector> staging;
    std::shared_ptr<T> send,recv;
    static std::shared_ptr<T> allocate(size_t n) {
        if(!n) return {};
        T *p=nullptr;
        precondition(cudaMallocHost(reinterpret_cast<void**>(&p),n*sizeof(T))==cudaSuccess,
                "CUDA pinned allocation failed");
        return std::shared_ptr<T>(p,[](T *x){cudaFreeHost(x);});
    }
    template<class Backend,class Params>
    void init(size_t ns,size_t nr,const Params &prm) {
        staging=Backend::create_vector(ns,prm);
        send=allocate(ns); recv=allocate(nr);
    }
    template<class Gather,class X>
    void pack(const Gather &g,const X &x,std::vector<T> &v) {
        g(x,*staging);
        if(!v.empty()) precondition(cudaMemcpy(send.get(),thrust::raw_pointer_cast(staging->data()),
                    v.size()*sizeof(T),cudaMemcpyDeviceToHost)==cudaSuccess,"CUDA send copy failed");
    }
    void unpack(const std::vector<T> &v,vector &x) {
        if(!v.empty()) precondition(cudaMemcpy(thrust::raw_pointer_cast(x.data()),recv.get(),
                    v.size()*sizeof(T),cudaMemcpyHostToDevice)==cudaSuccess,"CUDA receive copy failed");
    }
    T *send_ptr(std::vector<T>&) {return send.get();}
    T *recv_ptr(std::vector<T>&,vector&) {return recv.get();}
};
}
#endif
}}
#endif
