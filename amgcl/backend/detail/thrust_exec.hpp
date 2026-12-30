#ifndef AMGCL_BACKEND_DETAIL_THRUST_EXEC_HPP
#define AMGCL_BACKEND_DETAIL_THRUST_EXEC_HPP

/**
 * \file   amgcl/backend/detail/thrust_exec.hpp
 * \brief  Execution policies for the solution phase of the Thrust-based backends.
 *
 * Thrust waits for the device after each algorithm, and allocates device
 * memory for each reduction. Neither is needed during the solution: the
 * kernels go to a single stream, so these are executed in order, and the
 * scratch space may be kept between the reductions. The host only has to wait
 * when it needs a result.
 *
 * AMGCL_GPU_ASYNC_OPS enables both optimizations. A kernel may then still be
 * running when the call returns, so an application that accesses the vectors
 * from another stream, another device, or directly from the host should call
 * cudaStreamSynchronize() (hipStreamSynchronize()) for the default stream
 * first. Copying a vector to the host memory with Thrust is always safe.
 *
 * The macro has no effect together with AMGCL_GPU_AWARE_MPI, because an MPI
 * library accesses the device memory without looking at the stream.
 */

#include <cstddef>

#include <thrust/device_vector.h>
#include <thrust/execution_policy.h>

#if defined(AMGCL_GPU_ASYNC_OPS) && !defined(AMGCL_GPU_AWARE_MPI)
#  define AMGCL_GPU_ASYNC_ENABLED
#  include <map>
#  include <new>
#  include <utility>
#  include <thrust/device_malloc.h>
#  include <thrust/device_free.h>
#  if THRUST_DEVICE_SYSTEM == THRUST_DEVICE_SYSTEM_CUDA
#    include <cuda_runtime.h>
#    include <thrust/system/cuda/execution_policy.h>
#  elif defined(THRUST_DEVICE_SYSTEM_HIP) && THRUST_DEVICE_SYSTEM == THRUST_DEVICE_SYSTEM_HIP
#    include <hip/hip_runtime.h>
#    include <thrust/system/hip/execution_policy.h>
#  endif
#endif

namespace amgcl {
namespace backend {
namespace detail {

#ifdef AMGCL_GPU_ASYNC_ENABLED

/// Keeps the scratch space of the reductions.
/**
 * There are only a few different sizes, since these depend on the type of the
 * result. The memory belongs to the device that was active when it was
 * allocated, and is released when the thread exits.
 */
class scratch_pool {
    public:
        typedef char value_type;

        scratch_pool() {}
        scratch_pool(const scratch_pool&) = delete;
        scratch_pool& operator=(const scratch_pool&) = delete;

        ~scratch_pool() { clear(); }

        char* allocate(std::ptrdiff_t n) {
            if (n < 1) n = 1;
            const key k(device(), n);
            auto f = idle.find(k);
            char *p;
            if (f != idle.end()) {
                p = f->second;
                idle.erase(f);
            } else {
                p = thrust::raw_pointer_cast(thrust::device_malloc<char>(n));
                if (!p) throw std::bad_alloc();
            }
            busy[p] = k;
            return p;
        }

        void deallocate(char *p, std::size_t) {
            auto b = busy.find(p);
            idle.insert(std::make_pair(b->second, p));
            busy.erase(b);
        }

        /// Releases the memory that is not used at the moment.
        void clear() {
            for(auto &i : idle) {
                // Nothing can be done if this fails.
                try {
                    thrust::device_free(thrust::device_ptr<void>(static_cast<void*>(i.second)));
                } catch(...) {}
            }
            idle.clear();
        }

        /// The pool of the current thread.
        static scratch_pool& get() {
            static thread_local scratch_pool pool;
            return pool;
        }

    private:
        typedef std::pair<int, std::ptrdiff_t> key;

        std::multimap<key, char*> idle;
        std::map<char*, key> busy;

        static int device() {
            int id = 0;
#if THRUST_DEVICE_SYSTEM == THRUST_DEVICE_SYSTEM_CUDA
            cudaGetDevice(&id);
#elif defined(THRUST_DEVICE_SYSTEM_HIP) && THRUST_DEVICE_SYSTEM == THRUST_DEVICE_SYSTEM_HIP
            hipGetDevice(&id);
#endif
            return id;
        }
};

#if THRUST_DEVICE_SYSTEM == THRUST_DEVICE_SYSTEM_CUDA
/// For the algorithms that do not return a value.
inline auto kernel_policy() -> decltype(thrust::cuda::par_nosync) { return thrust::cuda::par_nosync; }

/// For the reductions. The host still waits for the result, but only once.
inline auto reduction_policy() -> decltype(thrust::cuda::par_nosync(scratch_pool::get())) {
    return thrust::cuda::par_nosync(scratch_pool::get());
}
#elif defined(THRUST_DEVICE_SYSTEM_HIP) && THRUST_DEVICE_SYSTEM == THRUST_DEVICE_SYSTEM_HIP
inline auto kernel_policy() -> decltype(thrust::hip::par_nosync) { return thrust::hip::par_nosync; }

inline auto reduction_policy() -> decltype(thrust::hip::par_nosync(scratch_pool::get())) {
    return thrust::hip::par_nosync(scratch_pool::get());
}
#else
inline auto kernel_policy() -> decltype(thrust::device) { return thrust::device; }
inline auto reduction_policy() -> decltype(thrust::device) { return thrust::device; }
#endif

#else // AMGCL_GPU_ASYNC_ENABLED

inline auto kernel_policy() -> decltype(thrust::device) { return thrust::device; }
inline auto reduction_policy() -> decltype(thrust::device) { return thrust::device; }

#endif

} // namespace detail
} // namespace backend
} // namespace amgcl

#endif
