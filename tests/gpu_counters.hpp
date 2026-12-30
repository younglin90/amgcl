#ifndef TESTS_GPU_COUNTERS_HPP
#define TESTS_GPU_COUNTERS_HPP

// Counts the calls to the CUDA runtime made from the code of a test. The
// calls made inside of the vendor libraries are not visible here.
//
// The target should be linked with the options from AMGCL_GPU_COUNTERS, see
// CMakeLists.txt. Without these (or with another Thrust device system) all of
// the counters stay zero, and enabled is false.

#include <cstddef>
#include <iostream>

struct gpu_counters {
    long kernels, syncs, allocs, uploads, downloads, copies;
    size_t upload_bytes, download_bytes;

    // Analysis phase of the cuSPARSE triangular solves and factorizations.
    long analyses;

#ifdef AMGCL_TEST_GPU_COUNTERS
    static const bool enabled = true;
#else
    static const bool enabled = false;
#endif

    static gpu_counters& now() { static gpu_counters c = {}; return c; }
    static void reset() { now() = gpu_counters(); }

    void transfer(size_t bytes, int kind) {
        switch(kind) {
            case 1:  ++uploads;   upload_bytes   += bytes; break;
            case 2:  ++downloads; download_bytes += bytes; break;
            default: ++copies;
        }
    }

    friend std::ostream& operator<<(std::ostream &os, const gpu_counters &c) {
        return os << "kernels " << c.kernels << ", syncs " << c.syncs
            << ", allocations " << c.allocs
            << ", to device "   << c.uploads   << " (" << c.upload_bytes   << " B)"
            << ", to host "     << c.downloads << " (" << c.download_bytes << " B)"
            << ", on device "   << c.copies
            << ", analyses "    << c.analyses;
    }
};

#ifdef AMGCL_TEST_GPU_COUNTERS
#include <cuda_runtime.h>

#define AMGCL_COUNT_CALL(name, args, call, action)                             \
    extern "C" __attribute__((weak)) cudaError_t __real_##name args;           \
    extern "C" cudaError_t __wrap_##name args {                                \
        action;                                                                \
        return __real_##name call;                                             \
    }

AMGCL_COUNT_CALL(cudaStreamSynchronize, (cudaStream_t s), (s), ++gpu_counters::now().syncs)
AMGCL_COUNT_CALL(cudaDeviceSynchronize, (), (), ++gpu_counters::now().syncs)
AMGCL_COUNT_CALL(cudaMalloc, (void **p, size_t n), (p, n), ++gpu_counters::now().allocs)
AMGCL_COUNT_CALL(cudaMemcpy,
        (void *d, const void *s, size_t n, cudaMemcpyKind k), (d, s, n, k),
        gpu_counters::now().transfer(n, k))
AMGCL_COUNT_CALL(cudaMemcpyAsync,
        (void *d, const void *s, size_t n, cudaMemcpyKind k, cudaStream_t t), (d, s, n, k, t),
        gpu_counters::now().transfer(n, k))

// The name depends on the version of the toolkit, hence the weak symbols.
AMGCL_COUNT_CALL(cudaLaunchKernel,
        (const void *f, dim3 g, dim3 b, void **a, size_t m, cudaStream_t t), (f, g, b, a, m, t),
        ++gpu_counters::now().kernels)
AMGCL_COUNT_CALL(__cudaLaunchKernel,
        (void *f, dim3 g, dim3 b, void **a, size_t m, cudaStream_t t), (f, g, b, a, m, t),
        ++gpu_counters::now().kernels)

#undef AMGCL_COUNT_CALL

#ifdef AMGCL_TEST_CUSPARSE_COUNTERS
#include <cusparse_v2.h>

#define AMGCL_COUNT_ANALYSIS(name, args, call)                                 \
    extern "C" cusparseStatus_t __real_##name args;                            \
    extern "C" cusparseStatus_t __wrap_##name args {                           \
        ++gpu_counters::now().analyses;                                        \
        return __real_##name call;                                             \
    }

AMGCL_COUNT_ANALYSIS(cusparseSpSV_analysis,
        (cusparseHandle_t h, cusparseOperation_t o, const void *a,
         cusparseConstSpMatDescr_t A, cusparseConstDnVecDescr_t x, cusparseDnVecDescr_t y,
         cudaDataType t, cusparseSpSVAlg_t g, cusparseSpSVDescr_t d, void *b),
        (h, o, a, A, x, y, t, g, d, b))
AMGCL_COUNT_ANALYSIS(cusparseDcsrilu02_analysis,
        (cusparseHandle_t h, int m, int nnz, const cusparseMatDescr_t d, const double *v,
         const int *p, const int *c, csrilu02Info_t i, cusparseSolvePolicy_t s, void *b),
        (h, m, nnz, d, v, p, c, i, s, b))
AMGCL_COUNT_ANALYSIS(cusparseScsrilu02_analysis,
        (cusparseHandle_t h, int m, int nnz, const cusparseMatDescr_t d, const float *v,
         const int *p, const int *c, csrilu02Info_t i, cusparseSolvePolicy_t s, void *b),
        (h, m, nnz, d, v, p, c, i, s, b))

#undef AMGCL_COUNT_ANALYSIS
#endif
#endif

#endif
