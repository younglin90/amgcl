# Experimental GPU paths

These paths are opt-in. Define AMGCL_GPU_CACHE_DESCRIPTORS for dense
descriptor reuse and AMGCL_GPU_FUSED_OPS for the Thrust kernels. The
test_cuda_batch CMake target enables both. Keep the flags consistent
across translation units.

The generic CUDA and HIP SpMV implementations keep dense descriptors beside
the existing workspace, replacing the vector pointers at each call. As with
the workspace, concurrent calls on a shared matrix are unsupported.
Thrust batches two to five matching real dot products, plus the paired
BiCGStab updates. Other sequences retain the sequential dispatch path.

Compile tests/test_cuda_batch.cu with NVCC, C++17, the repository include
path and cuSPARSE. The test swaps input and output pointers, checks an
aliased vector update and runs reduced-synchronization BiCGStab with a
separately evaluated residual. The three-row simulated CUDA case took
three iterations on both revisions, with relative residual 6.41e-17.

Define both AMGCL_GPU_AWARE_MPI and AMGCL_CUDA_ASYNC_HALO for the optional
MPI path. This requires GPU-aware MPI, a default-stream cuSPARSE handle,
one active exchange per pattern and Thrust with par_nosync. A CUDA event
orders gather after previous vector accesses. Local SpMV is enqueued before
waiting on the packing stream and starting persistent MPI transfers.
An MPI implementation that synchronizes the entire device could negate
the overlap. The packing step ran in simulation. The distributed path was compile-tested only. No physical GPU timings,
HIP runtime results or cross-device transfer tests are available.
