# Experimental GPU paths

See examples/gpu_options.md for the commands that measure these on a real GPU.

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
the overlap. The packing step ran in simulation. The direct device-pointer MPI path remains unverified. No physical GPU timings,
HIP runtime results or cross-device transfer tests are available.

## Asynchronous kernels

Thrust waits for the device after every algorithm and allocates device memory
for every reduction. Define AMGCL_GPU_ASYNC_OPS (for CUDA or HIP) to launch the
vector and matrix kernels of the solution phase without waiting, and to keep
the scratch space of the reductions in a pool that belongs to the host thread.
The host then only waits for the inner products and for the transfers of the
coarsest level. The results do not change, since the kernels are still
executed in order by the default stream. An application that reads the vectors
from another stream or through a raw pointer has to synchronize the default
stream first. The macro has no effect together with AMGCL_GPU_AWARE_MPI, and
the setup phase is not affected.

AMGCL_GPU_FUSED_OPS also covers the projections onto a Krylov basis and the
linear combinations of vectors, eight vectors per kernel. These are used by the
solvers with the classical Gram-Schmidt process (solver.cgs2=true for GMRES,
FGMRES and LGMRES), and by IDR(s).

tests/test_gpu_async.cpp is built with and without the macros, and prints the
number of kernels, synchronizations, allocations and transfers per solution
(see tests/gpu_counters.hpp). The counters do not see the calls made inside of
cuSPARSE. For a 16^3 Poisson problem with smoothed aggregation and SPAI0, two
levels, on the simulated GPU, without and with the three macros:

| Solver | Iterations | Kernels | Synchronizations | Allocations |
|---|---:|---:|---:|---:|
| CG | 13 | 185 -> 185 | 265 -> 108 | 41 -> 0 |
| BiCGStab | 8 | 206 -> 163 | 299 -> 96 | 47 -> 0 |
| GMRES, cgs2 | 13 | 624 -> 205 | 710 -> 110 | 211 -> 0 |

## Sliced ELLPACK format

amgcl/backend/device_sell.hpp has an adapter that keeps the matrices of the
CUDA or HIP backend in the sliced ELLPACK format with 32 rows per slice and
16-bit column distances. The values may be stored as 16-bit numbers:

```cpp
typedef amgcl::backend::cuda<double> SBackend;
typedef amgcl::backend::device_sell<
    amgcl::backend::cuda<float>, amgcl::backend::device_bfloat16> PBackend;
```

The vectors stay the same, so any solver and relaxation may be used. As with
the builtin_sell_bf16 backend, the rounded matrix is only good for the
preconditioner, so the system matrix is passed to the solver explicitly:
solve(*A, rhs, x). The adapter works with device_setup<PBackend>, and then
releases the CSR matrices unless precond.allow_rebuild is set. Bytes per nonzero
of the matrices of smoothed aggregation, 7-point Poisson problem, 100^3:

| Matrix | Rows | CSR, double | CSR, float | 16-bit values |
|---|---:|---:|---:|---:|
| A0 | 1000000 | 12.58 | 8.58 | 4.17 |
| P0 | 1000000 | 13.11 | 9.11 | 4.82 |
| R0 | 121207 | 12.13 | 8.13 | 4.31 |
| A1 | 121207 | 12.13 | 8.13 | 4.31 |
| P1 | 121207 | 12.90 | 8.90 | 4.85 |
| R1 | 7907 | 12.06 | 8.06 | 4.49 |
| A2 | 7907 | 12.06 | 8.06 | 4.36 |

The rows are sorted by length within a window of 256 when that saves at least
10%, distances over 65535 are stored in full, and a matrix with more padding
than nonzeros stays in the CSR format.

## Triangular solves without the level scheduling

The ilu0 relaxation of the CUDA backend solves the triangular systems with
cuSPARSE, which has to process the levels of the graph one after another. There
are 3n of these in each of the factors for a grid with n^3 points. There are
two alternatives:

* amgcl::relaxation::multicolor_dilu (amgcl/relaxation/multicolor_dilu.hpp)
  orders the unknowns by color, and takes 2 colors - 1 kernels that read each of
  the nonzeros once. Works for scalar and block values, CUDA and HIP, with the
  setup on the host or on the device. This is a compile-time choice.
* precond.relax.type=iluk with precond.relax.k=0 is ILU(0) with the solves
  replaced by precond.relax.solve.iters Jacobi iterations.
  precond.relax.solve.damping=1 with four iterations is usually better than the
  defaults (two iterations, 0.72), but reads each nonzero of the factors four
  times.

Iterations to 1e-8 on a 48^3 grid (convection-diffusion with recirculating
flow and upwind differences, Pe is the cell Peclet number, smoothed
aggregation, single precision hierarchy, CG for Pe=0 and BiCGStab otherwise):

| Pe | SPAI0 | ILU(0), exact solves | 2 Jacobi | 4 Jacobi, damping=1 | Multicolor DILU |
|---:|---:|---:|---:|---:|---:|
| 0 | 15 | 9 | 10 | 9 | 10 |
| 1 | 11 | 6 | 7 | 6 | 7 |
| 10 | 25 | 7 | 11 | 8 | 10 |
| 10000 | 44 | 9 | 15 | 12 | 22 |

Dependent steps per application on the finest level: 284 with the levels, 9
kernel pairs with four Jacobi iterations, 11 kernels with the six colors.

## Coarse level on the device

The default direct solver of the CUDA and HIP backends copies the coarsest
right-hand side to the host and the solution back on every visit, and the host
has to wait for the first of the two copies. amgcl::solver::device_dense
(amgcl/solver/device_dense.hpp) multiplies by the explicit inverse instead, so
that a cycle has no transfers at all:

```cpp
typedef amgcl::backend::cuda<double, amgcl::solver::device_dense<double>> Backend;
```

Works with nonsymmetric matrices, blocks, HIP, and device_setup. The memory is
quadratic in the number of coarse unknowns, so coarse_enough is 512 by default.
This may add a level to the hierarchy, and with it iterations. On a 24^3 grid,
examples/gpu_options takes 8 instead of 7 of these for diffusion, and 16 instead
of 11 for convection with the cell Peclet number 10.

## Rebuild with cuSPARSE ILU(0)

The factorization and the two triangular solves of the ilu0 relaxation start
with an analysis of the sparsity pattern. With precond.relax.reuse_analysis=true
the results are kept, and amg::rebuild() only computes the new values, so the
three analyses per level are skipped. The patterns are compared first, and the
relaxation is created from scratch if these differ. Needs CUDA 12.1 or later,
and keeps the work buffer of the factorization between the rebuilds. The
transfer operators and the patterns of the coarse matrices are reused as before.

## Reduction-based multigrid

coarsening::lair with spai0, the drops of the small entries (drop_r, drop_a) and
one_point works with the CUDA and HIP backends, also in single precision and with
device_sell. The setup runs on the host. The rebuild may run on the device with
device_setup: the Galerkin products and the removal of the small entries need no
transfers there, and only the matrix of the coarsest level is copied to the host.

test_lair_cuda checks this on the simulated GPU, and compares the iterations with
the ones of the builtin backend.

## Rebuild in the same memory

rebuild() copies every matrix to the device again, with the memory allocated and
the nonzero pattern sent for the second time. This can be avoided when only the
values change from step to step:

```cpp
Backend::params bprm(handle);
bprm.reuse_pattern = true;

// A is amgcl::backend::crs<double>, and precond.allow_rebuild is set.
Solver solve(A, prm, bprm);
std::shared_ptr<Backend::matrix> As;
amgcl::backend::update_matrix<Backend>(As, A, bprm);

// On each step:
solve.precond().rebuild(A, bprm);
amgcl::backend::update_matrix<Backend>(As, A, bprm);
solve(*As, f, x);
```

* The matrices of the CUDA and HIP backends only receive the values. The sliced
  ELLPACK matrices receive the padded array of the values, that is, about two bytes
  per nonzero with device_bfloat16, and the conversion on the device is skipped.
* With device_setup nothing is allocated either. A matrix that is already on the
  device (backend::device_csr) may be passed to rebuild(), and then only the
  matrix of the coarsest level goes through the host.
* This works for the SPAI0 and ILU(0) relaxation (the latter with
  relax.reuse_analysis=true), device_dense, CPR, CPR-DRS, CPTR, the Schur pressure
  correction, and pressure_transform. The other parts are created again as before.
* The pattern is verified: the host matrices are compared by a 64-bit hash of the
  pattern, and those on the device element by element. The matrix is copied anew
  if the pattern has changed, or if somebody else still refers to the old one.

## Coupled systems

CPR, CPR-DRS, CPTR, the Schur pressure correction and pressure_transform work with
the CUDA and HIP backends, including block values, single precision, the sliced
ELLPACK format, and a hierarchy that is built on the device. The backends of the
two parts may differ in the block size and in the precision, for example

```cpp
typedef amgcl::backend::device_bfloat16 half;
typedef amgcl::static_matrix<float, 4, 4> block;

typedef amgcl::preconditioner::cpr_drs<
    amgcl::amg<
        amgcl::backend::device_setup<amgcl::backend::device_sell<amgcl::backend::cuda<float>, half>>,
        amgcl::coarsening::smoothed_aggregation, amgcl::relaxation::spai0>,
    amgcl::relaxation::as_preconditioner<
        amgcl::backend::cuda<block>, amgcl::relaxation::ilu0>
    > Precond;
```

The splitting of the system matrix is still done on the host. With 16-bit values
pass the matrix to the outer solver explicitly. A nested make_solver may use the
rounded matrices when its solver is preonly, which does not need the matrix.

The Schur pressure correction splits a vector into the two sets of unknowns in a
single kernel, and puts the parts together in another one. The vectors are not
cleared before the nested solvers that ignore the initial guess, such as preonly,
and before the direct solver on the coarsest level.

tests/test_gpu_coupled.cpp compares a single application of each of these with
the builtin backend, before and after rebuild().

## CUDA MPI halo regression

With CUDA and MPI enabled, configure with `-DAMGCL_TEST_MPI_CUDA=ON`
for pinned staging. Add `-DAMGCL_TEST_GPU_AWARE_MPI=ON` to build the
direct-halo variant. Use a CUDA-aware MPI installation for a direct run.

```sh
cmake --build build --target test_mpi_cuda_staging test_cuda_direct_halo
mpiexec -n 2 ./build/tests/test_mpi_cuda_staging
mpiexec -n 4 ./build/tests/test_mpi_cuda_staging
mpiexec -n 4 ./build/tests/test_cuda_direct_halo --require-direct
```

Both executables compare every output row in FP32 and FP64 against exact
integer-valued results over five changing inputs and two beta values.
The ring has simultaneous imports and exports. The second case has
one receiver, one sender and, at four ranks, two isolated ranks. Two rows
reference the same ghost to exercise duplicate remote columns.

Without `--require-direct`, `device halo 0` means the active test used
host buffers on at least one rank. The direct variant can fall back when
Open MPI reports no CUDA support. The flag rejects a single-rank run or
any rank using host staging. The check uses AMGCL's existing runtime
capability query and cannot certify GPU placement, peer access or RDMA.
The test prints the selected device ID per rank.

With NVCC 13.0.88, Open MPI 5.0.7 and vgpu 0.2.3 (one simulated H100
per process), the pinned staging variant passed at 1, 2, 4 and 8 ranks.
The GPU-aware asynchronous build passed at 2 and 4 ranks using the
host fallback (device halo 0). Requiring direct communication on two
ranks exited with status 2 in both builds, as intended.
These tests exercise host-side MPI and simulated device operations. They
provide no physical GPU timing, device-transfer or overlap measurements.
