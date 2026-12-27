# CFD and parallel validation against 84d3ef2

The baseline is the preceding fork master. Timings are local wall seconds on a shared CPU. The example uses manufactured right-hand sides on Rothberg/cfd1. The acceptance test recomputes ||b-Ax||₂ / ||b||₂ in double precision, with a limit of 1e-8. Matrix input and RHS generation are outside the timed region. All figures below are observations, not guarantees.

## Five alternating trials, four OpenMP threads

| Path | Iterations per RHS | Worst relative residual | Median total including setup | Median sum of RHS 0, 2, 3 |
|---|---|---|---|---|
| Original pressure::solve per RHS | 50, 50, 53, 50 | 9.647e-9 | 4.45316 | 3.35715 |
| cfd_session with history 3 | 50, 0, 39, 43 | 8.910e-9 | 2.44814 | 2.44644 |

The first two loads are identical. The final two perturb the solution before forming the load. Excluding the duplicate's elapsed time still uses the same run. This measures reuse of both AMG and projection history against fresh construction. It does not isolate a kernel speedup or compare against every existing reuse API.

On sherman5, cfd_compare cpr3 and fpf3 took 40 and 20 iterations respectively. Relative residuals were 9.84748e-9 and 3.78514e-9. The medians of three solve-only timings were 7.061 and 2.797 ms. This small case is sensitive to scheduling.

## Reproduction

Run from the root with the original headers extracted in /tmp/base. Use the same compiler and machine for both executables.

```sh
mkdir -p /tmp/base
git archive 84d3ef2 | tar -x -C /tmp/base
flags="-std=c++17 -O3 -march=native -DNDEBUG -DAMGCL_NO_BOOST -fopenmp"
g++ $flags -I/tmp/base -DORIGINAL examples/cfd_series.cpp -o /tmp/before
g++ $flags -I. examples/cfd_series.cpp -o /tmp/after
python3 tests/validate_parallel.py series --matrix cfd1.mtx --before /tmp/before --after /tmp/after --repeat 5
mpicxx -std=c++17 -O2 -fopenmp -I. tests/test_mpi_pipeline.cpp -o /tmp/pipe
python3 tests/validate_parallel.py mpi --exe /tmp/pipe --side 64
python3 tests/validate_parallel.py mpi --exe /tmp/pipe --side 64 --weak
MPICXX=mpicxx bash tests/check_host.sh
```

The MPI driver compares single-reduction CG and pipeline CG within the current build. It sorts median maximum-rank solve times. Restrict rank and thread combinations to the allocation. The weak mode scales grid area with ranks. Local runs used one host, 1/2/4 ranks and 1/2 threads. Additional pipeline tests used 1/3/8 ranks, and merge and partition tests used 1/3/4/8. No inter-node scaling conclusion follows. Leak detection was disabled for the ASan run because the local runtime uses ptrace. UBSan was also run on an empty-row Matrix Market case.

## Scope by priority

Each entry describes the actual scope. Optional features require explicit selection. A simulator result establishes only functional coverage for the tested input.

| # | Implementation and limits |
|---|---|
|1|Scaled exceptional L2 norms and RHS normalization in pressure, session and MPI pipeline paths. Identity cases include 1e-170 and 1e155.|
|2|verified_solve accepts a bound real host solver and recomputes the original residual. Existing individual solver stopping tests remain independent.|
|3|Session check_interval restarts a correction from the true residual. Pipeline CG has replace_every.|
|4|Automatic session tries FGMRES after a BiCGStab runtime failure. Only completed calls contribute iteration counts.|
|5|Set check_interval for stagnation detection and fallback between correction blocks.|
|6|Optional symmetric diagonal equilibration of the preconditioner.|
|7|Relative preconditioner diagonal shift. Requires an existing nonzero diagonal. No general pivoting.|
|8|Constant gauge for a connected symmetric Neumann problem with compatible load. Disconnected gauges are unsupported.|
|9|Set spd=false and select flexible for nonsymmetric systems. No automatic non-normality classifier.|
|10|Optional mixed_probe limits the initial float trial. mixed_progress selects continued float correction or double fallback.|
|11|Damped fused ILU(0) sweep on eligible sparsity patterns.|
|12|balance_setup opt-in work estimate for ILU levels. No online calibration.|
|13|Redistributes whole dependency blocks using squared row width.|
|14|One OpenMP team for split and scheduled factorization. Separate regions remain across solver iterations.|
|15|host_operator weighted CSR partitions complete rows by row count plus NNZ.|
|16|Vectorization through the existing sliced backend and fused sweep lanes. No ISA-specific kernel added.|
|17|Slice padding and dependency blocks control work granularity. Cache-size autotuning remains open.|
|18|create_output first-touches weighted output on the same partitions. Requires stable thread binding. No multi-socket measurements.|
|19|Automatic CSR, weighted CSR or SELL. Block format remains explicit.|
|20|Checked session index width with compact columns and ptrdiff_t offsets.|
|21|active_communicators removes empty ranks on coarse levels for standard cycles without rebuild.|
|22|Contiguous block cuts account for work and crossing edges.|
|23|The local SpMV overlaps the halo transfer. Actual MPI progress is implementation dependent.|
|24|Optional MPI_Test between preconditioning and product. No progress thread required.|
|25|Reusable pipeline workspace, optional blocking reduction, true residual checks. Requires fixed SPD preconditioning.|
|26|Hierarchical sums over shared-memory groups and leaders. Only the single-node path ran locally.|
|27|AMGCL_MPI_NEIGHBOR_HALO selects graph collectives. First use must be collective.|
|28|Offline rank/thread sweep ranks measured configurations. No automatic job relaunch inside the library.|
|29|Chunked persistent halo and partition transfers. Other setup and graph counts retain MPI int limits.|
|30|read_partitioned reads Matrix Market once on rank zero and distributes CSR. Root must fit the matrix. No parallel file-system reader.|
|31|Device polynomial diagonal setup and host fallback for region-aware aggregation. Full native AMG coverage remains open.|
|32|Optional CUDA graph capture and replay for polynomial preconditioning.|
|33|Reusable per-instance device scratch. No global allocator pool.|
|34|Device weight can change across graph replays. Krylov convergence still uses host scalars.|
|35|Fused CUDA BiCGStab operations tested in both reduction modes.|
|36|Fixed Jacobi polynomial approximate inverse. Requires a stable weight. No new device ILU factorization.|
|37|GPU-aware asynchronous halo compiled. Direct device MPI transfers need physical validation.|
|38|Pinned scalar staging tested with two MPI ranks on one simulated device. Include cuda_staging.hpp before instantiation.|
|39|Node-local GPU mapping with explicit device order. Automatic NIC affinity remains open.|
|40|FP32 and FP64 polynomial arithmetic on double I/O. No measured physical GPU speedup.|
|41|A-image orthonormal session history with double orthogonalization.|
|42|Optional Eigen recycled_gmres carries harmonic Ritz vectors between solves. Tested on a small real nonsymmetric system.|
|43|Disable carry for deflation only across restarts.|
|44|set_matrix reuses unchanged operators, rebuilds matching graphs with small drift, resets for larger changes or a failed solve.|
|45|Pointwise block grouping with physical labels. No automatic block detection.|
|46|CPR post_smooth enables a second full-system correction.|
|47|PCD applies supplied pressure operators. The caller owns boundary conditions, gauge and inverse actions.|
|48|Matrix-free LSC middle product. Both commutators have algebraic tests only.|
|49|region labels prevent cross-material strong edges on the first grid.|
|50|solve_many shares setup and history sequentially. No simultaneous block Krylov method.|
|51|Matrix Market dimension, index, count and empty-row checks.|
|52|check_host.sh checks 15 host and optionally seven MPI headers independently.|
|53|Host ASan and UBSan smoke checks. No successful leak or race detector run claimed.|
|54|Tests include extreme scales, false solver success, gauge, updates and independent residuals.|
|55|Alternating series timing driver exits on residual failure or excessive median slowdown. Default limit 1.05.|
|56|Single-host strong and weak MPI sweeps with per-configuration times.|
|57|Simulator workflow targets for batch and graph tests. Physical CUDA, HIP and remote CI results remain unverified.|
|58|Session runtime method choice, ILU and CPR parameters. No global registry of every experimental path.|
|59|AMGCL_CFD_LIBRARY builds the real CPU C ABI. Python ctypes and Fortran bindings use zero-based CSR.|
|60|Per-object byte estimates for session, host operator, pipeline and polynomial scratch. These exclude allocator overhead and transient peak RSS.|

Use a separate session per concurrent caller. Input must be full sorted square CSR without duplicate columns. The session starts from a zero guess plus retained history. Explicitly select a suitable solver and preconditioner for the PDE. The tests cover a subset of matrices and build configurations.

## One-shot cross-check

A separate paired run used the same 84d3ef2 pressure test source restricted to modes 0 and -1, built against each header tree. One bound OpenMP thread, passive waiting, eight samples per version with alternating AB/BA order, no history. The compact double median changed from 1.569715 to 1.615755 seconds (+2.93%). Its observed ranges were 1.266–1.781 and 1.333–1.789 seconds. Mixed precision changed from 1.617290 to 1.595470 seconds (-1.35%). Both versions took 50 iterations with relative residuals 7.38638e-9 and 6.76106e-9 respectively. The small differences vary with scheduling. There is no demonstrated uniform speedup for a single RHS.
