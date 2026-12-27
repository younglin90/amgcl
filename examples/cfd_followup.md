# Follow-up to the parallel validation

Baseline a70e3d4, with 84d3ef2 as the earlier control. The 12 items below refer to the remaining scope after the first round. Experiments were on one shared Linux host. GPU results use a simulator and are functional only.

## Single RHS

The previous 2.93% slowdown was a difference between sample medians. Both versions had the same iteration count. Both copied an already constructed pressure matrix into AMG and sorted rows again. That work predates the reported difference, so it cannot by itself explain that difference. The exceptional-norm fallback does not execute for the ordinary cfd1 load. There is insufficient evidence to attribute the old difference to a specific change.

The experimental FP64 shared-CSR path shares the lifetime of the compact matrix with AMG, skips identity permutation storage, and sorts only if a permutation or an out-of-order row requires it. The shipped default keeps the previous BiCGStab setup policy. The opt-in pressure::solve_cg uses the shared matrix and requires an SPD operator with fixed SPD preconditioning. It rejects mixed precision. Timing used the same manufactured cfd1 RHS from test_pressure, mode 0 only, GCC C++17 with -O3 -march=native -fopenmp -DNDEBUG -DAMGCL_NO_BOOST, one bound thread and passive waiting. The setup timer surrounds the make_solver constructor. End-to-end timing covers pressure::solve, excluding input and independent verification. Values are seconds.

| Six trials per executable | 84d3ef2 | a70e3d4 | Shared-CSR BiCGStab experiment |
|---|---:|---:|---:|
| Initial median setup | 0.523 | 0.514 | 0.415 |
| Initial median total | 2.403 | 2.338 | 2.322 |
| Concurrent build median total | — | 3.550 | 4.406 |
| After-build median setup | — | 0.468 | 0.354 |
| After-build median total | — | 2.720 | 2.825 |

The after-build check saved 24.3% of median setup time and increased total median time by 3.8%. For this reason shared-CSR BiCGStab was not selected as the default. A separate run overlapped a simulator build and had large timing fluctuations. It is included to show the sensitivity of comparisons on this machine. Every one-thread BiCGStab FP64 trial required 50 iterations with independently computed relative residual 7.38638e-9. The experimental four-thread uncolored, colored and mixed modes passed at 50, 67 and 51 iterations respectively. The tolerance was 1e-8.

## Optional CG

The fixed-SPD CG experiment used the same one-thread flags, changing the outer method to CG and sharing the FP64 operator. Median setup was 0.534 s for a70e3d4 and 0.483 s for CG. Median total time was 2.341 s and 2.657 s respectively across six trials each, overlapping a build during part of the run. CG took 81 iterations and reached 7.94569e-9. BiCGStab took 50 and reached 7.38638e-9. These methods do different amounts of work per iteration. The experiment does not demonstrate a general one-thread improvement.

## Coverage and limits

1. **Stopping tests.** The runtime wrapper's verified method supplies a common original-system acceptance check for real host doubles with zero initial guess. Nine iterative algorithms passed for RHS scales 1e-170, 1 and 1e155. A deliberately insufficient preonly action was rejected. Raw template algorithms keep their internal criteria.
2. **OpenMP.** block_gcr keeps one team active throughout the iteration loop. Other solver families retain their separate parallel regions.
3. **Cache.** host_operator uses a Linux L1 data-cache query or 32 KiB fallback for the block traversal tile. This is a sizing heuristic. No cache speedup is inferred.
4. **Format selection.** Automatic selection detects complete aligned dense blocks of width 2, 3, 4, 5, 6 or 8 in balanced matrices with at least 128 rows. Explicit blocked mode validates the layout. Weighted CSR and SELL remain available. The original CSR is retained, increasing storage with packed formats.
5. **MPI.** Explicit nonnegative locality colors exercise leader reduction across groups, including uneven group sizes. The partition test passed at 1, 3, 4 and 8 ranks. The pipeline sweep exercised 1, 2 and 4 ranks with 1 and 2 threads. No inter-node measurement was possible.
6. **Device setup.** Include cuda_coarse.hpp and choose cuda<T,cuda_coarse_cholesky<T>> with device_setup for small SPD coarse grids. Default threshold 128, maximum 256. The native factory avoids the coarse matrix download. The scalar int32 cuSPARSE ILU constructor accepts device CSR iterators and was compiled with CUDA 13. No numerical ILU result is claimed. Region labels and some other setup paths still require the host.
7. **Device scalars.** cuda_small_cg uses a single CTA and device-resident reductions, convergence, residual replacement and status for up to 256 rows. Device pointers and a valid SPD matrix are required. Four scales including zero passed in simulation. General large-grid Krylov solvers still synchronize scalars with the host.
8. **Multiple GPUs.** On simulated H100 devices, rank 0 selected device 0 and rank 1 selected device 1. Five repeated halo products passed with pinned staging. This does not establish physical peer bandwidth, GPUDirect or CUDA-aware MPI support.
9. **Topology.** tests/rank_affinity.py is an optional launcher inside mpiexec. It selects a visible GPU by node-local rank and a nearby active RDMA port by PCI path, preserving an explicit UCX_NET_DEVICES setting. Use UUID visibility or matching CUDA and nvidia-smi index orders. Synthetic topology checks passed. MIG and hardware affinity remain untested.
10. **Multiple RHS.** Restarted block GCR shares an orthonormal image basis, reorthogonalizes twice and drops dependent directions. Tests include duplicate, zero and 1e-170 loads, 1/4/8 threads, and six block sizes. This unpreconditioned option is separate from the sequential session.
11. **CFD.** test_oseen constructs a 2D periodic staggered-grid constant-coefficient Oseen system and applies the Schur complement through velocity solves. PCD and LSC recovered the manufactured pressure with worst RMS error 1.43e-14 on 6x6 and 12x12 grids. Wall boundaries, variable coefficients and production cases remain untested.
12. **Memory and races.** ASan and UBSan passed for block GCR, host operators and Oseen. The standalone leak sanitizer could not work under ptrace. Valgrind on the single-thread block test reported zero errors and zero lost bytes, with 296 reachable bytes. Plain GCC TSan emitted warnings across OpenMP barriers. LLVM OpenMP with Archer and TSan passed the four-thread block test with non-instrumented modules ignored. This is targeted coverage, not a global race-free guarantee.

## Final integrated test

Build tests/test_pressure.cpp with GCC -O1 -std=c++17 -DAMGCL_NO_BOOST -I. -fopenmp and run with cfd1.mtx, OMP_NUM_THREADS=4 and OMP_WAIT_POLICY=PASSIVE. In three fixed-order runs, the default FP64 BiCGStab mode 0 took 4.69710, 4.12664 and 2.89903 seconds. FP64 solve_cg mode -3 took 3.07637, 3.75913 and 2.71002 seconds. The median reduction was 25.45%. All three runs returned 50 iterations at 7.38646e-9 and 81 iterations at 7.94569e-9 respectively. This is a within-build method comparison with a small sample and possible order effects. Do not compare these absolute times to the single-thread -O3 build. The default method remains BiCGStab.
