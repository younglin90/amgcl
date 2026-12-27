# AMGCL optimization tracking

Baseline 7c4255ae8af39560683946eb2d5d9e85b1f9a0e6. Open includes prior
implementations pending audit and comparison. Verified requires a build,
correctness checks and matched performance evidence. A hardware dependency
does not count as a pass.

| Priority | Scope | State | Evidence or dependency |
|---:|---|---|---|
| 1 | MPI phase profiling | In progress | Per-level timers, CSV and PMPI interception. Poisson smoke 1/2/4/8 passed. CFD overhead pending. |
| 2 | Benchmark controls and host interference | In progress | mpi_bench_host.py records pinning and guest steal. Two unit tests and noncontiguous affinity check passed. NUMA unavailable. |
| 3 | Halo and interior SpMV overlap | In progress | Existing local SpMV overlaps exchange. Direct receive path tested on 1/2/4/8. Progress experiments pending. |
| 4 | Halo packing and message aggregation | In progress | Removed builtin ghost unpack. Point-to-point and neighborhood tests passed. Traffic validation open. |
| 5 | Wait and synchronization reduction | In progress | Wait instrumentation available. Synchronization audit pending. |
| 6 | Global reduction fusion | In progress | Pipelined CG startup fusion. Large tests pending. |
| 7 | Pipelined CG | In progress | Pipelined CG regression test pending. |
| 8 | Pipelined BiCGStab | In progress | New opt-in FP64 right-preconditioned implementation. Smoke 1/2/4/8 passed, large tests pending. |
| 9 | Active coarse communicators | Open |  |
| 10 | Cost-aware rank merging | Open |  |
| 11 | Hierarchical MPI | Open |  |
| 12 | Weighted load balancing | Open |  |
| 13 | Rank sensitivity of convergence | Open |  |
| 14 | Distributed spectral estimation | Open |  |
| 15 | Adaptive damping | Open |  |
| 16 | Overlapping Schwarz | Open |  |
| 17 | Selective overlap | Open |  |
| 18 | Adaptive pivot repair | Open |  |
| 19 | Coarse correction | Open |  |
| 20 | Coarse solver selection | Open |  |
| 21 | Operator complexity | Open |  |
| 22 | Interpolation sparsification | Open |  |
| 23 | Adaptive smoothing | Open |  |
| 24 | Cycle choice | Open |  |
| 25 | Graph partitioning | Open |  |
| 26 | Distributed reordering | Open |  |
| 27 | Dynamic repartitioning | Open |  |
| 28 | Communication volume objective | Open |  |
| 29 | NUMA placement | Open |  |
| 30 | Cache-aware ordering | Open |  |
| 31 | SpMV bandwidth | Open |  |
| 32 | Local index compression | In progress | Checked narrowing after ghost renumbering. 32/64 comparison and ownership tests in progress. |
| 33 | Vector fusion | Open |  |
| 34 | RAP workspace reuse | Open |  |
| 35 | MPI and OpenMP tuning | Open |  |
| 36 | OpenMP team reuse | Open |  |
| 37 | Triangular solve scheduling | Open |  |
| 38 | Small-level serial dispatch | Open |  |
| 39 | SIMD | Open |  |
| 40 | Thread load balancing | Open |  |
| 41 | Shared memory halo | Open |  |
| 42 | CPU topology | Open |  |
| 43 | GPU AMG setup | Open | GPU hardware required |
| 44 | GPU sparse formats | Open | GPU hardware required |
| 45 | GPU kernel fusion | Open | GPU hardware required |
| 46 | GPU triangular solves | Open | GPU hardware required |
| 47 | CUDA Graph | Open | GPU hardware required |
| 48 | CUDA-aware MPI | In progress | Virtual CUDA staging pass 1/2/4/8. Direct physical path blocked. |
| 49 | Multi-GPU | In progress | Simulated CUDA MPI ranks tested. Multiple physical GPUs required. |
| 50 | GPU coarse placement | Open | GPU hardware required |
| 51 | Level precision | In progress | Prototype under development. Physical GPU required. |
| 52 | Residual-triggered precision recovery | In progress | Prototype under development. Physical GPU required. |
| 53 | Hierarchy reuse | In progress | Sequence reuse audit in progress. |
| 54 | Partial rebuild | In progress | Partial update implementation in progress. |
| 55 | Warm starts and recycling | In progress | Reprojection implementation in progress. |
| 56 | Nonsymmetric CFD | In progress | Generated upwind transient convection-diffusion benchmark. Production matrix validation pending. |
| 57 | Coupled flow systems | Open |  |
| 58 | Million to ten-million row systems | In progress | Distributed 1M and 10M transient FVM solves passed. Final timings pending. |
| 59 | Multi-node 16/32/64 ranks | Open | Multiple physical hosts required |
| 60 | CI regression checks | In progress | Five unit tests passed. CPU and MPI same-binary smoke passed. Hosted CI pending. |
