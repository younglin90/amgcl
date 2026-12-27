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
| 4 | Halo packing and message aggregation | In progress | Optional direct builtin receive. Point-to-point and neighbor tests passed. Mixed timings, default unchanged. |
| 5 | Wait and synchronization reduction | In progress | Wait instrumentation available. Synchronization audit pending. |
| 6 | Global reduction fusion | In progress | Pipelined CG startup fusion under evaluation. |
| 7 | Pipelined CG | In progress | Pipelined CG regression test pending. |
| 8 | Pipelined BiCGStab | In progress | 1M transport 24 iterations on 1/2/4/8. Four-rank regression. See mpi_transport.md. |
| 9 | Active coarse communicators | In progress | Cost merge with active communicators passed 1/2/4/8 smoke. CFD speed open. |
| 10 | Cost-aware rank merging | In progress | Opt-in message and value cost model. See mpi_cost_merge.md. |
| 11 | Hierarchical MPI | In progress | Existing hierarchical dot tested on one host. Multi-node pending. |
| 12 | Weighted load balancing | In progress | Combined row and nonzero weighting tested on small systems. |
| 13 | Rank sensitivity of convergence | In progress | cfd1 default 83/92/94 iterations at 2/4/8. Distributed estimator 89/96/99. |
| 14 | Distributed spectral estimation | In progress | Optional distributed_spd_ilu0 smoke passed 1/2/4/8. CFD iterations regressed. |
| 15 | Adaptive damping | In progress | No default switch after cfd1 comparison. Adaptive selection open. |
| 16 | Overlapping Schwarz | In progress | Restricted and summed one-layer ILU corrections, Thomas reference tests passed. |
| 17 | Selective overlap | In progress | Strong coupling selection and asymmetric overlap tested. Large timing pending. |
| 18 | Adaptive pivot repair | Open |  |
| 19 | Coarse correction | Open |  |
| 20 | Coarse solver selection | Open |  |
| 21 | Operator complexity | Open |  |
| 22 | Interpolation sparsification | Open |  |
| 23 | Adaptive smoothing | Open |  |
| 24 | Cycle choice | Open |  |
| 25 | Graph partitioning | In progress | Opt-in BFS and candidate comparison. External partitioners untested. |
| 26 | Distributed reordering | In progress | Distributed permutation and inverse tested on 1/2/3/4/8 ranks. |
| 27 | Dynamic repartitioning | In progress | Movement penalty and bounded search tested. Large CFD validation pending. |
| 28 | Communication volume objective | In progress | 96-row interleaved path on eight ranks reduced halo from 190 to 14 entries. |
| 29 | NUMA placement | In progress | NUMA detection with affinity fallback tested. Hardware binding unverified. |
| 30 | Cache-aware ordering | Open |  |
| 31 | SpMV bandwidth | Open |  |
| 32 | Local index compression | In progress | Checked local narrowing and storage donation tests passed. Slower 10M total, opt-in only. |
| 33 | Vector fusion | Open |  |
| 34 | RAP workspace reuse | Open |  |
| 35 | MPI and OpenMP tuning | In progress | cfd1, four workers, forward/reverse 1x4, 2x2 and 4x1. See mpi_transport.md. |
| 36 | OpenMP team reuse | Open |  |
| 37 | Triangular solve scheduling | Open |  |
| 38 | Small-level serial dispatch | Open |  |
| 39 | SIMD | Open |  |
| 40 | Thread load balancing | Open |  |
| 41 | Shared memory halo | Open |  |
| 42 | CPU topology | In progress | Three layout unit checks and affinity fallback passed. No physical topology visible. |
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
| 56 | Nonsymmetric CFD | In progress | Manufactured nonsymmetric upwind transient problem. Production CFD validation pending. |
| 57 | Coupled flow systems | Open |  |
| 58 | Million to ten-million row systems | In progress | 1M and 10M numerical tests passed. See mpi_transport.md for timing limits. |
| 59 | Multi-node 16/32/64 ranks | Open | Multiple physical hosts required |
| 60 | CI regression checks | In progress | Five unit tests passed. CPU and MPI same-binary smoke passed. Hosted CI pending. |
