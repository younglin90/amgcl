# Pressure and transport measurements

Interim evidence for the 60-item tracker. These measurements do not establish
regression-free performance. GPU and multi-host results are still outstanding.

## MPI pressure

Compared 7c4255a to a local build of 115439d with the pending shared halo,
pipelined CG and SPD pivot floor changes. Shared halos, direct receives and
pivot repair were off and the driver used ordinary CG. Both builds used
GCC -O2 -DNDEBUG -fopenmp -std=c++17 with the same mpi_pressure_modes
source and pressure policy 1. Each rank was pinned to a separate vCPU,
one OpenMP thread per rank. Elapsed time is maximum partition + setup +
solve time, excluding matrix file input, generation of the RHS and external
residual checks. Matrix Market inputs are cfd1, cfd2 and parabolic_fem.

One consecutive reference/candidate pair per case. Concurrent compilation,
other trials and guest steal varied. Run order was fixed. Compare numerical
results here, not production speed. Steal is the mean percentage reported by
mpi_bench_host.py for the assigned vCPUs during each process launch.

| Matrix | Ranks | Iterations both | True relative residual both | Setup s old/new | Total s old/new | Steal % old/new |
|---|---:|---:|---:|---:|---:|---:|
| cfd1 | 1 | 76 | 7.86208e-09 | 1.510 / 0.815 | 3.632 / 3.274 | 56.2 / 46.1 |
| cfd1 | 2 | 83 | 9.46341e-09 | 0.272 / 1.075 | 1.235 / 4.142 | 13.2 / 38.9 |
| cfd1 | 4 | 92 | 9.8264e-09 | 0.499 / 0.537 | 3.011 / 3.469 | 21.4 / 16.8 |
| cfd1 | 8 | 94 | 9.31264e-09 | 0.871 / 0.946 | 10.216 / 15.633 | 39.2 / 51.9 |
| cfd2 | 1 | 182 | 9.95135e-09 | 1.774 / 1.220 | 13.249 / 8.918 | 36.1 / 25.1 |
| cfd2 | 2 | 141 | 9.88225e-09 | 0.602 / 0.647 | 6.855 / 5.330 | 43.8 / 36.1 |
| cfd2 | 4 | 221 | 9.79511e-09 | 2.925 / 1.852 | 14.609 / 19.488 | 42.9 / 46.3 |
| cfd2 | 8 | 198 | 9.87634e-09 | 2.841 / 4.095 | 42.901 / 49.844 | 57.2 / 55.0 |
| parabolic_fem | 1 | 14 | 3.04315e-09 | 2.181 / 2.903 | 3.401 / 3.800 | 39.7 / 33.9 |
| parabolic_fem | 2 | 10 | 5.17839e-09 | 1.254 / 1.401 | 3.041 / 1.732 | 40.5 / 19.5 |
| parabolic_fem | 4 | 11 | 5.41506e-09 | 1.881 / 1.207 | 2.400 / 3.291 | 28.3 / 36.2 |
| parabolic_fem | 8 | 11 | 7.4641e-09 | 3.808 / 3.614 | 5.885 / 5.579 | 48.7 / 55.8 |

The iteration changes with rank count were already present at baseline.
For cfd1, changing two to four ranks increased the Krylov count from 83 to
92. At eight ranks only 8,832 rows remain per process. In a separate
instrumented **distributed damping** trial, sum of MPI wait time over
sum of pre-relaxation, residual, restriction, prolongation and post-relaxation
time on level zero grew from 6.9% to 50.9% to 90.3% (2/4/8 ranks).
This measure includes synchronization with descheduled ranks. It cannot
separate scheduling, network latency and workload imbalance. The trial used
89/96/99 iterations. It is not a profile of the default run above.

## Checks on a hosted runner

[Pressure regression run](https://github.com/younglin90/amgcl/actions/runs/52119064393)
on b13b9af compared to its parent 1d7d062. Those revisions use identical
solver headers. This checks the comparison harness and estimates noise.
One warm-up per build and six paired observations in ABBA blocks.

| Grid | Mode | Iterations both | Median seconds old/new | Median paired ratio | Relative MAD |
|---|---|---:|---:|---:|---:|
| Cube | Serial | 4 | 0.19328 / 0.19401 | 1.0069 | 1.44% |
| Cube | MPI 2 | 8 | 0.13343 / 0.13418 | 1.0005 | 0.60% |
| Duct | Serial | 4 | 0.26427 / 0.26422 | 0.9892 | 0.53% |
| Duct | MPI 2 | 9 | 0.21451 / 0.21271 | 0.9998 | 1.73% |

See [transport](mpi_transport.md), [sequence](cfd_sequence.md),
[batched kernels](host_batch.md) and [coupled flow](coupled_flow.md)
for the separate experiments. A faster individual kernel does not imply
a faster pressure solve.
