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

## Default pressure profile on cfd1

Build mpi_pressure_modes with -DAMGCL_MPI_LEVEL_PROFILE and link
examples/mpi_level_profile_pmpi.cpp once. Example for four ranks

    OMP_NUM_THREADS=1 AMGCL_PROFILE_PREFIX=trial mpiexec -n 4 ./mpi_pressure_modes cfd1.mtx 1
    python3 tests/mpi_profile_summary.py trial 4

The script weights MPI wait by measured phase seconds. It excludes setup,
coarsening, matrix input, outer Krylov operations and other uninstrumented
time. A CSV is written per rank and repetition after the solve. The default
solver below uses ordinary local damping. Timings are seconds.

| Ranks | Iterations | True residual | Total | Setup | Mean level 0 | Level 0 wait | Guest steal |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2 | 83 | 9.46e-9 | 1.227 | 0.294 | 0.672 | 12.0% | 18.5% |
| 4 | 92 | 9.83e-9 | 3.807 | 0.521 | 2.254 | 62.4% | 37.9% |
| 8 | 94 | 9.31e-9 | 7.577 | 1.728 | 3.532 | 88.1% | 40.2% |

The number of iterations increased by 13.3% from two to eight ranks while
the profiled time grew more than sixfold. Time spent waiting for peers is
a substantial component. The runs do not isolate the interconnect.
In a separate uninstrumented ABBA rerun the two-rank reference/candidate
medians were 2.517/2.584 s and the four-rank medians were 7.511/4.162 s.
These contradict the magnitude or direction of the original timing changes.
Enabling Open MPI yield-when-idle did not consistently win both trials on
four ranks. No default scheduling change was made.

The [hosted pressure check](https://github.com/younglin90/amgcl/actions/runs/52119941668)
for the block ILU fixes on 078b37c passed. Paired median time ratios were
1.012/1.009 on cube and 0.991/1.017 on duct for serial/two ranks. All four
iteration counts matched the parent revision.

## SPD pivot experiment

The optional ILU parameter spd_pivot_floor (AMGCL_ENABLE_SPD_PIVOT_FLOOR) sets the minimum eliminated
pivot relative to its own input diagonal, after any requested shift.
It defaults to zero. Positive settings require finite positive diagonals
and real floating-point scalar values. This policy is for SPD systems.
It cannot validate the input or turn an indefinite system into an SPD
operator. Only the incomplete factors are altered.

The four-row SPD regression has an unmodified final ILU pivot of -0.125.
At a ratio of 0.1 and scales 1e-4, 1 and 1e4, preconditioned CG took 4
FP64 iterations and 4 or 5 FP32 iterations. Maximum measured residuals
were below 5e-14 and 8e-6 at one and four OpenMP threads. On cfd1,
ratios 0, 0.05 and 0.15 all took 83 iterations at two ranks and 92 at
four. Total seconds in order 0 / 0.05 / 0.15 / 0 were
3.018 / 3.858 / 2.967 / 2.046 and 2.055 / 3.748 / 2.878 / 3.987,
respectively. These observations do not justify a positive default.

## Isolated active-communicator trial

One rank per virtual CPU, one OpenMP thread, GCC -O2 -march=native,
pressure mode 1. In the alternate mode active_communicators is enabled,
min_per_proc is 1400 and target_rows is 4096 at four and eight ranks.
This differs from the main comparison in compiler flags and placement.
Each row summarizes one ABBA block, two observations per policy.

| Matrix | Ranks | Iterations both | Peak true residual | Median total s standard / alternate | Guest steal % standard / alternate |
|---|---:|---:|---:|---:|---:|
| cfd1 | 4 | 92 | 9.83e-9 | 3.946 / 3.559 | 46.5 / 43.4 |
| cfd2 | 4 | 223 | 9.38e-9 | 6.913 / 6.091 | 32.3 / 32.7 |
| parabolic_fem | 4 | 11 | 5.42e-9 | 1.998 / 1.852 | 45.1 / 40.6 |
| cfd1 | 8 | 94 | 9.32e-9 | 4.043 / 4.764 | 42.2 / 42.2 |
| cfd2 | 8 | 198 | 9.88e-9 | 21.53 / 25.62 | 50.1 / 54.4 |
| parabolic_fem | 8 | 11 | 7.47e-9 | 12.20 / 7.915 | 62.9 / 56.9 |

The change cost extra time on both cfd matrices at eight ranks. Leave
the default intact. A larger set of paired trials on dedicated cores
would be required to distinguish policy effects from scheduling noise.

## Default-path isolation

[Hosted pressure comparison on a5ebc2d](https://github.com/younglin90/amgcl/actions/runs/52121345184)
passed its regression budget, with paired time ratios 1.0068 and 1.0044
on cube and 1.0093 and 1.0140 on duct (serial and MPI 2 respectively).
These are small increases. They do not prove a causal effect. To keep
the default elimination loop unchanged, define AMGCL_ENABLE_SPD_PIVOT_FLOOR
consistently in all translation units to enable the experimental parameter.
With it disabled, preprocessing the pressure_single and mpi_pressure_modes
drivers matched 078b37c after normalizing source paths and blank lines.
