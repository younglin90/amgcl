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

## Matched master comparison on 0ff0e02

The [hosted comparison](https://github.com/younglin90/amgcl/actions/runs/52121985037)
against a5ebc2d passed all four timing budgets. Paired median ratios were
0.9966 / 1.0042 for cube and 1.0050 / 1.0031 for duct, serial / two ranks.
Iterations stayed at 4 / 8 and 4 / 9 respectively.

The following separate comparison uses the initial 7c4255a baseline and
0ff0e02, with the same GCC options and pressure policy as above. Run
tests/mpi_bench_host.py -n N DRIVER MATRIX 1 in reference, candidate,
candidate, reference order. Each entry gives the mean of two observations
per revision. Setup includes partitioning. Steal is the mean across the
pinned guest CPUs over the application lifetime, including input.

| Matrix | Ranks | Iterations old / new | Peak true residual | Setup s old / new | Total s old / new | Total change | Steal % old / new |
|---|---:|---:|---:|---:|---:|---:|---:|
| cfd1 | 1 | 76 / 76 | 7.86e-09 | 0.630 / 0.651 | 2.061 / 2.404 | +16.6% | 28.6 / 31.9 |
| cfd1 | 2 | 83 / 83 | 9.46e-09 | 0.411 / 0.628 | 2.246 / 1.774 | -21.0% | 32.9 / 32.6 |
| cfd1 | 4 | 92 / 92 | 9.83e-09 | 0.467 / 0.574 | 2.165 / 2.112 | -2.5% | 34.0 / 34.8 |
| cfd1 | 8 | 94 / 94 | 9.31e-09 | 1.188 / 1.428 | 6.527 / 5.574 | -14.6% | 58.6 / 59.2 |
| cfd2 | 1 | 182 / 182 | 9.95e-09 | 1.211 / 0.971 | 7.761 / 6.972 | -10.2% | 32.0 / 28.8 |
| cfd2 | 2 | 141 / 141 | 9.88e-09 | 0.864 / 0.519 | 4.170 / 3.071 | -26.4% | 28.9 / 8.4 |
| cfd2 | 4 | 221 / 221 | 9.8e-09 | 0.447 / 0.747 | 3.630 / 6.539 | +80.1% | 23.8 / 43.4 |
| cfd2 | 8 | 198 / 198 | 9.88e-09 | 1.110 / 1.800 | 15.347 / 24.036 | +56.6% | 57.5 / 64.3 |
| parabolic_fem | 1 | 14 / 14 | 3.04e-09 | 2.307 / 1.583 | 3.482 / 2.356 | -32.3% | 34.6 / 27.3 |
| parabolic_fem | 2 | 10 / 10 | 5.18e-09 | 1.178 / 1.066 | 1.526 / 1.737 | +13.8% | 24.1 / 30.3 |
| parabolic_fem | 4 | 11 / 11 | 5.42e-09 | 0.878 / 0.724 | 1.413 / 1.251 | -11.4% | 41.2 / 30.6 |
| parabolic_fem | 8 | 11 / 11 | 7.46e-09 | 0.536 / 0.435 | 0.951 / 0.662 | -30.4% | 47.4 / 44.2 |

### Follow-up for the four increases

Each row below covers two new ABBA blocks, four launches per build.
Values are medians over solves. Steal is recorded once per launch.
The ratio range compares the median total time of each candidate launch
to that of the adjacent reference, pairing AB then BA. For cfd1 use
arguments 1 4 paired on CPU 3. The two coarse policies are equivalent
on one rank. For the other rows use policy 1 with two solves per launch
at two or four ranks and one at eight. A launch that failed before the
solver started due to an existing PRRTE session directory was excluded
and the entire block repeated with isolated temporary directories.

| Matrix | Ranks | Solves per build | Iterations old / new | Setup s old / new | Total s old / new | Steal % old / new | Range of paired ratios |
|---|---:|---:|---:|---:|---:|---:|---:|
| cfd1 | 1 | 16 | 76 / 76 | 0.422 / 0.447 | 2.466 / 2.567 | 31.5 / 29.8 | 0.87–1.10 |
| cfd2 | 4 | 8 | 221 / 221 | 0.618 / 0.753 | 7.726 / 7.899 | 44.0 / 41.7 | 0.90–1.23 |
| parabolic_fem | 2 | 8 | 10 / 10 | 0.719 / 0.839 | 1.164 / 1.344 | 25.5 / 33.6 | 0.49–1.90 |
| cfd2 | 8 | 4 | 198 / 198 | 3.626 / 1.457 | 45.380 / 24.739 | 64.9 / 57.6 | 0.46–1.15 |

All four ranges straddle 1. The initial 80.1% increase for cfd2 on four
ranks shrank to 2.2% in this follow-up. The eight-rank direction reversed.
For cfd1 the median process CPU times were 2.396 / 2.471 s. The median
total minus setup per sample was 1.881 / 1.887 s. Medians of components
do not sum to the median total. The remaining increases are unresolved.
Neither monotone strong scaling nor absence of regressions is established.
The high steal fractions include file input, so they cannot be subtracted
from the solver times to infer uncontended performance.

### Block GCR numerical check

GCC 14.2 with -O3 -march=native -ffp-contract=fast reproduced a failure
at block size 3 where two residuals differed by 7.73e-19. The original
test passed with contraction disabled. The revised test evaluates each
kernel against a separate row formula, scaling the error bound by the
absolute RHS plus the absolute products. This gives no absolute slack for
the zero load. All six block sizes passed with one and four threads and
both contraction settings, retaining the solver tolerance of 1e-8.

## CPU pressure pivot recovery

The default fixed-count estimator used to reject nonpositive inverse ILU
pivots on cfd2. Adaptive estimation already retried with diagonal scaling.
The candidate enables the same single retry for fixed-count pressure
solves. It multiplies the diagonal in the incomplete factorization by
1.05 and rechecks positivity and finiteness. It leaves the matrix and
the power count intact. Outside the pressure interface the new
retry_spd_shift setting defaults to false. That revision did not catch a zero
pivot that aborts elimination itself.

A second check of all valid pivots inside limit_damping was redundant.
The candidate performs that check before constructing the triangular
solver and repeats it only on refactorization. The four-row reference
case checks both failure without retry and agreement with an explicit
shift at three scales in FP32 and FP64. Boost serialization and a build
without Boost passed with one and four threads.

Reference a501bef and candidate used the same tests/pressure_modes.cpp
driver, GCC -O2 -DNDEBUG -fopenmp -std=c++17 -DAMGCL_REFERENCE_ILU.
Here the macro keeps adaptive_damping at its API default for both
builds. Inputs are in original order. One ABBA block per row, one
solve per process. OMP_WAIT_POLICY=PASSIVE and CPUs 0 through threads
minus one. Times are arithmetic means in seconds. Wall time includes
setup, all corrections and internal residual checks. CPU time sums the
threads. Mixed mode includes any FP64 correction. The true residual
is recomputed on the original matrix. Failed launches have no timing.

| Matrix | Threads | Mode | Old iterations | New iterations | Peak new residual | Old wall | New wall | Old CPU | New CPU |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| cfd1 | 1 | FP64 BiCGStab | 49 | 49 | 2.38e-09 | 2.756 | 2.674 | 2.668 | 2.583 |
| cfd1 | 1 | Mixed BiCGStab | 51 | 51 | 7.54e-09 | 2.959 | 3.007 | 2.802 | 2.925 |
| cfd1 | 1 | FP64 CG | 81 | 81 | 7.95e-09 | 2.086 | 1.861 | 2.031 | 1.832 |
| cfd2 | 1 | FP64 BiCGStab | 67 | 67 | 8.01e-09 | 5.165 | 4.959 | 4.997 | 4.884 |
| cfd2 | 1 | Mixed BiCGStab | failed | 68 | 9.49e-09 | failed | 5.840 | failed | 5.730 |
| cfd2 | 1 | FP64 CG | failed | 182 | 9.95e-09 | failed | 6.606 | failed | 6.437 |
| parabolic_fem | 1 | FP64 BiCGStab | 8 | 8 | 7.41e-09 | 2.716 | 2.944 | 2.654 | 2.815 |
| parabolic_fem | 1 | Mixed BiCGStab | 8 | 8 | 7.46e-09 | 2.323 | 2.240 | 2.304 | 2.152 |
| parabolic_fem | 1 | FP64 CG | 13 | 13 | 8.28e-09 | 2.119 | 2.520 | 2.094 | 2.504 |
| cfd1 | 4 | FP64 BiCGStab | 50 | 50 | 7.39e-09 | 2.665 | 4.363 | 3.539 | 5.719 |
| cfd1 | 4 | Mixed BiCGStab | 50 | 50 | 6.38e-09 | 4.249 | 4.112 | 5.839 | 5.638 |
| cfd1 | 4 | FP64 CG | 81 | 81 | 7.95e-09 | 3.844 | 3.078 | 5.571 | 4.234 |
| cfd2 | 4 | FP64 BiCGStab | failed | 69 | 8.39e-09 | failed | 6.666 | failed | 9.977 |
| cfd2 | 4 | Mixed BiCGStab | failed | 72 | 7.66e-09 | failed | 6.305 | failed | 10.651 |
| cfd2 | 4 | FP64 CG | failed | 182 | 9.95e-09 | failed | 9.602 | failed | 14.937 |
| parabolic_fem | 4 | FP64 BiCGStab | 8 | 8 | 7.41e-09 | 4.027 | 2.421 | 9.005 | 4.950 |
| parabolic_fem | 4 | Mixed BiCGStab | 8 | 8 | 7.46e-09 | 2.503 | 2.118 | 5.429 | 4.641 |
| parabolic_fem | 4 | FP64 CG | 13 | 13 | 8.28e-09 | 2.984 | 2.759 | 6.231 | 6.083 |

Increases from the first comparison were retested with three ABBA
blocks, six launches per revision. The middle two time columns below
are medians. Ratios pair adjacent launches and use candidate / reference.
Relative MAD is the median absolute deviation of the ratios divided by
their median. All repeat solves matched the reference iteration count.

| Matrix | Threads | Mode | Old wall s | New wall s | Median paired ratio | Relative MAD | Range |
|---|---:|---|---:|---:|---:|---:|---:|
| cfd1 | 4 | FP64 BiCGStab | 3.433 | 3.515 | 0.902 | 22.8% | 0.61–1.38 |
| parabolic_fem | 1 | FP64 CG | 2.617 | 2.055 | 0.909 | 3.1% | 0.58–0.96 |
| parabolic_fem | 1 | FP64 BiCGStab | 2.194 | 2.253 | 0.993 | 9.2% | 0.88–1.27 |
| cfd1 | 1 | Mixed BiCGStab | 2.597 | 2.819 | 1.057 | 6.7% | 0.89–1.24 |

Reversing order and using CPUs 4 through 7 for ten more pairs gave
median ratios of 1.066 on four-thread cfd1 FP64 BiCGStab and 1.019 on
one-thread cfd1 mixed BiCGStab. With each thread bound to one of CPUs
0 to 3, 16 pairs of cfd1 FP64 BiCGStab had wall medians 3.544 and 3.482 s,
a paired ratio of 1.004 and relative MAD 15.046%. A separate eight pairs,
each using medians of three launches per build, gave 3.536 and 3.212 s,
a paired ratio of 0.891 and relative MAD 25.0%. All 48 solves in that
last comparison took 50 iterations. The wall times cross in both
directions and the spread exceeds the 15% threshold for interpreting
a timing. The cfd2 convergence fix does not establish a speedup.

An independent variant skipped identity permutation construction and
sorting of already ordered rows on the uncolored path. In one ABBA
block four-thread FP64 BiCGStab on cfd1 slowed from 5.543 to 7.118 s
and parabolic_fem mixed slowed from 2.811 to 3.739 s. This variant was
excluded. See [cache experiments](pressure_cache.md) for the cost of
changing the actual order.

The pressure_regression.py driver now supports --threads. A separate
four-thread cfd1 run compared e08db6d with the final pivot retry using
pressure_single, binding threads to CPUs 0 to 3. Four ABBA blocks after
warm-up, three solves per process, gave 50 iterations for both versions.
Median wall times were 3.045 / 3.093 s. The median of the eight paired
ratios was 1.028, relative MAD 8.39%, with zero pairs above 1.20.
Median peak RSS was 175962 / 175914 KiB. This passed the pre-existing
regression budget. It still showed a small measured slowdown. The
reason for retaining the retry is recovery of the five failed cfd2
cases, with unchanged counts for the other 13 cases.

## MPI comparison after the pressure retry

Rebuilt dda591e from its Git tree. Same baseline 7c4255a, flags, input
and ABBA method as for 0ff0e02 above. Independent of the optional polling
and distributed BFS experiments. No default reordering policy was changed.
All 48 solves converged. The two builds took the same iterations at each
rank count. Large increases remain in several cases, especially cfd2 at
eight ranks. High scheduling interference and two samples per build
prevent a regression-free conclusion.

| Matrix | Ranks | Iterations old / new | Peak true residual | Setup s old / new | Total s old / new | Total change | Steal % old / new |
|---|---:|---:|---:|---:|---:|---:|---:|
| cfd1 | 1 | 76 / 76 | 7.86e-09 | 0.829 / 0.781 | 2.951 / 3.093 | +4.8% | 38.0 / 37.3 |
| cfd1 | 2 | 83 / 83 | 9.46e-09 | 0.552 / 0.298 | 2.550 / 1.810 | -29.0% | 31.1 / 26.2 |
| cfd1 | 4 | 92 / 92 | 9.83e-09 | 0.353 / 0.656 | 2.173 / 2.895 | +33.2% | 26.6 / 46.6 |
| cfd1 | 8 | 94 / 94 | 9.31e-09 | 0.586 / 0.473 | 4.105 / 3.424 | -16.6% | 49.9 / 41.7 |
| cfd2 | 1 | 182 / 182 | 9.95e-09 | 1.221 / 0.977 | 7.579 / 8.161 | +7.7% | 32.6 / 36.1 |
| cfd2 | 2 | 141 / 141 | 9.88e-09 | 1.471 / 1.233 | 6.510 / 7.072 | +8.6% | 45.3 / 40.7 |
| cfd2 | 4 | 221 / 221 | 9.8e-09 | 1.906 / 0.913 | 13.756 / 14.444 | +5.0% | 49.8 / 58.7 |
| cfd2 | 8 | 198 / 198 | 9.88e-09 | 1.348 / 1.341 | 14.251 / 26.233 | +84.1% | 55.2 / 64.6 |
| parabolic_fem | 1 | 14 / 14 | 3.04e-09 | 2.124 / 1.787 | 3.265 / 2.693 | -17.5% | 34.1 / 33.3 |
| parabolic_fem | 2 | 10 / 10 | 5.18e-09 | 1.200 / 0.773 | 1.923 / 1.546 | -19.6% | 34.2 / 29.4 |
| parabolic_fem | 4 | 11 / 11 | 5.42e-09 | 0.790 / 0.766 | 1.263 / 1.431 | +13.3% | 48.6 / 33.4 |
| parabolic_fem | 8 | 11 / 11 | 7.46e-09 | 1.318 / 1.994 | 2.263 / 3.541 | +56.5% | 58.1 / 59.4 |

### Rejected cooperative progress trial

The experimental single-thread host kernel called MPI_Testall every
1024 rows until the persistent halo completed. A neighbor variant used
MPI_Test with MPI_Ineighbor_alltoallv. Both still called finish_exchange.
One million upwind rows, 64-bit local columns, GCC -O2 and Open MPI,
forward then reverse order. All 24 solves took 24 iterations with true
relative residual below 8.81e-10. Mean total seconds for the standard
kernel, polling and neighbor polling respectively were 2.049 / 1.926 /
1.821 at one rank, 1.291 / 1.260 / 1.658 at two, 2.573 / 2.004 / 1.831
at four and 3.234 / 2.628 / 1.742 at eight. There is no halo at one
rank. Directed communication, nonzero beta, zero beta with a NaN output,
residuals, FP32 and FP64 passed 15 additional launches including direct
receives, 1/2/4/8 ranks and two ranks with two threads.

Pressure matrices in the same method order, one thread per rank and
two launches per method. All three iteration counts agreed per row.

| Matrix | Ranks | Iterations | Peak true residual | Mean total seconds | Guest steal % |
|---|---:|---:|---:|---:|---:|
| cfd1 | 4 | 92 | 9.83e-09 | 6.810 / 3.973 / 2.898 | 58.5 / 44.7 / 46.4 |
| parabolic_fem | 4 | 11 | 5.42e-09 | 3.215 / 2.595 / 2.816 | 60.1 / 46.1 / 57.8 |
| cfd2 | 4 | 221 | 9.8e-09 | 6.035 / 3.866 / 10.292 | 40.1 / 27.0 / 42.0 |
| cfd1 | 8 | 94 | 9.31e-09 | 4.915 / 8.321 / 11.541 | 46.7 / 62.3 / 70.1 |
| parabolic_fem | 8 | 11 | 7.46e-09 | 4.968 / 6.932 / 4.862 | 56.2 / 61.0 / 58.0 |
| cfd2 | 8 | 198 | 9.88e-09 | 29.182 / 35.651 / 15.547 | 65.9 / 69.3 / 55.9 |

At eight ranks polling increased time on all three pressure matrices.
The neighbor variant helped cfd2 but more than doubled time on cfd1.
Polling remains an unpublished experiment. These measurements cannot
isolate progress overhead from wait time induced by host scheduling.

## Weighted graph partition trial at 095cfd5

MPI FP64 CG with one thread per rank, default pressure layout followed
by two METIS runs and a repeat of the default. All 36 solves passed
the original relative residual tolerance of 1e-8. Both paths used the
same manufactured load and SPD ILU settings as mpi_pressure_modes.
The experimental root partition used METIS_PartGraphKway with seed 42,
a symmetric graph without self-loops, and vertex weights equal to row
length plus one. The root broadcast the permutation, retaining original
order within each part. Both policies used their pressure coarse settings
for the resulting layout. Each rank already had a copy of the full matrix.

Each pair is default / METIS. Cut counts off-rank matrix entries in both
directions. Preparation includes partition, broadcast and local CSR
assembly. Total includes preparation, setup and CG. Times are means of
two maximum-rank measurements per policy. Steal is the mean across
assigned guest CPUs for the whole four-solve launch.

| Matrix | Ranks | Cut | Iterations | Preparation s | Total s | Steal % |
|---|---:|---:|---:|---:|---:|---:|
| cfd1 | 2 | 42736 / 13088 | 83 / 83 | 0.012 / 0.089 | 1.318 / 1.411 | 20.0 |
| parabolic_fem | 2 | 2050 / 2090 | 10 / 14 | 0.295 / 0.435 | 1.574 / 2.645 | 33.8 |
| cfd2 | 2 | 21582 / 18234 | 141 / 199 | 0.070 / 0.164 | 3.843 / 7.155 | 33.3 |
| cfd1 | 4 | 90804 / 33310 | 92 / 87 | 0.026 / 0.113 | 2.088 / 2.673 | 39.3 |
| parabolic_fem | 4 | 6152 / 6182 | 11 / 14 | 0.292 / 0.389 | 0.871 / 1.338 | 44.0 |
| cfd2 | 4 | 72156 / 47164 | 221 / 212 | 0.021 / 0.214 | 8.402 / 5.464 | 38.5 |
| cfd1 | 8 | 195610 / 54980 | 94 / 89 | 0.028 / 0.531 | 12.239 / 14.615 | 63.8 |
| parabolic_fem | 8 | 13156 / 10850 | 11 / 14 | 0.970 / 1.625 | 4.056 / 7.041 | 60.8 |
| cfd2 | 8 | 155394 / 75264 | 198 / 188 | 0.029 / 0.861 | 21.738 / 18.137 | 58.4 |

On cfd1, partitioning reduced cut entries at eight ranks by 72% but
saved only five iterations. The mean preparation penalty was 0.50 s.
The cfd2 two-rank iteration count increased despite a smaller cut.
Seven of nine observed total times increased. Scheduling interference
was substantial. For example, cfd2 default at four ranks took 3.91 and
12.90 s. This experiment does not justify changing the default.

## MPI interface damping sensitivity

We ran 30 additional solves on the same three pressure matrices. Only the existing cut-dependent
0.8 multiplier in amgcl/mpi/relaxation/ilu0.hpp changed. Both the original matrix
and the adaptive power stopping implementation stayed fixed. One launch per
trial. Raw timings are not an acceptance gate due to guest steal and
concurrent compiler activity. All 30 true relative residuals passed 1e-8.

| Operator | MPI | 0.60 | 0.70 | 0.80 reference | 0.90 | 0.95 |
|---|---:|---:|---:|---:|---:|---:|
| cfd1 | 2 | 83 | 83 | 83 | 83 | 83 |
| cfd1 | 4 | 104 | 98 | 92 | 95 | 132 |
| cfd1 | 8 | 105 | 99 | 94 | 107 | 104 |
| cfd2 | 2 | 141 | 141 | 141 | 141 | 141 |
| cfd2 | 4 | 221 | 221 | 221 | 221 | 221 |
| cfd2 | 8 | 224 | 210 | 198 | 213 | 241 |
| parabolic_fem | 2 | - | - | 10 | 10 | 10 |
| parabolic_fem | 4 | - | - | 11 | 11 | 11 |
| parabolic_fem | 8 | - | - | 11 | 11 | 11 |

No candidate beat 0.80 in iterations. Retain current interface multiplier.

## MPI waiting and guest scheduling

The table below separates MPI_Wait plus MPI_Waitall from MPI_Allreduce.
A Linux PMPI probe timed each call between the initial timed barrier and
finalization, including setup, residual verification and teardown. Entries
are rank-summed wall seconds divided by rank-summed wall time for the
interval. One FP64 CG run per condition, one thread per rank. They are
observations of the default path. They include scheduling delays.

| Matrix | Ranks | Wait % | Allreduce % | Guest steal % |
|---|---:|---:|---:|---:|
| cfd1 | 1 | 0.0 | 0.0 | 24.9 |
| cfd1 | 2 | 3.9 | 0.6 | 25.7 |
| parabolic_fem | 2 | 1.6 | 0.3 | 17.8 |
| cfd2 | 2 | 5.2 | 0.4 | 27.6 |
| cfd1 | 4 | 43.0 | 6.4 | 46.1 |
| parabolic_fem | 4 | 9.0 | 3.8 | 42.1 |
| cfd2 | 4 | 45.7 | 6.6 | 44.4 |
| cfd1 | 8 | 57.4 | 20.5 | 53.7 |
| parabolic_fem | 8 | 36.0 | 18.1 | 60.8 |
| cfd2 | 8 | 62.4 | 17.8 | 61.0 |

On cfd1 wait calls per rank fell from about 865 at two ranks to 612 at
four, but their share of elapsed time rose from 3.9% to 43%. The waiting
thread accumulated CPU time for more than 95% of its measured wait duration
on all three eight-rank jobs. Open MPI can keep polling while a peer is
descheduled. Neither these counters nor the guest steal samples determine
how much delay was caused by the host, the network or work imbalance.

A diagnostic PMPI wrapper tested all waits for completion and requested
a one-microsecond sleep between tests after 15 microseconds. In the
four-rank ABBA trial it increased cfd1 from 1.91 to 2.58 s and parabolic_fem
from 0.85 to 1.15 s. At eight ranks it reduced observed time on all three
matrices, but steal also fell. The wrapper is not part of the library.

## Adaptive halo trial

The first local variant applies a 15 microsecond polling interval before sleeps
on all persistent halo exchanges. parabolic_fem slowed down across two
eight-rank blocks. Hold this version. The second local variant waits for 64 calls
on a request set before sampling 16 waits. At least two longer than
500 microseconds enable sleep after 15 microseconds of polling for the
next 64 calls. The process then reenters sampling. The 144-message
delayed-sender test passed and the receiving CPU used 0.329 seconds
instead of 0.515 seconds. Both point-to-point and neighbor collectives
passed tests/test_mpi_communication.cpp on 1/2/4/8 ranks. All timings
below are medians with one ABBA block at 2 and 4 and ABBA plus BAAB at
8 ranks. Solver reference is dda591e, with no edits to its MPI solver
path through a25e72d. All 48 launches passed 1e-8. All pairs have
identical reported iteration counts and true relative residuals.

| Matrix | Ranks | Iterations | Reference / trial total s | Guest steal % |
|---|---:|---:|---:|---:|
| cfd1 | 2 | 83 | 2.722 / 2.400 | 40.5 / 44.3 |
| cfd1 | 4 | 92 | 2.313 / 1.268 | 39.6 / 29.7 |
| cfd1 | 8 | 94 | 8.978 / 6.482 | 63.0 / 62.9 |
| cfd2 | 2 | 141 | 3.743 / 3.665 | 20.9 / 22.9 |
| cfd2 | 4 | 221 | 11.201 / 7.773 | 54.6 / 46.9 |
| cfd2 | 8 | 198 | 11.493 / 8.764 | 52.8 / 45.1 |
| parabolic_fem | 2 | 10 | 1.560 / 1.136 | 21.3 / 18.8 |
| parabolic_fem | 4 | 11 | 1.663 / 1.752 | 42.0 / 41.5 |
| parabolic_fem | 8 | 11 | 3.760 / 1.937 | 63.8 / 52.5 |

The instrumented follow-up recorded 1700/4528 backoff paths on cfd1
and 5920/10312 on cfd2 at eight ranks. parabolic_fem completed only 35
calls per request set at most, so backoff was never enabled. Its variation
illustrates the timing noise. Both trials remain local pending low-noise hardware runs.

## Pinned baseline comparison on the shared VM

Both 7c4255a and a25e72d were rebuilt from archived headers with the
same GCC -O2 FP64 drivers. One CPU thread or two single-thread MPI
ranks, one warmup per executable, six measured pairs in ABBA order.
The solve count and maximum original residual include warmups. Total
seconds are the median of measured launches, each CPU launch itself
using the median of three independent one-shot solves. The guard counts
measured launches with guest steal above 5% on any assigned CPU.
All per-CPU counters were present. Iterations agreed for every solve.

| Grid and mode | Solves | Iterations | Maximum relative residual | Total s baseline / candidate | Over limit out of 12 | Timing |
|---|---:|---:|---:|---:|---:|---|
| cube-cpu | 42 | 4 | 2.15e-09 | 0.4279 / 0.4264 | 12 | inconclusive |
| cube-mpi | 14 | 8 | 7.72e-09 | 0.3300 / 0.3641 | 11 | inconclusive |
| duct-cpu | 42 | 4 | 1.67e-09 | 0.5757 / 0.5571 | 12 | inconclusive |
| duct-mpi | 14 | 9 | 2.34e-09 | 0.6434 / 0.5310 | 12 | inconclusive |

Run tests/pressure_regression.py with --max-steal 0.05 and
--require-conclusive for this acceptance test. All four commands
returned nonzero for inconclusive timing. No iteration or RSS gate
failed. The large difference on duct-mpi cannot be attributed to the
solver with these measurements.

## Recovered host comparison against 7c4255a

Rebuilt 8108a93 and the original baseline with the same driver, GCC -O2,
AMGCL_NO_BOOST and Open MPI 5.0.7. One thread per pinned rank. Setup
includes partitioning. Total includes setup and solve. Times below
are means of two observations per build in ABBA order. A launch counts as noisy
when the peak guest steal across assigned CPUs exceeds 5%.

| Matrix | MPI | Iterations old / new | Max residual | Setup s old / new | Total s old / new | Noisy out of 4 |
|---|---:|---:|---:|---:|---:|---:|
| cfd1 | 1 | 76 / 76 | 7.86e-09 | 0.317 / 0.324 | 1.161 / 1.240 | 4 |
| cfd1 | 2 | 83 / 83 | 9.46e-09 | 0.170 / 0.214 | 0.618 / 0.669 | 0 |
| cfd1 | 4 | 92 / 92 | 9.83e-09 | 0.187 / 0.183 | 0.746 / 0.725 | 3 |
| cfd1 | 8 | 94 / 94 | 9.31e-09 | 0.128 / 0.166 | 0.474 / 0.556 | 2 |
| cfd2 | 1 | 182 / 182 | 9.95e-09 | 0.571 / 0.636 | 3.989 / 4.108 | 4 |
| cfd2 | 2 | 141 / 141 | 9.88e-09 | 0.324 / 0.359 | 2.077 / 1.924 | 3 |
| cfd2 | 4 | 221 / 221 | 9.8e-09 | 0.234 / 0.227 | 2.291 / 2.288 | 2 |
| cfd2 | 8 | 198 / 198 | 9.88e-09 | 0.172 / 0.168 | 1.964 / 1.770 | 1 |
| parabolic_fem | 1 | 14 / 14 | 3.04e-09 | 1.062 / 0.847 | 1.529 / 1.340 | 4 |
| parabolic_fem | 2 | 10 / 10 | 5.18e-09 | 0.521 / 0.453 | 0.755 / 0.740 | 3 |
| parabolic_fem | 4 | 11 / 11 | 5.42e-09 | 0.317 / 0.312 | 0.503 / 0.515 | 2 |
| parabolic_fem | 8 | 11 / 11 | 7.46e-09 | 0.180 / 0.187 | 0.347 / 0.345 | 0 |

### Repeated comparisons with one warmup per build and six measured pairs

| Matrix and rank | Iterations | Max residual | Median total s reference / candidate | Median paired ratio | Noisy out of 12 | Timing |
|---|---:|---:|---:|---:|---:|---|
| cfd1-4 | 92 | 9.83e-09 | 0.7287 / 0.6563 | 0.874 | 6 | inconclusive |
| cfd1-8 | 94 | 9.31e-09 | 0.4928 / 0.5392 | 1.136 | 5 | inconclusive |
| cfd2-4 | 221 | 9.8e-09 | 2.1903 / 2.3298 | 1.028 | 2 | inconclusive |
| cfd2-8 | 198 | 9.88e-09 | 1.5974 / 1.6111 | 1.013 | 4 | inconclusive |
| parabolic_fem-4 | 11 | 5.42e-09 | 0.5015 / 0.4849 | 0.987 | 6 | inconclusive |
| parabolic_fem-8 | 11 | 7.46e-09 | 0.3223 / 0.3054 | 1.005 | 5 | inconclusive |

### Unmerged adaptive halo trial against 8108a93, eight ranks

| Matrix and rank | Iterations | Max residual | Median total s reference / candidate | Median paired ratio | Noisy out of 12 | Timing |
|---|---:|---:|---:|---:|---:|---|
| cfd1 | 94 | 9.31e-09 | 0.4408 / 0.5020 | 1.073 | 8 | inconclusive |
| cfd2 | 198 | 9.88e-09 | 1.6881 / 1.6355 | 0.956 | 2 | inconclusive |

All 272 solves passed independent residual checks, including 112 cube and duct solves outside these tables. The measured 8-rank
totals were lower than 4-rank totals on this host, including both
reference and current in the six-pair run. This reversal from the earlier
high-interference VM happened on unchanged code. The adaptive waiting
trial increased the median paired time ratio on cfd1 and decreased it
on cfd2. No change to the default or publication of the trial is justified.
Both experimental patches remain outside master.

## Galerkin structure reuse across five full rebuilds

Run `test_reuse_kernels --rebuild matrix.mtx` on a real SPD matrix.
The reference coarsener exposes only the three-argument coarse product,
forcing the full symbolic step. The standard smoothed aggregation path
caches AP and RAP on the first rebuild. Both keep the original transfers.
The output includes row count, cache flag, cumulative rebuild seconds,
total seconds, worst external residual and each solve's iterations.

The load is fixed from a known vector on the initial operator. Each update
increases all diagonal entries by 0.01%. The total includes FP64 BiCGStab
and AMG construction, diagonal changes, five rebuilds, six zero-start
solves and independent residual verification. It excludes input and load
generation. Table entries are means of two observations per path in ABBA
order on a shared VM, GCC -O2, passive OpenMP. Each pair lists full then
cached products. This isolates the existing cache on 7c9c1bd, not a
revision speedup.

| Matrix | Threads | Iterations both | Rebuild s | Total s |
|---|---:|---:|---:|---:|
| cube | 1 | 26 | 0.733 / 0.628 | 1.594 / 1.474 |
| duct | 1 | 24 | 1.078 / 0.891 | 2.325 / 2.012 |
| cfd1 | 1 | 244 | 0.852 / 0.797 | 6.724 / 6.801 |
| cfd2 | 1 | 365 | 1.611 / 1.446 | 15.292 / 14.829 |
| parabolic_fem | 1 | 45 | 2.161 / 2.275 | 6.174 / 6.360 |
| cube | 4 | 26 | 0.848 / 0.700 | 1.942 / 1.737 |
| duct | 4 | 24 | 0.884 / 0.866 | 2.121 / 2.112 |
| cfd1 | 4 | 244 | 0.965 / 0.925 | 5.108 / 5.208 |
| cfd2 | 4 | 359 | 1.818 / 1.878 | 12.000 / 12.042 |
| parabolic_fem | 4 | 45 | 1.240 / 1.187 | 3.327 / 3.173 |

All 240 solves matched the per-step iteration counts and passed 1e-8.
Rebuild time fell in eight conditions. Total time fell in five conditions.
A separate experiment retained AP and RAP during initial construction.
On the same five matrices at one and four threads it added 13.96 to
36.45 MiB of initial reported workspace and increased median total time
in six conditions. That experiment used two solves with one diagonal
update to the first eight rows, four sequences per variant, 160 solves
in all. It passed numerical checks but was withheld.

## Pressure CI audit on 7c9c1bd

[Hosted run 52186630371](https://github.com/younglin90/amgcl/actions/runs/52186630371)
compared the same drivers with 7c4255a and 7c9c1bd headers. The six paired
ratios per case gave the following medians. No pair exceeded the configured
steal limit and all four classifications were within budget.

| Grid | Backend | Iterations both | Base median s | Candidate median s | Median paired ratio |
|---|---|---:|---:|---:|---:|
| cube | CPU | 4 | 0.16405 | 0.16400 | 1.0028 |
| cube | MPI 2 | 8 | 0.18177 | 0.18316 | 1.0106 |
| duct | CPU | 4 | 0.23213 | 0.23297 | 0.9928 |
| duct | MPI 2 | 9 | 0.28072 | 0.28153 | 1.0064 |

The budget checks detect large changes. Passing them does not prove
that every candidate time is lower. The Linux regression test now also
runs synthetic driver processes through the supervisor. It verifies a
nonzero return and saved evidence for simultaneous iteration and time
regressions, and rejection of an invalid residual during warmup.

## Phase attribution on 7c9c1bd

The optional `--phases` flag on `tests/mpi_profile_summary.py` splits
each level by solve phase. The denominator of level_fraction is total
rank-seconds on that level. Each wait, collective and start fraction
uses the corresponding phase's rank-seconds. Zero-duration phases
report null ratios. max_rank refers to accumulated phase wall time.
The slowest rank can differ across phases. Do not add their maxima.

For the comparison, build tests/mpi_pressure_modes.cpp twice at -O2
with OpenMP and AMGCL_NO_BOOST. Enable AMGCL_MPI_LEVEL_PROFILE and link
examples/mpi_level_profile_pmpi.cpp only for the instrumented executable.
Use one thread per MPI rank and one solve per invocation with mode 1.
For each prefix read the rank CSV files with and without --phases.

The comparison used a shared, single-host VM. Physical topology was
unavailable. Open MPI used no binding. The first pass ran off then on.
The reverse pass ran on then off in decreasing rank order. An optional
UCX VFS socket was unavailable on the first pass. VFS was disabled
for both binaries in the reverse pass. Times below are two-run means
including setup and solve, excluding CSV output. The last two columns
give forward and reverse percentages separately. The last column is
the fraction of level-zero MPI wait spent prolongating corrections.

| Matrix | Ranks | Steps | True residual | Seconds off / on | Level 0 wait % | Prolongation share of wait % |
|---|---:|---:|---:|---:|---:|---:|
| cfd1 | 1 | 76 | 7.86208e-09 | 1.081 / 1.1057 | 0.0 / 0.0 | n/a |
| cfd1 | 2 | 83 | 9.46341e-09 | 0.6342 / 0.9221 | 7.6 / 12.4 | 13.7 / 8.7 |
| cfd1 | 4 | 92 | 9.8264e-09 | 0.6883 / 0.8368 | 37.5 / 48.2 | 55.8 / 48.9 |
| cfd1 | 8 | 94 | 9.31264e-09 | 0.3863 / 0.3878 | 35.6 / 34.3 | 69.7 / 55.7 |
| cfd2 | 1 | 182 | 9.95135e-09 | 4.0488 / 4.0755 | 0.0 / 0.0 | n/a |
| cfd2 | 2 | 141 | 9.88225e-09 | 1.8309 / 2.0428 | 5.6 / 5.4 | 14.0 / 12.9 |
| cfd2 | 4 | 221 | 9.79511e-09 | 2.2646 / 2.0701 | 24.5 / 30.8 | 48.0 / 34.7 |
| cfd2 | 8 | 198 | 9.87634e-09 | 1.4132 / 1.1297 | 31.7 / 28.6 | 56.3 / 69.2 |
| parabolic_fem | 1 | 14 | 3.04315e-09 | 1.4597 / 1.3563 | 0.0 / 0.0 | n/a |
| parabolic_fem | 2 | 10 | 5.17839e-09 | 0.7673 / 0.6807 | 3.8 / 2.8 | 5.9 / 5.5 |
| parabolic_fem | 4 | 11 | 5.41506e-09 | 0.3988 / 0.4358 | 8.2 / 13.8 | 12.2 / 22.5 |
| parabolic_fem | 8 | 11 | 7.4641e-09 | 0.3326 / 0.3015 | 11.8 / 11.1 | 9.8 / 15.5 |

All 48 solves converged. Each matrix and rank count gave identical
printed residuals and iteration counts across both builds and orders.
All 24 profiles reproduced the original level totals. The sum of phase
shares was one, and the weighted wait and collective fractions matched
the original level fractions on every reported level.

At four ranks cfd1 took 8.5% longer than at two without profiling.
Steps rose from 83 to 92. Prolongation accounted for about half of
finest-level wait at four ranks and at most 14% at two. This locates
waiting in the algorithm. It does not separate late arrival from
transport costs. At eight ranks both cfd1 and cfd2 spent over half
of the finest-level wait in prolongation in both passes. The same
share stayed below 16% for parabolic_fem at eight ranks. The on/off
timing spread is too large to estimate instrumentation overhead
reliably. Detailed JSON is generated offline and has no solver cost.

## Four-rank pressure experiment with two coarse leaders

A 4-rank cfd1 profile showed 2766 coarse rows on rank 0, with no
coarse rows on ranks 1 to 3. The default pressure policy merges domains
below 1400 rows per rank and targets 4096 rows per leader. Reducing the
target to 2048 split those rows into groups of 1352 and 1414. In two
profiled runs per policy with the original 0.80 interface multiplier,
mean accumulated finest-level prolongation wait among ranks without
coarse rows fell from 0.118 to 0.070 s. Coarse work on the busiest rank
fell from about 0.070 to 0.050 s. The waits include time for peers to
reach communication and send data. This experiment does not isolate
network latency or scheduling.

Changing the split alone raised cfd1 iterations from 92 to 93. With
the split enabled, multipliers 0.81, 0.82 and 0.83 used 92, 92 and
91 steps respectively. At 0.84 this rose to 96. The experiment uses
the middle of the three settings that did not raise the count. The
setting was selected on cfd1, so cfd1 is not an independent validation
case. No new matrix classifier or automatic selection is implied.

For a four-rank adaptive pressure run, select the optional smoother
`amgcl::mpi::relaxation::scaled_spd_ilu0<B,82>` and set
`p.repart.target_rows=2048` after setting the pressure repartition
parameters. The percentage applies only under the existing spectral
and cut guards. The original `spd_ilu0<B>` uses 80 percent. Fixed
damping is unchanged. For the test driver, compile the alternate
executable with `-DAMGCL_MPI_SPLIT_LEADERS` and use pressure mode 1.
The alternate driver accepts only four ranks and does not support
the separate paired repartition test.

```sh
mpicxx -O2 -std=c++17 -DNDEBUG -fopenmp -I. tests/mpi_pressure_modes.cpp -o standard
mpicxx -O2 -std=c++17 -DNDEBUG -fopenmp -I. -DAMGCL_MPI_SPLIT_LEADERS tests/mpi_pressure_modes.cpp -o split
export OMP_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
for exe in standard split split standard
do
    mpiexec --bind-to none -n 4 ./$exe cfd1.mtx 1 3
done
```

The measured builds used GCC -O2 and AMGCL_NO_BOOST on Open MPI 5.
Each launch solved three times, giving six observations per executable.
One shared VM, CPU set 0 to 3, no per-rank binding. Both columns
include partitioning, setup and solve. All 60 true residuals passed.

| Matrix | Steps both | True residual standard / split | Standard median s | Split median s | Change |
|---|---:|---:|---:|---:|---:|
| cfd1 | 92 | 9.8264e-09 / 8.58133e-09 | 0.7401 | 0.5860 | -20.8% |
| cfd2 | 221 | 9.79511e-09 / 9.79511e-09 | 2.2043 | 2.0745 | -5.9% |
| parabolic_fem | 11 | 5.41506e-09 / 5.41506e-09 | 0.4301 | 0.4138 | -3.8% |
| cube | 8 | 6.50931e-09 / 6.50931e-09 | 0.1292 | 0.1266 | -2.0% |
| duct | 9 | 3.64705e-09 / 3.64705e-09 | 0.2376 | 0.2233 | -6.0% |

Only cfd1 changed its printed residual. For example cfd2 already used
two active leaders on the first coarse grid. In an earlier runtime
prototype cfd1 improved by 8.3% but cfd2 and cube median times increased
by about 4.4%. The observed differences on the other four matrices
should not be taken as consistent speedups. The runtime prototype was
discarded. The compiled default driver retained byte-identical .text
and .rodata sections versus the 73b921f headers in the tested GCC build.
This check does not extend to other compilers.

### Default path against 7c4255a

Same current driver, native headers from each revision, one launch
per executable in ABBA order, mode 1, one OpenMP worker per rank.
Seconds are means of two observations. CPU affinity was restricted
to the first N virtual CPUs for N ranks. No individual rank binding.
These short comparisons check convergence and report observed timing
on a shared host. They cannot certify a universal absence of regressions.

| Matrix | Ranks | Steps both | Residual both | 7c4255a s | Default s |
|---|---:|---:|---:|---:|---:|
| cfd1 | 1 | 76 | 7.86208e-09 | 1.2954 | 1.3797 |
| cfd1 | 2 | 83 | 9.46341e-09 | 0.7456 | 0.6653 |
| cfd1 | 4 | 92 | 9.8264e-09 | 0.7805 | 0.8223 |
| cfd1 | 8 | 94 | 9.31264e-09 | 0.4281 | 0.4963 |
| cfd2 | 1 | 182 | 9.95135e-09 | 4.2759 | 4.3950 |
| cfd2 | 2 | 141 | 9.88225e-09 | 1.8841 | 1.7791 |
| cfd2 | 4 | 221 | 9.79511e-09 | 1.8550 | 2.0277 |
| cfd2 | 8 | 198 | 9.87634e-09 | 1.5595 | 1.3000 |
| parabolic_fem | 1 | 14 | 3.04315e-09 | 1.5047 | 1.4209 |
| parabolic_fem | 2 | 10 | 5.17839e-09 | 0.7681 | 0.6831 |
| parabolic_fem | 4 | 11 | 5.41506e-09 | 0.4874 | 0.4729 |
| parabolic_fem | 8 | 11 | 7.4641e-09 | 0.2746 | 0.3508 |

Three slower cases were rerun with the pressure regression supervisor.
Each revision had one warmup, followed by six measured pairs. All
residuals passed and no iteration or peak RSS failure was detected.
The paired median time ratios were 1.116 for cfd1 at eight ranks,
1.079 for parabolic_fem at eight ranks and 0.971 for cfd2 at four
ranks. Respectively 8, 7 and 1 of the 12 timed launches exceeded
5% guest steal. All three timing comparisons against 7c4255a are
inconclusive. The new four-rank experiment is opt-in and the tested
default executable code is unchanged from the immediate parent.

## Exact zero during incomplete elimination

Define AMGCL_ENABLE_SPD_ZERO_RETRY consistently across translation
units to opt in. The default build retains the earlier failure behavior.
For the GCC -O2 pressure_modes driver the default .text and .rodata
sections matched f5e0d03 byte for byte. With the flag both sections
matched the experimental build measured below.

The earlier SPD retry checked inverse pivots after elimination. An
exact zero interrupts elimination before that check. For real scalar
ILU with damping iterations and either adaptive damping or explicit
SPD retry, the candidate recognizes this specific exception after all
workers have joined. It clears the recorded failed row and exception,
then refills every factor row from the unmodified operator with the
configured diagonal shift. A second failure propagates. Missing
diagonals, unshifted general ILU without retry, and explicitly shifted
factorizations receive no extra retry.

The manufactured four-row block in test_pivot_floor has diagonal
(1,3,3,1) and symmetric off-diagonal entries A12=A13=A24=1 and
A34=-1 in one-based indexing. After the first elimination its Schur
complement has leading principal minors 2, 3 and 1. ILU(0) loses the
(2,3) fill, so the last pivot is exactly 1 - 1/2 - 1/2. Repeating
4096 independent blocks yields a 16384-row matrix. A matrix-market
run of pressure_modes on this system stopped at a zero pivot for
all six reference configurations at f5e0d03. The candidate converged
in four iterations in all six. Its largest external residual was
3.42e-10. No speed ratio is defined for a failed reference.

| Threads | FP64 BiCGStab s | FP64 CG s | Mixed BiCGStab s |
|---:|---:|---:|---:|
| 1 | 0.00782 | 0.00803 | 0.01054 |
| 4 | 0.01476 | 0.01061 | 0.01316 |

The factor test compares the repaired action and damping against an
explicit shift at three powers of two in FP32 and FP64, checks the
input values, and exercises another zero after the retry. The serial
build and Boost and no-Boost OpenMP builds at 1, 2, 4 and 8 threads
passed. All 15 Boost ILU setup tests passed.

The following comparison uses tests/pressure_modes.cpp with GCC -O2,
adaptive damping, passive OpenMP and the first one or four CPUs.
Each number is a two-run mean in ABBA order. Wall times include setup
and solve. The external check uses the original matrix. Modes b, c and
m are FP64 BiCGStab, FP64 CG and mixed BiCGStab respectively.

| Matrix | Threads | Mode | Steps both | Residual both | f5e0d03 s | Candidate s | Change |
|---|---:|---|---:|---:|---:|---:|---:|
| cfd1 | 1 | b | 46 | 5.65864e-09 | 1.3726 | 1.2989 | -5.4% |
| cfd1 | 1 | c | 79 | 8.03892e-09 | 1.1492 | 1.2741 | +10.9% |
| cfd1 | 1 | m | 47 | 8.86445e-10 | 1.7605 | 1.6743 | -4.9% |
| cfd2 | 1 | b | 67 | 8.00718e-09 | 2.9691 | 2.8690 | -3.4% |
| cfd2 | 1 | c | 182 | 9.95135e-09 | 3.7390 | 3.5061 | -6.2% |
| cfd2 | 1 | m | 68 | 9.48799e-09 | 3.7992 | 3.5737 | -5.9% |
| parabolic_fem | 1 | b | 8 | 9.48883e-09 | 1.1820 | 1.0882 | -7.9% |
| parabolic_fem | 1 | c | 13 | 8.28166e-09 | 1.0712 | 1.0154 | -5.2% |
| parabolic_fem | 1 | m | 8 | 7.45771e-09 | 1.0188 | 1.0615 | +4.2% |
| cfd1 | 4 | b | 46 | 5.65864e-09 | 0.8307 | 0.9292 | +11.9% |
| cfd1 | 4 | c | 76 | 8.95486e-09 | 0.7596 | 0.6940 | -8.6% |
| cfd1 | 4 | m | 47 | 2.13817e-09 | 0.9205 | 0.9732 | +5.7% |
| cfd2 | 4 | b | 69 | 8.39274e-09 | 2.2173 | 2.0665 | -6.8% |
| cfd2 | 4 | c | 182 | 9.95135e-09 | 2.7928 | 2.5487 | -8.7% |
| cfd2 | 4 | m | 72 | 7.65731e-09 | 2.4667 | 2.2944 | -7.0% |
| parabolic_fem | 4 | b | 8 | 9.48883e-09 | 0.6734 | 0.6674 | -0.9% |
| parabolic_fem | 4 | c | 13 | 8.28166e-09 | 0.6450 | 0.6185 | -4.1% |
| parabolic_fem | 4 | m | 8 | 7.4577e-09 | 0.6729 | 0.5526 | -17.9% |

All 72 solves passed. To investigate the four increases, eight more
pairs per condition used randomized balanced order. No iteration count
or printed residual changed. Median wall times and paired ratios below
include all launches. The last column counts pairs in which neither
launch exceeded 5% peak guest steal.

| Matrix | Threads | Mode | Reference s | Candidate s | Median ratio | Low-steal pairs |
|---|---:|---|---:|---:|---:|---:|
| cfd1 | 1 | c | 1.1096 | 1.0890 | 0.9810 | 2/8 |
| cfd1 | 4 | b | 0.8338 | 0.8668 | 1.0416 | 6/8 |
| cfd1 | 4 | m | 0.9522 | 0.9490 | 1.0154 | 5/8 |
| parabolic_fem | 1 | m | 1.1056 | 1.0455 | 0.9328 | 2/8 |

The largest paired median increase was 4.16% on cfd1 with four threads.
Among its six low-steal pairs it was 0.51%. The measurements support
the numerical recovery result. They are insufficient to certify
unchanged timing on a dedicated host.

An additional 16 randomized pairs pinned one OpenMP worker per CPU
on CPUs 0 through 3 for four-thread cfd1 BiCGStab. All 32 solves
took 46 steps with relative residual 5.65864e-9. The reference and
candidate medians were 0.8520 and 0.8663 s. The median paired ratio
was 1.0266, with seven faster pairs and nine slower pairs. For the
five low-steal pairs it was 1.0388. The change is intended for systems
that fail with a zero pivot. It stays disabled by default.

The MPI build with Boost also passed the pressure shift and distributed
ILU tests at 1, 2, 4 and 8 ranks. The repeated-block matrix needed four
CG steps at each rank count. Across the twelve combinations of cfd1,
cfd2 and parabolic_fem with those rank counts, every step count and
printed true residual agreed with the f5e0d03 reference.

## Hosted pressure regression audit through d5f421e

Of the first 25 commits after 7c4255a, 21 have a completed pressure
workflow. The four earlier commits have no pressure results. The
separate general CI workflow succeeded on 14 commits, failed on six
and was cancelled on five. Both workflows passed on d5f421e. A pressure
pass does not override a compiler or test failure in general CI.

The table uses the actual header reference from each job log. Six
runs compare with 7c4255a and 15 with the preceding commit. The four
numeric columns show the median paired candidate / reference ratio
of total seconds. Values above one are slower. Each row links to
its run. All 84 comparisons met the workflow budget and kept the same
median iteration count, respectively 4, 8, 4 and 9. For comparisons
against 7c4255a alone, ratios ranged from 0.9740 to 1.0134. Do not
chain ratios across hosts or use these manufactured grids to infer
large CFD, multi-node or GPU performance.

| Commit | Reference | Cube CPU | Cube MPI | Duct CPU | Duct MPI | General CI |
|---|---|---:|---:|---:|---:|---|
| [d5f421e](https://github.com/younglin90/amgcl/actions/runs/52195482609) | d880c20 | 0.9975 | 1.0026 | 1.0075 | 1.0085 | success |
| [d880c20](https://github.com/younglin90/amgcl/actions/runs/52192293021) | f5e0d03 | 1.0065 | 1.0017 | 0.9996 | 1.0046 | success |
| [f5e0d03](https://github.com/younglin90/amgcl/actions/runs/52190269824) | 73b921f | 1.0010 | 1.0059 | 1.0019 | 1.0036 | success |
| [73b921f](https://github.com/younglin90/amgcl/actions/runs/52188222354) | 7c4255a | 0.9943 | 1.0007 | 0.9985 | 0.9994 | success |
| [7c9c1bd](https://github.com/younglin90/amgcl/actions/runs/52186630371) | 7c4255a | 1.0028 | 1.0106 | 0.9928 | 1.0064 | cancelled |
| [9df77e5](https://github.com/younglin90/amgcl/actions/runs/52185318256) | 7c4255a | 1.0029 | 0.9996 | 1.0134 | 0.9826 | success |
| [e6f9738](https://github.com/younglin90/amgcl/actions/runs/52179847028) | 7c4255a | 1.0017 | 1.0001 | 0.9818 | 0.9740 | success |
| [8108a93](https://github.com/younglin90/amgcl/actions/runs/52147733843) | a1192ef | 0.9945 | 1.0096 | 1.0040 | 0.9973 | success |
| [a1192ef](https://github.com/younglin90/amgcl/actions/runs/52143889714) | 7c4255a | 1.0014 | 1.0100 | 0.9960 | 1.0039 | success |
| [9721ffe](https://github.com/younglin90/amgcl/actions/runs/52140816639) | 7c4255a | 1.0128 | 1.0128 | 0.9907 | 0.9929 | success |
| [a25e72d](https://github.com/younglin90/amgcl/actions/runs/52135667595) | 9efb4a3 | 1.0057 | 1.0020 | 0.9972 | 1.0082 | success |
| [9efb4a3](https://github.com/younglin90/amgcl/actions/runs/52134645665) | 095cfd5 | 1.0152 | 1.0061 | 0.9909 | 1.0290 | success |
| [095cfd5](https://github.com/younglin90/amgcl/actions/runs/52133134437) | dda591e | 0.9960 | 1.0069 | 1.0055 | 0.9861 | cancelled |
| [dda591e](https://github.com/younglin90/amgcl/actions/runs/52130454927) | e08db6d | 1.0143 | 0.9964 | 1.0012 | 0.9984 | success |
| [e08db6d](https://github.com/younglin90/amgcl/actions/runs/52129790381) | 3a05d99 | 0.9843 | 0.9921 | 0.9934 | 1.0012 | cancelled |
| [3a05d99](https://github.com/younglin90/amgcl/actions/runs/52126582708) | a501bef | 0.9982 | 1.0013 | 1.0033 | 1.0266 | success |
| [a501bef](https://github.com/younglin90/amgcl/actions/runs/52123240928) | 0ff0e02 | 1.0049 | 0.9948 | 1.0091 | 0.9943 | success |
| [0ff0e02](https://github.com/younglin90/amgcl/actions/runs/52121985037) | a5ebc2d | 0.9966 | 1.0042 | 1.0050 | 1.0031 | failure |
| [a5ebc2d](https://github.com/younglin90/amgcl/actions/runs/52121345184) | 078b37c | 1.0068 | 1.0044 | 1.0093 | 1.0140 | cancelled |
| [078b37c](https://github.com/younglin90/amgcl/actions/runs/52119941668) | b13b9af | 1.0117 | 1.0088 | 0.9913 | 1.0168 | failure |
| [b13b9af](https://github.com/younglin90/amgcl/actions/runs/52119064393) | 1d7d062 | 1.0069 | 1.0005 | 0.9892 | 0.9998 | failure |

## Pressure tuner experiment pending full validation

This is an unmerged experiment against d5f421e for priorities 21 and
23. Adjacent candidates with the same cycle, coarse threshold, direct
solver setting, transfer drop and smoother type share one hierarchy.
Only the sweep count and extra coarse smoothing flag can vary. Each
eligible pilot starts from zero and is charged the same standalone
setup cost. The winning settings are restored before the second RHS.
An over-budget hierarchy is rejected once for the adjacent group,
and FGMRES allocation is deferred until the first eligible hierarchy.

The rejection test used two ILU V-cycle candidates from pressure_tune,
an all-ones RHS, maximum operator complexity 1.0 and FP64. GCC -O2
with OpenMP, passive waiting and pinned CPUs. Each row contains two
measurements per build in ABBA order, 24 runs in total. All searches
rejected both candidates as required. Times cover construction up to
the expected exception. Memory is peak process RSS including input.

| Matrix | Threads | Rejection seconds d5f421e / trial | Peak MiB d5f421e / trial |
|---|---:|---:|---:|
| cfd1 | 1 | 0.5822 / 0.2280 | 220.1 / 164.0 |
| cfd2 | 1 | 1.1010 / 0.5051 | 366.5 / 269.7 |
| parabolic_fem | 1 | 1.8538 / 0.8948 | 791.1 / 380.1 |
| cfd1 | 4 | 0.6072 / 0.2498 | 222.6 / 165.1 |
| cfd2 | 4 | 1.0003 / 0.4860 | 371.4 / 272.1 |
| parabolic_fem | 4 | 1.0271 / 0.4367 | 796.8 / 381.9 |

No linear solve is timed in that table. In the separate feasible
one-thread cfd1 comparison, both pilots took 87 steps in both builds.
Median calibration was 2.9799 / 2.7913 s. Total including the second
RHS was 4.9300 / 4.7942 s. All four launches exceeded 5% peak guest
steal. An earlier prototype took longer on this case. Timing remains
inconclusive. The remaining feasible matrix and thread combinations
need their outputs checked after an execution interruption. Neither
priority has been counted as verified.

## Rank sensitivity of pressure interpolation

On the original cfd1 ordering the fine operator has 70656 rows.
Consecutive two-, four- and eight-way row splits send 42736, 90804
and 195610 matrix entries off rank, respectively. These are counts
of off-rank CSR entries, not unique halo values. The incomplete
factors are local and omit the off-rank entries. The smoothed
aggregation correction uses the distributed operator. With the
zero-power row-sum estimate, the scaled infinity norm is computed
separately on each rank. The corresponding fine interpolation weights
range from 0.149 to 0.151 at two ranks, 0.149 to 0.168 at four and
0.149 to 0.182 at eight. Thus changing rank count changes both the
local factorization and the transfer operators.

The following probes used the same manufactured sinusoidal load and
started from zero. They diagnose sensitivity without isolating every
effect of partitioning.

* At four ranks changing the initial strength threshold from 0.08
  to 0.03 through 0.07 gave 94 steps each, versus 92. Thresholds
  0.09, 0.10 and 0.12 gave 93, 96 and 112. At 0.14 SPD ILU setup
  failed. No change to this threshold was adopted.
* Varying the local retry shift between 1.005 and 1.05 left the
  default 92 and 94 steps at four and eight ranks unchanged.
  At transfer multiplier 1.4 the same shift probes gave 83 and
  85 steps. The shift setting alone did not explain the gap.
* Eight power iterations for interpolation gave 83 and 85 steps
  on cfd1 but raised cfd2 at four ranks from 221 to 240. A fixed
  1.4 multiplier also raised cfd2 from 141 to 156 at two ranks and
  from 221 to 247 at four. A blanket change would regress both.

### Initial experimental multiplier (superseded)

The first prototype used `p.coarsening.pressure_interpolation=true` with
`estimate_spectral_radius=true`, `power_iters=0` and the default
unit relaxation. The final selection rule follows the ramp tests. The additional
decision runs once when building the first transfer. The coarsener
first sums the off-rank entries. If there is more than one per row
on average, it also takes the maximum of the existing local bounds.
For a maximum at least four it increases the interpolation multiplier
to 1.4 throughout the hierarchy. The local denominators are unchanged.
This does not modify the ILU damping or the coarse repartitioner.
A nonunit explicit relaxation, a positive power count, a single rank
or disabling the option retains the original interpolation weights.

The thresholds are empirical. A large row-sum bound can damp the
transfer excessively, and cross-rank coupling is absent from each
local factor. The extra multiplier is a heuristic for the combination,
not a guarantee of convergence. The three pressure matrices were used
in the parameter screen. They are not independent validation data.
A separate synthetic test raised the bound on rank zero alone by a
diagonal congruence, checked the decision on every rank, tested low
cut and low bound separately and verified a nonunit override. These
tests passed at 1, 2, 3, 4, 8 and 9 ranks, including inactive ranks.

Compile tests/mpi_pressure_modes.cpp with GCC -O2 -DNDEBUG -std=c++17
-fopenmp -DAMGCL_BENCH_TRANSFER and MPI. For example, run

    python3 tests/mpi_bench_host.py --pin-threads -n 4 ./mpi cfd1.mtx 1 8 transfer

The transfer mode alternates default and optional interpolation in
ABBA blocks, keeping repartition enabled in both. The option column
is zero for default and one for selection. This experiment uses
FP64 CG with a maximum of 300 iterations and a true relative residual
limit of 1e-8. Timings are medians of maximum-rank seconds including
partitioning, hierarchy construction, Krylov allocation and solution.
Matrix input, RHS generation and the final independent residual
check are outside the timer. Setup includes partitioning. The last
column reports the highest observed virtual CPU steal fraction.
One worker per rank was pinned on the same shared guest.

### Sinusoidal manufactured solution

The original RHS is A times 1 + sin(0.013 i), with zero-based i.
Each case used four samples per method, plus four more for each case
where the weight changed or the initial median was higher. All 152
samples are retained in the table. Within each pair, the left number
is the default and the right number is the candidate.

| Matrix | Ranks | Samples/arm | Off-rank entries | Steps | Worst true residual | Setup s | Total s | Change | Peak steal |
|---|---:|---:|---:|---|---|---|---|---:|---:|
| cfd1 | 1 | 4 | 0 | 76 / 76 | 7.862e-09 / 7.862e-09 | 0.3424 / 0.2998 | 1.5137 / 1.3880 | -8.3% | 8.2% |
| cfd1 | 2 | 4 | 42736 | 83 / 83 | 9.463e-09 / 9.463e-09 | 0.2110 / 0.1873 | 0.8748 / 0.8514 | -2.7% | 3.1% |
| cfd1 | 4 | 8 | 90804 | 92 / 83 | 9.826e-09 / 9.012e-09 | 0.1853 / 0.1743 | 0.7473 / 0.6524 | -12.7% | 5.4% |
| cfd1 | 8 | 8 | 195610 | 94 / 85 | 9.313e-09 / 9.788e-09 | 0.1250 / 0.1239 | 0.4829 / 0.4479 | -7.2% | 16.9% |
| cfd2 | 1 | 8 | 0 | 182 / 182 | 9.951e-09 / 9.951e-09 | 0.5390 / 0.4976 | 4.4972 / 4.6381 | +3.1% | 8.8% |
| cfd2 | 2 | 4 | 21582 | 141 / 141 | 9.882e-09 / 9.882e-09 | 0.2832 / 0.2811 | 2.2743 / 2.2062 | -3.0% | 6.3% |
| cfd2 | 4 | 4 | 72156 | 221 / 221 | 9.795e-09 / 9.795e-09 | 0.2355 / 0.2238 | 2.4313 / 2.4074 | -1.0% | 7.3% |
| cfd2 | 8 | 8 | 155394 | 198 / 196 | 9.876e-09 / 9.226e-09 | 0.1854 / 0.1754 | 2.0011 / 1.9025 | -4.9% | 5.2% |
| parabolic_fem | 1 | 8 | 0 | 14 / 14 | 3.043e-09 / 3.043e-09 | 0.8228 / 0.7258 | 1.4194 / 1.5392 | +8.4% | 14.7% |
| parabolic_fem | 2 | 8 | 2050 | 10 / 10 | 5.178e-09 / 5.178e-09 | 0.3713 / 0.3828 | 0.6675 / 0.6796 | +1.8% | 9.0% |
| parabolic_fem | 4 | 8 | 6152 | 11 / 11 | 5.415e-09 / 5.415e-09 | 0.2351 / 0.2391 | 0.4246 / 0.4390 | +3.4% | 5.5% |
| parabolic_fem | 8 | 4 | 13156 | 11 / 11 | 7.464e-09 / 7.464e-09 | 0.2068 / 0.1876 | 0.4087 / 0.3242 | -20.7% | 7.2% |

For cfd1 the four-rank run matched the two-rank iteration count.
At eight ranks two more steps were needed. cfd2 still needs more
steps at four than two ranks. No uniform rank-independence is claimed.
The only changed weights are cfd1 at four and eight ranks and cfd2 at
eight. The other nine pairs serve as controls. The one-rank cases
do not run any policy collectives. The lower-cut multi-rank cases
perform one additional sum. In the controls the total changes range
from -20.7% to +8.4%. In particular parabolic_fem took 1.8% and 3.4%
longer at two and four ranks. A speedup on these layouts is unproven.
The policy is off by default.

### Additional right-hand sides

For the three changed layouts we replaced the manufactured solution
by cos(0.047 i) + 0.25 sin(0.0017 i) and then by 1 + i / n. The
partition and solver parameters were unchanged. Each case first ran
ABBA, then three additional ABBA blocks. First, the trigonometric case.

| Matrix | Ranks | Samples/arm | Off-rank entries | Steps | Worst true residual | Setup s | Total s | Change | Peak steal |
|---|---:|---:|---:|---|---|---|---|---:|---:|
| cfd1 | 4 | 8 | 90804 | 89 / 81 | 8.364e-09 / 9.519e-09 | 0.1824 / 0.1820 | 0.8269 / 0.6929 | -16.2% | 5.2% |
| cfd1 | 8 | 8 | 195610 | 87 / 87 | 9.543e-09 / 8.715e-09 | 0.1232 / 0.1248 | 0.4531 / 0.4415 | -2.6% | 7.4% |
| cfd2 | 8 | 8 | 155394 | 171 / 170 | 9.982e-09 / 9.614e-09 | 0.1597 / 0.1520 | 1.3158 / 1.2919 | -1.8% | 5.6% |

For the linear ramp the initial four ABBA blocks showed higher
medians despite equal or lower iteration counts. The elapsed times
include setup. In one four-rank pair the candidate took 1.244 s with
0.313 s in setup. In the same launch another candidate took 0.610 s
with 0.162 s in setup. The weight and step count were the same.

| Matrix | Ranks | Samples/arm | Off-rank entries | Steps | Worst true residual | Setup s | Total s | Change | Peak steal |
|---|---:|---:|---:|---|---|---|---|---:|---:|
| cfd1 | 4 | 8 | 90804 | 92 / 85 | 8.895e-09 / 9.967e-09 | 0.1713 / 0.1793 | 0.6900 / 0.7773 | +12.7% | 9.2% |
| cfd1 | 8 | 8 | 195610 | 98 / 92 | 7.977e-09 / 7.417e-09 | 0.1234 / 0.1227 | 0.4473 / 0.4576 | +2.3% | 4.1% |
| cfd2 | 8 | 8 | 155394 | 197 / 197 | 9.805e-09 / 9.665e-09 | 0.1507 / 0.1549 | 1.2987 / 1.3663 | +5.2% | 4.4% |

To check for order effects we scheduled four BAAB blocks per case.
One BAAB batch overlapped a distributed ILU diagnostic on the same
cores and was excluded in full. The table below combines the initial
ABBA blocks with the separately scheduled BAAB blocks.

| Matrix | Ranks | Samples/arm | Off-rank entries | Steps | Worst true residual | Setup s | Total s | Change | Peak steal |
|---|---:|---:|---:|---|---|---|---|---:|---:|
| cfd1 | 4 | 16 | 90804 | 92 / 85 | 8.895e-09 / 9.967e-09 | 0.1797 / 0.1807 | 0.7393 / 0.7551 | +2.1% | 9.2% |
| cfd1 | 8 | 16 | 195610 | 98 / 92 | 7.977e-09 / 7.417e-09 | 0.1265 / 0.1273 | 0.5180 / 0.5145 | -0.7% | 4.1% |
| cfd2 | 8 | 16 | 155394 | 197 / 197 | 9.805e-09 / 9.665e-09 | 0.1494 / 0.1549 | 1.2987 / 1.3259 | +2.1% | 4.7% |

We then repeated all three cases with 16 further samples per arm,
four ABBA blocks and four BAAB blocks. Ranks were pinned to CPUs
8,7,6,5 for four workers and 8 through 1 in descending order for
eight workers. An unrelated compilation used CPU 0 during part of
the second run. The virtual CPUs still share host resources. This
second placement gave the following results.

| Matrix | Ranks | Samples/arm | Off-rank entries | Steps | Worst true residual | Setup s | Total s | Change | Peak steal |
|---|---:|---:|---:|---|---|---|---|---:|---:|
| cfd1 | 4 | 16 | 90804 | 92 / 85 | 8.895e-09 / 9.967e-09 | 0.1765 / 0.1763 | 0.7082 / 0.6743 | -4.8% | 4.5% |
| cfd1 | 8 | 16 | 195610 | 98 / 92 | 7.977e-09 / 7.417e-09 | 0.1580 / 0.1727 | 0.6359 / 0.7538 | +18.5% | 9.6% |
| cfd2 | 8 | 16 | 155394 | 197 / 197 | 9.805e-09 / 9.665e-09 | 0.1718 / 0.1687 | 1.5877 / 1.5276 | -3.8% | 6.0% |

Pooled ramp medians across both placements follow.

| Matrix | Ranks | Samples/arm | Off-rank entries | Steps | Worst true residual | Setup s | Total s | Change | Peak steal |
|---|---:|---:|---:|---|---|---|---|---:|---:|
| cfd1 | 4 | 32 | 90804 | 92 / 85 | 8.895e-09 / 9.967e-09 | 0.1773 / 0.1793 | 0.7324 / 0.6944 | -5.2% | 9.2% |
| cfd1 | 8 | 32 | 195610 | 98 / 92 | 7.977e-09 / 7.417e-09 | 0.1401 / 0.1356 | 0.5754 / 0.5572 | -3.2% | 9.6% |
| cfd2 | 8 | 32 | 155394 | 197 / 197 | 9.805e-09 / 9.665e-09 | 0.1557 / 0.1570 | 1.4514 / 1.4111 | -2.8% | 6.0% |

The pooled medians hide variation between placements. For example,
on the second placement cfd1 at eight ranks took 18.5% longer even
though the count fell by six. Summed process CPU time divided by
maximum elapsed time gave about 7.1 workers in both arms, down from
about 7.97 in the original trials. The compilation on a different CPU
coincided with that drop. This result cannot separate contention from
a policy effect. Across both placements the median of the individual
four-run block ratios (sum of B times divided by sum of A times)
was 1.018, 0.994 and 1.051 in table order. These differ from the
ratios of pooled medians.

For an additional check we ran no other benchmarks or builds,
kept the second CPU placement and ran six blocks per order per layout.

| Matrix | Ranks | Samples/arm | Off-rank entries | Steps | Worst true residual | Setup s | Total s | Change | Peak steal |
|---|---:|---:|---:|---|---|---|---|---:|---:|
| cfd1 | 4 | 24 | 90804 | 92 / 85 | 8.895e-09 / 9.967e-09 | 0.1803 / 0.1766 | 0.7283 / 0.6907 | -5.2% | 5.8% |
| cfd1 | 8 | 24 | 195610 | 98 / 92 | 7.977e-09 / 7.417e-09 | 0.1221 / 0.1212 | 0.4536 / 0.4406 | -2.9% | 4.9% |
| cfd2 | 8 | 24 | 155394 | 197 / 197 | 9.805e-09 / 9.665e-09 | 0.1547 / 0.1541 | 1.3584 / 1.3976 | +2.9% | 2.8% |

Summed CPU time per wall second returned to about 7.97 workers at
eight ranks on cfd1 and the 18.5% slowdown did not recur. At eight
ranks on cfd2 the block ratio median was 1.016. With unchanged
iterations on the ramp, there was insufficient evidence for using
the new weight on this layout.

### Guarding against nearly uniform interpolation weights

The revised rule compares the maximum and minimum scaled row bounds
over nonempty ranks, using one two-scalar maximum reduction on the
bound and its negative. The ratio also equals the ratio of largest
to smallest unmodified interpolation weights. In addition to a cut
above one entry per row and maximum bound at least four, the revised
rule requires a ratio above 1.10. This isolates layouts where the
local estimates appreciably differ. It does not equalize them.
The observed ratios for cfd1 at four and eight ranks are 1.127 and
1.220, compared with 1.051 for cfd2 at eight ranks. We chose this
empirical threshold after the above screen. All of these results are
in-sample. The extra guard excludes cfd2 from the weight adjustment.
Use the same options on every rank. An explicit nonunit multiplier
still takes precedence.

The synthetic tests also exercise large uniform bounds with and
without inactive ranks. For each of the following comparisons we
used four ABBA blocks on cfd1 at four and eight ranks and cfd2 at
eight and two blocks on the other layouts. Runs used one thread per
rank starting at CPU zero. The control uses the same executable
with the option off. A build against the previous 7dc064c headers
also gave 83, 92 and 94 steps for the sinusoidal cfd1 case at two,
four and eight ranks, with matching recomputed residuals.


#### Sinusoidal load

| Matrix | Ranks | Samples/arm | Off-rank entries | Steps | Worst true residual | Setup s | Total s | Change | Peak steal |
|---|---:|---:|---:|---|---|---|---|---:|---:|
| cfd1 | 1 | 4 | 0 | 76 / 76 | 7.862e-09 / 7.862e-09 | 0.3029 / 0.2699 | 1.2222 / 1.2010 | -1.7% | 10.2% |
| cfd1 | 2 | 4 | 42736 | 83 / 83 | 9.463e-09 / 9.463e-09 | 0.2091 / 0.2061 | 0.9492 / 0.9864 | +3.9% | 3.2% |
| cfd1 | 4 | 8 | 90804 | 92 / 83 | 9.826e-09 / 9.012e-09 | 0.1788 / 0.1749 | 0.7286 / 0.6573 | -9.8% | 4.2% |
| cfd1 | 8 | 8 | 195610 | 94 / 85 | 9.313e-09 / 9.788e-09 | 0.1203 / 0.1162 | 0.4282 / 0.4035 | -5.8% | 6.1% |
| cfd2 | 1 | 4 | 0 | 182 / 182 | 9.951e-09 / 9.951e-09 | 0.5137 / 0.5049 | 4.4616 / 4.5457 | +1.9% | 13.3% |
| cfd2 | 2 | 4 | 21582 | 141 / 141 | 9.882e-09 / 9.882e-09 | 0.3041 / 0.3054 | 2.1993 / 2.1473 | -2.4% | 2.6% |
| cfd2 | 4 | 4 | 72156 | 221 / 221 | 9.795e-09 / 9.795e-09 | 0.2688 / 0.2247 | 2.0616 / 1.9784 | -4.0% | 9.5% |
| cfd2 | 8 | 8 | 155394 | 198 / 198 | 9.876e-09 / 9.876e-09 | 0.1531 / 0.1579 | 1.7726 / 1.8002 | +1.6% | 3.9% |
| parabolic_fem | 1 | 4 | 0 | 14 / 14 | 3.043e-09 / 3.043e-09 | 0.7114 / 0.7208 | 1.3120 / 1.3189 | +0.5% | 12.4% |
| parabolic_fem | 2 | 4 | 2050 | 10 / 10 | 5.178e-09 / 5.178e-09 | 0.3728 / 0.3775 | 0.6594 / 0.6639 | +0.7% | 1.4% |
| parabolic_fem | 4 | 4 | 6152 | 11 / 11 | 5.415e-09 / 5.415e-09 | 0.2282 / 0.2262 | 0.4078 / 0.4230 | +3.7% | 1.8% |
| parabolic_fem | 8 | 4 | 13156 | 11 / 11 | 7.464e-09 / 7.464e-09 | 0.1666 / 0.1676 | 0.2894 / 0.2969 | +2.6% | 9.4% |

#### Alternative trigonometric load

| Matrix | Ranks | Samples/arm | Off-rank entries | Steps | Worst true residual | Setup s | Total s | Change | Peak steal |
|---|---:|---:|---:|---|---|---|---|---:|---:|
| cfd1 | 4 | 8 | 90804 | 89 / 81 | 8.364e-09 / 9.519e-09 | 0.1779 / 0.1775 | 0.8013 / 0.6294 | -21.5% | 2.7% |
| cfd1 | 8 | 8 | 195610 | 87 / 87 | 9.543e-09 / 8.715e-09 | 0.1249 / 0.1260 | 0.4647 / 0.4981 | +7.2% | 3.9% |
| cfd2 | 8 | 8 | 155394 | 171 / 171 | 9.982e-09 / 9.982e-09 | 0.1732 / 0.1582 | 1.6305 / 1.6712 | +2.5% | 3.0% |

#### Linear ramp

| Matrix | Ranks | Samples/arm | Off-rank entries | Steps | Worst true residual | Setup s | Total s | Change | Peak steal |
|---|---:|---:|---:|---|---|---|---|---:|---:|
| cfd1 | 4 | 8 | 90804 | 92 / 85 | 8.895e-09 / 9.967e-09 | 0.1865 / 0.1777 | 0.7559 / 0.6796 | -10.1% | 4.9% |
| cfd1 | 8 | 8 | 195610 | 98 / 92 | 7.977e-09 / 7.417e-09 | 0.1255 / 0.1179 | 0.4350 / 0.4293 | -1.3% | 6.0% |
| cfd2 | 8 | 8 | 155394 | 197 / 197 | 9.805e-09 / 9.805e-09 | 0.1484 / 0.1672 | 1.3777 / 1.3310 | -3.4% | 6.6% |

#### Matched repeats

The adjusted interpolation at eight ranks on the alternative
trigonometric cfd1 load had the same step count and a higher total
median. Three of four within-block ratios were below one. To check
this discrepancy we added eight ABBA blocks for both alternative loads
at both cfd1 layouts with adjusted weights. We also added three blocks
on each unmodified multi-rank layout with a higher sinusoidal median.
The following tables include the original observations and all repeats.
No sample was filtered for CPU steal.

Sinusoidal load, including repeats

| Matrix | Ranks | Samples/arm | Off-rank entries | Steps | Worst true residual | Setup s | Total s | Change | Peak steal |
|---|---:|---:|---:|---|---|---|---|---:|---:|
| cfd1 | 1 | 4 | 0 | 76 / 76 | 7.862e-09 / 7.862e-09 | 0.3029 / 0.2699 | 1.2222 / 1.2010 | -1.7% | 10.2% |
| cfd1 | 2 | 10 | 42736 | 83 / 83 | 9.463e-09 / 9.463e-09 | 0.2077 / 0.2037 | 0.9118 / 0.9167 | +0.5% | 3.5% |
| cfd1 | 4 | 8 | 90804 | 92 / 83 | 9.826e-09 / 9.012e-09 | 0.1788 / 0.1749 | 0.7286 / 0.6573 | -9.8% | 4.2% |
| cfd1 | 8 | 8 | 195610 | 94 / 85 | 9.313e-09 / 9.788e-09 | 0.1203 / 0.1162 | 0.4282 / 0.4035 | -5.8% | 6.1% |
| cfd2 | 1 | 4 | 0 | 182 / 182 | 9.951e-09 / 9.951e-09 | 0.5137 / 0.5049 | 4.4616 / 4.5457 | +1.9% | 13.3% |
| cfd2 | 2 | 4 | 21582 | 141 / 141 | 9.882e-09 / 9.882e-09 | 0.3041 / 0.3054 | 2.1993 / 2.1473 | -2.4% | 2.6% |
| cfd2 | 4 | 4 | 72156 | 221 / 221 | 9.795e-09 / 9.795e-09 | 0.2688 / 0.2247 | 2.0616 / 1.9784 | -4.0% | 9.5% |
| cfd2 | 8 | 14 | 155394 | 198 / 198 | 9.876e-09 / 9.876e-09 | 0.1537 / 0.1512 | 1.6491 / 1.6939 | +2.7% | 3.9% |
| parabolic_fem | 1 | 4 | 0 | 14 / 14 | 3.043e-09 / 3.043e-09 | 0.7114 / 0.7208 | 1.3120 / 1.3189 | +0.5% | 12.4% |
| parabolic_fem | 2 | 10 | 2050 | 10 / 10 | 5.178e-09 / 5.178e-09 | 0.3475 / 0.3170 | 0.6411 / 0.6182 | -3.6% | 4.7% |
| parabolic_fem | 4 | 10 | 6152 | 11 / 11 | 5.415e-09 / 5.415e-09 | 0.2340 / 0.2385 | 0.4223 / 0.4375 | +3.6% | 3.4% |
| parabolic_fem | 8 | 10 | 13156 | 11 / 11 | 7.464e-09 / 7.464e-09 | 0.1639 / 0.1687 | 0.2865 / 0.2934 | +2.4% | 9.4% |

Alternative trigonometric load, including repeats

| Matrix | Ranks | Samples/arm | Off-rank entries | Steps | Worst true residual | Setup s | Total s | Change | Peak steal |
|---|---:|---:|---:|---|---|---|---|---:|---:|
| cfd1 | 4 | 24 | 90804 | 89 / 81 | 8.364e-09 / 9.519e-09 | 0.1774 / 0.1762 | 0.7340 / 0.6407 | -12.7% | 2.7% |
| cfd1 | 8 | 24 | 195610 | 87 / 87 | 9.543e-09 / 8.715e-09 | 0.1268 / 0.1244 | 0.4511 / 0.4516 | +0.1% | 10.0% |
| cfd2 | 8 | 8 | 155394 | 171 / 171 | 9.982e-09 / 9.982e-09 | 0.1732 / 0.1582 | 1.6305 / 1.6712 | +2.5% | 3.0% |

Linear ramp load, including repeats

| Matrix | Ranks | Samples/arm | Off-rank entries | Steps | Worst true residual | Setup s | Total s | Change | Peak steal |
|---|---:|---:|---:|---|---|---|---|---:|---:|
| cfd1 | 4 | 24 | 90804 | 92 / 85 | 8.895e-09 / 9.967e-09 | 0.1783 / 0.1790 | 0.7441 / 0.6882 | -7.5% | 4.9% |
| cfd1 | 8 | 24 | 195610 | 98 / 92 | 7.977e-09 / 7.417e-09 | 0.1188 / 0.1196 | 0.4433 / 0.4105 | -7.4% | 6.0% |
| cfd2 | 8 | 8 | 155394 | 197 / 197 | 9.805e-09 / 9.805e-09 | 0.1484 / 0.1672 | 1.3777 / 1.3310 | -3.4% | 6.6% |

The guarded comparison covers 404 solves in 18 matrix, layout and
load combinations. No iteration count rose. All true residuals were
at most 1e-8. On the original cfd1 load this brings four ranks to
the two-rank count. At eight ranks the gap to two ranks fell from
11 to two iterations. For the additional trigonometric case at eight
ranks the pooled medians were 0.4511 and 0.4516 s. The median block
ratio was 0.961. We treat this as inconclusive for speed. All five
other adjusted cases had lower medians. For the ramp the reductions
were 7.5% and 7.4% at four and eight ranks respectively.

Layouts rejected by the guard keep their original steps and reported
residuals. Their timing differences include host noise and the cost
of the selection reductions on multi-rank runs. The option is off
by default. These tests support the rank sensitivity improvement for
the tested cfd1 layouts only. They do not establish uniform speedups,
rank-independent convergence for all inputs or multi-node scaling.

## Four-thread zero-pivot retry timing follow-up

For this follow-up both arms used 7dc064c, GCC -O2 -DNDEBUG
-fopenmp -std=c++17 and tests/pressure_modes.cpp in FP64 BiCGStab
mode on cfd1 with adaptive damping. Each independent process pinned
one worker per CPU with passive waiting. The first experiment
compared the ordinary build (A) with AMGCL_ENABLE_SPD_ZERO_RETRY
(B). The second compared B with an experimental retry build that
cached the factorization schedule and skipped the prefix of nonzero
entries during row compaction. The two experiments ran at different
times. Use only within-experiment comparisons.

Each experiment used 16 four-run blocks alternating CPU sets 1 to 4
and 5 to 8. The order repeated ABBA, BAAB, BAAB, ABBA. All 128 solves
used 46 iterations and the reported true residual was 5.65864e-9.
The block ratio divides the two candidate times summed within a block
by the two baseline times. Wall and process CPU columns are separate
medians in seconds across the 32 samples per arm.

| Comparison | Wall s | Process CPU s | Median block ratio | Faster blocks | Peak steal |
|---|---|---|---:|---:|---:|
| Ordinary vs retry | 0.97894 / 1.04222 | 1.73254 / 1.77790 | 1.0655 | 5/16 | 19.4% |
| Retry vs experimental retry | 0.90754 / 0.95408 | 1.56797 / 1.65127 | 1.0405 | 5/16 | 13.9% |

No zero-pivot failure occurred in the ordinary build. The first
difference cannot be attributed to actually repeating elimination
after a zero pivot. The extra schedule state and changed compaction
loop did not improve this workload. The experimental change is
withheld. The existing retry remains opt-in.

### Narrow numeric product markers

An isolated trial at 841efcc used int instead of ptrdiff_t for each
thread's column-to-position marker when the cached product's terminal
offset was below INT_MAX. Position arithmetic stayed in ptrdiff_t.
Both builds ran only the cached sequence above, in ABBA order on
CPU 3, one thread, GCC -O2 -DNDEBUG -fopenmp -DAMGCL_NO_BOOST.
Times are means in seconds, baseline / narrow. The initial operator
plus five diagonal updates gave 72 solves. Every per-step iteration
count matched. The VM was shared with other benchmarks.

| Matrix | Steps by solve | Rebuild s | Total s | Worst true residual |
|---|---|---:|---:|---:|
| parabolic_fem | 9/8/7/7/7/7 | 3.6339 / 3.4336 | 13.2456 / 12.0114 | 9.83469e-10 |
| cfd1 | 59/42/39/35/36/33 | 1.7151 / 1.8676 | 18.0422 / 20.4739 | 9.66674e-10 |
| cfd2 | 115/58/53/45/46/48 | 5.0109 / 3.6826 | 57.9554 / 51.1615 | 9.9997e-10 |

The marker array used half as much memory for these products, but both
rebuild and total time rose on cfd1. The change was withheld. The
observations cannot isolate marker access costs from host interference.

## Comparing weighted leader counts at four ranks

An experiment at 3ec8770 compared the configured weighted placement
to one leader and half as many leaders as nonempty ranks. The setup
used a single allgather of per-rank scores for all distinct maps after
computing global work offsets. Mapping would recompute the choice to
avoid retaining a stale result. The opt-in cost guard used a message
cost of 4096 equivalent nonzeros and a value cost of one, with the
pressure row limits in both modes. This is a sensitivity test of that
particular charge. It was not inferred from network timings.

The standard cost-merge unit tests with additional checks for the
minimum score, uneven stencils and full solves passed on 1/2/4/8
ranks. The four-rank driver used the same FP64 adaptive ILU CG
pressure search, fixed input ordering, passive waiting and one thread
per rank on CPUs 4–7. ABBA means include selection in setup. Total
is maximum rank time through CG, excluding file input and independent
residual verification. All 12 solves matched on iterations and printed
residual.

| Matrix | Steps | Relative residual | Setup s fixed / search | Total s fixed / search |
|---|---:|---:|---:|---:|
| cfd1 | 93 | 8.80025e-09 | 1.5004 / 1.2912 | 8.0213 / 7.6663 |
| cfd2 | 218 | 9.71599e-09 | 1.8134 / 1.8368 | 23.4341 / 25.0898 |
| parabolic_fem | 11 | 5.39434e-09 | 2.3709 / 2.7397 | 4.4605 / 4.4644 |

A separate setup trace recorded the estimated peak cost at the first
eligible coarse level. The three columns show the existing unmerged
layout and the two proposed costs in equivalent nonzeros.

| Matrix | Coarse rows | Unmerged | Fixed proposal | Best proposal |
|---|---:|---:|---:|---:|
| cfd1 | 2766 | 57033 | 181322 | 100027 |
| cfd2 | 4955 | 76907 | 136124 | 136124 |
| parabolic_fem | 1036 | 20625 | 29739 | 21184 |

Both paths rejected all three merges. Thus the differing total times
cannot be credited to better distribution. No leader-search change
was adopted. Calibration of the communication charge remains open.

### Follow-up on a fixed worker

The slowdown does not reproduce, and the code does not do more work.
Commit 3ec8770 is not the cause. Measured on 2026-12-30 with one pinned
thread of a shared virtual machine, GCC 13 -O2, and the duct grid
generated in the process. The builds alternate. Setup includes the
transpose. Medians of per-solve times, first solve of each run excluded.

| Build | Solves | Total ms | Setup ms | Transpose ms | Solve ms | Instructions, one solve with input |
|---|---:|---:|---:|---:|---:|---:|
| 9d99c9f, before the change | 40 | 385.5 | 188.3 | 4.12 | 184.4 | 3005.52M |
| byte-identical copy of 9d99c9f | 40 | 381.1 | 187.3 | 4.05 | 183.0 | 3005.52M |
| 3ec8770, after the change | 40 | 385.2 | 189.2 | 3.78 | 184.4 | 3005.56M |
| 7c4255a, reference of the hosted runs | 50 | 390.5 | 191.8 | 4.16 | 186.0 | 3009.39M |
| cd0efe1, master | 50 | 387.9 | 191.1 | 3.81 | 186.3 | 3005.56M |

* The transpose takes 1% of the total, and became 8% faster, so the
  shorter lifetime of the temporaries cannot explain 2.4%.
* Page faults per solve are equal within 2%. Simulated L1 and last-level
  misses and branch mispredictions of 7c4255a and cd0efe1 differ by less
  than 0.2% (valgrind --tool=callgrind).
* An identical binary differed by 1.2%, and changing only the alignment of
  the functions moved the paired change between -0.6% and +1.3%.

The hosted runs have other processors, and their times could not be split
into phases from here. The remaining 2 to 3% there is within what the
placement of the code and of the memory may cause, but this was not
observed directly.
