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
retry_spd_shift setting defaults to false. This does not catch a zero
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
