# Distributed transient transport benchmark

Build the MPI test target mpi_transport. With one OpenMP thread per rank run

    mpiexec -n 4 ./mpi_transport 100 100 100 64
    mpiexec -n 4 ./mpi_transport 100 100 100 64 pipeline
    mpiexec -n 4 ./mpi_transport 250 200 200 32

The driver generates owned rows of a nonsymmetric upwind convection-diffusion
operator with an analytic discrete solution. The preconditioner is the identity.
This isolates Krylov and halo costs. It does not test AMG convergence on a
production flow case. The last integer selects local CSR width. Global IDs stay
wide. Add -DAMGCL_MPI_DIRECT_HOST_HALO when compiling to test receiving into the
builtin ghost vector. The standard packing path remains the default.

Columns are rows, ranks, local bits, iterations, recomputed relative residual,
maximum absolute solution error, maximum setup seconds and maximum total seconds.
Total includes backend transfer, releasing input storage, solver construction
and solution, excluding assembly and external verification. The pipeline
allocates workspace inside the solve, so compare total times.

## Single-host observations

FP64, GCC -O2 -march=native, Open MPI, 1M rows, 64-bit CSR. Median seconds of
two observations per method in forward and reverse order. Steal is the mean
fraction of guest CPU time lost across assigned vCPUs, summarized by median.

| Ranks | BiCGStab | Pipelined | Steal standard / pipeline |
|---:|---:|---:|---:|
| 1 | 3.326 | 2.273 | 35% / 27% |
| 2 | 2.852 | 1.842 | 47% / 34% |
| 4 | 1.150 | 1.590 | 38% / 50% |
| 8 | 5.619 | 3.809 | 58% / 50% |

All runs took 24 iterations, true relative residual below 8.81e-10.
At 10M rows, four ranks, standard BiCGStab, 64/32-bit local CSR took
8.464/11.493 seconds, and 10.107/14.535 seconds with direct receives.
Both widths took 23 iterations with residual 8.20e-10 and maximum absolute
error below 1.91e-8. These single observations and the four-rank pipeline
slowdown preclude a general speedup claim. No automatic switch is enabled.

For a pressure matrix, run tests/mpi_layout.py --workers 4 with the path to
mpi_pressure_modes and the matrix as positional arguments. The tool tries
divisors of the worker count in both orders and checks convergence. On cfd1
one rank with four threads took 3.690/3.652 s, two with two took 3.000/2.141 s,
four with one took 2.074/1.802 s. Only affinity was visible in this VM.
Repeat on an isolated host before using the result elsewhere.

## Restricted Schwarz on a transient upwind grid

Build the same driver with -DAMGCL_BENCH_SCHWARZ. The last argument now
selects ILU(0) on owned rows (local), one layer of all remote neighbors
(full), or remote connections with at least half the largest off-diagonal
magnitude in each owned row (selective). Corrections use only owned rows.
The solver is ordinary BiCGStab in all three cases.

    mpicxx -std=c++17 -O2 -DNDEBUG -fopenmp -DAMGCL_BENCH_SCHWARZ -I. tests/mpi_transport.cpp -o transport_ras
    python3 tests/mpi_bench_host.py -n 4 ./transport_ras 101 99 100 32 selective

For 999,900 unknowns with 32-bit local columns, one thread per rank, run
local, full, selective, selective, full, local. Each row summarizes two
observations per mode in that order. All 24 solves passed the true residual
and maximum absolute solution error checks. Their maxima were 9.85e-10
and 3.92e-8 respectively. Setup is included in total time.

| Ranks | Iterations local / full / selective | Median setup s | Median total s | Median guest steal % |
|---|---:|---:|---:|---:|
| 1 | 6 / 6 / 6 | 1.600 / 0.817 / 1.549 | 2.281 / 1.845 / 2.088 | 37 / 27 / 43 |
| 2 | 7 / 6 / 7 | 1.223 / 1.639 / 1.107 | 2.047 / 3.349 / 1.727 | 50 / 61 / 43 |
| 4 | 7 / 6 / 7 | 0.972 / 1.223 / 1.520 | 1.866 / 1.674 / 2.117 | 46 / 47 / 50 |
| 8 | 8 / 6 / 7 | 0.706 / 0.926 / 0.311 | 1.969 / 1.766 / 0.836 | 56 / 50 / 43 |

Full overlap kept six iterations at all four rank counts, but setup and
communication can outweigh the reduction in iterations. Selective overlap
had a lower measured total at eight ranks and a higher one at four.
Even the equivalent one-rank variants showed substantial dispersion.
These timings include contention from a concurrent pressure test on
separate CPUs during part of the series. No automatic switch is enabled.

## MPI and OpenMP placement checks on one host

Run the following from the repository root with a built pressure driver.

    python3 tests/mpi_layout.py ./mpi_pressure_modes input.mtx --workers 8
    python3 tests/mpi_layout.py ./mpi_pressure_modes input.mtx --workers 4 --max-steal 0.05

The runner assigns distinct CPU groups to ranks. The layout tuner now
also uses --pin-threads, which derives explicit singleton OMP_PLACES
from each rank's ordered list. On a guest without CPU topology files
the previous abstract threads setting produced libgomp errors.
A Linux probe read the current CPU and affinity mask from every OpenMP
worker using an intentionally nonmonotonic CPU list. All six layouts
with more than one thread per rank retained the entire rank mask before
the change. With explicit places, every worker in all ten layouts for
1, 2, 4 and 8 CPUs ran on the requested CPU with a singleton mask.
The guest still lacks a physical NUMA map.

Each layout is tried twice in opposite orders. A candidate must beat
a successful baseline by over 10% on both passes. With --max-steal,
a missing CPU counter or a launch above the limit excludes that layout.
The tuner exits without a recommendation if baseline counters fail.
Without a limit it records the counters and uses all successful trials.
The final JSON includes wall time for the full search, including
launch and input. The break-even estimate divides that cost by the
median total solve time saved per future system, rounded up. A null
value indicates no switch or no usable baseline comparison.
It assumes the same matrix, placement and performance on later solves.

### Matched pressure runs

GCC -O2 -DNDEBUG -DAMGCL_NO_BOOST -fopenmp with the same
mpi_pressure_modes driver and two header revisions. Adaptive mode,
FP64 CG, passive waiting, 4 or 8 logical CPUs on one shared guest.
For each placement method, matrix and CPU count we ran four searches
in ABBA revision order. Times are median seconds from four independent
solves per cell including partitioning and hierarchy setup. Group
measurements preceded the pinned series. Differences between the two
series include changes in background load. The final column counts
pinned launches across both revisions with peak guest steal at most 5%.

| Matrix | CPUs | MPI × threads | Steps | Residual | Group 7c4255a / d880c20 | Pinned 7c4255a / d880c20 | Low steal pinned |
|---|---:|---:|---:|---:|---:|---:|---:|
| cfd1 | 4 | 1 × 4 | 76 | 7.86208e-09 | 0.9178 / 0.9670 | 1.2271 / 1.0974 | 1/8 |
| cfd1 | 4 | 2 × 2 | 83 | 9.46341e-09 | 0.7230 / 0.7542 | 0.8541 / 0.8520 | 4/8 |
| cfd1 | 4 | 4 × 1 | 92 | 9.8264e-09 | 0.6992 / 0.7156 | 0.8997 / 0.7660 | 6/8 |
| cfd2 | 4 | 1 × 4 | 182 | 9.95135e-09 | 3.2566 / 3.0139 | 4.1588 / 3.8556 | 0/8 |
| cfd2 | 4 | 2 × 2 | 141 | 9.88225e-09 | 1.7951 / 1.8438 | 2.1968 / 1.9067 | 2/8 |
| cfd2 | 4 | 4 × 1 | 221 | 9.79511e-09 | 1.9671 / 1.9043 | 2.3835 / 2.1733 | 6/8 |
| parabolic_fem | 4 | 1 × 4 | 14 | 3.04315e-09 | 0.7979 / 0.8023 | 0.7499 / 0.7878 | 4/8 |
| parabolic_fem | 4 | 2 × 2 | 10 | 5.17839e-09 | 0.5908 / 0.6361 | 0.6175 / 0.6193 | 6/8 |
| parabolic_fem | 4 | 4 × 1 | 11 | 5.41506e-09 | 0.4586 / 0.5055 | 0.4783 / 0.5045 | 4/8 |
| cfd1 | 8 | 1 × 8 | 76 | 7.86208e-09 | 1.0426 / 0.9427 | 1.0343 / 0.9753 | 7/8 |
| cfd1 | 8 | 2 × 4 | 83 | 9.46341e-09 | 0.6718 / 0.6831 | 0.7534 / 0.7219 | 7/8 |
| cfd1 | 8 | 4 × 2 | 92 | 9.8264e-09 | 0.5926 / 0.6518 | 0.7176 / 0.6586 | 7/8 |
| cfd1 | 8 | 8 × 1 | 94 | 9.31264e-09 | 0.4466 / 0.4224 | 0.5625 / 0.4307 | 1/8 |
| cfd2 | 8 | 1 × 8 | 182 | 9.95135e-09 | 3.6751 / 3.6352 | 3.5022 / 3.4032 | 7/8 |
| cfd2 | 8 | 2 × 4 | 141 | 9.88225e-09 | 1.8701 / 2.0699 | 1.8249 / 1.7534 | 8/8 |
| cfd2 | 8 | 4 × 2 | 223 | 9.70476e-09 | 2.1732 / 2.4132 | 2.2956 / 2.2259 | 6/8 |
| cfd2 | 8 | 8 × 1 | 198 | 9.87634e-09 | 1.4002 / 1.4604 | 1.2602 / 1.3800 | 5/8 |
| parabolic_fem | 8 | 1 × 8 | 14 | 3.04315e-09 | 0.8796 / 0.7942 | 0.7124 / 0.6010 | 4/8 |
| parabolic_fem | 8 | 2 × 4 | 10 | 5.17839e-09 | 0.7068 / 0.7374 | 0.6036 / 0.5914 | 7/8 |
| parabolic_fem | 8 | 4 × 2 | 11 | 5.41506e-09 | 0.7320 / 0.7270 | 0.6787 / 0.6812 | 8/8 |
| parabolic_fem | 8 | 8 × 1 | 11 | 7.4641e-09 | 0.3293 / 0.3162 | 0.2791 / 0.2835 | 7/8 |

All 336 solves passed. Each of the 21 combinations had identical
iterations and printed true residuals across revisions and placement
methods. The 528 libgomp topology diagnostics disappeared. The
independent hwloc topology warning remained. With four ranks cfd2
needed 221 steps with one thread per rank and 223 with two. At each
fixed thread count, pinning preserved convergence.

The two pinned searches with d880c20 made the same selection for each
matrix and CPU budget. These exploratory runs included noisy samples.
In particular, just one of eight pinned cfd1 launches at eight ranks
met the 5% limit. These choices do not establish physical scaling.

| Matrix | CPUs | Selected MPI × threads | Search seconds | Estimated future solves to break even |
|---|---:|---:|---:|---:|
| cfd1 | 4 | 4 × 1 | 11.86 / 10.81 | 28 / 30 |
| cfd2 | 4 | 2 × 2 | 23.61 / 24.80 | 14 / 13 |
| parabolic_fem | 4 | 4 × 1 | 14.30 / 14.94 | 49 / 53 |
| cfd1 | 8 | 8 × 1 | 12.96 / 12.30 | 23 / 24 |
| cfd2 | 8 | 8 × 1 | 28.53 / 28.57 | 12 / 15 |
| parabolic_fem | 8 | 8 × 1 | 17.70 / 19.60 | 51 / 46 |

The estimate uses a single MPI rank with the entire thread budget as
the reference. A fresh search for one solve would cost more than the
saving on every tested input. This tuner remains a separate benchmark.

At eight ranks cfd2 showed the largest pinned increase, 1.2602 to
1.3800 seconds. Another 12 pairs in randomized balanced order gave
medians of 1.3781 and 1.2969 seconds and a median paired ratio of
0.9734. The paired setup ratio was 1.0366. All 24 runs took 198
iterations with residual 9.87634e-9. Only one pair met the 5% limit
on both launches, with totals of 1.28336 and 1.28374 seconds. The
timing difference remains unresolved.

Two four-CPU searches on the manufactured cube exercised the optional
counter checks. With zero tolerance, a noisy baseline stopped selection
with exit code 2. With a limit of 1, all counters were present, the
search returned four ranks and the original residual checks passed.

## Direct assembly of the Schwarz subdomain

The earlier implementation at d880c20 appended every retained entry
to temporary column and value vectors, then copied those arrays into
CSR. The new implementation takes the owned block size from its last
row pointer. It counts retained interface entries, allocates the final
CSR once, and fills the same principal submatrix in the same order.
Only interface entries require a second lookup. The correction and
triangular solve are unchanged. The project baseline 7c4255a predates
this Schwarz implementation, so the comparisons below use d880c20
for the same method and overlap.

The Thomas reference test passed with 1, 2, 3, 4 and 8 ranks using
one and two threads, including asymmetric selection, summed and
restricted corrections, empty owners and in-place application.
The transport driver used GCC -O2 -DNDEBUG -fopenmp, one pinned
worker per rank and passive waiting. The 101 × 99 × 100 grid used
32-bit local columns and ABBA order. The 201 × 199 × 50 grid used
64-bit columns and BAAB order. Pairs are median seconds before /
after. Total includes setup. Low steal counts launches with at most
5% peak guest steal across all assigned CPUs. Each build started with
two runs per combination. Cases with increased total or a reduction
below 5% received four more runs per build in ABBA then BAAB order.

### Restricted corrections

| Rows | Ranks | Mode | Runs per build | Steps | Residual | Setup s | Total s | Change | Low steal |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 999900 | 1 | local | 2 | 6 | 3.89676e-10 | 0.5028 / 0.2819 | 0.8307 / 0.6228 | -25.0% | 3/4 |
| 999900 | 1 | full | 2 | 6 | 3.89676e-10 | 0.4000 / 0.3422 | 0.8530 / 0.7003 | -17.9% | 0/4 |
| 999900 | 1 | selective | 2 | 6 | 3.89676e-10 | 0.5571 / 0.2531 | 0.9327 / 0.7493 | -19.7% | 0/4 |
| 999900 | 2 | local | 2 | 7 | 8.9609e-10 | 0.2565 / 0.2171 | 0.4841 / 0.4441 | -8.2% | 3/4 |
| 999900 | 2 | full | 2 | 6 | 4.3442e-10 | 0.3283 / 0.2105 | 0.5388 / 0.4256 | -21.0% | 4/4 |
| 999900 | 2 | selective | 2 | 7 | 9.00495e-10 | 0.2941 / 0.1569 | 0.5788 / 0.3730 | -35.6% | 3/4 |
| 999900 | 4 | local | 2 | 7 | 9.74554e-10 | 0.1613 / 0.1008 | 0.3256 / 0.2401 | -26.3% | 0/4 |
| 999900 | 4 | full | 2 | 6 | 4.92632e-10 | 0.1871 / 0.1513 | 0.3221 / 0.2916 | -9.5% | 1/4 |
| 999900 | 4 | selective | 2 | 7 | 9.84535e-10 | 0.1445 / 0.0975 | 0.2855 / 0.2374 | -16.8% | 3/4 |
| 999900 | 8 | local | 2 | 8 | 4.03673e-10 | 0.1198 / 0.0551 | 0.2258 / 0.1447 | -35.9% | 2/4 |
| 999900 | 8 | full | 2 | 6 | 4.95692e-10 | 0.1249 / 0.0767 | 0.2594 / 0.2067 | -20.3% | 2/4 |
| 999900 | 8 | selective | 6 | 7 | 9.37571e-10 | 0.0889 / 0.0593 | 0.2114 / 0.1944 | -8.0% | 4/12 |
| 1999950 | 1 | local | 6 | 6 | 2.66713e-10 | 1.0667 / 0.6791 | 2.0683 / 1.4585 | -29.5% | 2/12 |
| 1999950 | 1 | full | 2 | 6 | 2.66713e-10 | 1.1274 / 0.6228 | 1.8592 / 1.3379 | -28.0% | 0/4 |
| 1999950 | 1 | selective | 2 | 6 | 2.66713e-10 | 0.7888 / 0.6235 | 1.7861 / 1.5957 | -10.7% | 0/4 |
| 1999950 | 2 | local | 2 | 7 | 9.19405e-10 | 0.7711 / 0.2922 | 1.2575 / 0.8085 | -35.7% | 2/4 |
| 1999950 | 2 | full | 2 | 6 | 2.92838e-10 | 0.9665 / 0.3512 | 1.4258 / 0.8532 | -40.2% | 3/4 |
| 1999950 | 2 | selective | 2 | 7 | 9.22237e-10 | 0.5366 / 0.3822 | 1.0887 / 0.8589 | -21.1% | 2/4 |
| 1999950 | 4 | local | 2 | 7 | 5.27631e-10 | 0.5187 / 0.2322 | 0.8857 / 0.5715 | -35.5% | 3/4 |
| 1999950 | 4 | full | 6 | 6 | 3.24046e-10 | 0.4733 / 0.2853 | 0.8109 / 0.6107 | -24.7% | 2/12 |
| 1999950 | 4 | selective | 2 | 7 | 5.10587e-10 | 0.5159 / 0.2989 | 0.9513 / 0.7199 | -24.3% | 0/4 |
| 1999950 | 8 | local | 2 | 7 | 8.17549e-10 | 0.4283 / 0.1416 | 0.7831 / 0.4626 | -40.9% | 1/4 |
| 1999950 | 8 | full | 2 | 6 | 3.77383e-10 | 0.3217 / 0.2101 | 0.6018 / 0.5380 | -10.6% | 3/4 |
| 1999950 | 8 | selective | 2 | 7 | 8.6553e-10 | 0.5036 / 0.1205 | 0.7959 / 0.5249 | -34.0% | 1/4 |

The initial increases on the larger grid were 26.3% for one local
rank and 0.3% for four ranks with full overlap. The first one-rank
candidate setup took 2.427 s versus 0.699 s on the next trial.
All launches are retained. After repeats all 24 medians decreased.
The measurements do not isolate the cause of the outlier.

A separate 32-launch ABBA comparison on 999,900 rows collected
Linux ru_maxrss from a fresh child on each rank. Each value is the
median of the maximum over ranks, in MiB.

| Ranks | Full before / after | Selective before / after |
|---:|---:|---:|
| 1 | 623.9 / 510.2 | 623.9 / 510.2 |
| 2 | 326.1 / 267.0 | 318.5 / 261.7 |
| 4 | 178.0 / 147.2 | 166.6 / 137.5 |
| 8 | 101.3 / 85.1 | 89.7 / 75.3 |

### Summed corrections

Build mpi_transport with both -DAMGCL_BENCH_SCHWARZ and
-DAMGCL_BENCH_SUMMED_SCHWARZ. Sum the overlapping corrections
instead of retaining only the owned part. Selective overlap initially
took 0.1% and 2.0% longer at two and four ranks respectively. The
same repeat rule and reporting convention apply here.

| Rows | Ranks | Mode | Runs per build | Steps | Residual | Setup s | Total s | Change | Low steal |
|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 999900 | 1 | full | 2 | 6 | 3.89676e-10 | 0.6199 / 0.3293 | 1.0462 / 0.7358 | -29.7% | 0/4 |
| 999900 | 1 | selective | 2 | 6 | 3.89676e-10 | 0.4481 / 0.3082 | 0.7807 / 0.6670 | -14.6% | 0/4 |
| 999900 | 2 | full | 2 | 9 | 7.79957e-10 | 0.2482 / 0.2002 | 0.6206 / 0.5491 | -11.5% | 1/4 |
| 999900 | 2 | selective | 6 | 9 | 5.2316e-10 | 0.2584 / 0.2039 | 0.5898 / 0.4889 | -17.1% | 7/12 |
| 999900 | 4 | full | 2 | 9 | 8.75878e-10 | 0.1548 / 0.0972 | 0.3283 / 0.2822 | -14.0% | 3/4 |
| 999900 | 4 | selective | 6 | 8 | 8.93556e-10 | 0.1336 / 0.0946 | 0.2899 / 0.2462 | -15.1% | 5/12 |
| 999900 | 8 | full | 2 | 11 | 2.34872e-10 | 0.1078 / 0.0706 | 0.3177 / 0.2691 | -15.3% | 1/4 |
| 999900 | 8 | selective | 2 | 9 | 8.02957e-10 | 0.0824 / 0.0594 | 0.2356 / 0.2187 | -7.2% | 2/4 |

Across the 120 restricted and 48 summed solves, every build pair
matched in steps, printed true residual and maximum absolute error.
The worst residual was 9.84535e-10 and the largest error 1.73369e-7.
Setup and total medians decreased in all 32 combinations after repeats.
Individual differences on this shared guest have substantial uncertainty.
Full restricted overlap kept six steps at every rank count on both grids.
Selective overlap is cheaper in some cases but may take another step.
There is no automatic choice between corrections or overlap modes.

A separate no-Boost check ran test_mpi_schwarz with GCC AddressSanitizer
and UndefinedBehaviorSanitizer at 1, 2, 3, 4 and 8 ranks with two threads
per rank. All 30 cases passed. Leak detection was disabled for MPI.

## Pipelined BiCGStab vector traffic

The pipelined solver now stores the intermediate residual and its image
in the slots for the old residual and image. It accumulates the next two
inner products during the solution and direction update. This removes
one separate vector traversal per regular step. Validation, RHS scale
and an initial guess flag share one reduction on multiple ranks. Only
a globally zero initial guess permits skipping the initial matvec.
Restarts and the final residual still use the original matrix.

The exact type mpi::dummy<B> copies its input. For this type the solver
uses the unpreconditioned vectors directly. A derived or unrelated
preconditioner still takes the general path. A fresh workspace allocates
seven full vectors for the identity and ten otherwise, down from twelve.
At one million rows the logical FP64 storage across ranks is 56 or 80 MB
versus 96 MB. Capacity may be larger when a workspace is reused.

For a single solve with local or overlapping Schwarz, build
tests/mpi_transport.cpp with -DAMGCL_BENCH_SCHWARZ and append pipeline
after the overlap mode. Omit pipeline for standard BiCGStab.

    mpiexec -n 4 ./mpi_transport 64 64 64 64 full pipeline
    mpiexec -n 4 ./mpi_transport 64 64 64 64 local pipeline

### Comparison with 36701d3

One shared host, GCC -O2 -march=native, Open MPI, FP64, 64-bit indices,
one pinned thread per rank. A comparison driver using the transport
assembly rotated three methods through ABC CBA, BCA ACB, CAB BAC.
Each solve started from zero with fresh setup and workspace. The times
are median seconds for setup plus solve as defined above. The maximum
new residual is recomputed independently. The last column gives the
maximum observed steal fraction over the assigned CPUs and launches.
Steps are ordered as old pipeline, new pipeline, standard BiCGStab.
Changes are ratios of total medians minus one.

| Case | Ranks | Runs each | Steps | Max new residual | Old pipeline | New pipeline | Standard | vs old | vs standard | Steal |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Identity 100³ | 1 | 12 | 24/24/24 | 8.8e-10 | 1.01042 | 0.86556 | 0.87145 | -14.3% | -0.7% | 11.0% |
| Identity 100³ | 2 | 12 | 24/24/24 | 8.8e-10 | 0.60832 | 0.49654 | 0.57630 | -18.4% | -13.8% | 2.1% |
| Identity 100³ | 4 | 12 | 24/24/24 | 8.8e-10 | 0.41086 | 0.31652 | 0.35355 | -23.0% | -10.5% | 3.9% |
| Identity 100³ | 8 | 12 | 24/24/24 | 8.8e-10 | 0.32820 | 0.25463 | 0.23716 | -22.4% | +7.4% | 6.1% |
| Identity 160×100×128 | 1 | 6 | 24/24/24 | 7.74e-10 | 1.86454 | 1.62437 | 1.69062 | -12.9% | -3.9% | 9.5% |
| Identity 160×100×128 | 2 | 6 | 24/24/24 | 7.72e-10 | 1.11965 | 0.91243 | 1.06393 | -18.5% | -14.2% | 5.3% |
| Identity 160×100×128 | 4 | 6 | 24/24/24 | 7.77e-10 | 0.84250 | 0.65765 | 0.66893 | -21.9% | -1.7% | 5.6% |
| Identity 160×100×128 | 8 | 6 | 24/24/24 | 7.73e-10 | 0.62768 | 0.48778 | 0.63320 | -22.3% | -23.0% | 6.1% |
| Local 64³ | 1 | 12 | 7/7/7 | 1.3e-10 | 0.18254 | 0.17977 | 0.15598 | -1.5% | +15.3% | 12.5% |
| Local 64³ | 2 | 12 | 7/7/7 | 3.17e-10 | 0.11987 | 0.11334 | 0.10594 | -5.4% | +7.0% | 3.1% |
| Local 64³ | 4 | 12 | 7/7/7 | 3e-10 | 0.06970 | 0.06655 | 0.05926 | -4.5% | +12.3% | 4.9% |
| Local 64³ | 8 | 12 | 7/7/7 | 4.97e-10 | 0.05218 | 0.04709 | 0.04251 | -9.8% | +10.8% | 14.1% |
| Full 64³ | 1 | 12 | 7/7/7 | 1.3e-10 | 0.19136 | 0.16872 | 0.16260 | -11.8% | +3.8% | 13.3% |
| Full 64³ | 2 | 12 | 7/7/7 | 1.55e-10 | 0.12626 | 0.11949 | 0.10212 | -5.4% | +17.0% | 4.8% |
| Full 64³ | 4 | 12 | 7/7/7 | 2.17e-10 | 0.07752 | 0.07183 | 0.06873 | -7.3% | +4.5% | 5.7% |
| Full 64³ | 8 | 12 | 7/7/7 | 2.03e-10 | 0.06249 | 0.05845 | 0.05597 | -6.5% | +4.4% | 14.5% |

Across 504 timed single-thread-per-rank solves, all three methods used
24 iterations without preconditioning or seven with Schwarz. The largest
true relative residual was 8.803e-10 and maximum absolute error was below
8.60e-9. Local uses zero overlap and full uses restricted corrections on
the one-layer overlap. The median fell against the prior pipeline in
all 16 cells. Small changes are sensitive to placement and host load.
On the 100³ grid four-rank total fell 23.0% against the old pipeline and
10.5% against standard BiCGStab. At eight ranks the new pipeline still
took 7.4% longer than standard on this grid. Standard was also faster in
all eight pooled Schwarz comparisons. Solver selection remains explicit.

A separate trial delayed speculative work near tolerance. It used the
last global residual and the minimized residual estimate to decide when
to wait. Over 216 solves it did not consistently improve the relative
timings. For example the old-to-new improvement at eight ranks on 100³
was 13.5% in that trial versus 22.4% above. We retained the simpler
overlap schedule.

The distributed unit test covers reuse across preconditioners, a nonzero
guess on just one rank, invalid input on one rank, residual replacement,
empty partitions, extreme RHS values and the reduction counts. With a
single-step diagonal solve the overlapping version used three blocking
and two nonblocking reductions on multiple ranks, zero blocking and two
nonblocking on one. Nine layouts passed with one or two OpenMP threads.
GCC C++14 and separate no-Boost AddressSanitizer and UndefinedBehaviorSanitizer
builds passed on 1, 2, 4 and 8 ranks with MPI leak detection disabled.
The transport driver also passed 64 checks on 30×28×31 with 32/64-bit
local indices, four rank counts, both solvers and identity, local, full
or selective Schwarz configurations.

An additional 54 solves on 100³ used two pinned threads per rank.
All took 24 steps with recomputed relative residual below 8.81e-10.

| Ranks | Old pipeline | New pipeline | Standard | Change vs old |
|---:|---:|---:|---:|---:|
| 1 | 0.65719 | 0.54043 | 0.62850 | -17.8% |
| 2 | 0.40288 | 0.31786 | 0.34143 | -21.1% |
| 4 | 0.39258 | 0.30102 | 0.34583 | -23.3% |

## Second local index comparison

Open MPI with two ranks and a single OpenMP thread per rank on a shared
VM. FP64, GCC 14.2 -O3 -march=native. Each row reports the mean of two
observations per arm in ABBA order, with setup included in total time.
The operator and error check are the same as in the first transport test.

- width compares 64 and 32-bit local CSR on a175f0a.
- pairedwidth compares 32-bit baseline and a trial using one parallel
  region for conversion with separate loops for owned and borrowed data.
- pairedsplit compares the same baseline and a trial counting local and
  remote entries per row without first clearing the pointer arrays.

| Trial | Rows | Iterations | True residual | Setup s A / B | Total s A / B |
|---|---:|---:|---:|---:|---:|
| width | 1000000 | 24 | 8.80126e-10 | 0.2080 / 0.2278 | 1.2253 / 0.8820 |
| width | 10000000 | 23 | 8.19768e-10 | 2.1565 / 2.7051 | 10.9806 / 14.2890 |
| pairedwidth | 1000000 | 24 | 8.80126e-10 | 0.4089 / 0.2307 | 1.2073 / 1.3071 |
| pairedwidth | 10000000 | 23 | 8.19768e-10 | 2.4538 / 2.6961 | 12.7551 / 14.4509 |
| pairedsplit | 1000000 | 24 | 8.80126e-10 | 0.2464 / 0.1417 | 1.6719 / 1.1058 |
| pairedsplit | 10000000 | 23 | 8.19768e-10 | 2.6617 / 3.0914 | 11.5290 / 13.3889 |

All 24 runs agreed on iterations and reported residual at each size.
The 10M width comparison added 0.55 s in setup and 3.31 s in total.
Index conversion alone therefore cannot account for the gap. Neither
trial improved both sizes consistently. Input storage stayed wide.

The split trial also passed distributed SpMV at 1/2/3/4/8 ranks.
Two-rank pressure checks used the same ABBA order at -O2 with mode 1.

| Matrix | Steps | True residual | Baseline / split mean total s |
|---|---:|---:|---:|
| cfd1 | 83 | 9.46341e-09 | 1.4149 / 1.2248 |
| cfd2 | 141 | 9.88225e-09 | 3.9581 / 4.7729 |
| parabolic_fem | 10 | 5.17839e-09 | 1.1943 / 1.1851 |

Shared VM interference remains substantial. Neither implementation was
adopted. The 10M timings still need a controlled host.
