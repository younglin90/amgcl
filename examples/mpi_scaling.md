# MPI pressure scaling

The comparison uses master 0a6af1bf and the same mpi_pressure_modes.cpp
driver for both builds. Build the reference with the old include tree first
and -DAMGCL_LEGACY_PARTITION. Build the candidate with the current headers.
Use GCC 14.2, C++17, -O2 -march=native -DNDEBUG -fopenmp and Open MPI 5.0.7.

    export OMP_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE
    mpiexec --bind-to none -n 4 bash -c 'exec taskset -c "$OMPI_COMM_WORLD_RANK" "$@"' rank ./mpi_pressure_modes cfd1.mtx 1 2

Run with 1, 2, 4 and 8 ranks on one host. Each rank reads the entire
symmetric Matrix Market input. Use the unpermuted manufactured solution
x[i] = 1 + sin(0.013 i) to form b = Ax once. Each sample starts from zero
and builds a fresh FP64 smoothed aggregation preconditioner with SPD ILU0,
adaptive power estimation (budget 12), coarse threshold 500 and ordinary CG.
The driver reports the maximum elapsed time across ranks from partitioning
through solve, including permutation, local CSR construction and AMG setup.
This excludes input, RHS construction, the independent residual check and
destruction. After the input name and adaptive flag, columns are iterations,
true relative residual, total seconds, cumulative setup seconds, partition
seconds and global directed off-rank nonzeros. A true residual above 1e-8
fails the run even at the 300 iteration cap.

## Why cfd1 loses scalability

| ranks | directed off-rank entries | sum of distinct imported columns per rank | max/mean local nnz | fine local damping range |
|---|---:|---:|---:|---:|
| 2 | 42736 | 5417 | 1.014 | 0.656–0.830 |
| 4 | 90804 | 11631 | 1.018 | 0.623–1 |
| 8 | 195610 | 24620 | 1.025 | 0.650–1 |

Contiguous equal row ranges are nearly balanced by nnz. More interfaces
remove more couplings from the local ILU factors and the local spectral
probes. MPI still applies the full matrix. This changes the preconditioner
and the coarse hierarchy, and increases the halo traffic per global sweep.
In a separate diagnostic build, holding the partition fixed and multiplying
all levels' local damping by 1, 0.8, 0.65 and 0.5 gave the following counts.

| ranks | 1 | 0.8 | 0.65 | 0.5 |
|---|---:|---:|---:|---:|
| 2 | 83 | 90 | 95 | 111 |
| 4 | 161 | 93 | 102 | 115 |
| 8 | failed at 300 | 95 | 103 | 114 |

This isolates sensitivity to damping. The diagnostic used -O1 and scaled
coarse levels as well, so its counts can differ from the main comparison.
No global spectral bound is implied.

For adaptive MPI SPD ILU0, each level uses the minimum of the local
damping estimates already collected for failure detection. Below 0.8, one
additional setup reduction counts directed off-rank nonzeros. When the
fraction exceeds 3% for two ranks or 2% for larger teams, multiply each
local damping by 0.8. These are empirical thresholds. The scales are fixed
throughout CG. No additional per-iteration synchronization is needed.

A separate PMPI diagnostic of cfd1 counted calls per rank over the complete
program including verification. MPI_Allreduce / MPI_Waitall counts on the
reference and the interface correction were 106 / 859 and 107 / 859 at
two ranks, 180 / 1471 and 120 / 949 at four, and 320 / 2827 and 125 / 964
at eight (reference failed). These counts cover the intercepted C calls
only. Wait time includes late arrival and scheduling, not just data movement.

On cfd2 at four ranks three blocks retried indefinite ILU factors with a
5% diagonal shift. The other block passed the pivot check but its local
damping was only 0.00524 in a diagnostic build. With the interface change
alone the true relative residual was 4.21e-5 after 300 steps. Retrying a
positive but weak block below half the requested damping with a 5% shift
gave 1.57e-8. The final implementation first uses 2.5% for distributed
adaptive factor repair, with 5% fallback on failure. A successful existing
factor is replaced only for higher damping. Only the preconditioner changes.
Single-rank and nonadaptive settings retain their previous factorization.

The optional pressure_order helper for full CSR before distribution tries
breadth-first numbering only above 20% off-rank entries and accepts it only
if the cut drops by at least half. The driver broadcasts the new-to-old
order and applies the same permutation to both axes and the RHS. This
affects parabolic_fem only. Applications with an already distributed matrix
do not automatically repartition. This driver is for validation on a single
host and replicates the full input on each rank.

## Results

Times are medians in seconds. For cfd1 at 1, 2 and 4 ranks the comparison
uses the final back-to-back tests in both execution orders (six each)
and an additional ABBA sequence (four more each).
Single-rank parabolic_fem also includes a reversed pair and ABBA (eight each).
Other rows use the original reference and final candidate (two samples
each, stopping at the first failure). Shared host scheduling produced
large variation. Time to a failed cap is not time to solution.

| matrix | ranks | steps old / new | true residual old / new | setup old / new | total old / new | time saved | cut old / new |
|---|---:|---|---|---|---|---:|---|
| cfd1 | 1 | 76 / 76 | 7.86e-09 / 7.86e-09 | 0.517 / 0.466 | 2.198 / 2.137 | +2.8% | 0 / 0 |
| cfd1 | 2 | 83 / 83 | 9.46e-09 / 9.46e-09 | 0.281 / 0.336 | 1.488 / 1.455 | +2.2% | 42736 / 42736 |
| cfd1 | 4 | 151 / 93 | 9.36e-09 / 8.8e-09 | 0.310 / 0.269 | 2.724 / 1.999 | +26.6% | 90804 / 90804 |
| cfd1 | 8 | 300 / 94 | 1.95e-07 / 8.78e-09 | 1.989 / 1.575 | 33.879 / 8.986 | n/a | 195610 / 195610 |
| cfd2 | 1 | 182 / 182 | 9.95e-09 / 9.95e-09 | 1.439 / 1.632 | 14.832 / 12.381 | +16.5% | 0 / 0 |
| cfd2 | 2 | 221 / 141 | 9.29e-09 / 9.88e-09 | 0.885 / 0.530 | 8.357 / 5.243 | +37.3% | 21582 / 21582 |
| cfd2 | 4 | 300 / 241 | 6.27e-05 / 9.33e-09 | 1.461 / 0.307 | 9.489 / 5.652 | n/a | 72156 / 72156 |
| cfd2 | 8 | 300 / 197 | 3.37e-08 / 9.94e-09 | 0.838 / 1.173 | 35.353 / 14.966 | n/a | 155394 / 155394 |
| parabolic_fem | 1 | 14 / 14 | 3.04e-09 / 3.04e-09 | 1.764 / 1.795 | 2.921 / 2.669 | +8.6% | 0 / 0 |
| parabolic_fem | 2 | 20 / 10 | 7.53e-09 / 5.18e-09 | 4.257 / 0.890 | 5.186 / 1.279 | +75.3% | 1575940 / 2050 |
| parabolic_fem | 4 | 16 / 11 | 5.67e-09 / 5.39e-09 | 3.893 / 0.606 | 4.863 / 1.218 | +75.0% | 2471600 / 6152 |
| parabolic_fem | 8 | 17 / 11 | 4.38e-09 / 7.46e-09 | 9.178 / 2.338 | 12.928 / 3.583 | +72.3% | 2586550 / 13156 |

### Individual total times (seconds)

* cfd1 1 new 2.15074, 2.35709, 2.06066, 3.09938, 3.11283, 2.58188, 1.63783, 1.80819, 1.84085, 2.12308
* cfd1 1 old 2.26584, 2.13069, 2.03846, 2.42972, 2.78629, 1.96505, 2.51414, 2.32887, 1.8884, 1.79272
* cfd1 2 new 1.30123, 1.31585, 2.34384, 2.44908, 1.64203, 1.47072, 1.43957, 1.69856, 1.2949, 1.1708
* cfd1 2 old 1.25676, 1.11517, 1.4688, 2.05399, 1.70098, 1.23435, 1.50685, 1.32801, 1.5886, 1.67693
* cfd1 4 new 0.853186, 0.751742, 1.01014, 4.70841, 2.06943, 3.88685, 1.92817, 1.08157, 4.66173, 2.3091
* cfd1 4 old 2.89378, 2.06213, 1.8704, 5.58962, 3.86898, 3.07384, 8.06417, 2.55337, 1.36189, 1.0491
* cfd1 8 new 8.85347, 9.11803
* cfd1 8 old 33.8794
* cfd2 1 new 12.152, 12.6096
* cfd2 1 old 15.9324, 13.7323
* cfd2 2 new 4.09676, 6.38937
* cfd2 2 old 9.21585, 7.49875
* cfd2 4 new 5.14647, 6.15743
* cfd2 4 old 9.4895
* cfd2 8 new 14.8015, 15.1311
* cfd2 8 old 35.3534
* parabolic_fem 1 new 4.16576, 2.89499, 3.09938, 2.488, 2.76205, 2.37694, 2.51012, 2.57587
* parabolic_fem 1 old 2.30525, 2.60573, 3.21552, 2.89869, 3.01563, 3.00123, 2.9438, 2.22099
* parabolic_fem 2 new 1.58905, 0.968298
* parabolic_fem 2 old 4.87558, 5.49737
* parabolic_fem 4 new 1.1102, 1.3254
* parabolic_fem 4 old 4.98933, 4.73755
* parabolic_fem 8 new 3.78412, 3.38254
* parabolic_fem 8 old 11.57, 14.285

## Limits of strong scaling

At 2 and 4 ranks respectively, the median of (total minus setup) per CG
iteration on cfd1 was 12.49 and 14.84 ms before, and 13.80 and 18.11 ms
after. This is an approximation using the two rank maxima. The revised
four-rank solver still needs ten more steps than two ranks. Full time
at four ranks went from 1.83 to 1.37 times the two-rank time. The
iteration reduction does not eliminate communication and scheduling
overhead. Eight ranks have only 8832 fine rows each on cfd1. The revised
solver at eight ranks remained slower than four on all three matrices.
Small changes, especially at one rank where the algorithm is unchanged,
cannot be attributed to the patch from these measurements. This is not
a multi-node scaling test. The matrix set was used for tuning.

In a separate cfd1 sensitivity run with OMPI_MCA_mpi_yield_when_idle=1
in the environment, the 2/4-rank reference medians were 2.029/1.422 s.
The candidate took 1.564/1.410 s (eight samples per build and rank count
across both orders). Eight ranks took 5.391 s on the candidate (two runs).
The iteration counts were unchanged. This comparison is sensitive to host
load and does not isolate the runtime setting. No runtime setting is
forced by the library.
