# CPU pressure retry and scheduling experiments

The control headers were taken at a175f0a. The two trials changed
independent paths. Both used GCC 14.2 -O2 -DNDEBUG -std=c++17 -fopenmp
-DAMGCL_NO_BOOST on a shared VM with passive waiting and logical CPU
affinity. Each input uses its original operator and a manufactured RHS.
Reported wall times include solver setup. Input and external residual
checks are excluded. These measurements do not establish production
throughput. In particular, the host had no visible physical core map.

## Early SPD retry

Both builds enabled AMGCL_ENABLE_SPD_ZERO_RETRY. The candidate ends the
first unshifted factorization on finding a nonpositive or nonfinite
scalar pivot if damping and retry are enabled. The original code already
handles an exact zero, then checks inverse pivots after factorization.
Both variants leave the operator unchanged. The trial adds a branch
even when there is no invalid pivot. The synthetic FP32 and FP64 pivot
tests passed at one and four threads.

The pressure_modes driver used b for FP64 BiCGStab, c for CG and m for
mixed precision. Each row is an ABBA block of four separate processes
with two runs per arm. Times are means. CPU seconds sum across threads.

| Threads | Matrix | Mode | Steps | Worst true relative residual | Total s control / early | CPU s control / early |
|---:|---|---|---:|---:|---:|---:|
| 1 | cfd2 | b | 67 | 8.00718e-09 | 5.7402 / 5.7248 | 5.6612 / 5.6605 |
| 1 | cfd2 | c | 182 | 9.95135e-09 | 7.2046 / 6.8036 | 7.1553 / 6.7600 |
| 1 | cfd2 | m | 68 | 9.48799e-09 | 7.3448 / 6.9019 | 7.3143 / 6.8839 |
| 1 | cfd1 | b | 46 | 5.65864e-09 | 2.2355 / 2.1319 | 2.2289 / 2.1241 |
| 1 | cfd1 | c | 79 | 8.03892e-09 | 1.6548 / 1.6099 | 1.6493 / 1.6093 |
| 1 | cfd1 | m | 47 | 8.86445e-10 | 2.8267 / 2.8033 | 2.8051 / 2.7624 |
| 1 | parabolic_fem | b | 8 | 9.48883e-09 | 1.7031 / 1.7689 | 1.6935 / 1.7469 |
| 1 | parabolic_fem | c | 13 | 8.28166e-09 | 1.5135 / 1.5371 | 1.5032 / 1.5304 |
| 1 | parabolic_fem | m | 8 | 7.45771e-09 | 1.5405 / 2.2426 | 1.5334 / 2.1332 |
| 4 | cfd2 | b | 69 | 8.39274e-09 | 5.9570 / 5.7716 | 8.6092 / 8.6143 |
| 4 | cfd2 | c | 182 | 9.95135e-09 | 7.1549 / 8.1003 | 10.7595 / 11.9383 |
| 4 | cfd2 | m | 72 | 7.65731e-09 | 6.4940 / 6.9906 | 11.0826 / 11.4380 |
| 4 | cfd1 | b | 46 | 5.65864e-09 | 2.3397 / 2.5918 | 3.2053 / 3.4589 |
| 4 | cfd1 | c | 76 | 8.95486e-09 | 2.2884 / 2.1025 | 3.0243 / 2.8545 |
| 4 | cfd1 | m | 47 | 2.13817e-09 | 3.7410 / 3.1395 | 5.7330 / 4.8743 |
| 4 | parabolic_fem | b | 8 | 9.48883e-09 | 2.4079 / 1.7805 | 4.8075 / 3.5434 |
| 4 | parabolic_fem | c | 13 | 8.28166e-09 | 1.8571 / 1.8909 | 3.6094 / 3.6841 |
| 4 | parabolic_fem | m | 8 | 7.4577e-09 | 1.5494 / 1.3844 | 3.1728 / 2.9544 |

All 72 solves passed the external residual check with the same step
counts within each block. The candidate increased four-thread cfd2 CG
time from 7.155 to 8.100 seconds and mixed time from 6.494 to 6.991
seconds. A per-pivot early test is not consistently profitable. The
original retry path is retained.

## Reusing weighted row boundaries

This trial caches the cut points of the weighted host operator once
for the configured OpenMP team. Teams of other sizes use the existing
binary searches. The CPU path test passed with dynamic teams enabled
and disabled, including changes between one, three, two and four threads.

For each matrix, the pressure_simd driver ran a single weighted FP64 CG
solve per process on four threads. The first block was ABBA, the second
BAAB with the matrix order reversed. A uses the original weighted path
and B the cached cuts. The first two timing columns give block means.
The last two give medians of all four measurements per arm.

| Matrix | Steps | Worst true relative residual | ABBA total s A / B | BAAB total s A / B | Solve s A / B | Total s A / B |
|---|---:|---:|---:|---:|---:|---:|
| cfd1 | 76 | 8.95486e-09 | 5.9036 / 5.2284 | 5.0009 / 4.4167 | 3.5389 / 2.9418 | 5.5501 / 4.7985 |
| cfd2 | 182 | 9.95135e-09 | 15.3878 / 13.5195 | 14.2944 / 13.5488 | 10.8631 / 9.8905 | 14.2944 / 13.5488 |
| parabolic_fem | 13 | 8.28166e-09 | 3.2959 / 3.1529 | 3.2050 / 3.2610 | 1.4734 / 1.5730 | 3.2714 / 3.2306 |

All 24 solves passed. The cfd1 and cfd2 totals improved in both orders.
The parabolic_fem solve median increased by 6.8% and the total effect
changed sign across blocks. Two binary searches per thread are a small
fraction of the work. These timings do not isolate the benefit of caching
the cuts. The default weighted implementation is unchanged.

## Restoring contiguous factor rows on retry

After a complete factorization failed the positive inverse-pivot check,
the trial used known lower and upper row counts to restore two spans
from each input row. The first nonlower column had already been checked.
Only rows with a unique diagonal separating the spans used this path.
The usual split remained in effect after an exact zero-pivot exception.
Factorization compacts each row, so both values and columns still need
to be copied. The pivot floor test passed at 1/2/4/8 threads.

Each condition used four separate ABBA launches of pressure_modes
against dd32b0c and the proposed change. We used GCC -O2, C++17,
NDEBUG, AMGCL_NO_BOOST, AMGCL_ENABLE_SPD_ZERO_RETRY and passive OpenMP
bound to consecutive logical CPUs from zero. Times are arithmetic
means in seconds including setup and solve, excluding input, load
generation and independent residual evaluation. Mixed denotes mixed
BiCGStab. The other modes used FP64. Other logical CPUs on the same VM
also ran work, so cache and bandwidth contention remain possible.

| Threads | Matrix | Solver | Steps | Worst true relative residual | Total s original / trial |
|---:|---|---|---:|---:|---:|
| 1 | cfd2 | BiCGStab | 67 | 8.00718e-09 | 6.8803 / 6.4015 |
| 1 | cfd2 | CG | 182 | 9.95135e-09 | 7.5032 / 7.8495 |
| 1 | cfd2 | Mixed | 68 | 9.48799e-09 | 6.6093 / 6.4095 |
| 1 | cfd1 | BiCGStab | 46 | 5.65864e-09 | 2.2068 / 3.8590 |
| 1 | cfd1 | CG | 79 | 8.03892e-09 | 1.6891 / 1.7164 |
| 1 | cfd1 | Mixed | 47 | 8.86445e-10 | 2.8254 / 2.8569 |
| 1 | parabolic_fem | BiCGStab | 8 | 9.48883e-09 | 1.8391 / 1.5728 |
| 1 | parabolic_fem | CG | 13 | 8.28166e-09 | 1.7968 / 2.6042 |
| 1 | parabolic_fem | Mixed | 8 | 7.45771e-09 | 1.4717 / 1.4546 |
| 4 | cfd2 | BiCGStab | 69 | 8.39274e-09 | 5.6901 / 6.0196 |
| 4 | cfd2 | CG | 182 | 9.95135e-09 | 7.5199 / 6.1134 |
| 4 | cfd2 | Mixed | 72 | 7.65731e-09 | 5.6313 / 6.1503 |
| 4 | cfd1 | BiCGStab | 46 | 5.65864e-09 | 2.1609 / 2.3277 |
| 4 | cfd1 | CG | 76 | 8.95486e-09 | 1.8548 / 1.9913 |
| 4 | cfd1 | Mixed | 47 | 2.13817e-09 | 2.7652 / 2.3863 |
| 4 | parabolic_fem | BiCGStab | 8 | 9.48883e-09 | 1.5770 / 1.3726 |
| 4 | parabolic_fem | CG | 13 | 8.28166e-09 | 1.0719 / 1.1623 |
| 4 | parabolic_fem | Mixed | 8 | 7.4577e-09 | 1.0955 / 1.1443 |

All 72 solves retained their per-layout iteration counts and passed
the 1e-8 residual check. Mean total fell in 7 of 18 conditions.
The two single-thread cfd1 BiCGStab trial times were 5.554 and
2.164 s. Both were retained. Four-thread cfd2 CG improved while both
BiCGStab modes on the same layout slowed. The measurements do not
establish a consistent net benefit. No change was adopted.
