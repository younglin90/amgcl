# Distributed spectral damping for pressure ILU

Include `amgcl/mpi/relaxation/distributed_spd_ilu0.hpp` and use
`amgcl::mpi::relaxation::distributed_spd_ilu0<B>` as the relaxation type
in `amgcl::mpi::amg`. This is an opt-in extension of `spd_ilu0` for a
real FP32 or FP64 builtin backend. Supply an SPD operator with matching
row and column ownership and positive-definite local factors. Construct
from the setup matrix before its host storage is discarded. All ranks in
a level's communicator must use the same relaxation type.

Let B be the existing local inverses multiplied by their fixed positive
damping factors. Each setup iteration computes r = A x using the actual
off-rank coefficients, z = B r and the Rayleigh quotient
(rᵀ z) / (xᵀ r) in the A inner product. Normalize z for the next step.
There is one halo exchange and one reduction of three doubles per step.
The probe starts from a deterministic global row sequence and stops
after at least five steps if the quotient changes by at most 0.1%, or
earlier if the configured budget runs out. It uses the same step cap as
the local estimator, as an additional budget. Adaptive mode defaults to
12. A positive damping_iters with adaptive_damping false disables this
extra probe. One-rank and disconnected levels skip the numerical probe.

The largest observed quotient gives a common damping multiplier of
min(1, 1.5 / estimate). This limits the original damping only from above.
It preserves symmetry of the block correction and does not change during
CG. Finite power iteration cannot certify an upper bound on the spectrum
or guarantee convergence. The smoother exposes probe_steps, estimate and
multiplier for diagnostics. Extra setup may outweigh savings in a single
solve. The method does not add overlapping solves, change the ILU pivot
repair policy, or claim rank-independent convergence.

## Correctness check

The standalone `tests/test_mpi_distributed_ilu.cpp` ran with GCC 14.2,
C++17, Open MPI 5.0.7, one OpenMP thread per rank and all ranks pinned
to CPU 6. With identical sparsity and a two-row unit-diagonal operator,
off-diagonal weights -0.01 and -0.99 yielded damping 1 and 0.753769
respectively in both FP32 and FP64. This test includes idle ranks,
an explicit fixed mode, disagreement on probe settings and repeat
application with unchanged damping. An additional 192-row Dirichlet
Laplacian exercises FP64 AMG with CG and a recomputed relative residual.

| Ranks | CG iterations | True relative residual |
|---:|---:|---:|
| 1 | 1 | 5.31e-13 |
| 2 | 3 | 6.37e-13 |
| 4 | 7 | 1.55e-9 |
| 8 | 8 | 3.37e-9 |

These small tests do not measure CFD speed or distributed scaling.

## Effect of shortening the distributed probe

These diagnostics use distributed_spd_ilu0 and default interpolation.
Only the distributed stage was capped. All local ILU probes retained
their original 12-step budget. Each cell is one FP64 CG solve with
the sinusoidal load and the pressure repartitioner. The estimate is
the fine-level A-inner-product Rayleigh quotient at step 12. The two
columns of iteration counts compare 12 and 5 allowed distributed
probes, with a target of 1.5 in both. The final column gives the
larger recomputed relative residual. The instrumented run included
trace output and some launches shared CPU cores with a second
experiment, so its timings are excluded.

| Matrix | Ranks | Estimate | CG at 12 | CG at 5 | Worst true residual |
|---|---:|---:|---:|---:|---:|
| cfd1 | 2 | 1.83533 | 89 | 83 | 9.463e-09 |
| cfd1 | 4 | 1.65341 | 96 | 92 | 9.826e-09 |
| cfd1 | 8 | 1.70776 | 99 | 94 | 9.313e-09 |
| cfd2 | 2 | 1.63147 | 149 | 141 | 9.882e-09 |
| cfd2 | 4 | 2.0031 | 186 | 221 | 9.888e-09 |
| cfd2 | 8 | 1.51449 | 199 | 198 | 9.876e-09 |
| parabolic_fem | 2 | 1.64807 | 9 | 10 | 5.178e-09 |
| parabolic_fem | 4 | 1.67005 | 9 | 11 | 5.415e-09 |
| parabolic_fem | 8 | 1.67549 | 9 | 11 | 7.464e-09 |

At four ranks on cfd2 the fifth estimate was 1.371, below the
threshold for any extra damping. By step 12 the estimate exceeded
2 and the extra multiplier was about 0.749. On cfd1 at four ranks
the corresponding estimates were 1.194 and 1.653 and the late
damping increased CG iterations. A fixed early cutoff would miss
the cfd2 case and also lose iterations on parabolic_fem. No such
cutoff has been enabled.

## Optional shorter distributed power iteration

Set `p.relax.short_power = true` with the distributed SPD smoother
and adaptive damping, on every rank. This flag controls the distributed
stage here. The local SPD wrapper already requests its own short local
probe in both cases. The distributed option defaults to false. The
step cap, the existing stabilization check, the fixed-mode bypass
and the final target of 1.5 are unchanged. Ranks collectively reject
different shortening settings when the cap exceeds five and the
difference could affect communication.

At the fifth and each subsequent sample, the extra stopping test
requires all of the following.

* The first A-inner-product quotient was below 0.9.
* The last three quotients increased strictly. The latest relative
  increase is no larger than the preceding relative increase.
* The largest quotient so far plus the latest absolute increment is
  below 1.5.

The rule avoids additional damping in some cases where the local
inverse is already damped. The constants were chosen from the
pressure diagnostics above. The test is a heuristic. A late mode may
still be missed, so this option does not certify positive definiteness
or guarantee the convergence of CG. The last probe no longer writes
a normalized vector that no iteration will read.

### Late interface modes

Take two identity blocks of width n with one symmetric coupling of
-0.99 between their first rows. The eigenvalues outside one are
0.01 and 1.99. With a local factor of 0.85 and n = 128, the fifth
sample is 0.926102, but the twelfth reaches 1.69095. A prototype
that checked only one increment of headroom and the starting quotient
missed the additional damping on seven of eight widths. The relative
growth test retained the reference estimate and step count for all
eight powers of two from 64 to 8192 at 2, 4 and 8 ranks, including
empty owners. The test suite also covers weak and strong two-row
operators, disabled probes, low caps and inconsistent options.

### Interference check on cfd2

An initial timing with the superseded five-step shortcut at eight
ranks gave 1.4493 vs 1.6509 s across 16 runs per arm. In its last
12 pairs setup fell from 0.1882 to 0.1738 s, but time per step
estimated from (total minus setup) divided by the iteration count
rose from 6.24 to 6.91 ms. A second experiment used two blocks of
16 runs per comparison with the order reversed between launches.
The shortcut then took 1.3385 vs 1.4533 s. Labeling identical
reference runs as different methods produced 1.8028 vs 1.7068 s.
There is substantial within-host variation. This control does not
prove the first slowdown was entirely due to host contention.

### Reproduction and guarded results

Compile tests/mpi_pressure_modes.cpp with GCC -O2 -DNDEBUG -std=c++17
-fopenmp -DAMGCL_BENCH_DISTRIBUTED_DAMPING and MPI. For example,

    python3 tests/mpi_bench_host.py --pin-threads -n 8 ./mpi cfd2.mtx 1 8 damping

Both arms use the pressure repartitioner, ordinary interpolation and
distributed_spd_ilu0 with a 12-step budget. This comparison measures
the shortened distributed stage against the original distributed
algorithm, not against the separate local-only spd_ilu0 smoother.
The control and candidate share the final-vector optimization.
The driver runs ABBA then BAAB with one pinned worker per rank.
All runs start from zero. Times are medians of maximum-rank seconds
including partitioning, setup and FP64 CG. Input and the independent
true-residual check are outside the timer. The left value in each
pair is the control. The last column shows maximum virtual CPU steal.

The primary load uses the exact solution 1 + sin(0.013 i). Additional
loads replace it by cos(0.047 i) + 0.25 sin(0.0017 i) and 1 + i / n,
respectively, with zero-based global row i. Each row includes all
runs from both the diagnostic and benchmark drivers for that load.
The diagnostic driver was compiled against an overlay with identical
smoother source. It selected the load outside the timer. The alternate
loads used cfd1 and cfd2. The initial primary comparison used two
launches for each multi-rank case and one for single rank. We added
32 solves per multi-rank primary layout with a higher total median.
The alternate loads used one launch each and 16 additional solves
for each higher median, including differences below 0.1%.

#### Primary load

| Matrix | Ranks | Samples/arm | Off-rank entries | Steps | Worst true residual | Setup s | Total s | Change | Peak steal |
|---|---:|---:|---:|---|---|---|---|---:|---:|
| cfd1 | 1 | 4 | 0 | 76 / 76 | 7.862e-09 / 7.862e-09 | 0.3126 / 0.2758 | 1.4292 / 1.4940 | +4.5% | 14.6% |
| cfd1 | 2 | 8 | 42736 | 89 / 83 | 8.657e-09 / 8.947e-09 | 0.2311 / 0.2240 | 0.9739 / 0.9362 | -3.9% | 4.4% |
| cfd1 | 4 | 8 | 90804 | 96 / 92 | 9.380e-09 / 9.826e-09 | 0.1943 / 0.1832 | 0.7515 / 0.7222 | -3.9% | 4.3% |
| cfd1 | 8 | 8 | 195610 | 99 / 94 | 8.966e-09 / 9.399e-09 | 0.1437 / 0.1294 | 0.5000 / 0.4731 | -5.4% | 8.1% |
| cfd2 | 2 | 8 | 21582 | 149 / 141 | 9.744e-09 / 9.849e-09 | 0.3687 / 0.3413 | 2.3485 / 2.2492 | -4.2% | 2.9% |
| cfd2 | 4 | 8 | 72156 | 186 / 186 | 9.888e-09 / 9.888e-09 | 0.2650 / 0.2747 | 2.0457 / 2.0302 | -0.8% | 4.3% |
| cfd2 | 8 | 24 | 155394 | 199 / 198 | 9.828e-09 / 9.902e-09 | 0.1803 / 0.1729 | 1.5325 / 1.4556 | -5.0% | 5.6% |
| parabolic_fem | 2 | 24 | 2050 | 9 / 9 | 3.792e-09 / 3.792e-09 | 0.4694 / 0.4666 | 0.7428 / 0.7319 | -1.5% | 3.9% |
| parabolic_fem | 4 | 8 | 6152 | 9 / 9 | 2.075e-09 / 2.075e-09 | 0.3323 / 0.3240 | 0.5062 / 0.4989 | -1.4% | 5.0% |
| parabolic_fem | 8 | 8 | 13156 | 9 / 9 | 4.200e-09 / 4.200e-09 | 0.2503 / 0.2335 | 0.4146 / 0.3903 | -5.9% | 13.6% |

#### Trigonometric load

| Matrix | Ranks | Samples/arm | Off-rank entries | Steps | Worst true residual | Setup s | Total s | Change | Peak steal |
|---|---:|---:|---:|---|---|---|---|---:|---:|
| cfd1 | 2 | 12 | 42736 | 83 / 76 | 8.073e-09 / 9.290e-09 | 0.2192 / 0.2153 | 0.8297 / 0.8440 | +1.7% | 7.6% |
| cfd1 | 4 | 12 | 90804 | 92 / 89 | 9.753e-09 / 8.364e-09 | 0.1990 / 0.1900 | 0.7566 / 0.7141 | -5.6% | 5.0% |
| cfd1 | 8 | 4 | 195610 | 92 / 87 | 8.381e-09 / 9.624e-09 | 0.1555 / 0.1336 | 0.5257 / 0.4853 | -7.7% | 16.9% |
| cfd2 | 2 | 4 | 21582 | 139 / 133 | 9.691e-09 / 9.741e-09 | 0.3577 / 0.3213 | 2.2126 / 2.0587 | -7.0% | 3.0% |
| cfd2 | 4 | 4 | 72156 | 175 / 175 | 9.985e-09 / 9.985e-09 | 0.2573 / 0.2589 | 1.9317 / 1.9053 | -1.4% | 1.9% |
| cfd2 | 8 | 4 | 155394 | 172 / 171 | 9.964e-09 / 9.996e-09 | 0.2276 / 0.1640 | 1.3519 / 1.1667 | -13.7% | 7.6% |

#### Ramp load

| Matrix | Ranks | Samples/arm | Off-rank entries | Steps | Worst true residual | Setup s | Total s | Change | Peak steal |
|---|---:|---:|---:|---|---|---|---|---:|---:|
| cfd1 | 2 | 4 | 42736 | 90 / 85 | 8.420e-09 / 9.897e-09 | 0.2408 / 0.1987 | 0.9691 / 0.8994 | -7.2% | 4.7% |
| cfd1 | 4 | 12 | 90804 | 95 / 92 | 9.411e-09 / 8.895e-09 | 0.2072 / 0.1801 | 0.7789 / 0.7377 | -5.3% | 6.0% |
| cfd1 | 8 | 12 | 195610 | 102 / 98 | 8.765e-09 / 8.108e-09 | 0.1377 / 0.1338 | 0.4710 / 0.4699 | -0.2% | 14.2% |
| cfd2 | 2 | 4 | 21582 | 156 / 149 | 9.987e-09 / 9.619e-09 | 0.3662 / 0.3401 | 2.3749 / 2.2304 | -6.1% | 4.0% |
| cfd2 | 4 | 4 | 72156 | 186 / 186 | 9.340e-09 / 9.340e-09 | 0.2828 / 0.2637 | 2.0039 / 1.9680 | -1.8% | 2.3% |
| cfd2 | 8 | 12 | 155394 | 198 / 197 | 9.588e-09 / 9.868e-09 | 0.1757 / 0.1576 | 1.3854 / 1.2696 | -8.4% | 5.3% |

The tables cover 392 solves. The only multi-rank increase in these
pooled medians was 1.7% on the alternate trigonometric cfd1 case
at two ranks. Another 32 solves for that case pinned to CPUs 5 and 6
gave 0.9522 vs 0.8821 s. Pooling both placements gives 0.9215 vs
0.8640 s. The median ratio of block totals was 0.953 across the 14
blocks. This is placement-sensitive. At one rank the distributed
probe is bypassed in both arms. The 4.5% increase in that control
had peak CPU steal of 14.6%. No single-rank gain is claimed.

Across all 424 solves there was no increase in iteration count and
all true residuals met 1e-8. For cfd2 at eight ranks with the
primary load, the first eight samples per arm gave 1.4804 vs
1.5241 s. With all 24 per arm the medians were 1.5325 vs 1.4556 s
and the median block ratio was 0.979. The first run alone would
have given a different timing conclusion. These results are limited
to the tested matrices on this shared single host.

The distributed unit test passed at 1, 2, 3, 4, 8 and 9 ranks with
one thread each and at 2x2, 4x2 and 2x4 ranks by threads. For the
two-row weak coupling of 0.1 with local setting 0.7, both FP32 and
FP64 shortened nine steps to five while keeping a unit multiplier.

## Automatic interface damping for local ILU

Use `amgcl::mpi::relaxation::adaptive_spd_ilu0<B>` from
`amgcl/mpi/relaxation/ilu0.hpp` as the AMG relaxation type. This opt-in
variant uses the local power probes. It needs no distributed power sweep.
Use the same type on all ranks. The ordinary, scaled and distributed
smoothers retain their existing policies.

On each distributed level the existing 0.8 multiplier is applied when
both of the following conditions hold.

* At least one block has damping below 0.8, or an adaptive local probe
  reduced the requested damping to a value in [0.8, 1). An explicit
  cap in this interval alone does not trigger the margin.
* Remote entries exceed 3% of all entries for two ranks or 2% otherwise.

On multi-rank levels a single MPI sum collects the number of failed
setups, number of blocks triggering the margin and total remote entries.
The first trial used a second collective on marginal levels. On two-rank
cfd2 it left all 141 iterations unchanged but the total median was 1.9%
higher over 16 runs per arm. That timing alone does not isolate the cost
of a collective. The final variant avoids this additional synchronization.
PMPI counted one reduction per adaptive constructor in the four-rank
connected and disconnected marginal tests. No solve collectives are
added. A setup failure on one rank was detected by all participants.
A positive damping_iters with adaptive_damping disabled preserves
the original nonadaptive behavior. The multiplier stays fixed through
the solve. Like the local estimator, this heuristic cannot certify SPD.

On cfd2 with four ranks the finest level had 72,156 remote entries
(2.337%) and minimum local damping 0.805724. The old 0.8 trigger missed
the interface correction. After four pipeline steps even the explicit
restart gave a negative preconditioned residual product (-0.394195).
The four-rank pipeline sweep succeeded at 0.75, 0.80 and 0.85 (186,
180 and 175 iterations) and failed at 0.90. We retained the existing
0.80 margin. No breakdown or convergence test was relaxed.

### Matched FP64 measurements

Reference 4d6e4f1, GCC -O2, Open MPI on one host, one pinned thread per
rank. Use the matrix assembly, pressure ordering and coarse repartition
of tests/mpi_pressure_modes.cpp with mode 1 and the original interpolation
in both arms. Alternate spd_ilu0 and adaptive_spd_ilu0 in ABBA then BAAB
order in the same executable. Use ordinary CG with a 300-step cap and
recompute the relative residual independently. Times in seconds are
medians. Setup includes the partition and total includes setup and solve.
Steal is the maximum recorded across assigned CPUs and trials.

| Matrix | Ranks | Runs each | Remote entries | Steps old / new | Max residual old / new | Setup old / new | Total old / new | Change | Steal |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cfd1 | 1 | 12 | 0 | 76 / 76 | 7.862e-09 / 7.862e-09 | 0.2888 / 0.2998 | 1.3860 / 1.3519 | -2.5% | 15.3% |
| cfd1 | 2 | 4 | 42736 | 83 / 83 | 9.463e-09 / 9.463e-09 | 0.1804 / 0.1727 | 0.8633 / 0.8200 | -5.0% | 5.8% |
| cfd1 | 4 | 16 | 90804 | 92 / 92 | 9.826e-09 / 9.826e-09 | 0.1798 / 0.1775 | 0.7383 / 0.7620 | +3.2% | 2.7% |
| cfd1 | 8 | 16 | 195610 | 94 / 94 | 9.313e-09 / 9.313e-09 | 0.1258 / 0.1189 | 0.4445 / 0.4308 | -3.1% | 7.5% |
| cfd2 | 1 | 4 | 0 | 182 / 182 | 9.951e-09 / 9.951e-09 | 0.5249 / 0.5586 | 4.9987 / 4.9000 | -2.0% | 14.6% |
| cfd2 | 2 | 8 | 21582 | 141 / 141 | 9.882e-09 / 9.882e-09 | 0.3101 / 0.3038 | 2.1900 / 2.1509 | -1.8% | 2.9% |
| cfd2 | 4 | 8 | 72156 | 221 / 180 | 9.795e-09 / 9.755e-09 | 0.2649 / 0.2203 | 2.2707 / 1.8494 | -18.6% | 2.4% |
| cfd2 | 8 | 4 | 155394 | 198 / 198 | 9.876e-09 / 9.876e-09 | 0.1424 / 0.1479 | 1.3212 / 1.1403 | -13.7% | 5.2% |
| parabolic_fem | 1 | 12 | 0 | 14 / 14 | 3.043e-09 / 3.043e-09 | 0.7022 / 0.7015 | 1.2788 / 1.2741 | -0.4% | 18.2% |
| parabolic_fem | 2 | 4 | 2050 | 10 / 10 | 5.178e-09 / 5.178e-09 | 0.3554 / 0.3499 | 0.6942 / 0.6650 | -4.2% | 1.7% |
| parabolic_fem | 4 | 20 | 6152 | 11 / 11 | 5.415e-09 / 5.415e-09 | 0.2144 / 0.2217 | 0.4130 / 0.4119 | -0.3% | 5.7% |
| parabolic_fem | 8 | 20 | 13156 | 11 / 11 | 7.464e-09 / 7.464e-09 | 0.1705 / 0.1714 | 0.3288 / 0.3280 | -0.2% | 9.0% |

The original solution was 1 + sin(0.013 i). Only cfd2 on four ranks
changed iteration counts. For a repeatable comparison build
tests/mpi_pressure_modes.cpp with -DAMGCL_BENCH_ADAPTIVE_INTERFACE
and run with arguments `cfd2.mtx 1 8 margin` on four ranks. Column nine
is zero for the original and one for the adaptive interface. The main comparison
used this switch throughout. For alternate solutions and pipeline
tests a local driver selected the same two smoothers at construction.

Two additional manufactured solutions on four-rank cfd2 gave the
following results with four runs per arm.

| Solution | Steps old / new | Maximum residual old / new | Total seconds old / new |
|---|---:|---:|---:|
| cos(0.047 i) + 0.25 sin(0.0017 i) | 222 / 170 | 9.630e-9 / 9.696e-9 | 2.1829 / 1.6912 |
| 1 + i/n | 233 / 181 | 9.445e-9 / 9.640e-9 | 2.3544 / 1.8695 |

Using pipelined CG with the new smoother on these three loads gave
180, 170 and 181 steps and total medians of 1.8009, 1.7546 and 1.8490 s
(four fresh solves each). All recomputed residuals were below 1e-8.
The original pipeline failed on the first load so there is no paired
pipeline speed ratio. The other two pipeline loads tested only the new
smoother. tests/test_mpi_distributed_ilu.cpp also covered FP32 and FP64
with disconnected and connected blocks, idle ranks, user caps and
nonadaptive mode on 1, 2, 4 and 8 ranks.

The table includes all 256 primary solves. Single-rank repeats on cfd1
and parabolic_fem used CPU 4 after initial trials on CPU 0. Another 80
controls used the adaptive smoother in both positions on cfd1 and
parabolic_fem at 1, 4 and 8 ranks. Control median changes ranged from
-5.2% to +5.1%. On four-rank cfd1 the primary median rose 3.2%. The
first round rose 8.8%, the additional 12 runs per arm fell 0.4% and
the identical-code control rose 5.1%. Timing there remains unresolved.
Only four-rank cfd2 showed a repeatable iteration reduction and lower
total time on all three loads. No speed claim is made for unchanged
iteration counts, including the large single-round drop on eight-rank
cfd2. The new smoother is optional and does not alter default selection.
