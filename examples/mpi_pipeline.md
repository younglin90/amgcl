# Distributed Krylov reductions

The standard MPI CG and BiCGStab wrappers use single_reduction and
fewer_reductions respectively. In the main recurrence these use one and
two blocking reductions per iteration. Cancellation checks, setup and
verified stopping can add reductions. Their defaults remain unchanged.

The optional pipelined CG combines the initial RHS and residual norms in
one collective. This also applies to unscaled checks for extreme inputs.
A 256 by 256 Poisson test on 1/2/4/8 ranks matched the original iteration
counts (18 or 19) and true residuals (at most 9.67e-9). The one-rank
ABBA repeat gave median solve times of 102.91 and 108.09 ms. This noisy
comparison does not establish a speedup.


## Right-preconditioned pipelined BiCGStab

Include `amgcl/mpi/solver/pipelined_bicgstab.hpp` and use a square,
row-distributed FP64 matrix with matching column ownership. All ranks
must use identical settings. Use distinct local std::vector<double>
objects for b and x and a fixed linear right preconditioner P. Variable
or nonlinear preconditioners invalidate the image recurrences.

    amgcl::mpi::solver::pipelined_bicgstab solve;
    amgcl::mpi::solver::pipelined_bicgstab::workspace work;
    solve.tol = 1e-8;
    solve.replace_every = 50;
    auto result = solve(A, P, b, x, work);

The reusable scratch has twelve local vectors. Do not share it between
simultaneous calls or alias input/output with scratch. Let M denote the
action of P and B = A M. With shadow residual h, the two ordinary stages
are

1. Reduce (v,h) and (r,r) while computing M v and z = B v for v = B p.
2. Form s = r - alpha v and t = B r - alpha z. Reduce (s,s), (s,t),
   (t,t), (s,h) and (t,h) while computing M t and B t.

The solution update uses M s = M r - alpha M v. The next B r follows
from t - omega B t. Recurrences update M p and B p using the same beta.
A cancellation-prone shadow product triggers a fresh start. Every
candidate convergence and iteration cap recomputes b - A x. A periodic
restart bounds recurrence length. Setting replace_every to zero disables
only periodic restarts. An unrecoverable zero divisor raises an exception.

Set overlap=false to compare the same recurrence with blocking reductions.
With overlap=true, poll=true calls MPI_Test between M and A. Nonblocking
collectives allow overlap but MPI progress is implementation-dependent.
The terminal step may speculatively compute images that are discarded.
PMPI counts include solver collectives only when P itself is local.

## Smoke verification

    mpicxx -std=c++17 -O1 -fopenmp -I. tests/test_mpi_pipelined_bicgstab.cpp -o pipe_test
    OMP_NUM_THREADS=1 mpiexec -n 4 ./pipe_test

The test reports mode, iterations, independently checked relative residual,
blocking and nonblocking allreduce counts, and maximum elapsed seconds.
Modes 0 through 3 are the standard distributed BiCGStab, blocking image
recurrence, overlapping image recurrence, and overlap with polling and
replacement every fourth step. This is a small correctness check. The
problem has 48 owned rows per rank and is unsuitable for scaling claims.

## Startup reduction follow-up

A subsequent change skips inner-loop singleton collectives and checks for
convergence before the extra preconditioner application on a singleton.
The prior and updated pipelined solvers were run in a single process image
with the same AMG object, separate scratch vectors and zero initial guesses.
A 128 by 128 Poisson system used target_rows 0 and 2000, one ABBA warm-up
block per target followed by four timed blocks per target. This gives 16
measured solves per method and rank count. Times exclude hierarchy setup.

| Ranks | Maximum true residual both | Old median ms | Updated median ms | Median paired ratio | Relative MAD |
|---|---:|---:|---:|---:|---:|
| 1 | 3.41e-9 | 9.893 | 9.201 | 0.939 | 3.8% |
| 2 | 4.01e-9 | 20.023 | 20.722 | 0.954 | 14.1% |
| 4 | 3.99e-9 | 8.246 | 8.019 | 1.053 | 11.2% |
| 8 | 4.73e-9 | 791.529 | 790.842 | 0.932 | 44.9% |

Both solvers used 16 or 17 iterations depending on the rank count and
target. At two and four ranks, the ratio of medians and the median of
paired ratios have opposite directions. Eight-rank noise was particularly
high. The changes save collectives but no consistent multi-rank speedup
is established.

## Pipelined CG startup, local update and termination

The comparison uses f08c979 as the reference. The optional pipelined
CG now combines validity, maximum RHS magnitude and presence of a
nonzero guess in one maximum reduction. A single nonzero guess on
one owner requires an initial residual exchange on every rank. If
all ranks start from zero, the initial residual is a copy of the RHS
and a single squared norm suffices. Restart and final residual
checks continue to evaluate the original system.

After a restart, only two products are needed locally because the
true residual was just tested. On other steps the vector update
accumulates the next three products directly. This removes a separate
read of r, u and w per ordinary step. When repeating the
last observed residual ratio would put the next residual at or
below tolerance, the overlapping solver waits for the new reduction before launching
the next preconditioner application. This is a scheduling heuristic.
The stopping tolerance and positive-curvature requirements are unchanged.
A two-eigenvalue test takes two steps and three preconditioner calls
with and without overlap. The first step leaves a residual near 4e-8.
With unconditional overlap a fourth preconditioner result is discarded.

### Poisson comparison

These timings reuse an AMG hierarchy and separate workspaces for the
two implementations in the same executable. Each arm has two warm-up
solves and twelve measured solves per launch for each row target.
The solver order alternates ABBA and BAAB. PMPI counts blocking
and nonblocking allreduces within the solve, excluding setup, the
outer timing reduction and the external residual. Single-rank solves
skip the two previously unconditional startup reductions. The nonblocking
count did not change. All pairs matched in iteration count. Timings
are medians in milliseconds. Peak wall time over ranks was recorded
per solve.

The scheduling decision uses only established global values. For
squared residuals h and g on two successive steps, it checks
g / h <= target / g. This avoids squaring g and keeps overlap
when the convergence rate is too slow. The ensuing reduction still
determines whether to recompute the residual. A prediction cannot
terminate CG.

#### 128 by 128

| Ranks | Target rows | Steps | Max true residual | Blocking old / new | Nonblocking both | Solve ms old / new | Change |
|---|---|---|---|---|---|---|---|
| 1 | 0 | 16 | 3.406e-09 | 2 / 0 | 0 | 5.984 / 5.845 | -2.3% |
| 1 | 2000 | 16 | 3.406e-09 | 2 / 0 | 0 | 6.686 / 6.315 | -5.6% |
| 2 | 0 | 16 | 4.010e-09 | 4 / 3 | 17 | 7.644 / 7.328 | -4.1% |
| 2 | 2000 | 16 | 4.010e-09 | 4 / 3 | 17 | 7.583 / 7.263 | -4.2% |
| 4 | 0 | 16 | 3.984e-09 | 4 / 3 | 17 | 5.219 / 4.930 | -5.5% |
| 4 | 2000 | 17 | 2.942e-09 | 4 / 3 | 18 | 4.590 / 4.348 | -5.3% |
| 8 | 0 | 16 | 4.721e-09 | 4 / 3 | 17 | 4.205 / 3.912 | -7.0% |
| 8 | 2000 | 17 | 3.125e-09 | 4 / 3 | 18 | 3.540 / 3.314 | -6.4% |

#### 256 by 256

| Ranks | Target rows | Steps | Max true residual | Blocking old / new | Nonblocking both | Solve ms old / new | Change |
|---|---|---|---|---|---|---|---|
| 1 | 0 | 18 | 5.598e-09 | 2 / 0 | 0 | 56.553 / 56.577 | +0.0% |
| 1 | 2000 | 18 | 5.598e-09 | 2 / 0 | 0 | 48.010 / 49.979 | +4.1% |
| 2 | 0 | 19 | 6.840e-09 | 4 / 3 | 20 | 36.253 / 34.319 | -5.3% |
| 2 | 2000 | 19 | 6.840e-09 | 4 / 3 | 20 | 34.377 / 32.237 | -6.2% |
| 4 | 0 | 19 | 5.362e-09 | 4 / 3 | 20 | 16.302 / 16.143 | -1.0% |
| 4 | 2000 | 19 | 5.362e-09 | 4 / 3 | 20 | 16.847 / 16.570 | -1.6% |
| 8 | 0 | 18 | 9.667e-09 | 4 / 3 | 19 | 20.235 / 18.727 | -7.5% |
| 8 | 2000 | 19 | 6.310e-09 | 4 / 3 | 20 | 18.973 / 19.363 | +2.1% |


#### Repeated 256 by 256 cases

The first pass showed increases on one rank and at eight ranks with
target 2000. Both layouts were repeated at these rank counts.

| Ranks | Target rows | Steps | Max true residual | Blocking old / new | Nonblocking both | Solve ms old / new | Change |
|---|---|---|---|---|---|---|---|
| 1 | 0 | 18 | 5.598e-09 | 2 / 0 | 0 | 46.714 / 48.440 | +3.7% |
| 1 | 2000 | 18 | 5.598e-09 | 2 / 0 | 0 | 43.898 / 44.385 | +1.1% |
| 8 | 0 | 18 | 9.667e-09 | 4 / 3 | 19 | 21.917 / 21.046 | -4.0% |
| 8 | 2000 | 19 | 6.310e-09 | 4 / 3 | 20 | 12.445 / 11.665 | -6.3% |

### Pressure cases

All tests below compare the same pipelined CG recurrence before and
after the change. The reference is the f08c979 header with a different
type name, compiled into the same executable. The pressure driver uses
one pinned OpenMP worker per rank on one shared host, GCC -O2 -DNDEBUG
-std=c++17 -fopenmp and the pressure repartition policy. The exact
solution is 1 + sin(0.013 i), initial x is zero and the cap is 300.
The independent residual must be at most 1e-8.

With local spd_ilu0 on cfd2 at four ranks, the reference exited on
nonpositive curvature. An instrumented comparison showed that after
four steps both solvers had a negative preconditioned residual
product of -0.394195. Recomputing the residual and restarting gave
the same product, while (A u, u) was 5.84281. This violates the SPD
requirement on the preconditioner for that residual. We keep this
failure separate and do not disable the positivity test. Only for
that row, both arms used distributed_spd_ilu0 with the full probe.
A failure has no speed ratio.

The first prototype fused validation and the dot-product pass.
Waiting before applying the preconditioner whenever the relative
residual was within eight times tolerance was then tested. That
second prototype took 1.1717 vs 1.1388 s on cfd2 at eight ranks
(24 samples per arm). The corresponding solve-only comparison with
a shared preconditioner was 1.4065 vs 1.3124 s (eight per arm).
These exploratory runs motivated the ratio check above. They are
excluded from the following measurements of the revised solver.

In an instrumented replay of the revised recurrence, the fixed
threshold would have delayed the preconditioner on 10, 13 and 12
steps for cfd1 at 2, 4 and 8 ranks, respectively. The counts at
eight ranks for cfd2 and parabolic_fem were 64 and one. The ratio
prediction chose just one wait in each case. Each was a terminal
step. These counts describe scheduling, not a decomposition of the
observed wall times.

#### Total times

The pressure driver used the same manufactured load, row ordering,
hierarchy parameters and true-residual check as mpi_pressure_modes.
Both arms used a new AMG object and workspace for each timed solve.
Times use maximum rank elapsed seconds including partitioning, setup
and solution, excluding input, RHS construction and the independent
residual check. We ran eight solves per case with CPUs in ascending
order starting at zero and eight with CPUs in descending order from
eight. Each group of eight used ABBA then BAAB, where A is f08c979.
For the five cases with higher pooled medians we ran sixteen more
solves per case on CPUs in descending order from three. The table
retains both initial and additional samples. Peak steal is the
maximum virtual CPU steal observed during any launch for the case.
The left and right values give the reference and revised solver.

| Matrix | Ranks | Samples/arm | Off-rank entries | Steps | Worst true residual | Setup s | Total s | Change | Peak steal |
|---|---:|---:|---:|---|---|---|---|---:|---:|
| cfd1 | 1 | 16 | 0 | 76 / 76 | 7.862e-09 / 7.862e-09 | 0.3066 / 0.3090 | 1.4507 / 1.4943 | +3.0% | 19.1% |
| cfd1 | 2 | 8 | 42736 | 83 / 83 | 9.463e-09 / 9.463e-09 | 0.1999 / 0.2038 | 0.9326 / 0.9116 | -2.2% | 4.0% |
| cfd1 | 4 | 16 | 90804 | 92 / 92 | 9.826e-09 / 9.826e-09 | 0.1769 / 0.1781 | 0.7231 / 0.7284 | +0.7% | 5.5% |
| cfd1 | 8 | 8 | 195610 | 94 / 94 | 9.313e-09 / 9.313e-09 | 0.1334 / 0.1180 | 0.4619 / 0.4117 | -10.9% | 10.1% |
| cfd2 | 1 | 16 | 0 | 182 / 182 | 9.951e-09 / 9.951e-09 | 0.5099 / 0.5108 | 4.6953 / 4.5799 | -2.5% | 17.0% |
| cfd2 | 2 | 16 | 21582 | 141 / 141 | 9.882e-09 / 9.882e-09 | 0.3030 / 0.3055 | 2.1197 / 2.1809 | +2.9% | 3.9% |
| cfd2 | 4 | 8 | 72156 | 186 / 186 | 9.888e-09 / 9.888e-09 | 0.2691 / 0.2631 | 2.0734 / 2.0551 | -0.9% | 2.4% |
| cfd2 | 8 | 8 | 155394 | 198 / 198 | 9.876e-09 / 9.876e-09 | 0.1634 / 0.1443 | 1.3744 / 1.3247 | -3.6% | 6.8% |
| parabolic_fem | 1 | 16 | 0 | 14 / 14 | 3.043e-09 / 3.043e-09 | 0.7594 / 0.7797 | 1.5061 / 1.4614 | -3.0% | 14.1% |
| parabolic_fem | 2 | 8 | 2050 | 10 / 10 | 5.178e-09 / 5.178e-09 | 0.3859 / 0.3584 | 0.7223 / 0.6721 | -7.0% | 4.9% |
| parabolic_fem | 4 | 8 | 6152 | 11 / 11 | 5.415e-09 / 5.415e-09 | 0.2211 / 0.2401 | 0.4576 / 0.4518 | -1.3% | 3.8% |
| parabolic_fem | 8 | 8 | 13156 | 11 / 11 | 7.464e-09 / 7.464e-09 | 0.1787 / 0.1792 | 0.3155 / 0.2965 | -6.0% | 9.4% |

#### Solve-only comparison

A separate run reused the same hierarchy for both solvers and kept
one workspace per solver. One warm-up solve per arm preceded sixteen
timed solves. We ran a second placement for the three cases with
higher initial medians. This includes cfd2 at eight ranks, where
the first placement gave 1.0845 vs 1.2210 s. For this case the
median of the ratios of four-solve block totals across placements
was 1.037 despite a lower pooled solve median. We cannot establish
a uniform timing advantage from these measurements.

| Matrix | Ranks | Samples/arm | Steps | Worst true residual | Solve s | Change | Peak steal |
|---|---:|---:|---|---|---|---:|---:|
| cfd1 | 2 | 8 | 83 / 83 | 9.463e-09 / 9.463e-09 | 0.7093 / 0.6951 | -2.0% | 3.0% |
| cfd1 | 4 | 16 | 92 / 92 | 9.826e-09 / 9.826e-09 | 0.5536 / 0.5421 | -2.1% | 4.2% |
| cfd1 | 8 | 16 | 94 / 94 | 9.313e-09 / 9.313e-09 | 0.3475 / 0.3262 | -6.1% | 8.0% |
| cfd2 | 2 | 8 | 141 / 141 | 9.882e-09 / 9.882e-09 | 1.8211 / 1.7957 | -1.4% | 4.1% |
| cfd2 | 4 | 8 | 186 / 186 | 9.888e-09 / 9.888e-09 | 1.8520 / 1.8180 | -1.8% | 5.1% |
| cfd2 | 8 | 16 | 198 / 198 | 9.876e-09 / 9.876e-09 | 1.3522 / 1.2895 | -4.6% | 5.5% |
| parabolic_fem | 8 | 8 | 11 / 11 | 7.464e-09 / 7.464e-09 | 0.2073 / 0.1827 | -11.9% | 3.2% |

#### Further checks on small rank counts

After the first 272 one-shot solves, three cases still had higher
medians. We added 16 trials per arm over CPU groups starting at 1
and 5. This brought cfd1 on one rank from +3.0% to -1.9%, while
cfd1 at four ranks and cfd2 at two ranks were still 1.5% and 1.9%
higher. For a final independent check we rotated the case order on
three other placements, starting with CPUs (0,4,1,5), (6,2,7,3)
and (4,8,0,2), using the required prefix. Each used one ABBA and one
BAAB block. This last check alone gave the following results.

| Matrix | Ranks | Samples/arm | Off-rank entries | Steps | Worst true residual | Setup s | Total s | Change | Peak steal |
|---|---:|---:|---:|---|---|---|---|---:|---:|
| cfd1 | 1 | 12 | 0 | 76 / 76 | 7.862e-09 / 7.862e-09 | 0.2971 / 0.2900 | 1.3683 / 1.3386 | -2.2% | 15.5% |
| cfd1 | 4 | 12 | 90804 | 92 / 92 | 9.826e-09 / 9.826e-09 | 0.1770 / 0.1803 | 0.7419 / 0.7101 | -4.3% | 3.0% |
| cfd2 | 2 | 12 | 21582 | 141 / 141 | 9.882e-09 / 9.882e-09 | 0.3066 / 0.3094 | 2.2020 / 2.1422 | -2.7% | 2.7% |

Pooling all one-shot results for these three layouts gives the following medians.

| Matrix | Ranks | Samples/arm | Off-rank entries | Steps | Worst true residual | Setup s | Total s | Change | Peak steal |
|---|---:|---:|---:|---|---|---|---|---:|---:|
| cfd1 | 1 | 44 | 0 | 76 / 76 | 7.862e-09 / 7.862e-09 | 0.2927 / 0.2912 | 1.4018 / 1.3471 | -3.9% | 19.1% |
| cfd1 | 4 | 44 | 90804 | 92 / 92 | 9.826e-09 / 9.826e-09 | 0.1762 / 0.1773 | 0.7217 / 0.7197 | -0.3% | 5.5% |
| cfd2 | 2 | 44 | 21582 | 141 / 141 | 9.882e-09 / 9.882e-09 | 0.3044 / 0.3090 | 2.1399 / 2.1437 | +0.2% | 4.5% |

These 440 one-shot and 160 solve-only observations all passed 1e-8
and matched the baseline iterations and displayed true residuals
within each pair. The negative-curvature runs mentioned above are
outside these totals. These are single-host comparisons and cannot
establish network scaling or rule out smaller timing regressions.

The unit test ran at 1, 2, 3, 4, 8 and 9 ranks with one thread,
and at 2x2, 4x2 and 2x4 ranks by threads. It covers a guess supplied
on just one owner, an iteration cap of zero, forced residual
replacement, blocking and overlapping modes, nonfinite input, an
invalid size on one rank, extreme scaling and the terminal call count.

#### Rejected tiled update

A separate implementation updated p, s, x and r, then q, z, u
and w, then the local products in blocks of 1024 rows. A stand-alone
update benchmark aligned all arrays to the same offset in 4096-byte
pages. On 17664 and 61720 rows, per-update medians fell from 249.26
to 86.36 and 847.59 to 274.00 microseconds. Offsetting each successive
array by another 320 bytes changed the corresponding comparisons to
70.91 vs 73.80 and 254.79 vs 254.16 microseconds. The numerical
checksums agreed within each comparison. The benefit depended on the
layout. In the actual eight-rank cfd2 solve-only test the tiled median
increased by 31.3%. The tiled implementation was rejected.

### Interpretation

Using every one-shot observation, the eight-rank medians decreased
by 10.9%, 3.6% and 6.0% on cfd1, cfd2 and parabolic_fem. No speed
claim is made for cfd1 at four ranks or cfd2 at two ranks. The
pooled median changes were -0.3% and +0.2%, respectively. For these
two cases the median of the candidate/reference ratios of the 22
four-run block totals was 1.007 and 0.993, respectively. Even the
direction of such small effects depends on the estimator. The one-rank
256 grid also showed slower timings. These changes are confined to the
optional pipelined solver. The standard CG wrapper is unchanged.
