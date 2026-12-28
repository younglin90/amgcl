# Sampling AMG hierarchies for repeated pressure solves

The opt-in `amgcl/solver/pressure_tuner.hpp` interface takes a full scalar
SPD matrix in builtin double CSR format and a representative nonzero
right-hand side. Use it only when repeated solves can justify the initial
cost of building and running several hierarchies. The selected hierarchy
is held for further solves on the same matrix. Do not call the same
instance concurrently.

    using tuner = amgcl::solver::pressure_tuner;
    tuner::options p;
    p.rhs_count = 10;
    tuner T(A, pilot_rhs, p);
    double rel = T.solve(b, x);

All trials use FP64 FGMRES, including for nonlinear K-cycles. The five
SPAI0 candidates include a standard V-cycle, a sparse
V-cycle, a sparse V-cycle with two symmetric sweeps and an inexact
coarse solve, a cost-limited W-cycle and a Krylov cycle. Two additional
candidates use damped ILU(0) with spectral estimation. The last doubles
pre- and post-smoothing on levels with fewer than half the original
nonzeros. The caller may replace this list. A change to the sweep count and the coarse solver in the same
trial cannot isolate the effect of either parameter.

For each transfer, interpolation coefficients smaller than the chosen
fraction of their row maximum are lumped onto the largest entry.
Recompute R as the transpose of P and form the Galerkin operator from
these transfers. Preserve P applied to a constant and retain the original
transfer if the dropped one cancels a row anchor or leaves a coarse
column without support. This does not certify full rank. No explicit
near-nullspace bases or block systems are supported with dropping.

The tuner records total P and R nonzeros, removed P entries, levels and
operator complexity, the sum of A nonzeros across levels divided by fine
nonzeros. The complexity ceiling rejects completed hierarchies before
solving. It is not a peak memory limit. Timings exclude the common outer
solver allocation and independent residual check from the ranking,
using setup seconds plus projected RHS count times solve seconds.
Only candidates meeting the true residual target are eligible.
`T.calibration` includes the entire search and all rejected candidates.
A single pilot timing is noisy. Check the recorded `T.trials` before
attributing any change to a parameter. Future solves are independently
verified and throw before replacing the output on failure.

The solver reserves one restart for residual correction on subsequent
right-hand sides when the iteration budget allows. The correction uses
a freshly formed residual, a separate workspace and the remaining budget.
The relative tolerance and final verification use the original system.

## Small validation of the first five candidates

Built `tests/test_pressure_tuner.cpp` with GCC 14.2, C++17, -O2 -DNDEBUG
-fopenmp. Nine runs used one OpenMP thread pinned to CPU 6, a 32 by 32
Dirichlet grid, three AMG levels, FP64 tolerance 1e-8 and a projected
10 right-hand sides. Each candidate was sampled once per run in a fixed
order. The table gives the median of each setup plus pilot solve in ms.
The untuned V-cycle uses the same coarsening path with dropping disabled.

| Cycle | Sweeps | Coarse | Drop | P+R nnz | Operator complexity | Iterations | True relative residual | Median ms |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| V | 1 | direct | 0 | 5840 | 1.32372 | 11 | 5.65e-9 | 1.126 |
| V | 1 | direct | 0.25 | 5548 | 1.31811 | 11 | 9.72e-9 | 0.729 |
| V | 2 | smoother | 0.25 | 5548 | 1.31811 | 10 | 2.78e-9 | 0.992 |
| limited W | 1 | direct | 0.25 | 5548 | 1.31811 | 10 | 3.88e-9 | 0.598 |
| K | 1 | direct | 0.25 | 5548 | 1.31811 | 11 | 4.89e-9 | 0.687 |

Median total calibration was 6.127 ms. The selected candidate varied
across runs. All 45 candidate solves met tolerance. The worst independently
checked relative residual on the second RHS was 6.02e-9 or less. The test
also checks row sums, R = P transpose, zero RHS and rejection at an
infeasible complexity ceiling. These short, order-sensitive runs demonstrate
functionality only.

## Large pressure trials

The original five SPAI0 choices failed to produce an eligible hierarchy
for cfd1 and cfd2. The ILU trials with 350 iterations and a restart of 30
converged on both pilot vectors, but the all-ones RHS failed verification
on cfd2. No output from that failure was accepted.

The pressure_tune target compares two ILU V-cycles, both with coarse
threshold 500, restart 50, maximum 600 iterations and tolerance 1e-8.
The two differ only in the extra coarse sweeps. The pilot is A times
1 + sin(0.013 i). A second solve uses a vector of ones as RHS. The
selection cost assumes ten RHS. Calibration includes both pilot solves.
These single observations on a contended host do not demonstrate a
speedup over a one-shot pressure solve.

| Matrix | Iterations uniform / extra | Pilot residual uniform / extra | Calibration s | Selected | Second true residual |
|---|---:|---:|---:|---|---:|
| cfd1 | 87 / 87 | 9.71e-9 / 8.18e-9 | 15.57 | uniform | 8.94e-9 |
| cfd2 | 149 / 146 | 9.64e-9 / 9.92e-9 | 30.02 | extra | 9.98e-9 |
| parabolic_fem | 13 / 12 | 5.05e-9 / 7.54e-9 | 10.53 | extra | 4.59e-9 |

The chosen hierarchy can vary with timing. The changed restart, budget
and correction policy were tested together. Their individual contributions
to convergence have not been isolated.

## Reproducing the ILU-only comparison

    OMP_NUM_THREADS=1 ./pressure_tune cfd1.mtx

Build the optional pressure_tune test target. Each candidate line gives
cycle, sweeps, direct coarse flag, extra coarse flag, drop fraction, levels,
transfer entries, entries dropped from P, complexity, iterations, residual,
setup seconds, solve seconds and any rejection. The last line includes
calibration, the second residual and elapsed seconds including checking.
A second build against 078b37c plus the tuner headers recorded 18.637 s
for cfd1, 39.524 s for cfd2 and 7.004 s for parabolic_fem including both
pilots and the new RHS. It selected the same candidates as the first run.

Each ILU choice was then forced independently on all three matrices to
test both outcomes of a noisy choice. All six checks passed. Total includes
one build, one pilot, the all-ones solve and external verification.

| Matrix | Second residual uniform / extra | Total seconds uniform / extra |
|---|---:|---:|
| cfd1 | 8.94e-9 / 8.85e-9 | 8.66 / 7.89 |
| cfd2 | 9.83e-9 / 9.98e-9 | 41.73 / 37.70 |
| parabolic_fem | 4.51e-9 / 4.59e-9 | 5.51 / 7.83 |

## Reusing adjacent smoothing trials

Set `o.reuse_smoothing_trials = true` to share an AMG hierarchy
between consecutive choices with equal cycle type, coarse threshold,
direct solver flag, drop fraction and smoother type. The default is
false. The pre- and post-sweep counts and the extra coarse sweep
flag can vary. These settings are fixed during each FGMRES solve and
restored to the winning configuration before solving a new RHS.

The first candidate in each group pays setup once. The standalone
score of a reused candidate includes that same setup time so that a
later choice has no artificial cost advantage. Check `trial.reused`
before summing individual times, or use `calibration` to measure
overall tuning cost. An over-budget group reuses its rejection with
zero extra setup and solve times. FGMRES workspace allocation waits
for the first eligible hierarchy. This reduces the cost of rejected
searches, but does not cap the memory for building the first hierarchy.

### Complexity ceiling

GCC -O2 -DNDEBUG -fopenmp with the 8891eb8 and experimental headers.
The same two ILU choices, all-ones pilot and maximum complexity of
1.0 forced both trials to exceed the ceiling. Each row reports ABBA
medians from two runs per build. Times end at the expected exception.
Peak RSS includes input storage. No pilot solve ran in this test.

| Matrix | Threads | Rejection s before / reuse | Change | Peak MiB before / reuse | Change |
|---|---:|---:|---:|---:|---:|
| cfd1 | 1 | 0.6008 / 0.3308 | -44.9% | 220.1 / 163.9 | -25.5% |
| cfd2 | 1 | 1.1488 / 0.4715 | -59.0% | 366.5 / 269.7 | -26.4% |
| parabolic_fem | 1 | 2.5462 / 0.8956 | -64.8% | 791.1 / 380.1 | -52.0% |
| cfd1 | 4 | 0.6829 / 0.3059 | -55.2% | 222.7 / 164.9 | -25.9% |
| cfd2 | 4 | 1.1719 / 0.5210 | -55.5% | 371.6 / 272.2 | -26.8% |
| parabolic_fem | 4 | 1.2605 / 0.4826 | -61.7% | 796.4 / 381.8 | -52.1% |

The 32 by 32 unit test accepted an equal ceiling, recorded the repeated
rejection, rebuilt on a transfer change, and matched the independent
solutions for the selected sweep policy. Both the serial no-Boost
build and the Boost OpenMP build with 1, 2, 4 and 8 threads passed.

### Feasible searches

Build tests/pressure_tune.cpp with GCC -O2 -DNDEBUG -fopenmp
-DAMGCL_NO_BOOST -std=c++17, use the matrix path alone at 8891eb8
and append --reuse for the shared version. A complete launch includes
two pilot solves and the all-ones second solve. Times exclude matrix
input and common RHS construction. Each group ran ABBA and BAAB
on different pinned CPU sets with passive waiting. Cases with less
than 1% reduction in median total after four samples per build ran
another ABBA and BAAB. All observations were retained. The last
column counts launches with peak CPU steal of at most 5%.

| Matrix | Threads | Runs per build | Pilot steps uniform / extra | Calibration s before / reuse | Total s before / reuse | Change | Worst second residual | Low steal |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| cfd1 | 1 | 4 | 87 / 87 | 3.5618 / 3.2138 | 5.8756 / 5.4342 | -7.5% | 8.93568e-09 | 0/8 |
| cfd2 | 1 | 4 | 149 / 146 | 8.4294 / 7.9050 | 20.9242 / 20.3967 | -2.5% | 9.97638e-09 | 0/8 |
| parabolic_fem | 1 | 8 | 13 / 12 | 3.4462 / 2.3863 | 4.0842 / 3.0915 | -24.3% | 4.58578e-09 | 0/16 |
| cfd1 | 4 | 4 | 87 / 87 | 2.7108 / 2.4359 | 4.4535 / 4.2949 | -3.6% | 8.93555e-09 | 2/8 |
| cfd2 | 4 | 8 | 149 / 146 | 6.4624 / 6.1705 | 15.8547 / 16.1292 | +1.7% | 9.97638e-09 | 2/16 |
| parabolic_fem | 4 | 4 | 13 / 12 | 1.6424 / 1.0906 | 1.9884 / 1.4422 | -27.5% | 4.58581e-09 | 4/8 |

The four-thread cfd2 slowdown came after calibration. Across the
separate executables the median post-calibration time increased
from 9.44 to 9.97 s, with peak steal medians of 5.5% and 7.5%.
For a control we ran the same new executable on CPUs 0–3 with and
without --reuse in ABBA BAAB order. Median calibration fell from
6.6303 to 5.8599 s. The median remainder rose from 9.8012 to
10.0328 s. Median total fell from 16.8633 to 15.8927 s (-5.8%).
All four independent builds of the hierarchy selected uniform
smoothing. Three of four reuse runs selected extra smoothing.
Both pilot iteration counts remained 149 and 146, and the worst
second residual was 9.97638e-9.
The timings do not isolate
the effect of host interference from that of selection. Reuse
is optional. The measured calibration saving does not guarantee
a faster solve for a new RHS.

## Sharing cycle setup

Cycle reuse is disabled by default.
Use `reuse_cycle_trials` to share setup among consecutive candidates
with the same ILU flag, transfer drop, coarse size threshold and direct
solver choice. This also enables smoothing reuse. Build the level mask
for the strongest cycle in each group and allocate K workspace only
if requested. A V pilot still uses one visit. The winning cycle and
smoothing settings are restored before the next RHS. K workspace can
remain allocated even when another cycle wins. All pilots in the group
are charged the same measured group setup in the score.

### Matched FP64 pressure searches

Starting at 841efcc, build tests/pressure_tune.cpp with GCC, C++17,
-O2 -DNDEBUG -fopenmp -DAMGCL_NO_BOOST. Use the matrix path followed
by the indicated option. Each comparison ran A B B A on pinned CPUs
with passive OpenMP waiting. Seconds are means of the two runs per
mode. Total starts before constructing the tuner and includes calibration,
pilot checks, reporting and a second solve with a fresh all-ones RHS
and an independent residual check. File input and construction of
the pilot RHS A times (1 + sin(0.013 i)) are outside the timer.
The score uses ten projected solves, not ten actual solves. All
pilots use restarted FGMRES(50), 600 steps maximum and a relative
residual limit of 1e-8, with damped ILU, one sweep and no dropping.

The comparison used the same executable for both modes. Unit tests
exercised direct and relaxed coarse solves, cycle transitions and the
selected hierarchy against a fresh solve on another RHS. Tests ran
in serial and with 1, 2, 4 and 8 OpenMP threads, both with and without
Boost for OpenMP.

### Cycle pilots

Compare `--cycles` with `--shared-cycles` at threshold 500.
Winner digits follow launch order, with 0 for V, 1 for limited W
and 2 for K. Pilot steps matched by cycle. The winning cycle can
change with measured solve cost.

| Matrix | Threads | Steps V / W / K | Calibration s A / B | Total s A / B | Worst second residual | Winners |
|---|---:|---:|---:|---:|---:|---|
| cfd1 | 1 | 87 / 86 / 86 | 12.3660 / 12.7981 | 18.9220 / 18.6966 | 8.93568e-09 | 0022 |
| cfd2 | 1 | 149 / 145 / 147 | 27.7311 / 27.7024 | 59.5554 / 56.5624 | 9.82694e-09 | 2021 |
| parabolic_fem | 1 | 13 / 10 / 10 | 14.8252 / 9.6773 | 16.3879 / 11.5059 | 9.65867e-09 | 2221 |
| cfd1 | 4 | 87 / 86 / 86 | 36.2367 / 26.1552 | 50.1797 / 38.0867 | 8.93555e-09 | 0202 |
| cfd2 | 4 | 149 / 145 / 147 | 73.9542 / 59.2252 | 138.2390 / 127.3345 | 9.82698e-09 | 1201 |
| parabolic_fem | 4 | 13 / 10 / 10 | 16.0819 / 10.9010 | 18.5911 / 13.0289 | 6.62437e-09 | 2220 |

Across 24 launches, 72 pilot solves and 24 follow-up solves met
the true residual target. Total means decreased in all six comparisons.
On one-thread cfd1, calibration increased 3.5% and the total difference
was only 1.2%. The reduction in setup count from three to one is
deterministic. The timing differences include shared-host interference
and changes in which cycle won. They do not establish a faster individual
cycle or a general speedup on future right-hand sides.

## Skipping equivalent coarse solver thresholds

The option is disabled by default.
Use `deduplicate_thresholds` to avoid consecutive pilot solves that
differ only in coarse size threshold. For terminal size L and minimum
finer size U, every threshold in [L,U) stops at the same level. With
a single level use the input size for L and no upper bound. A rejected
trial or hierarchy that stopped above its threshold cannot justify a
skip. A duplicate keeps the earlier measured statistics and score,
sets `duplicate` and `reused`, and cannot displace the original on
a tie. Its times are copied values. Use calibration for wall time.
A new cycle group after a skip starts with fresh workspace.

The same FP64 search protocol and ABBA order as above were used
in a separate build for this option. The integrated unit tests cover
both interval endpoints, changes in six other candidate properties,
a chain of single-level skips, and a K pilot after a skipped V.
They passed with 1, 2, 4 and 8 OpenMP threads with and without Boost,
and in serial without Boost.

### Coarse threshold pilots

Compare `--thresholds` with `--unique-thresholds` for direct V
pilots at 500 and 512. Each B launch skipped the second pilot.
Both direct configurations had matching iteration counts in A.

| Matrix | Threads | L / U | Steps | Calibration s A / B | Total s A / B | Worst second residual |
|---|---:|---:|---:|---:|---:|---:|
| cfd1 | 1 | 238 / 2972 | 87 | 12.4213 / 6.0464 | 20.9336 / 15.0785 | 8.93568e-09 |
| cfd2 | 1 | 492 / 5072 | 149 | 22.4082 / 11.7921 | 60.1436 / 45.5186 | 9.82694e-09 |
| parabolic_fem | 1 | 281 / 4193 | 13 | 11.3335 / 6.8960 | 14.0790 / 9.6226 | 4.51349e-09 |
| cfd1 | 4 | 238 / 2972 | 87 | 14.1228 / 5.6583 | 21.4951 / 18.2360 | 8.93555e-09 |
| cfd2 | 4 | 492 / 5072 | 149 | 24.9421 / 14.4165 | 58.0356 / 46.1895 | 9.82698e-09 |
| parabolic_fem | 4 | 281 / 4193 | 13 | 10.4844 / 5.5266 | 13.0888 / 8.6245 | 4.51346e-09 |

The one-thread comparison below adds a third V candidate with a
smoother at 512. Use `--coarse-solvers` and `--unique-solvers`.
Only the second direct candidate can be skipped. The last candidate
is solved independently in both modes. Winners 0 and 1 denote direct
and 2 denotes the smoother.

| Matrix | Steps by candidate | First setup s A / B | Calibration s A / B | Total s A / B | Worst second residual | Winners |
|---|---:|---:|---:|---:|---:|---|
| parabolic_fem | 13 / 13 / 18 | 1.7575 / 1.6563 | 12.2608 / 8.1834 | 14.4541 / 10.7785 | 4.51349e-09 | 0001 |
| cfd1 | 87 / 87 / 87 | 0.8046 / 0.8391 | 17.6810 / 13.2518 | 26.5497 / 20.5284 | 9.01332e-09 | 2000 |
| cfd2 | 149 / 149 / 149 | 2.0191 / 1.8990 | 48.9317 / 35.9119 | 99.9069 / 88.3332 | 9.82694e-09 | 1022 |

The threshold-only tests executed 60 solves, and the searches with
a third candidate executed 42. Copied scores are excluded from those
counts. All 102 solves passed. Mean total fell by 15.2–34.1% across
the six threshold-only cases and by 11.6–25.4% with a third candidate.
These savings require redundant thresholds. The measured costs of
distinct direct and smoother solves can change the winner, as seen
on one-thread cfd2. There is no automatic change to the coarse solver
outside the explicitly configured search.

## K-cycle correction tolerance experiment (withheld)

A local trial varied `choice::correction_tolerance` in [0,1] to change the relative
coarse residual threshold for skipping the second K correction.
The default remains 0.25. This is independent of the outer FGMRES
residual requirement. Other cycle kinds ignore the threshold.
A change in correction accuracy must run a new pilot even when
the coarse size threshold is equivalent. The shared path reused the K workspace and restored the selected
accuracy for the next RHS. This extra parameter and the switches
below are only in the experimental driver.

The comparison uses the FP64 pressure protocol above with
`--corrections` and `--shared-corrections` in ABBA order, one
thread. Both modes use K at threshold 500. Winner indices 0, 1
and 2 indicate tolerances 0, 0.25 and 0.75 respectively. The
control builds each hierarchy independently for the same search.
This measures the cost of exploring three settings, not the cost
of a single solve with a fixed parameter.

| Matrix | Threads | Steps 0 / 0.25 / 0.75 | Calibration s A / B | Total s A / B | Worst second residual | Winners |
|---|---:|---:|---:|---:|---:|---|
| cfd1 | 1 | 85 / 86 / 86 | 16.4510 / 13.3978 | 23.6251 / 22.3687 | 8.11178e-09 | 1211 |
| cfd2 | 1 | 144 / 147 / 147 | 40.7416 / 41.4732 | 81.6220 / 79.7770 | 9.81438e-09 | 2102 |
| parabolic_fem | 1 | 9 / 10 / 12 | 10.0633 / 5.7335 | 11.2333 / 7.0881 | 6.62442e-09 | 1001 |

For each tolerance, steps matched between modes. All 36 pilots
and 12 follow-up solves met the true residual target. Serial and
OpenMP (1/2/4/8 threads with and without Boost) unit tests checked
the two endpoint settings, rejected negative tolerance and compared
a second RHS using the selected setting against a fresh hierarchy.
The time of the first accepted pilot alone does not predict the
winning setting or the total cost of calibration.

On cfd2 the first ABBA calibration rose despite a lower total.
A second BAAB block on another pinned CPU gave 33.1043 / 28.8391 s
calibration and 66.4471 / 68.9002 s total. Combining both blocks
gave mean calibration 36.9230 / 35.1561 s and mean total
74.0346 / 74.3386 s. Median total was 70.8126 / 70.3560 s.
All 16 additional solves passed, with unchanged pilot iteration
counts. The mean increase occurred after calibration. The two modes
chose different corrections and the host was shared. The evidence
does not distinguish these effects. The option was withheld.

## Scalar interpolation filtering at one percent

The initial attempt built the transpose after filtering and used a
row minimum to detect unchanged transfers. The comparator used the
original pressure transfer at the same relative threshold 0.01.
In the one-thread ABBA test on CPU 8 the trial lost total time on
both cfd1 and cfd2 and was withheld. The host was heavily shared.
On cfd2 the time after calibration grew by far more than setup,
so these observations do not isolate the cause of that slowdown.

| Matrix | Steps | Setup s A / B | Calibration s A / B | Total s A / B | Worst second residual | Winners |
|---|---:|---:|---:|---:|---:|---|
| parabolic_fem | 13 | 4.1747 / 3.7082 | 8.9751 / 8.1794 | 13.1904 / 12.1046 | 4.51349e-09 | 0000 |
| cfd1 | 87 | 1.4998 / 1.8561 | 12.6523 / 12.5573 | 29.8551 / 32.1621 | 9.33596e-09 | 0000 |
| cfd2 | 149 | 4.2230 / 8.7005 | 39.0953 / 67.2004 | 146.5565 / 230.7510 | 9.83277e-09 | 0000 |

The revised filter finds the largest entry and counts retained entries
in the same parallel row loop. It keeps a threshold per row to avoid
searching for the largest coefficient again while copying. Only the row
pointers are allocated for the filtered CSR when nothing is dropped.
Column coverage and cancellation checks still protect the original
interpolation. The transpose is built once from the final transfer.

### First transfer only

The isolated test generated first-level transfers six times per process
on CPU 3 with one thread, fresh coarsening and spectral estimation each
time. The first invocation was excluded for each launch. Columns show
medians over ten observations per mode in ABBA order. P and R nonzero
counts and weighted value checksums matched. CPU seconds are process
time. First-level removal counts exclude coarser levels.

| Matrix | Removed P entries | CPU s A / B | Elapsed s A / B |
|---|---:|---:|---:|
| cfd1 | 15451 | 0.15470 / 0.14684 | 0.15471 / 0.14695 |
| cfd2 | 34385 | 0.19774 / 0.17219 | 0.19774 / 0.17219 |
| parabolic_fem | 0 | 0.23278 / 0.21374 | 0.23293 / 0.21394 |

### Two complete solves per launch

The revised comparison used CPU 3 and the same FP64 pilot, ILU, V-cycle,
coarse size 500, all-ones second load and ABBA means as the cycle
experiments. Build tests/pressure_tune.cpp with the old and new headers
and pass `--drop-1pct`. For the original measurement the equivalent
one-candidate driver set the drop parameter directly. Only the filter
changed between modes. Input and pilot RHS generation are excluded.

| Matrix | Steps | Setup s A / B | Calibration s A / B | Total s A / B | Worst second residual | Winners |
|---|---:|---:|---:|---:|---:|---|
| parabolic_fem | 13 | 1.4771 / 0.9533 | 3.5168 / 2.4431 | 4.7530 / 3.6026 | 4.51349e-09 | 0000 |
| cfd1 | 87 | 0.7260 / 0.5494 | 5.2023 / 4.0526 | 11.3045 / 9.1864 | 9.33596e-09 | 0000 |
| cfd2 | 149 | 1.9930 / 2.0144 | 14.5859 / 14.9994 | 63.9704 / 57.8516 | 9.83277e-09 | 0000 |

Both trials matched their controls for pilot steps, removed entries,
transfer size and reported second residual. The revised path removed
15462 entries on cfd1, 34399 on cfd2 and none on parabolic_fem
across all levels. On cfd2 the revised total fell while the setup
mean rose slightly. Savings after calibration cannot be attributed
to filtering from these samples. The first-transfer test independently
showed a CPU time reduction on each matrix.

The unit test compares FP32 and FP64 CSR offsets, columns and values
with the generic drop routine at thresholds 0, 0.01, 0.25 and 0.5 on
a 257-row problem. The separate 1024-row test checks row sums and the
transpose. The performance claim is limited to running the same
filter more efficiently. Aggressive dropping can still cost iterations.
The default threshold and candidate list are unchanged.

## Checking consecutive K correction tolerances

The follow-up to the withheld tolerance-only experiment adds an
opt-in decision check. The outer tolerance is unchanged. Each
`pressure_tuner::choice` has a `correction_tolerance` between 0 and 1.
Its default of 0.25 matches the K cycle default. It controls whether
the coarse residual after one correction is small enough to stop.
The setting is restored with the winning cycle. It has no numerical
effect on V or limited W.

Set `options::deduplicate_corrections` to compare consecutive K pilots
that differ only in their inner tolerance. At each visited K correction,
evaluate both stopping tests on the same squared residual and coarse
RHS norm, using the same comparison including equality. If one decision
differs, run the next pilot. If every decision matches, the recursion
and outer pilot followed the same operations for this input. Only a
successful, independently verified pilot can supply a duplicate score.
The skipped trial cannot win a tie or be used to infer equivalence to
a third tolerance. The check does not infer that later RHS vectors will
make the same decisions. It is inactive on subsequent solves.

As with coarse threshold pruning, use total calibration time rather
than summing copied scores. The optional `solve_with_iterations(b,x,count)`
reports outer iterations including a true-residual correction, if any.
The original `solve(b,x)` interface remains available.

### Follow-up measurement

At 3ec8770 plus the trial, compare `--corrections` (independent)
with `--shared-corrections` (shared hierarchy and decision check),
using the same compiler, ABBA order, pilot, follow-up load and times
as the cycle comparison. Tolerances and winner indices correspond
to 0, 0.25 and 0.75 in order. Each row includes two launches per
method. The last two columns follow ABBA order. Pilot counts matched
by tolerance, including the independently computed controls for each
skipped pilot.

| Threads | Matrix | Steps by tolerance | Skips | Calibration s A / B | Total s A / B | Worst second residual | Winners | Second steps |
|---:|---|---:|---:|---:|---:|---:|---|---|
| 1 | cfd2 | 144 / 147 / 147 | 2 | 42.6481 / 23.6046 | 86.2949 / 68.8695 | 9.81438e-09 | 0010 | 526 / 526 / 526 / 526 |
| 1 | cfd1 | 85 / 86 / 86 | 2 | 16.1534 / 11.9632 | 25.2338 / 20.2251 | 8.35362e-09 | 1002 | 141 / 140 / 140 / 141 |
| 1 | parabolic_fem | 9 / 10 / 12 | 0 | 12.9538 / 6.7957 | 14.7008 / 8.8645 | 3.14817e-09 | 0000 | 10 / 10 / 10 / 10 |
| 4 | cfd2 | 144 / 147 / 147 | 2 | 46.1748 / 29.5784 | 89.3460 / 69.7173 | 9.81427e-09 | 2111 | 526 / 526 / 526 / 526 |
| 4 | cfd1 | 85 / 86 / 86 | 2 | 31.4059 / 20.6309 | 43.3457 / 34.1417 | 8.35362e-09 | 1011 | 141 / 140 / 141 / 141 |
| 4 | parabolic_fem | 9 / 10 / 12 | 0 | 21.3563 / 14.2768 | 24.7242 / 17.5827 | 6.62437e-09 | 0101 | 10 / 10 / 10 / 10 |

A separate one-thread run fixed each cfd2 setting in turn. All three
second loads needed 526 iterations, compared to 144, 147 and 147
on the pilot. Process CPU seconds for the second solve and external
check were 57.77, 66.54 and 66.74 for tolerances 0, 0.25 and 0.75.
The per-tolerance sample size was one. These runs identify the larger
iteration burden of the second RHS, but cannot attribute earlier
timing differences to the tolerance alone. Different candidate choices
and shared-host variation remain possible influences.

The unit test covered near-equal tolerances in both orders, a changed
decision, independent and shared setup, altered smoothing, restoration
of the selected tolerance and zero-load iteration reporting. It passed
serially and with and without Boost at 1/2/4/8 threads. The original
cycle suite passed 149 assertions across seven tests.

The 24 launches executed 64 pilots and 24 follow-up solves. All
met the 1e-8 external residual target. Across the six comparisons,
mean total including selection fell by 19.8% to 39.7%. No pilot
was skipped for parabolic_fem, where the inner decisions differed.
There the shared setup still avoided rebuilding two hierarchies.
These are optional search comparisons, not a speedup claim for the
default solver or for changing the correction tolerance alone.
