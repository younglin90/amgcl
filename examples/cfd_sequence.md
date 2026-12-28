# Repeated CFD operator updates

The real-valued CPU `amgcl::solver::cfd_session<>` owns a sorted full CSR
operator. Its original behavior is the default. For a slowly varying mesh
operator with unchanged sparsity, the following settings enable delayed
preconditioner refresh, a fine-level refresh for localized changes and a
warm start after coefficient updates.

```cpp
using S = amgcl::solver::cfd_session<>;
S::params p;
p.history = 3;
p.retain_history = true;
p.reuse_threshold = 0.005;
p.partial_rows = 2;
S session(A0, p);
std::vector<double> x;
auto first = session.solve(b0, x);
auto update = session.set_matrix(A1);
auto next = session.solve(b1, x);
```

These are illustrative budgets. Both solves must pass the original-system
residual check. The preconditioner is fixed during each solve. A changed
operator always supplies every Krylov matrix product and true residual.

* An identical current operator returns `reused` when the session is healthy.
* `lagged` retains the entire hierarchy and its matching equilibration. Enable
  with a positive `reuse_threshold` no larger than `rebuild_threshold`.
* `partial` refreshes the entire finest matrix and smoother and freezes
  transfers and coarser levels. Enable with a positive `partial_rows` limit
  on the number of changed rows since the last full update. It is a
  level-selective approximation. It does not modify isolated ILU rows.
  A one-level hierarchy falls back to `rebuilt`. Once a fine-only update
  has occurred, lagging stays disabled until a full update.
* `rebuilt` refreshes all numeric levels with existing transfers when the
  row budget is exceeded but coefficient drift remains small.
* `reset` recreates the hierarchy and discards history after a pattern
  change, excessive drift or a previous nonconverged result. As before,
  the caller must call `set_matrix` again to request that reset.

Drift is the largest absolute coefficient difference divided by the larger
of the two absolute coefficient values, ignoring unchanged entries. Both
the drift and row count compare against the original unscaled operator
from the last full hierarchy refresh, preventing repeated small steps from
evading the limit. While updates are deferred the session can retain one
additional original matrix. Every call still validates all CSR entries.

With `retain_history` and nonzero `history`, the solver recalculates
the images A U and reorthogonalizes retained solution directions after
an eligible update. Numerically dependent directions are removed. A
nonfinite projection or a residual larger than the cold start discards the
projection. Reprojection costs up to one SpMV per direction plus vector
orthogonalization and can be unprofitable for unrelated right-hand sides.
This recycles solution directions rather than all inner Krylov vectors.

## Verification

```sh
g++ -I. -std=c++17 -O2 -DNDEBUG -fopenmp tests/test_cfd_sequence.cpp -o /tmp/test_cfd_sequence
OMP_NUM_THREADS=1 /tmp/test_cfd_sequence
OMP_NUM_THREADS=1 /tmp/test_cfd_sequence --timing
```

The normal run checks direct and multilevel updates, accumulated drift,
equilibration, warm starts, reset behavior, and independently recomputed
residuals. The optional small ABBA run prints policy, total iterations,
elapsed seconds, and estimated final session bytes. Each series has one
setup, five solves, four matrix updates, manufactured RHS construction and
external residual checks. It is a correctness and instrumentation smoke test.
It cannot establish speedup or memory overhead on a production CFD case.

A single-thread 100,000-row repeat of the same five-solve experiment (change
the grid size in compare) gave 2.203 / 1.944 s for the default and 0.774 /
1.133 s for the sequence policy in ABBA order. Totals include setup and
external residual verification. The iteration sums were 5 and 2, respectively.
Reported storage grew from 41,494,852 to 42,117,080 bytes. The update changes
one diagonal entry, so these observations do not cover a changing mesh.

## Five solves with localized updates on SuiteSparse operators

Build the cfd_matrix_sequence target in Release mode. Run with spd or
general followed by the Matrix Market file. These GCC -O2 measurements
use one OpenMP thread with passive waiting. The five loads are M times
1 + sin(0.013 i + 0.001 j) for the original matrix M and load j. Before
each subsequent solve, multiply the first eight diagonal entries by
1.0006. Both policies use history length three. The reference rebuilds
on each change. The candidate retains history, allows 0.001 relative
drift and up to eight changed rows. It lagged once then partially
rebuilt three times. The timer includes setup, updates, solves and
independent residual checks against each updated matrix.

| Matrix | Mode | Total iterations, rebuild to reuse | Worst relative residual, reuse | Rebuild s | Reuse s |
|---|---|---:|---:|---:|---:|
| cfd1 | spd | 248 to 143 | 8.90e-9 | 14.695 | 8.817 |
| cfd2 | spd | 341 to 253 | 9.89e-9 | 25.193 | 24.225 |
| parabolic_fem | spd | 40 to 14 | 7.67e-9 | 11.560 | 6.631 |
| orsirr_1 | general | 15 to 11 | 6.58e-9 | 0.00875 | 0.00458 |
| sherman5 | general | 135 to 87 | 9.87e-9 | 0.06090 | 0.04019 |

Each time is the mean of two runs in ABBA order on a shared guest.
Concurrent workloads and timing variation limit interpretation. In
particular cfd2 reuse took 28.19 and 20.26 s. Its speedup is inconclusive.
The SPD session at 095cfd5 failed setup on cfd2. Both columns here use
the SPD pivot retry on setup failure. The other two SPD iteration counts
were unchanged across revisions. These artificial changes exercise the
update policy without reproducing a production transient simulation.

## Time-dependent Taylor–Green pressure projection

Build pressure_vortex, then run it with the number of cells per side,
the step count and the number of previous solutions to store. The
registered CTest cases run 64 8 0 and 64 8 3. The domain is periodic
on [0,2 pi] squared. Let X=x-0.25t and Y=y-0.125t. The exact velocity
at viscosity 0.01 is the sum of the drift (0.25,0.125) and
exp(-0.02t) times (sin X cos Y, -cos X sin Y).

An explicit Euler predictor uses centered advection and diffusion
on staggered velocity faces. Each step forms a fresh pressure RHS from
its divergence, solves with a constant nullspace and subtracts the
pressure gradient. The same pressure operator is used throughout. Each
step checks the original five-point pressure equation independently
and measures the RMS divergence after correction. The analytical
velocity is used only for initialization and the final error check.

### Revision comparison

GCC -O2 FP64 with passive OpenMP waiting. Use the same driver against
7c4255a and 9721ffe. The time interval includes construction of the
solver hierarchy, the flow steps and their checks. Mesh and CSR creation
are excluded. Runs use the same final time with dt=0.15h. Only the linear
algebra uses OpenMP. Each time is the mean of two runs in forward and
reverse order. The time columns list baseline cold, current cold,
baseline history 3 and current history 3. Iterations are summed over
steps for cold and history 3. Each count matched across revisions.

| Threads | Cells per side | Steps | Total iterations | Total s in the four modes | Relative velocity L2 error |
|---|---:|---:|---:|---:|---:|
| 1 | 64 | 8 | 40 / 25 | 0.0417 / 0.0332 / 0.0216 / 0.0215 | 9.11e-05 |
| 1 | 128 | 16 | 80 / 54 | 0.2600 / 0.2251 / 0.1738 / 0.3298 | 4.13e-05 |
| 1 | 256 | 32 | 224 / 138 | 3.5559 / 3.4378 / 2.3644 / 2.3681 | 2.02e-05 |
| 4 | 64 | 8 | 40 / 25 | 0.1247 / 0.1889 / 0.2987 / 0.2774 | 9.11e-05 |
| 4 | 128 | 16 | 80 / 54 | 0.8510 / 0.6017 / 0.6921 / 0.6171 | 4.13e-05 |
| 4 | 256 | 32 | 224 / 138 | 5.6086 / 5.0796 / 3.8801 / 3.8306 | 2.02e-05 |

Across 896 pressure solves the largest true relative pressure residual
was 9.41e-9 or less and the maximum RMS divergence was below 1.38e-10.
Velocity error fell with refinement. This is a combined time and space
study. It does not isolate the spatial order. The runs used a shared VM
with other activity during part of the four-thread series. They cannot
establish regression-free timing.

### History length on 9721ffe

Two forward/reverse blocks per grid, median seconds over four samples
for each history size. The columns within each cell use 0, 1, 2, 3.

| Threads | Cells per side | Total iterations | Total s |
|---|---:|---:|---:|
| 1 | 64 | 40 / 35 / 31 / 25 | 0.0352 / 0.0236 / 0.0301 / 0.0201 |
| 1 | 128 | 80 / 72 / 64 / 54 | 0.4145 / 0.2188 / 0.2076 / 0.1947 |
| 4 | 64 | 40 / 35 / 31 / 25 | 0.1374 / 0.1529 / 0.1722 / 0.1480 |
| 4 | 128 | 80 / 72 / 64 / 54 | 0.7641 / 0.7193 / 0.6270 / 0.6166 |

On the 4096-cell four-thread case every nonempty history took longer
than cold starts despite fewer iterations. Projection and two-pass
orthogonalization add vector sweeps and inner products. At 16384 cells
history 3 had the lowest observed median in this sweep. The history
feature predates these revisions. This test adds a physical trajectory
with feedback from prior steps, but does not validate a production case
or a time-dependent matrix.

## Limiting OpenMP teams across a session

Set params.session_rows_per_thread to a positive row count to limit
OpenMP work during set_matrix and solve, including history projection,
Krylov vector operations and preconditioner setup. For example, 65536
uses at most one thread below 131072 rows and two at 131072 rows.
The limit is floor(rows / grain), bounded below by one and above by the
caller's current maximum. The default zero keeps the original behavior.
The independent rows_per_thread setting still applies within AMG levels.
The session restores the calling task's previous limit on exit, including
exceptions. This option has no effect in builds without OpenMP.

The earlier per-level control left many short parallel regions in the
outer solver. A separate GCC runtime probe counted GOMP_parallel calls
requesting multiple workers, including work outside the timed solver.
With history length three, four requested threads and passive waiting,
the 64 by 64 case had 558 such calls and the 128 by 128 case had 1758.
Limiting the session reduced both counts to nine. These are requests
for parallel regions, not counts of operating system thread creations.

Run pressure_vortex 64 8 3 0 and pressure_vortex 64 8 3 65536 to
compare. Timings below exclude the probe. GCC -O2 with OMP_NUM_THREADS=4,
OMP_WAIT_POLICY=PASSIVE and the same four logical CPUs, three ABBA
blocks per row. Each median covers six integrations including setup.

| Side | Steps | Total iterations both | Default s | Limited s | Default range s | Limited range s |
|---:|---:|---:|---:|---:|---:|---:|
| 64 | 8 | 25 | 0.1497 | 0.0335 | 0.113–0.182 | 0.024–0.083 |
| 128 | 16 | 54 | 0.6942 | 0.2604 | 0.502–1.205 | 0.155–0.359 |

An additional 48 integrations covered one and four requested threads,
64, 128 and 256 cells per side, with history lengths zero and three.
Counts matched in each comparison. Residual, divergence and velocity
checks passed. Single-thread timings varied even when both modes used
identical team sizes. This shared VM cannot establish a universal crossover.

## Periodic shear with a changing pressure matrix

Build pressure_density and run it with the side length in cells,
step count, lag threshold and history length. Two CTest cases exercise
full refresh and history on a 64 by 64 grid. For the older API compile
the driver with AMGCL_DENSITY_BASELINE and pass zero for both options.

The imposed periodic shear velocity is (sin y, 0). The density
1 + 0.45 sin(x - t sin y) cos y is passively transported by that field.
The prescribed pressure sin(x - t) cos y + 0.2 cos(2y + t) produces
a face acceleration with the inverse arithmetic mean of adjacent
densities. The driver adds the discrete gradient forcing to the shear,
assembles the updated pressure matrix and divergence RHS, solves with
a constant nullspace and corrects the face velocities. The independent
check uses corrected velocity divergence normalized by predictor
divergence, plus absolute RMS errors in pressure and velocity. This
manufactured projection test prescribes the state at each step. It does
not test density transport discretization or a production trajectory.

Each series runs 12 steps with dt = h / 4 on a square of side 2 pi.
Compare four settings in this order and then in reverse. The first
two are full refresh without history at 7c4255a and 8108a93. The last
two are 8108a93 with a 0.02 lag threshold, first without history then
with three pressure vectors reprojected on the current operator.
Lagged counts are for the last setting out of 11 possible updates.
Total times include assembly, setup, updates, solves and validation.
GCC -O2 FP64 on a shared VM, passive OpenMP waiting, two samples per
setting. Only the linear algebra uses OpenMP.

| Threads | Side | Lagged | Iterations in the four settings | Mean total s in the four settings |
|---|---:|---:|---:|---:|
| 1 | 64 | 9 | 60 / 60 / 60 / 30 | 0.0445 / 0.0461 / 0.0325 / 0.0222 |
| 1 | 128 | 10 | 64 / 64 / 69 / 11 | 0.3320 / 0.2517 / 0.1679 / 0.0622 |
| 1 | 256 | 11 | 84 / 84 / 84 / 44 | 1.1279 / 1.0651 / 0.9147 / 0.5200 |
| 4 | 64 | 9 | 60 / 60 / 60 / 30 | 0.1300 / 0.1386 / 0.0832 / 0.1099 |
| 4 | 128 | 10 | 64 / 64 / 69 / 11 | 0.3582 / 0.3514 / 0.2064 / 0.0926 |
| 4 | 256 | 11 | 84 / 84 / 84 / 44 | 1.2709 / 1.4329 / 0.8741 / 0.6038 |

All 576 solves passed. The largest normalized divergence was below
9.95e-9. Maximum RMS velocity and pressure errors were below 3.62e-11
and 1.68e-9 respectively. On 128 by 128, lag alone increased the number
of iterations from 64 to 69. The pressure family spans at most three
spatial vectors, which strongly favors history projection. On 64 by 64
with four threads, projection reduced iterations but took longer than
lag alone. The measured timings do not establish a general speedup.

## Repeated operator updates and history storage

The repeated_refresh regression builds a three-vector solution space,
changes the first diagonal 60 times without an intervening solve and
then forms a load from a linear combination of all three computed
solutions using the final operator. It requires zero Krylov iterations
and a separately computed relative residual at most 1e-8. The check
runs with and without equilibration.

A local trial against e6f9738 reused the two buffers of each retained
pair, combined the two vector updates in one OpenMP loop and skipped
the scaling array when equilibration was disabled. The trial removed
72 allocations totaling 36 MiB of cumulative allocation traffic in the
256 by 256 density case (12 steps, lag 0.02, history 3). This measures
scalar operator new requests, not peak resident memory.

The following table compares FP64 timings in seconds. Update time
is the mean of two samples of 60 lagged updates after three independent
loads, changing the first diagonal by 0.01 to 0.05 percent from its
initial value. Total time is a separate five-solve cfd_matrix_sequence
test with retention enabled, including setup and external residuals.
Each executable ran twice in ABBA order, giving four retained sequences
per version. Values are medians for the full sequences. GCC -O2,
passive OpenMP, pinned to the first one or four virtual CPUs.

| Threads | Matrix | 60 updates before / trial | Five solves before / trial | Iterations both |
|---:|---|---:|---:|---:|
| 1 | cfd1 | 0.7692 / 0.7425 | 3.2768 / 3.3496 | 143 |
| 1 | cfd2 | 1.4048 / 1.3112 | 9.5522 / 10.1154 | 253 |
| 1 | parabolic_fem | 2.8897 / 2.2915 | 2.3179 / 2.1715 | 14 |
| 4 | cfd1 | 0.6565 / 0.5902 | 2.5974 / 2.6039 | 143 |
| 4 | cfd2 | 1.3527 / 1.0086 | 7.2330 / 7.2058 | 255 |
| 4 | parabolic_fem | 2.1267 / 1.6775 | 1.3207 / 1.2722 | 14 |

All 480 solves including controls passed the external residual check.
The maximum relative residual was below 9.91e-9. The cfd2 single-thread
total increased by 5.9% with retention and 6.7% in the full-rebuild
control. A second run on another CPU in reverse order also showed
higher cfd2 totals. Guest steal exceeded 5% in each repeat on that CPU.
These data cannot isolate the source of the slowdown. The solver
changes were withheld.

## Serial cutoff for complete pressure sessions

Set `params.session_serial_below` to run setup, updates and solves with
one OpenMP worker below the specified row count. Zero disables this
option. At or above the cutoff the session keeps the caller's limit,
subject to session_rows_per_thread if also set. AMG level caps still
apply. The cutoff affects only the session and restores the calling
task's prior setting on exit.

The row-grain policy with 65536 rows per worker performed well for
small Taylor-Green cases but reduced a 384 by 384 grid to two workers.
In an initial eight-run comparison per grid and team, four steps on
this grid took median 0.3772 / 0.7764 seconds at four requested
workers and 0.4206 / 0.7255 seconds at eight, default / grain. Smaller
grids selected a single worker. The new option allows the same small
grids to run serially without capping larger grids at two.

Use GCC -O2 -DNDEBUG -DAMGCL_NO_BOOST -fopenmp -std=c++17 with
close binding on consecutive CPUs and passive waiting. The three
commands below exercise default, grain and cutoff respectively.
The first two were built from 93e1179. All calculations include
session setup and four projection steps with history length three.

    ./pressure_vortex 384 4 3 0
    ./pressure_vortex 384 4 3 65536
    ./pressure_vortex 384 4 3 0 131072

The first table compares revisions. The second uses the new binary
for all three configurations to control for code layout. Run order
was ABC CBA CAB BAC in both. Times are medians in seconds. The last
two columns give cutoff changes relative to default and to grain.
Every run passed the residual, divergence and velocity checks.

| Workers | Side | Runs/mode | Iterations | Worst residual | Worst RMS divergence | Default | Grain | Cutoff | vs default | vs grain |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 128 | 4 | 12 | 8.580e-09 | 6.311e-11 | 0.0580 | 0.0555 | 0.0338 | -41.6% | -39.0% |
| 4 | 256 | 4 | 14 | 5.087e-09 | 1.871e-11 | 0.1795 | 0.1682 | 0.1680 | -6.4% | -0.1% |
| 4 | 384 | 4 | 13 | 7.714e-09 | 1.893e-11 | 0.3731 | 0.8716 | 0.4012 | +7.5% | -54.0% |
| 8 | 128 | 4 | 12 | 8.580e-09 | 6.311e-11 | 0.0938 | 0.0372 | 0.0367 | -60.8% | -1.1% |
| 8 | 256 | 4 | 14 | 5.087e-09 | 1.871e-11 | 0.2346 | 0.1760 | 0.1813 | -22.7% | +3.0% |
| 8 | 384 | 4 | 13 | 7.714e-09 | 1.893e-11 | 0.4035 | 0.7450 | 0.4168 | +3.3% | -44.1% |

| Workers | Side | Runs/mode | Iterations | Worst residual | Worst RMS divergence | Default | Grain | Cutoff | vs default | vs grain |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 128 | 4 | 12 | 8.580e-09 | 6.311e-11 | 0.0575 | 0.0331 | 0.0332 | -42.1% | +0.4% |
| 4 | 256 | 4 | 14 | 5.087e-09 | 1.871e-11 | 0.1772 | 0.1779 | 0.1671 | -5.7% | -6.0% |
| 4 | 384 | 4 | 13 | 7.714e-09 | 1.893e-11 | 0.3703 | 0.8284 | 0.3871 | +4.5% | -53.3% |
| 8 | 128 | 4 | 12 | 8.580e-09 | 6.311e-11 | 0.1993 | 0.0446 | 0.0420 | -78.9% | -5.7% |
| 8 | 256 | 4 | 14 | 5.087e-09 | 1.871e-11 | 0.3007 | 0.2004 | 0.1917 | -36.2% | -4.3% |
| 8 | 384 | 4 | 13 | 7.714e-09 | 1.893e-11 | 0.5653 | 0.8349 | 0.4835 | -14.5% | -42.1% |

On 384 squared, relative to the existing grain cap the cutoff saved
44–54% across revisions. Relative to default the four-worker cutoff
was 7.5% slower across builds and 4.5% slower within one binary.
The eight-worker comparison changed sign. Separate untimed probes
intercepted omp_set_num_threads. The sequences with cutoff zero
and 131072 were identical for the 384 grid (50 calls at four
workers and 100 at eight). The option leaves the team unchanged
there. No gain is claimed over default at that size. On 128 squared
with four workers, cutoffs zero and 16384 both gave 44 calls, while
16385 and 131072 gave ten including restoration. The cutoff is
exclusive and disabled by default. These tests establish a useful
range on one guest, not a portable optimal threshold.

## Replay supplied matrices and loads

Build the existing `cfd_matrix_sequence` target. The optional replay mode
takes at least two chronological pairs, each a square Matrix Market
real coordinate operator and a matching real array column. Keep the row
count, unknown numbering and input files fixed throughout the comparison.
Use `general` for nonsymmetric operators. The `spd` flag is a caller
assertion. The driver streams one pair at a time, preserving the original
coefficients and RHS. It does not create a new load or perturb a diagonal.

```sh
g++ -I. -std=c++17 -O2 -DNDEBUG -DAMGCL_NO_BOOST -fopenmp tests/cfd_matrix_sequence.cpp -o /tmp/sequence
python3 tests/test_cfd_replay.py /tmp/sequence
OMP_NUM_THREADS=1 /tmp/sequence spd --replay combined A0.mtx b0.mtx A1.mtx b1.mtx A2.mtx b2.mtx
```

Runs 0 and 3 use the default session with no history. Runs 1 and 2 use
the requested policy. Choose `lag` for relative drift up to 0.001,
`partial` for fine-only refresh of up to eight changed rows, `history`
for three retained solution directions or `combined` for all three.
Inspect the action column to confirm which paths actually ran. Compare
the sums of `iterations` and `total_s` per run. Each step times session
creation or refresh plus the solve, excluding file I/O, sorting, external
verification and destruction. External FP64 checks use the original
matrix and RHS, require a relative residual at most 1e-8 and require
exactly zero residual for a zero load. Discard the whole comparison on
nonzero exit. A successful replay only verifies convergence. Check total
time and iteration changes separately before adopting a policy.

### Static supplied-load controls

For each SuiteSparse archive below, pass the same pair twice, for example
`general --replay history sherman5.mtx sherman5_b.mtx sherman5.mtx sherman5_b.mtx`.
The test used the archived RHS without perturbation, GCC 14.2 with the
flags above, one pinned CPU and passive waiting on a shared host. Times
sum both steps for each run, in execution order.

| Matrix | Mode | Rows | Iterations default / history | Worst true residual | Seconds A/B/B/A |
|---|---|---:|---:|---:|---|
| [Wissgott/parabolic_fem](https://sparse.tamu.edu/Wissgott/parabolic_fem) | spd | 525825 | 14 / 7 | 3.35e-9 | 13.405 / 9.459 / 9.638 / 15.194 |
| [HB/sherman5](https://sparse.tamu.edu/HB/sherman5) | general | 3312 | 56 / 28 | 1.23e-9 | 0.193 / 0.104 / 0.034 / 0.085 |

Both policies reused the hierarchy on the second step. History supplied a
converged guess for that identical solve. Timing varied substantially,
especially on sherman5. These static controls check real RHS ingestion and
a best case for history. They provide no evidence of speedup for changing
loads or of partial refresh quality in a transient production trajectory.
