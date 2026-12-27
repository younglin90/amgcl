# CFD matrix comparison

This example compares the same solver between upstream AMGCL (`0fe1ba0`) and
the fork (`08ea6f8`). It also switches the strength rule within the fork to
isolate its effect. The new initial guess is tested separately. Each run here
starts from zero.

## Reproduction

From the root of the fork, with a second checkout of the upstream headers:

```sh
flags="-std=c++17 -O3 -march=native -fopenmp -DNDEBUG -DAMGCL_NO_BOOST"
g++ $flags -I. examples/cfd_compare.cpp -o fork-cfd
g++ $flags -I/path/to/upstream -DAMGCL_BASELINE examples/cfd_compare.cpp -o original-cfd
export OMP_NUM_THREADS=1
for exe in ./original-cfd ./fork-cfd; do
    "$exe" sa orsirr_1/orsirr_1.mtx sherman5/sherman5.mtx cfd1/cfd1.mtx
    "$exe" cpr3 sherman5/sherman5.mtx
done
```

Use the Matrix Market archives from the SuiteSparse Matrix Collection.
The matrix names link to the source pages. The RHS is manufactured as
`b = A x*`, with `x*[j] = 1 + sin(0.013 j)` for zero-based j. This checks
the original operators under a controlled load. It does not reproduce
the physical forcing or a transient CFD trajectory.

The solver is double precision BiCGStab with smoothed aggregation, ILU(0),
and a coarse threshold of 500 rows. The driver independently recomputes
`||b - A x||₂ / ||b||₂` with the input CSR. It returns 1 if any run misses
1e-8 and 2 for invalid arguments or exceptions. A return of 1 is expected
for the full comparison. The CSV excludes a warm-up and reports three runs.
Timings exclude reading, RHS construction and residual verification. Do not
draw timing conclusions from these shared-host runs.

## Observed convergence

GCC 14.2, AMD EPYC 9V74, one OpenMP thread. Entries show iterations and true
relative residual. A star marks the iteration limit without convergence.

| Matrix | Rows | Upstream | Fork directional | Fork symmetrized |
|---|---:|---:|---:|---:|
| [HB/orsirr_1](https://sparse.tamu.edu/HB/orsirr_1) | 1,030 | 3 / 4.13e-9 | 3 / 4.13e-9 | 3 / 4.13e-9 |
| [HB/sherman5](https://sparse.tamu.edu/HB/sherman5) | 3,312 | 300* / 8.02e-3 | 300* / 3.57e-1 | 24 / 7.46e-9 |
| [Rothberg/cfd1](https://sparse.tamu.edu/Rothberg/cfd1) | 70,656 | 300* / 7.26e-8 | 300* / 6.12e-8 | 300* / 6.12e-8 |

On sherman5 the change in strength rule matters even when all other fork
settings are held fixed. The directional fork and upstream may follow
different floating-point trajectories. On the symmetric pressure matrix
cfd1 both rules give the same result and the run misses tolerance.
`eps0` sets the strength threshold to zero for a separate sensitivity check.

The `cpr3` mode assumes interleaved triples, with the first variable treated
as pressure. It uses CPR with SA/ILU(0) on pressure, ILU(0) on the full
system and FGMRES. Both checkouts reach 9.85e-9 in 40 iterations on sherman5.
This changes both the outer solver and preconditioner. It does not isolate
the cost of CPR or exercise its rebuild path.

## Pressure mode for cfd1

Build the revised fork as above and run:

```sh
OMP_NUM_THREADS=1 ./fork-cfd pressure cfd1/cfd1.mtx
OMP_NUM_THREADS=4 ./fork-cfd pressure cfd1/cfd1.mtx
```

The original 300-step result was an iteration limit. Extending just the
limit gave convergence at 347 iterations with one thread. The original
three levels had 70656, 2972 and 126 unknowns. Both ILU levels had positive
pivots, but 80 power iterations on the fine-grid operator (LU)^-1 A gave
a dominant eigenvalue of about 2.716. With unit damping, the error multiplier
1 - damping * lambda is about -1.716 for this mode. The outer solver can
still converge despite amplification in the smoother.

A separate issue concerns smoothing the tentative prolongator. On the fine
level, the diagonal-scaled filtered operator has an estimated largest
eigenvalue of 6.96 (150 power steps). The standard weight 2/3 can amplify
high modes. The existing SA spectral option uses a Gershgorin bound on the
unfiltered operator by default. This is a proxy for the filtered operator.

The pressure mode keeps the same BiCGStab solver, tolerance, coarse threshold
and iteration cap. It enables two settings for real SPD systems:

```cpp
p.precond.coarsening.estimate_spectral_radius = true;
p.precond.relax.damping_iters = 12;
```

| One-thread change from the fork baseline | Iterations | True relative residual |
|---|---:|---:|
| Neither | 300 (limit) | 6.12e-8 |
| SA spectral estimate alone | 289 | 1.37e-9 |
| ILU0 damping estimate alone | 78 | 3.72e-9 |
| Both | 50 | 7.39e-9 |

Three timed runs after warm-up took 50 iterations each at both thread counts.
For the manufactured RHS the relative solution error was 7.46e-6 at one
thread. The residual tolerance is not a forward error guarantee. Additional
one-thread solves with b[j] = 1 and b[j] = sin(0.013 j) took 76 and 70
iterations respectively. Results can vary with the build and hardware.
The mode is opt-in, does not check matrix definiteness and does not change
the original comparison modes.

### Compact pressure mode and parallel controls

Run `cfd_compare compact cfd1.mtx` for the same pressure settings with
32-bit column indices when the matrix dimension fits, native row offsets,
and `p.precond.rows_per_thread = 4096`. Larger dimensions use native
indices. On 64-bit platforms this saves four bytes per nonzero in the
fine operator's column array (6.97 MiB for cfd1). Input arrays remain
native. This switch is local to the example.

In an OpenMP build a positive `rows_per_thread` limits each cycle level
to the smaller of the current team limit and max(1, floor(rows / grain)).
The previous setting is restored on return. Zero retains the caller's
setting. ILU0 power iteration uses first-touch temporary vectors and
retains the original random sequence. NUMA placement depends on binding
and OS policy. No cross-socket speedup was measured.

The following comparison uses 78e6fea pressure as the reference. GCC 14.2,
C++17, -O3 -march=native -fopenmp -DNDEBUG -DAMGCL_NO_BOOST, shared EPYC
9V74 host, OMP_WAIT_POLICY=PASSIVE. Each case ran in the order compact,
pressure, pressure, compact. Each process discarded one warm-up and timed
three trials. Times in ms are medians of six observations. Total is the
median of per-run sums. Matrix loading and residual checks are excluded.

| Threads | Setup reference / compact | Solve reference / compact | Total reference / compact | Iterations | True residual |
|---:|---:|---:|---:|---:|---:|
| 1 | 284.65 / 254.30 | 1502.91 / 1290.30 | 1806.54 / 1592.54 | 50 / 50 | 7.38638e-9 |
| 4 | 259.54 / 224.06 | 945.91 / 866.78 | 1209.06 / 1097.40 | 50 / 50 | 7.38644e-9 |
| 8 | 386.67 / 355.14 | 1089.91 / 939.06 | 1474.90 / 1372.95 | 50 / 50 | 7.38639e-9 |

The table is from a dedicated repeat without concurrent build jobs.
During a separate run overlapping compilation, compact total time was
10.4% higher at one thread and 2.4% higher at eight. These figures cover
the combination of changes and do not isolate the effect of each.

### MPI coarse partitioning

For MPI AMG with partition::merge, `p.repart.target_rows = 0` preserves
fixed groups. A positive target bins whole contiguous domains by their
row midpoint after the min_per_proc trigger. At most half of the nonempty
ranks retain rows, with a minimum of one. All ranks remain in the
communicator. This does not reduce the size of global collectives.

A separate 256 by 256 five-point Poisson solve on one host used eight MPI
ranks, one thread each, SA, SPAI0, coarse_enough 32, min_per_proc 1500
and single-reduction CG. Median maximum-rank solve time over six trials
(excluding setup) was 19.58 ms with fixed groups and 11.26 ms with
target_rows 2000. Iterations changed from 18 to 19 and true relative
residuals from 9.67e-9 to 6.31e-9. The result depends on partition sizes
and hardware. The MPI benchmark driver is tests/test_mpi_pipeline.cpp
at d3ae1cf, with side length 256 and the overlap flag zero.

### Optional experimental solvers

- `amgcl/solver/pressure.hpp` provides a one-shot CPU pressure solve with
  a zero initial guess for fully stored, real SPD matrices. A positive
  `color_block` symmetrically reorders contiguous blocks before ILU0.
  Set `mixed = true` to try FP32 AMG with double Krylov vectors for
  up to half the iteration budget. A double residual check determines
  whether to use FP64 correction. Check the returned residual against
  the requested tolerance. Both experiments are off by default.
- Run `test_pressure` for a generated Poisson case or pass a Matrix Market
  file. Output columns are mode (-2 native, 0 compact, 4 colored, -1 mixed),
  iterations, true relative residual, fallback flag and elapsed seconds.
  With cfd1 the colored and mixed paths took 67 and 51 iterations versus
  50 for the compact path. Neither showed a consistent speed advantage.
- `amgcl/mpi/solver/pipelined_cg.hpp` implements an optional MPI solver for
  real SPD problems with a fixed linear SPD preconditioner, double host
  vectors and matching local row and column partitions. Call
  `amgcl::mpi::solver::pipelined_cg{}(A,P,b,x)` on all ranks. The solver
  checks the true residual at termination. The `test_mpi_pipeline` test
  compares it to single-reduction CG. In the eight-rank fixed grouping
  case above, pipelining increased median solve time to 23.30 ms.
- GPU compile options and test coverage are in [GPU_EXPERIMENT.md](../GPU_EXPERIMENT.md).
