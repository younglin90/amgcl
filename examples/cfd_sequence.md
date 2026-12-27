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
