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
