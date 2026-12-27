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
