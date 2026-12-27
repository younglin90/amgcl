# Distributed Krylov reductions

The standard MPI CG and BiCGStab wrappers use single_reduction and
fewer_reductions respectively. In the main recurrence these use one and
two blocking reductions per iteration. Cancellation checks, setup and
verified stopping can add reductions. Their defaults remain unchanged.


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
