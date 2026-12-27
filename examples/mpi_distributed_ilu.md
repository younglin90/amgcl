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
