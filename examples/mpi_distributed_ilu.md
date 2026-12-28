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
