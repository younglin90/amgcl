# Default serial FP64 pressure setup

This supersedes the opt-in setting described in pressure_validation.md.
The default `pressure::params::serial_damping_iters = -1` selects adaptive setup for one-thread FP64 BiCGStab with no coloring or mixed precision. Zero restores the previous setup. Positive values request a fixed number of estimates. CG and the general ILU0 defaults are unchanged.

Each AMG level estimates the norm of the preconditioned operator by power iteration. Starting at step five, stop when the norm is below 1.4 and its change is at most 2.5% of the current estimate, or when it reaches 1.8 (damping at most 5/6). Otherwise continue up to step 12. These are empirical cutoffs. They do not certify a spectral bound or minimize runtime on an arbitrary matrix. No matrix names, dimensions or benchmark timings enter the choice.

If completed ILU factors have nonpositive or nonfinite inverse pivots, adaptive setup retries the factorization once with the diagonal multiplied by 1.05. The system, residual and Galerkin operators are unchanged. Missing diagonals and zero pivots that throw before factorization completes are outside this retry. The pressure solver assumes a real SPD operator.

For budgets of at least 200, half is reserved for recovery. A failed adaptive trial is charged its budget. A useful iterate is retained for correction and a nonimproving or nonfinite iterate is discarded. The recovery solve uses fixed 12-step estimation with the standard pivot checks. Smaller budgets use a single solve. Applications must check the returned true relative residual.

## Reproduction

Baseline 99fa3dc1f40fc48e4852004affd73d0657bbaad7. Build tests/pressure_single.cpp against both trees with GCC C++17 -O3 -march=native -fopenmp -DNDEBUG -DAMGCL_NO_BOOST, without benchmark overrides. Use SuiteSparse Matrix Market inputs Rothberg/cfd1, Rothberg/cfd2 and Wissgott/parabolic_fem. Generate the two additional finite-volume operators with `python tests/pressure_fvm.py /tmp`. The cube is isotropic and the duct has directional weights 1, 4 and 16.

Run `OMP_PROC_BIND=true python tests/validate_parallel.py single --before OLD --after NEW --repeat 2 --matrix MATRIX`. Each pair reverses launch order. Each executable performs three fresh solves per launch with one thread, passive waiting and manufactured RHS A times (1 + sin(0.013 i)). Wall time includes conversion, setup, solve, true residual check and destruction. It excludes parsing, RHS generation and the independent residual check. These single-host samples are sensitive to contention. The two generated systems are not industrial datasets.

## Observations

The reference threw "ILU0: damping_iters requires finite positive pivots" during cfd2 setup. Three independent candidate runs on cfd2 took 5.76042, 6.20900 and 4.97488 s, each with 67 iterations and 9.73685e-9 independent relative residual. There is no reference solve time for this case.

In the initial six samples per version the cube was 6.86% slower by median (0.405052 vs 0.432831 s), exceeding the 5% regression threshold. Individual runs ranged from 0.326 to 0.857 s. The duct was 26.50% faster. Both short cases were extended with eight more pairs each. The pooled figures include every original sample, for 30 solves per version on each generated case and six on each of the other two cases.

| Matrix | Steps old / new | Max residual old / new | Median seconds old / new | Time reduction |
|---|---|---|---|---|
| cfd1 | 50 / 44 | 7.38638e-09 / 8.51389e-09 | 2.4831 / 2.022455 | 18.55% |
| cube | 4 / 4 | 2.15179e-09 / 2.15179e-09 | 0.4534815 / 0.3743955 | 17.44% |
| duct | 4 / 4 | 1.67004e-09 / 1.67004e-09 | 0.641952 / 0.5122675 | 20.20% |
| parabolic_fem | 8 / 8 | 7.41382e-09 / 7.41382e-09 | 2.11954 / 1.797785 | 15.18% |

* cfd1 old [2.58291, 2.22992, 2.40834, 2.55786, 2.84883, 2.18949] new [2.33643, 2.15637, 1.83748, 1.85225, 2.21667, 1.88854]
* cube old [0.408581, 0.856593, 0.461484, 0.388596, 0.342892, 0.401523, 0.464606, 0.915214, 0.451701, 0.473606, 0.333027, 0.337637, 0.36639, 0.558143, 0.358794, 0.868728, 0.400493, 0.391418, 0.504529, 0.455262, 0.411237, 0.535246, 0.40444, 1.16713, 0.513215, 0.435015, 0.721016, 0.676421, 0.406317, 0.519251] new [0.493697, 0.837522, 0.371965, 0.325772, 0.351027, 0.590328, 0.340411, 0.598831, 0.343771, 0.346022, 0.286703, 0.321556, 0.354672, 0.336022, 0.422436, 0.497271, 0.333552, 0.35247, 0.416553, 0.385868, 1.00139, 0.513017, 0.69011, 0.3795, 0.395462, 0.350437, 0.331702, 0.51526, 0.376826, 0.304621]
* duct old [0.614199, 0.542115, 0.797867, 0.74662, 0.954192, 0.530499, 1.03663, 0.656642, 0.54713, 0.724799, 0.529574, 1.1166, 0.727782, 0.711691, 0.720248, 1.04124, 0.517747, 0.757123, 0.729699, 1.23619, 0.606738, 0.770282, 0.523091, 0.584196, 0.627262, 0.500358, 0.494941, 0.561965, 0.523652, 0.560025] new [0.478553, 0.411298, 0.521593, 0.652195, 0.455423, 0.756258, 0.590814, 0.469453, 0.479348, 0.646429, 0.575779, 0.442069, 1.02588, 0.642749, 0.539091, 0.979779, 0.482205, 0.468576, 1.10043, 0.447484, 0.495573, 0.892725, 0.501036, 0.421154, 0.876167, 0.502942, 0.72071, 0.619852, 0.36967, 0.436674]
* parabolic_fem old [3.12781, 2.07472, 2.05468, 2.5147, 2.16436, 1.58464] new [1.81723, 1.8021, 1.67759, 1.96961, 1.79347, 1.69595]
