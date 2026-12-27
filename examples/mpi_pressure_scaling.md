# Pressure AMG coarse-level scaling

Baseline: cca26ba. The full grid keeps its original rank count. On four or
more MPI ranks the pressure preset tries merging at 1400 rows per active
rank instead of 200. It requests approximately 4096 rows per leader on 4–7 ranks and 2048 on larger teams,
without splitting existing domains. These thresholds are empirical.
The scalar pressure driver uses this preset in adaptive SPD ILU mode.
Generic AMG, explicit ILU reference mode and one- and two-rank
configurations retain the original settings.

    AMG::params p;
    p.repart = AMG::params::repart_params::pressure(comm.size, !order.empty());

Apply this before any custom repartition overrides. On cfd1 the next
level after 70656 rows has 2766 rows at four ranks and 2587 at eight.
Both used to stay distributed. With fewer leaders, coarse ILU and the
next transfer no longer need the same cross-rank exchanges. The
fine-grid residual, transfers to and from the leader and Krylov reductions
still synchronize ranks. Waiting for a leader can cost more than the
messages saved.

At eight or more ranks, pass true only when pressure_order returned a
nonempty permutation on all ranks. In this case the policy retains the
original merge settings. On parabolic_fem at eight ranks, applying the
2048-row target after BFS took 4.096 s against 3.603 s (six samples each),
with cumulative setup increasing from 2.175 to 2.761 s. This was rejected.
The fallback is empirical. It does not guarantee speedups on other grids.

## Instrumentation

Initial 4096-row policy on both team sizes, before the 8-rank change.
Separate PMPI runs on cfd1, one sample per configuration. The counts
cover C calls across setup, solve and residual verification. Durations
are rank averages in seconds and include arrival skew and descheduling.

| ranks | Waitall calls before / after | Waitall s | Allreduce calls | Allreduce s |
|---:|---:|---:|---:|---:|
| 4 | 949 / 608 | 1.397 / 0.324 | 120 / 118 | 0.196 / 0.055 |
| 8 | 964 / 618 | 2.027 / 3.692 | 125 / 121 | 0.625 / 1.136 |

## Reproduction

Use the input files and build flags in [mpi_scaling.md](mpi_scaling.md).
Run each matrix with 1, 2, 4 and 8 ranks. The paired mode uses the same
executable and loaded matrix, alternating the original and pressure merge
parameters in ABBA order. Repeat counts must be multiples of four.
The two extra columns are the preset flag and summed process CPU seconds
divided by maximum elapsed seconds. This ratio includes MPI polling.
It does not measure productive CPU work.

    export OMP_NUM_THREADS=1 OMP_WAIT_POLICY=PASSIVE OPENBLAS_NUM_THREADS=1
    mpiexec --bind-to none -n 4 bash -c 'exec taskset -c "$OMPI_COMM_WORLD_RANK" "$@"' rank ./mpi_pressure_modes cfd1.mtx 1 4 paired

The timed part includes partitioning, AMG setup and CG. It excludes
Matrix Market input, RHS generation and independent residual verification.
FP64, relative tolerance 1e-8, 300 iterations maximum, one shared host.

## Timings

Entries are reference / candidate medians, including both successful
and unfavorable timing results. Counts give the number of solves per
version. At 1, 2 and 4 ranks the initial separate binaries (two solves
each) used the same numerical parameters as the final policy. Subsequent
paired runs used the same executable. At 8 ranks only the final 2048-row
target or its reordered fallback and their paired baselines are included below. The 4096-row trial
at eight ranks increased the paired median on cfd1 from 5.195 to 8.988 s
and on parabolic_fem from 1.530 to 2.761 s. The smaller target lets two
leaders share the 2587-row level on cfd1.

CPU ratios use paired samples only. Times at one and two ranks provide
a control for scheduling noise because no merge parameters change.
Small differences are inconclusive. Individual times follow the table.
These three matrices were also used for tuning.

| Matrix | MPI | Runs A B | CG steps | True relative residual | Setup s | Total s | Saved | CPU ratio |
|---|---:|---|---|---|---|---|---:|---|
| cfd1 | 1 | 4 4 | 76 / 76 | 7.86e-09 / 7.86e-09 | 0.487 / 0.644 | 2.676 / 2.450 | +8.4% | 0.94 / 0.94 |
| cfd1 | 2 | 4 4 | 83 / 83 | 9.46e-09 / 9.46e-09 | 0.348 / 0.278 | 1.290 / 1.263 | +2.1% | 1.96 / 1.98 |
| cfd1 | 4 | 6 6 | 93 / 92 | 8.8e-09 / 9.83e-09 | 0.564 / 0.296 | 2.139 / 1.500 | +29.9% | 3.97 / 3.99 |
| cfd1 | 8 | 6 6 | 94 / 94 | 8.78e-09 / 9.31e-09 | 0.702 / 0.697 | 6.453 / 4.801 | +25.6% | 7.85 / 7.89 |
| cfd2 | 1 | 4 4 | 182 / 182 | 9.95e-09 / 9.95e-09 | 0.944 / 1.039 | 6.953 / 7.622 | -9.6% | 0.96 / 0.97 |
| cfd2 | 2 | 4 4 | 141 / 141 | 9.88e-09 / 9.88e-09 | 0.528 / 0.473 | 3.456 / 3.230 | +6.6% | 1.96 / 1.97 |
| cfd2 | 4 | 6 6 | 241 / 223 | 9.33e-09 / 9.38e-09 | 0.555 / 0.448 | 6.231 / 4.858 | +22.0% | 3.98 / 3.97 |
| cfd2 | 8 | 2 2 | 197 / 198 | 9.94e-09 / 9.88e-09 | 0.522 / 1.374 | 9.646 / 7.193 | +25.4% | 7.92 / 7.88 |
| parabolic_fem | 1 | 4 4 | 14 / 14 | 3.04e-09 / 3.04e-09 | 1.607 / 1.742 | 2.451 / 2.916 | -19.0% | 0.98 / 0.95 |
| parabolic_fem | 2 | 4 4 | 10 / 10 | 5.18e-09 / 5.18e-09 | 0.768 / 1.081 | 1.145 / 1.604 | -40.0% | 1.99 / 1.98 |
| parabolic_fem | 4 | 6 6 | 11 / 11 | 5.39e-09 / 5.42e-09 | 0.607 / 0.338 | 0.862 / 0.594 | +31.1% | 3.99 / 4.00 |
| parabolic_fem | 8 | 4 4 | 11 / 11 | 7.46e-09 / 7.46e-09 | 1.736 / 0.785 | 4.103 / 1.583 | +61.4% | 7.71 / 7.89 |

### Individual total times in seconds

* cfd1 1 reference 2.83759, 2.23267, 2.91851, 2.51409
* cfd1 1 preset 2.32798, 2.57215, 2.60277, 2.19462
* cfd1 2 reference 1.1845, 1.26707, 1.40949, 1.31292
* cfd1 2 preset 1.21803, 1.30708, 1.45757, 1.18582
* cfd1 4 reference 5.04682, 3.01267, 2.18206, 0.957846, 2.09676, 1.20239
* cfd1 4 preset 1.39886, 1.27613, 2.44906, 1.60042, 1.33101, 2.55524
* cfd1 8 reference 6.25978, 10.6415, 4.45829, 9.13989, 6.64643, 4.80218
* cfd1 8 preset 6.53511, 4.84943, 2.94429, 3.36245, 4.75232, 6.92746
* cfd2 1 reference 6.93771, 6.89171, 9.74688, 6.96812
* cfd2 1 preset 7.62979, 7.61378, 8.28128, 6.47451
* cfd2 2 reference 2.81308, 3.63504, 4.33754, 3.27774
* cfd2 2 preset 3.16572, 3.29411, 3.63496, 3.05633
* cfd2 4 reference 6.68869, 5.774, 4.48562, 4.44149, 10.9727, 10.9837
* cfd2 4 preset 4.51656, 4.57667, 4.9107, 4.80604, 9.62993, 7.19324
* cfd2 8 reference 12.3848, 6.90797
* cfd2 8 preset 7.58852, 6.79795
* parabolic_fem 1 reference 4.28457, 2.4138, 2.48776, 2.36724
* parabolic_fem 1 preset 2.88712, 3.04855, 2.57742, 2.94556
* parabolic_fem 2 reference 0.967335, 1.28524, 1.44906, 1.00525
* parabolic_fem 2 preset 2.22045, 2.11733, 1.08982, 0.884858
* parabolic_fem 4 reference 1.7109, 0.831481, 1.02391, 0.576359, 0.587561, 0.892301
* parabolic_fem 4 preset 1.02414, 0.660267, 0.594715, 0.557488, 0.592647, 0.539258
* parabolic_fem 8 reference 4.47934, 2.57058, 4.78568, 3.72696
* parabolic_fem 8 preset 2.73664, 1.6722, 1.17036, 1.49431

The reordered eight-rank fallback and all one- and two-rank tests compare
identical merge policies. Their timing differences illustrate substantial
run-to-run variation rather than evidence of an algorithmic effect.
The four-rank cfd1 median is still above the two-rank median. On all
three matrices eight ranks take longer than four. These results do not
demonstrate monotonic strong scaling or multi-node performance.
