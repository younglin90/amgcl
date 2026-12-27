# Adaptive ILU damping on parallel pressure problems

Baseline 1d2a0c07edecf3c93f47d6d59c1254b1a71e39b7. The power iteration is an estimate of the dominant mode of the ILU-preconditioned matrix. It cannot certify a safe upper bound. The stopping heuristic is described in pressure_auto.md. Setup fixes the damping for each level before Krylov iterations start. No iteration-dependent preconditioner is introduced into CG.

## Scope

* OpenMP pressure solves, mixed FP32 correction with FP64 residual checking and pressure CG use adaptive damping with adaptive_damping=true and the default serial_damping_iters=-1. Setting serial_damping_iters to zero restores fixed 12-step estimates. Positive overrides still affect only the original single-thread uncolored FP64 BiCGStab path. The previously implemented half-budget retry remains limited to that path. CG requires an SPD operator and fixed SPD preconditioner.
* SPD cfd_session supports adaptive estimates on construction and rebuild. Set adaptive_damping=true. Both extensions are opt-in because shorter setup does not guarantee shorter total time. General nonsymmetric sessions do not request power iterations.
* Select `mpi::relaxation::spd_ilu0<B>` for an SPD MPI AMG hierarchy. Each rank estimates on its local diagonal block, then a single MPI_MIN per level detects setup failures. The positive block scales stay local. This collective must be entered on all participating ranks. The local estimate does not include off-rank couplings. Standard MPI ILU remains available for general matrices. A positive damping_iters and adaptive_damping=false use a fixed count.
* For cuSPARSE ILU(0) on an SPD matrix, set damping_iters=12 to enable automatic estimation. Set adaptive_damping=false for a fixed count. Generic CUDA ILU defaults to zero power iterations because it also handles nonsymmetric problems. The current implementation requires the default stream. It retains a temporary copy of device coefficients, computes matrix-vector products, triangular solves and reductions on device, and checks a scalar on the host after each step. Seed generation uses the host. This path does not implement the CPU shifted pivot retry. The damping is applied by pre/post smoothing, not by raw triangular solves.

## Earlier prototype measurements

The manufactured load is A times the vector 1 + sin(0.013 i). All timed CPU solves include setup and the solver call, excluding Matrix Market parsing and the independent residual check. Run tests/pressure_modes.cpp with matrix path and b (FP64 BiCGStab), m (mixed) or c (FP64 CG). Define AMGCL_REFERENCE_ILU only on the reference build. Compile against each header tree using GCC C++17 -O1 -DAMGCL_NO_BOOST -fopenmp. Use two threads, passive waiting and binding. MPI tests/mpi_pressure_modes.cpp uses GCC -O1, two local ranks, one thread each, and maximum rank time. Use -DAMGCL_REFERENCE_ILU and argument 0 on the old headers and argument 1 on the new headers. Both request a 12-step cap and CG maximum of 300. Each rank reads the complete matrix before partitioning for this test. No inter-node scaling was measured.

The opt-in path was also tested in an earlier -O2 -march=native -DNDEBUG build. The two-pair run on cfd1 increased BiCGStab time by 17.68% and mixed time by 19.89%, while CG time fell by 33.92%. On parabolic_fem the mixed time rose by 49.98%. A separate exploratory run overlapping other jobs gave substantially different timings and is excluded from timed comparisons. The results are sensitive to compiler settings and contention. These heuristics do not guarantee speedups.

In the -O2 cfd2 test the original two-thread pressure modes all failed the positive-pivot check. Adaptive setup retried the factorization with a diagonal shift. FP64 BiCGStab, mixed and CG took 68, 70 and 182 iterations, respectively. Independent residuals were 6.71306e-9, 9.02154e-9 and 9.95135e-9. No speedup can be calculated for those failures. The original local factors also failed in the two-rank fixed setup. An experimental common damping per level reached only 9.65e-8 at the default 100 CG iterations and converged at 189 with a larger budget. The prototype local-scale MPI solver reached 8.97885e-9 at 206 iterations in the 300-iteration driver. The library CG default budget is unchanged.

CUDA 13 tests ran on a simulated H100. tests/test_cuda_ilu_device.cu checked FP32 and FP64 applications on three RHS vectors and verified early termination after five iterations. tests/cuda_pressure_modes.cu compared the fine-grid estimate against a fixed 12-iteration control. For cfd1 the adaptive estimate took 5 steps and returned damping 0.813305, vs 0.5882 for the control. The cube and duct both took 5 steps and retained unit damping. The fixed CUDA control is new because the original CUDA implementation had no such estimator. No GPU end-to-end CFD convergence or hardware timing conclusion follows.

## Final comparisons

The prototype pressure tests use both revisions compiled at -O1 without native tuning. Each has four samples per version in alternating order. The prototype MPI runs have two samples per version in reverse launch order on the second pair. Timing samples are consecutive within each mode and exclude other builds and solver jobs from this task. Wall-clock variation remains significant on this shared machine. Positive reductions indicate faster execution.

| Matrix | Mode | Iterations old / new | Worst true residual old / new | Median seconds old / new | Time reduction |
|---|---|---|---|---|---|
| cfd1.mtx | BiCGStab | 50 / 49 | 7.38642e-09 / 8.32786e-09 | 2.51951 / 2.78149 | -10.40% |
| cfd1.mtx | Mixed | 50 / 43 | 3.87505e-09 / 7.64234e-09 | 2.82980 / 1.89030 | +33.20% |
| cfd1.mtx | CG | 81 / 76 | 7.94569e-09 / 9.37808e-09 | 2.43202 / 2.25737 | +7.18% |
| parabolic_fem.mtx | BiCGStab | 8 / 8 | 7.41382e-09 / 7.41382e-09 | 2.54376 / 3.19793 | -25.72% |
| parabolic_fem.mtx | Mixed | 8 / 8 | 7.45767e-09 / 7.45767e-09 | 2.11377 / 1.68890 | +20.10% |
| parabolic_fem.mtx | CG | 13 / 13 | 8.28166e-09 / 8.28166e-09 | 2.73104 / 2.47816 | +9.26% |
| cfd1.mtx | MPI CG | 85 / 87 | 9.0703e-09 / 8.62943e-09 | 2.75619 / 2.21981 | +19.46% |
| parabolic_fem.mtx | MPI CG | 20 / 20 | 7.52682e-09 / 7.52682e-09 | 5.66483 / 5.98279 | -5.61% |
| cube.mtx | MPI CG | 8 / 8 | 7.72081e-09 / 7.72081e-09 | 0.53412 / 0.38758 | +27.44% |
| duct.mtx | MPI CG | 9 / 9 | 2.33781e-09 / 2.33781e-09 | 1.10332 / 0.51795 | +53.06% |

### Individual wall times in seconds

* cfd1.mtx BiCGStab reference [2.43491, 2.11904, 2.60411, 2.92208] adaptive [2.15737, 2.49, 3.28003, 3.07298]
* cfd1.mtx Mixed reference [3.79554, 2.77718, 2.82407, 2.83553] adaptive [1.48194, 1.76467, 2.01592, 2.27408]
* cfd1.mtx CG reference [2.0312, 2.703, 3.157, 2.16105] adaptive [1.68417, 2.31744, 2.56731, 2.19729]
* parabolic_fem.mtx BiCGStab reference [3.39856, 2.1032, 2.36551, 2.72201] adaptive [3.53361, 2.46593, 3.21881, 3.17705]
* parabolic_fem.mtx Mixed reference [1.4777, 2.34537, 2.46856, 1.88218] adaptive [1.67185, 1.41856, 1.70595, 2.28238]
* parabolic_fem.mtx CG reference [1.74219, 2.80308, 2.84412, 2.65899] adaptive [1.60502, 2.34815, 2.64206, 2.60816]
* cfd1.mtx MPI CG reference [2.67956, 2.83282] adaptive [2.18414, 2.25548]
* parabolic_fem.mtx MPI CG reference [5.77336, 5.55629] adaptive [5.01592, 6.94966]
* cube.mtx MPI CG reference [0.364201, 0.704037] adaptive [0.38611, 0.389046]
* duct.mtx MPI CG reference [1.11459, 1.09205] adaptive [0.512576, 0.523324]

## Follow-up on setup and solve regressions

The tables above describe the earlier prototype. The follow-up uses the same reference commit, GCC C++17 -O2 -march=native -DNDEBUG -fopenmp and passive waiting. OpenMP processes were bound on CPUs 4, 6, 7 and 8 with two or four workers. MPI used one thread per rank on one machine. The BiCGStab driver uses the adaptive option. The MPI driver compares standard local fixed ILU and the new SPD smoother. Timings exclude matrix input and external verification. Profiling builds additionally record each level's power count and last norm. CPU setup surrounds the solver constructor and iteration timing surrounds the solver call including clearing the initial guess. MPI setup is the maximum construction time and total is maximum elapsed time through CG. Their difference is an approximation because the slowest ranks may differ. All samples use fresh processes. One-shot times on a shared machine can vary substantially.

### What changed

* The earlier two-thread cfd1 setup stopped at 1.84433 after five products. The estimate had grown by about 18% relative to the latest value. Freezing the estimate there changed the damping from 0.5882 to 0.8133. In a four-run diagnostic BiCGStab took 53 rather than 50 steps. The final rule continues above the damping threshold while relative growth exceeds 15%. On this input the sixth product gave 2.14822 and 46 solver iterations. This is an empirical stopping test, with no certified upper bound.
* For a small, slowly moving norm, three samples can suffice if it is below 1.1, the last change is below 2% and the changes are nonincreasing. From five samples, the short estimator can stop below 1.4 if two more changes of the current magnitude would still leave the estimate below 1.5. This removes redundant power iterations on parabolic_fem. The existing heuristic is retained outside the short estimator. Uncolored adaptive FP64 BiCGStab now shares the owned sorted CSR with AMG and can use the existing half-budget correction for budgets of at least 200.
* In the diagnostic MPI parabolic_fem case the original and previous versions required 20 iterations each. Median setup rose from 3.877 to 4.103 s and estimated iteration time changed from 0.903 to 0.892 s. Fewer local power products did not remove variation in hierarchy construction. The measurement does not isolate an individual MPI collective as the cause.
* For cfd2, the original wavefront heuristic admitted an unblocked triangular schedule with 4,357 levels and about 454 work units per level at two threads. The original cutoff was 400. A parallel level solve synchronizes between consecutive levels. Explicit passive waiting makes such narrow schedules expensive. The new lower bound is 1,024 units per worker per unblocked level with passive waiting. Only triangular substitution falls back to serial execution. The cube and duct use blocked schedules and are excluded. The cfd1 schedule already fell below the original cutoff. No runtime environment variable is changed.

The earlier cfd1 MPI prototype stopped at 5 and 11 power steps on the two fine blocks, with 89 CG iterations at -O2. The new rule continued to 6 on the rapidly growing block. For parabolic_fem, the change from 12 to 5 or fewer products per large block leaves the finest-level damping at one in both cases. Independent host measurements cannot distinguish scheduling delays, bandwidth contention and time inside collectives without a hardware trace. Individual timings are not evidence of a change in network latency.

The 2-thread cfd1 first four trials gave a 33.77% slowdown. The two-thread comparisons were extended to 12 samples per version and the two-rank comparisons to eight on cfd1 and parabolic_fem. The cfd1 four-rank and generated two-rank cases were also extended to four samples per version. These include the initial measurements. The two-thread cfd2 intermediate build took 83.155 s including 78.448 s during the solve, overlapping a compiler job. That time is not a clean control and is excluded from speedup claims. Its level count and the code's barrier placement are independent of the wall timer.

### Final measurements

Times in seconds are medians. Setup and iteration medians are independent and need not sum to the median total. Positive savings indicate a shorter total. Rows with one sample are smoke tests. The reference cfd2 setup failed on nonpositive ILU pivots in the previous campaign and has no valid solve time. CPU and MPI runs use a 300-iteration limit and relative tolerance 1e-8.

| Mode | Workers | Matrix | Samples per build | Steps old / new | Max new residual | Setup old / new | Iteration old / new | Total old / new | Savings |
|---|---|---|---|---|---|---|---|---|---|
| cpu | 2 | cfd1 | 12 | 50 / 46 | 5.65867e-09 | 0.42347 / 0.53541 | 1.8331 / 1.8062 | 2.3324 / 2.2919 | +1.73% |
| cpu | 2 | parabolic_fem | 12 | 8 / 8 | 9.48883e-09 | 1.5224 / 1.1325 | 0.68508 / 0.753 | 2.2983 / 1.8995 | +17.35% |
| cpu | 2 | cfd2 | 1 | NA / 65 | 9.91472e-09 | NA / 2.077 | NA / 3.6087 | NA / 5.7329 | NA |
| cpu | 2 | cube | 1 | 4 / 4 | 2.15179e-09 | 0.57924 / 0.62968 | 0.61448 / 0.339 | 1.2123 / 0.98379 | +18.85% |
| cpu | 2 | duct | 1 | 4 / 4 | 1.67004e-09 | 1.323 / 0.82348 | 0.3535 / 0.28223 | 1.7089 / 1.12 | +34.46% |
| mpi | 2 | cfd1 | 8 | 85 / 83 | 9.46341e-09 | 0.30677 / 0.30939 | 1.1299 / 1.0178 | 1.4271 / 1.2847 | +9.98% |
| mpi | 2 | parabolic_fem | 8 | 20 / 20 | 7.52682e-09 | 4.0168 / 3.467 | 0.87834 / 1.063 | 4.8952 / 4.7683 | +2.59% |
| mpi | 2 | cfd2 | 1 | NA / 221 | 9.28991e-09 | NA / 0.35611 | NA / 6.6028 | NA / 6.9589 | NA |
| mpi | 2 | cube | 4 | 8 / 8 | 7.72081e-09 | 0.29374 / 0.28352 | 0.12749 / 0.1034 | 0.48594 / 0.38131 | +21.53% |
| mpi | 2 | duct | 4 | 9 / 9 | 2.33781e-09 | 0.37416 / 0.2921 | 0.23962 / 0.16277 | 0.59067 / 0.45487 | +22.99% |
| cpu | 4 | cfd1 | 1 | 50 / 46 | 5.65863e-09 | 0.82015 / 0.65797 | 2.4115 / 1.8875 | 3.2628 / 2.575 | +21.08% |
| cpu | 4 | parabolic_fem | 1 | 8 / 8 | 9.48883e-09 | 1.4733 / 1.4428 | 1.1076 / 0.88659 | 2.9402 / 2.386 | +18.85% |
| mpi | 4 | cfd1 | 4 | 284 / 151 | 9.36471e-09 | 0.54804 / 0.61398 | 7.6046 / 4.1691 | 8.1526 / 4.7831 | +41.33% |
| mpi | 4 | parabolic_fem | 1 | 16 / 16 | 5.6667e-09 | 7.5806 / 6.6219 | 2.4871 / 0.89127 | 10.068 / 7.5132 | +25.37% |

### Raw final wall times by launch order within each build

* cpu 2 cfd1 reference [1.46075, 3.18959, 2.09035, 2.38134, 2.40629, 2.15156, 2.61529, 2.61227, 2.22724, 2.13284, 2.5998, 2.28345] adaptive [4.20891, 2.7157, 2.12245, 3.26601, 2.16602, 2.83065, 2.15805, 2.4881, 2.38595, 2.19792, 2.00972, 2.03938]
* cpu 2 parabolic_fem reference [2.95776, 2.09683, 1.94186, 2.91311, 2.53097, 2.3402, 1.69706, 1.92827, 2.06554, 2.25635, 2.86886, 3.60891] adaptive [1.75369, 1.22435, 1.94668, 2.21138, 2.72383, 2.20141, 3.21757, 1.85228, 1.84618, 1.79871, 1.71949, 2.85578]
* cpu 2 cfd2 reference [] adaptive [5.73291]
* cpu 2 cube reference [1.21228] adaptive [0.983794]
* cpu 2 duct reference [1.70894] adaptive [1.11998]
* mpi 2 cfd1 reference [1.62904, 1.42665, 1.31088, 1.42753, 1.2239, 1.62147, 1.18339, 2.04935] adaptive [1.89357, 1.66969, 1.75241, 1.27615, 1.26585, 1.29327, 1.15681, 1.27057]
* mpi 2 parabolic_fem reference [5.01302, 4.53575, 4.7773, 4.37173, 5.60707, 5.83032, 4.49471, 5.41195] adaptive [5.03412, 6.89694, 4.66299, 4.10989, 7.83422, 4.18342, 4.32291, 4.87357]
* mpi 2 cfd2 reference [] adaptive [6.95894]
* mpi 2 cube reference [0.264213, 0.418268, 0.709123, 0.553602] adaptive [1.07079, 0.350267, 0.29703, 0.412363]
* mpi 2 duct reference [0.917946, 0.611497, 0.539781, 0.569834] adaptive [0.461725, 0.989403, 0.448008, 0.392934]
* cpu 4 cfd1 reference [3.26282] adaptive [2.57497]
* cpu 4 parabolic_fem reference [2.94024] adaptive [2.38596]
* mpi 4 cfd1 reference [3.31214, 15.0437, 11.8823, 4.4229] adaptive [5.08993, 5.64652, 2.58445, 4.47631]
* mpi 4 parabolic_fem reference [10.0677] adaptive [7.51316]
