# Single-thread pressure and accelerator validation

Reference commit 69d14f37be331008a58fe9e54f31c7dccd52fdb3. The test is one independent solve per sample. It does not use history, a prior solution, a cached hierarchy or a relaxed tolerance. The RHS is the product of Rothberg/cfd1 with the vector 1 + sin(0.013 i). A separate double precision residual check uses the input CSR after the timer stops.

## Serial FP64 setting

For the measured configuration set `amgcl::solver::pressure::params::serial_damping_iters` to 5 on the params object passed to `pressure::solve`. Zero retains the original BiCGStab path with 12 power iterations. A positive value changes setup only for one-thread uncolored FP64 BiCGStab without mixed precision. CG, coloring, mixed precision and multithreaded execution retain their setup rules.

The damping estimate depends on the matrix. In a separate one-thread diagnostic on cfd1 with a prebuilt compact CSR, power counts 1 through 4 left relative residuals around 9.1e-5 at 120 steps. Counts 5, 6, 7, 8, 9, 10, 11 and 12 took 44, 46, 48, 48, 49, 49, 49 and 50 steps respectively. The 6-step setting was tested with a row accumulator in the earlier diagnostic. The estimate caps the relaxation parameter at 1.5 divided by the estimated norm of the preconditioned operator. Fewer power iterations can underestimate this norm and destabilize smoothing. The 5-step choice was selected on this same problem. No transfer to other matrices is assumed.

## Diagnosis

The older 2.93% change cannot be assigned a unique cause retrospectively. The previous measurement had neither component timers nor a trace of the machine load. These operations are observable in the current reference.

* The uncolored FP64 path constructs the identity permutation and inverse, copies the matrix into compact CSR and sorts it. The reference then enters the AMG constructor taking a matrix by reference, which copies and sorts it again. With 1,828,364 stored entries, 70,656 rows, 32-bit columns and 64-bit offsets, the redundant CSR alone represents about 21.46 MiB of storage. The single-thread candidate shares the owned CSR and sorts only on an inversion. The external matrix remains untouched.
* GCC -O3 -march=native emitted a vmovsd store inside both inner loops of the serial ILU forward and backward substitutions. In a discarded experimental build the branch back to the next nonzero precedes that store. Its local accumulator preserves the dependency order and stores the result once per row. Assuming the complete fine-grid pattern and no discarded entries, the number of solution-element stores in a triangular pair drops from 1,828,364 to 141,312. This is a count of instructions in those loops, not a measured DRAM bandwidth reduction.
* A diagnostic using a prebuilt compact matrix rotated four configurations four times. The original implementation had median setup 0.472 s, iteration 1.977 s and total 2.454 s. Sharing alone took 2.475 s total. Sharing with row accumulation took 2.356 s. Halving damping estimation from 12 to 6 reduced iterations from 50 to 46 but took 2.557 s. The last change was rejected. Medians of components do not add to the median of the total.
* A separate candidate fused residual evaluation with forward substitution and applied the correction in the backward loop. Total median time for 18 full solves increased from 2.511 to 2.855 s. This path was removed.

## Reproduction

Run in the repository root on Linux with GCC. Use the same machine and compiler for both binaries. Avoid overlapping compilation with the measurements.

```sh
mkdir -p /tmp/amgcl-original
git archive 69d14f3 | tar -xC /tmp/amgcl-original
flags="-std=c++17 -O3 -march=native -fopenmp -DNDEBUG -DAMGCL_NO_BOOST"
g++ $flags -I/tmp/amgcl-original tests/pressure_single.cpp -o /tmp/old-pressure
g++ $flags -DAMGCL_BENCH_SERIAL_DAMPING=5 -I. tests/pressure_single.cpp -o /tmp/new-pressure
OMP_PROC_BIND=true python3 tests/validate_parallel.py single --repeat 6 \
    --before /tmp/old-pressure --after /tmp/new-pressure --matrix cfd1.mtx
```

Each pair alternates order, with three independent setups and solves per executable. Input parsing, generation of the RHS and the external residual check are excluded. Internal residual verification, matrix conversion, solver construction and destruction are included. CPU time is process CPU time. Frequency, bandwidth and cache contention can affect both timers. The driver reports raw samples and rejects an excessive median regression.

## Additional regression cases

* The closed-wall MAC test removes boundary-normal unknowns and reflects tangential velocities with an odd extension. It uses harmonic viscosity at faces, a rank-one pressure gauge and a reference Schur operator assembled by velocity solves. FGMRES with PCD or LSC passed 12 combinations of 6x6 and 10x10 cells, and viscosity contrasts 1, 10 and 100. Worst relative residual 9.633e-9, worst pressure RMS error 3.19e-8. This is a manufactured variable-viscosity Stokes case in addition to the periodic Oseen test. No industrial flow dataset was used.
* test_cuda_ilu_device checks repeated device-CSR ILU(0) applications on a tridiagonal matrix with no dropped fill. Worst sum of absolute solution errors was 4.45e-16 in FP64 and 9.54e-7 in FP32.
* cuda_grid_cg uses 256-thread blocks with grid-stride loops, device-resident recurrence scalars, two-stage reductions and a reusable workspace. The host checks completion in batches of eight iterations. Candidate convergence triggers an explicit scaled residual check. The solver assumes valid signed 32-bit device CSR and a real SPD matrix. The test checks the unscaled system independently. At 1,025 and 65,537 rows the nonzero cases took 13 and 11 iterations respectively, all below 4.0e-9 for RHS scales 1, 1e-170 and 1e155. Zero RHS, iteration limit and negative curvature were also tested.
* With AMGCL_GPU_AWARE_MPI and AMGCL_CUDA_ASYNC_HALO, Open MPI without CUDA support originally crashed in MPI_Startall. CUDA builds now consult MPIX_Query_cuda_support where available and stage through the host when it reports no support. The two-rank test reported device halo 0 and passed five updates per rank on two simulated devices. Other MPI implementations still require a compatible device-aware library when the macro is enabled.
* The MPI benchmark records the number of shared-memory domains. The optional --min-domains check prevents a local run from being counted as an inter-node test. The pipeline reuses scratch across repetitions. Simulation cannot validate physical CUDA throughput, CUDA-aware transport, RDMA, NIC affinity or scaling across nodes.

## End-to-end results

GCC with OpenMP, one bound thread, PASSIVE wait policy. Each row compares 18 baseline solves with 18 candidate solves. The reference was rerun for each experiment. The first row here tests row accumulation without fusion. The last row corresponds to the new opt-in path. All runs used BiCGStab and the original tolerance.

| Experiment | Wall median, s (old / new) | Change | Mean, s (old / new) | CPU median, s (old / new) | Steps (old / new) | Worst relative residual |
|---|---|---|---|---|---|---|
| Shared CSR and ILU accumulator, rejected | 2.370615 / 2.491420 | +5.10% | 2.406021 / 2.670987 | 2.354950 / 2.482965 | [50] / [50] | 7.38638e-09 |
| Shared CSR only | 2.469720 / 2.502230 | +1.32% | 2.558346 / 2.587091 | 2.452275 / 2.494450 | [50] / [50] | 7.38638e-09 |
| Shared CSR and five power iterations | 2.599440 / 2.422230 | -6.82% | 2.541176 / 2.416484 | 2.584300 / 2.403095 | [50] / [44] | 8.51389e-09 |

The accumulator variant failed the 5% median regression check. Its removal leaves the general ILU kernel unchanged. Large fluctuations within a binary limit attribution of small differences. The timing comparison covers this matrix and machine only.

### Shared CSR and five power iterations, raw wall times in seconds

| Pair | Launch order | Reference | Shared CSR |
|---|---|---|---|
| 1 | reference first | 2.60183, 2.76876, 2.623 | 2.30055, 2.25688, 2.38601 |
| 2 | candidate first | 2.30524, 2.81659, 2.80461 | 1.76057, 2.53801, 2.24234 |
| 3 | reference first | 2.64217, 2.64886, 2.98146 | 2.45845, 2.56709, 2.55576 |
| 4 | candidate first | 2.43864, 2.30206, 2.30495 | 2.04916, 2.25061, 1.81853 |
| 5 | reference first | 2.22072, 2.59705, 2.39401 | 2.99312, 2.90846, 2.66166 |
| 6 | candidate first | 2.66839, 2.41078, 2.21204 | 2.17609, 2.83089, 2.74254 |

The local MPI runs passed the 1e-8 residual bound for 24 strong and 24 weak scaling configurations with 1, 2 and 4 ranks and 1 and 2 threads. Each configuration had three samples. All runs found one shared-memory domain. Requiring two domains failed as expected.
