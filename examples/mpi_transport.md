# Distributed transient transport benchmark

Build the MPI test target mpi_transport. With one OpenMP thread per rank run

    mpiexec -n 4 ./mpi_transport 100 100 100 64
    mpiexec -n 4 ./mpi_transport 100 100 100 64 pipeline
    mpiexec -n 4 ./mpi_transport 250 200 200 32

The driver generates owned rows of a nonsymmetric upwind convection-diffusion
operator with an analytic discrete solution. The preconditioner is the identity.
This isolates Krylov and halo costs. It does not test AMG convergence on a
production flow case. The last integer selects local CSR width. Global IDs stay
wide. Add -DAMGCL_MPI_DIRECT_HOST_HALO when compiling to test receiving into the
builtin ghost vector. The standard packing path remains the default.

Columns are rows, ranks, local bits, iterations, recomputed relative residual,
maximum absolute solution error, maximum setup seconds and maximum total seconds.
Total includes backend transfer, releasing input storage, solver construction
and solution, excluding assembly and external verification. The pipeline
allocates workspace inside the solve, so compare total times.

## Single-host observations

FP64, GCC -O2 -march=native, Open MPI, 1M rows, 64-bit CSR. Median seconds of
two observations per method in forward and reverse order. Steal is the mean
fraction of guest CPU time lost across assigned vCPUs, summarized by median.

| Ranks | BiCGStab | Pipelined | Steal standard / pipeline |
|---:|---:|---:|---:|
| 1 | 3.326 | 2.273 | 35% / 27% |
| 2 | 2.852 | 1.842 | 47% / 34% |
| 4 | 1.150 | 1.590 | 38% / 50% |
| 8 | 5.619 | 3.809 | 58% / 50% |

All runs took 24 iterations, true relative residual below 8.81e-10.
At 10M rows, four ranks, standard BiCGStab, 64/32-bit local CSR took
8.464/11.493 seconds, and 10.107/14.535 seconds with direct receives.
Both widths took 23 iterations with residual 8.20e-10 and maximum absolute
error below 1.91e-8. These single observations and the four-rank pipeline
slowdown preclude a general speedup claim. No automatic switch is enabled.

For a pressure matrix, run tests/mpi_layout.py --workers 4 with the path to
mpi_pressure_modes and the matrix as positional arguments. The tool tries
divisors of the worker count in both orders and checks convergence. On cfd1
one rank with four threads took 3.690/3.652 s, two with two took 3.000/2.141 s,
four with one took 2.074/1.802 s. Only affinity was visible in this VM.
Repeat on an isolated host before using the result elsewhere.
