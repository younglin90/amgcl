# Per-level MPI AMG profiling

Define `AMGCL_MPI_LEVEL_PROFILE` consistently in all translation units using
MPI AMG. This changes the level layout. Builds without it have no additional
level state, timers or MPI calls. The profiling build adds no collectives.
Do not take a snapshot while another thread is using the same preconditioner.

    auto setup = P.level_profiles();
    P.clear_level_profiles();
    auto result = cg(P.system_matrix(), P, b, x);
    auto solve = P.level_profiles();
    std::ofstream out("rank-" + std::to_string(comm.rank) + ".csv");
    amgcl::mpi::write_level_profile(out, comm.rank, solve);

Both snapshots are rank-local. CSV uses one row per visited phase. Inactive
ranks can have shorter histories after a communicator split. Match rows by
level and phase, retaining the active rank count. Do not reduce a variable
number of records on the parent communicator without first matching them.

The setup phase measures the level constructor body, including local sorting
and relaxation or direct solver construction. Coarsening covers transfer
operators, Galerkin construction and repartition. Rebuild has its own phase.
Setup excludes initial allocations, backend migration and communicator
splitting. Solve phases cover pre and post smoothing blocks, residual,
restriction, prolongation and direct solve. Counts are phase visits, not
smoothing sweeps. Recursive coarse calls are measured on their own levels.
Time outside those phases, including the outer Krylov solver and K-cycle
control arithmetic, is excluded. These are host wall times. Asynchronous
device work is not synchronized.

## Selected MPI call times

Link `examples/mpi_level_profile_pmpi.cpp` once to intercept C MPI calls
using PMPI. Do not link another interceptor defining the same symbols.
Without that file the MPI subcounters remain zero. The timed calls are
Wait and Waitall, Startall, Allreduce, Gatherv and Scatterv. Their durations
are subsets of wall time, so do not sum them with wall time. Subtracting
those durations gives time outside selected calls, including local work,
other MPI functions and scheduling delays. Wait time includes late arrival.
Communication may overlap computation. No network latency or pure compute
time can be inferred from this measurement alone.

## Smoke test

Build with a C++ MPI wrapper from the repository root.

    mpicxx -std=c++17 -O1 -fopenmp -I. -DAMGCL_MPI_LEVEL_PROFILE \
        -DAMGCL_TEST_PMPI tests/test_mpi_level_profile.cpp \
        examples/mpi_level_profile_pmpi.cpp -o level_profile
    OMP_NUM_THREADS=1 mpiexec -n 2 ./level_profile profile

The optional prefix writes solve samples to `profile.ACTIVE.RANK.csv`.
For a control build omit both defines and the PMPI source. The test uses a
96 by 96 Poisson grid, smoothed aggregation, SPAI0 and CG. It verifies
the true relative residual, repeated applications, counter reset, rebuild
and active communicator splitting. It reports the maximum rank-local sum
of construction and CG times, excluding warmup, rebuild and verification.
These small solves check instrumentation and do not establish speedup.
