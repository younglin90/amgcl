# Multi-host regression for 16, 32 and 64 MPI ranks

Build `mpi_transport` and `mpi_pressure_modes` in each build tree with comparable
compiler, MPI and optimization options. Build `test_mpi_pipeline` in the
candidate tree. Put the binaries, this checkout, input matrices and a writable
report directory at identical absolute paths on all Linux nodes. Use a shared
filesystem for the report directory. The same Python 3.8+ interpreter path must
work everywhere. Example inside an allocation of at least two hosts capable of
running 64 bound ranks in total:

```sh
python3 tests/mpi_multihost.py /shared/ref/tests /shared/new/tests \
    --launcher 'mpiexec --map-by node --bind-to core' \
    --ranks 16 32 64 --min-hosts 2 --repeat 4 \
    --matrix /shared/cfd1.mtx --matrix /shared/cfd2.mtx \
    --output /shared/results/run01.json
```

Use a fresh output filename per run. The launcher accepts `-n COUNT`. Each
rank records its MPI launcher rank, hostname, hashed Linux boot ID and CPU
affinity before replacing the wrapper with the requested executable.
Open MPI, PMI, PMIx and Slurm rank variables are recognized. A preflight
requires distinct hostnames paired one-to-one with kernel boot identities.
Subsequent launches at the same rank count must reproduce the complete rank
mapping with disjoint CPU sets per host. The candidate hierarchical test
independently counts MPI shared-memory domains, checks reductions and runs CG
with both coarse redistribution targets and both overlap modes. Its domain
count must match the observed hosts. This guard detects logical rank splitting
on a single Linux kernel. It cannot establish physical placement of VMs or
identify network hardware.

Each build solves the same 64-bit transport grid (default 100 cubed) and
adaptive pressure cases in alternating order. One OpenMP thread per rank is
requested. Raw samples and comparisons use reference then candidate order.
Total wall time is the maximum rank time reported by each driver, including
setup and solve. Hierarchical CG samples are solve-only diagnostics in seconds.
A failed executable, missing rows, malformed timing, true relative residual
above 1e-8, or transport maximum error at least 1e-6 invalidates the run.
An increase in maximum iterations or median total time flags a regression.
The default slowdown allowance is zero. For example, `--tolerance 0.03`
allows a 3% increase. A regression and an incomplete run both exit nonzero.
`multihost_verified` indicates that all placements and runs were checked.
Only `status=passed` also passes the comparison limits.

For a functional check on one host, use the same build directory twice and
add `--smoke --ranks 2 --repeat 1 --grid 12 10 8`. This relaxes host count
and binding restrictions, omits performance comparisons, and always leaves
`multihost_verified` false. Run parser tests with
`python3 tests/test_mpi_multihost.py`.
