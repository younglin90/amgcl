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

## Shared-memory checks

Add `--shared-halo` to test the optional shared-memory route. Also build
`test_mpi_shared_halo` and `mpi_transport_shared` in the candidate tree.
For a full run, place consecutive ranks on each host, for example with
`--map-by slot --bind-to core` and an allocation that spans at least two
hosts at every rank count. Interleaving ranks across hosts may leave no
on-host edges for the transport stencil. A full run rejects transport
samples that do not use both shared windows and MPI fallback.

For each placement the asymmetric five-row fixture checks FP32 and FP64,
including delayed readers, forced fallback and groups of two. The harness
reconstructs expected routing counts from the placement and fixture.
It also compares reference `mpi_transport` against candidate
`mpi_transport_shared` in a separate alternating series. Shared window setup
is charged to setup and total time. Counts are collected after timing and
report values per exchange summed over ranks. For grids with at least as
many z planes as ranks, each boundary exchanges two planes in total, so
the harness also checks exact transport counts against the host order.
The same comparison thresholds apply as for the standard transport case.
Smoke runs permit one route and do not establish speed or multi-host coverage.

### Single-host validation against a175f0a

Open MPI 5.0.7, GCC 14.2, C++17, -O2, OpenMP with one thread per rank.
The asymmetric FP32 and FP64 checks passed at 1, 2, 4 and 8 ranks. At 4 and
8 ranks with two-rank groups, the fixture sent 5 shared and 25 fallback
values, and 18 shared and 108 fallback values respectively. The 48-by-48
hierarchical CG checks had true relative residual at most 8.19e-9. The
50-by-50 five-point test with diagonal 5 and neighbors -1 took 4, 5, 6 and
6 pressure iterations at those rank counts.

On a 48 by 40 by 32 transport grid with two bound ranks, four paired samples
(two ABBA blocks) all took 25 iterations with relative residual 9.39e-10 and
maximum error 4.39e-9 or less. Shared windows carried 3,840 values per
exchange. Ordinary and shared total medians were 0.4703 and 0.2807 seconds,
with ranges 0.2782–0.5338 and 0.2406–0.7778 seconds. This shared VM smoke
run is too variable to establish a speed benefit. Full multi-host validation
at 16, 32 and 64 ranks remains outstanding.

A separate 12 by 10 by 8 sanity check at 1, 4 and 8 ranks matched 16
iterations and a residual below 6.70e-10. Single ordinary/shared totals
were 0.0020/0.0040, 0.654/0.955 and 2.554/3.994 seconds. The last two
layouts oversubscribed two CPUs. Small-case setup overhead and those
slowdowns rule out an unconditional switch. The new target only measures
the existing opt-in implementation. Default solver behavior is unchanged.
