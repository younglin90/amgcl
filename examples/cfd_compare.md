# CFD matrix comparison

This example compares the same solver between upstream AMGCL (`0fe1ba0`) and
the fork (`08ea6f8`). It also switches the strength rule within the fork to
isolate its effect. The new initial guess is tested separately. Each run here
starts from zero.

## Reproduction

From the root of the fork, with a second checkout of the upstream headers:

```sh
flags="-std=c++17 -O3 -march=native -fopenmp -DNDEBUG -DAMGCL_NO_BOOST"
g++ $flags -I. examples/cfd_compare.cpp -o fork-cfd
g++ $flags -I/path/to/upstream -DAMGCL_BASELINE examples/cfd_compare.cpp -o original-cfd
export OMP_NUM_THREADS=1
for exe in ./original-cfd ./fork-cfd; do
    "$exe" sa orsirr_1/orsirr_1.mtx sherman5/sherman5.mtx cfd1/cfd1.mtx
    "$exe" cpr3 sherman5/sherman5.mtx
done
```

Use the Matrix Market archives from the SuiteSparse Matrix Collection.
The matrix names link to the source pages. The RHS is manufactured as
`b = A x*`, with `x*[j] = 1 + sin(0.013 j)` for zero-based j. This checks
the original operators under a controlled load. It does not reproduce
the physical forcing or a transient CFD trajectory.

The solver is double precision BiCGStab with smoothed aggregation, ILU(0),
and a coarse threshold of 500 rows. The driver independently recomputes
`||b - A x||₂ / ||b||₂` with the input CSR. It returns 1 if any run misses
1e-8 and 2 for invalid arguments or exceptions. A return of 1 is expected
for the full comparison. The CSV excludes a warm-up and reports three runs.
Timings exclude reading, RHS construction and residual verification. Do not
draw timing conclusions from these shared-host runs.

## Observed convergence

GCC 14.2, AMD EPYC 9V74, one OpenMP thread. Entries show iterations and true
relative residual. A star marks the iteration limit without convergence.

| Matrix | Rows | Upstream | Fork directional | Fork symmetrized |
|---|---:|---:|---:|---:|
| [HB/orsirr_1](https://sparse.tamu.edu/HB/orsirr_1) | 1,030 | 3 / 4.13e-9 | 3 / 4.13e-9 | 3 / 4.13e-9 |
| [HB/sherman5](https://sparse.tamu.edu/HB/sherman5) | 3,312 | 300* / 8.02e-3 | 300* / 3.57e-1 | 24 / 7.46e-9 |
| [Rothberg/cfd1](https://sparse.tamu.edu/Rothberg/cfd1) | 70,656 | 300* / 7.26e-8 | 300* / 6.12e-8 | 300* / 6.12e-8 |

On sherman5 the change in strength rule matters even when all other fork
settings are held fixed. The directional fork and upstream may follow
different floating-point trajectories. On the symmetric pressure matrix
cfd1 both rules give the same result and the run misses tolerance.
`eps0` sets the strength threshold to zero for a separate sensitivity check.

The `cpr3` mode assumes interleaved triples, with the first variable treated
as pressure. It uses CPR with SA/ILU(0) on pressure, ILU(0) on the full
system and FGMRES. Both checkouts reach 9.85e-9 in 40 iterations on sherman5.
This changes both the outer solver and preconditioner. It does not isolate
the cost of CPR or exercise its rebuild path.
