# Coupled pressure and velocity regression

The manufactured periodic problem in `tests/test_coupled_flow.cpp`
stores pressure and the two outgoing face velocities in each cell.
Its continuity equation is 0.02 p + D u, where D takes backward face
differences. Momentum uses the corresponding forward gradient -Dᵀ p,
a unit mass term, a five-point negative Laplacian with coefficient 0.25
and a backward upwind difference with coefficient 0 or 0.75.
The pressure mass term fixes the pressure gauge and changes the equation.
This test does not cover a singular incompressible pressure operator.

The right-hand side is the matrix applied to a known periodic solution.
Every case starts at zero and uses FP64 FGMRES with restart 60, maximum
1200 iterations and tolerance 1e-9. The harness independently computes
the norm of b - A x relative to b, and the solution error relative to the
exact solution. Both must pass, with limits 1.01e-9 and 1e-7 respectively.
The default test uses a 12 by 12 grid.

The four methods use existing AMGCL preconditioners.

* `ilu` uses a single full-system ILU(0).
* `cpr` uses three unknowns per block with ILU(0) for both stages.
* `schur` uses pressure correction with iterative velocity solves.
* `diagonal` uses the inverse velocity diagonal inside the Schur product.

Both pressure correction variants use adjust_p=2 and disable SIMPLEC.
Their inner pressure and velocity solves use FGMRES with ILU(0), a
three-iteration cap and relative tolerance 0.01.

```sh
g++ -std=c++17 -O2 -march=native -fopenmp -I. tests/test_coupled_flow.cpp -o /tmp/coupled
OMP_NUM_THREADS=1 /tmp/coupled
OMP_NUM_THREADS=1 /tmp/coupled --timing
```

The 12 by 12 tests passed with 1, 2 and 4 OpenMP workers pinned to one
logical CPU. An initial FGMRES(30) trial at zero wind ended with a relative
residual of 7.77e-8 after 240 iterations with full-system ILU(0). Raising
the restart size to 60 allowed that case to reach the unchanged target
in 118 iterations. The larger cap accommodates the 48 by 48 timing grid.

## Timing sample

GCC 14.2, one OpenMP worker pinned to logical CPU 7, shared host. All
methods use the same 6912 unknowns and start from zero. Four repetitions
rotate method order. Setup includes solver construction, excluding input
assembly and parameter selection. Total covers construction through
solver return, before independent verification. Each column reports
its own median, so the displayed times need not add exactly.

| Wind | Method | Steps | Relative residual | Relative solution error | Setup ms | Solve ms | Total ms |
|---:|---|---:|---:|---:|---:|---:|---:|
| 0 | ilu | 357 | 9.35e-10 | 7.31e-10 | 4.009 | 255.600 | 259.609 |
| 0 | cpr | 230 | 8.97e-10 | 1.07e-09 | 6.338 | 188.077 | 193.877 |
| 0 | schur | 34 | 8.02e-10 | 3.73e-09 | 11.348 | 102.462 | 116.386 |
| 0 | diagonal | 37 | 8.19e-10 | 3.4e-09 | 9.086 | 80.253 | 88.936 |
| 0.75 | ilu | 531 | 9.91e-10 | 5.4e-10 | 6.163 | 450.116 | 458.878 |
| 0.75 | cpr | 239 | 9.94e-10 | 1.05e-09 | 4.810 | 278.611 | 287.469 |
| 0.75 | schur | 18 | 7.74e-10 | 1.75e-08 | 13.146 | 76.444 | 90.750 |
| 0.75 | diagonal | 24 | 6.49e-10 | 1.7e-08 | 12.714 | 77.560 | 90.243 |

The diagonal approximation used more outer iterations in both cases.
Its median total at zero wind was lower than the iterative Schur result.
At wind 0.75 the two timings were too close to establish a ranking on
this host. These measurements compare existing algorithms on a manufactured
system. They do not establish a repository revision speedup or predict
performance on large meshes.

## Fixed inner iteration budget

The optional Schur-only mode runs the two pressure corrections for
both winds. Grid sides 48, 96 and 160 are supported. Each invocation
prints four rows with the same error tests and timing boundaries as
above. The default profile uses inner FGMRES(30). The compact profile
sets both inner restart lengths to three, equal to their fixed iteration
limit. Neither changes the outer restart length. A run that increases
the inner limit would need a fresh comparison.

```sh
export OMP_NUM_THREADS=4 OMP_WAIT_POLICY=PASSIVE
for mode in default compact compact default
do
    /tmp/coupled --schur 160 "$mode"
done
```

For N coupled unknowns the inner velocity and pressure sizes sum to N.
The two sets of Arnoldi and preconditioned vectors therefore save
2 (30 - 3) N doubles, or 31.64 MiB at N = 76800. This is a storage
calculation for the bases alone. Peak process memory was not measured.

The pilot used separate GCC -O2 -march=native executables with matching
9df77e5 solver headers and only the inner restart setting varied.
Each sample sums the four solves. The table shows separate medians of
setup and total times in milliseconds over six alternating pairs on a
shared VM with explicit logical CPU places. All 288 solves passed.
Within each thread and grid configuration the iteration counts, printed
residuals and printed solution errors matched between profiles.

| Threads | Wait | Grid side | Setup default / compact | Total default / compact |
|---:|---|---:|---:|---:|
| 1 | passive | 96 | 71.51 / 56.40 | 679.49 / 677.29 |
| 1 | passive | 160 | 233.10 / 165.47 | 2307.88 / 2188.84 |
| 4 | passive | 96 | 104.06 / 85.32 | 1341.07 / 1355.52 |
| 4 | passive | 160 | 244.48 / 151.25 | 2564.30 / 2566.17 |
| 4 | active | 96 | 44.38 / 35.40 | 463.85 / 441.11 |
| 4 | active | 160 | 160.01 / 107.25 | 1652.76 / 1541.21 |

The smaller workspace consistently lowered median setup time in this
pilot. At four threads with passive waiting, total times rose by 1.1%
and 0.07%. Active waiting can occupy CPUs between parallel regions.
No library or waiting-policy default changed.

A separate trial grouped all builtin FGMRES basis initialization into
one parallel region and removed a redundant residual allocation. On
the 96 grid, instrumented OpenMP parallel entries fell from 21765 to
20793 per four solves. Combined with compact inner storage, the 160
grid at four active workers took 1554.67 ms versus 1426.14 ms in that
trial (three samples per version). This change was withheld.

The final single-executable driver passed another 144 solves across
all three grid sizes, two pairs per configuration. On the 160 grid,
the two-run mean total with four active workers was 1457.81 ms for
default and 1747.28 ms for compact, reversing the pilot ranking.
With four passive workers it was 2772.44 and 2576.43 ms respectively.
Treat compact as a memory experiment. Neither run establishes a
general throughput improvement.
