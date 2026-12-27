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
