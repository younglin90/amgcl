# Optional pivoted direct solve for real CFD operators

The iterative CPU session requires nonzero diagonal entries when spd is
false. Some coupled discretizations have zero diagonal blocks. For a
fixed matrix that fits in memory, the separate amgcl/solver/umfpack.hpp
adapter can factor such systems with SuiteSparse UMFPACK. Include its
header directory and link libumfpack. The default library and test build
do not require UMFPACK. The external library has its own license.

    #include <amgcl/solver/umfpack.hpp>
    amgcl::solver::umfpack factor(A);
    std::vector<double> x;
    factor(rhs, x);
    factor(second_rhs, x);
    auto update = factor.set_matrix(next);
    factor(next_rhs, x);

Use full, finite, nonempty, square, FP64 host CSR with sorted, unique
columns. Dimensions and stored entries must fit signed 32-bit indices.
The solver owns its CSR and factors. It treats CSR as CSC of the transpose
and requests the transposed solve to recover the original system. Identical
input reuses the factors. New coefficients on the same graph reuse symbolic
analysis. A changed pattern triggers full analysis. A failed refresh leaves
the last successful matrix and factors active. A refresh can temporarily
hold both numeric factorizations. There is no automatic selection or
unbounded fallback from an iterative solve.

Set -DAMGCL_TEST_UMFPACK=ON when configuring the tests. The optional
test checks a nonsymmetric system with a missing diagonal, in-place RHS,
singular refresh, invalid values and indices, graph changes and both
compact and wide input indices. It also takes Matrix Market paths.

## Original matrices with manufactured loads

Sources in the SuiteSparse Matrix Collection include
[Goodwin_127](https://sparse.tamu.edu/Goodwin/Goodwin_127),
[af23560](https://sparse.tamu.edu/Bai/af23560),
[ex40](https://sparse.tamu.edu/FIDAP/ex40),
[orsirr_1](https://sparse.tamu.edu/HB/orsirr_1) and
[sherman5](https://sparse.tamu.edu/HB/sherman5).

Run test_umfpack with GCC -O2, one CPU, one OpenMP and BLAS thread.
Each solve uses the original matrix and b=A*x with x[i] equal to
1+sin(0.013*i+0.1*j) for loads j=0,1,2. Timings include factorization
and three solves, excluding input, load generation and the independent
residual check. The reference refactors for every RHS. The candidate
factors once. Each time is the mean over two observations in ABBA order.
The ratio compares the two uses of the same direct solver.

| Matrix | Rows | Maximum true relative residual | Refactor s | Reuse s | Speedup |
|---|---:|---:|---:|---:|---:|
| orsirr_1 | 1030 | 5.54e-16 | 0.02276 | 0.00769 | 2.96x |
| sherman5 | 3312 | 4.9e-16 | 0.05111 | 0.03063 | 1.67x |
| ex40 | 7740 | 4.07e-16 | 1.75276 | 0.39783 | 4.41x |
| af23560 | 23560 | 2.95e-16 | 5.56923 | 1.25232 | 4.45x |
| Goodwin_127 | 178437 | 4.68e-16 | 65.98270 | 23.97290 | 2.75x |

The Goodwin_127 process peaked at 1,020,364 KiB RSS including the driver
and input. Its matrix has 48,386 zero diagonal entries and ex40 has 1,824.
The general CFD session rejected both during setup. On af23560 the
default general session reached 300 iterations with relative residual
0.999935 for the first load. The direct path passed all three loads on
each matrix. The timing ratios above do not compare against failed solves.
They quantify factor reuse only. The tests do not reproduce the source
simulations or their physical right-hand sides.
