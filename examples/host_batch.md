# CPU kernels for a shared matrix and multiple right-hand sides

Include `amgcl/backend/host_batch.hpp`. The scalar CSR matrix stays in its
original representation. Store independent vectors interleaved by row, with
entry `i` of lane `k` at `K*i+k` in a `std::vector<T>`. Use a small fixed
lane count such as four or eight. This opt-in interface leaves ordinary
single-vector solvers unchanged.

```cpp
using Batch = amgcl::backend::host_batch<8,double>;
Batch op;
op.product(A,x,y,1.,0.);       // y = A x
op.residual(A,b,x,r);          // r = b - A x
op.jacobi(A,inv,b,x,tmp,3,.72);
Batch::triangular factors(L,U,D);
factors.solve(r);
```

Supply valid zero-based CSR matrices and preallocate every output. Product
and residual also accept rectangular matrices. Neither output may overwrite
the input x. Jacobi requires square A, distinct b, x and tmp, and one inverse
diagonal entry per row. Odd sweep counts swap the storage of x and tmp.
The factor solve requires immutable strictly lower L, strictly upper U
and inverse upper diagonal D that outlive the schedule. The lower diagonal
is implicitly one.

The kernels share CSR reads across lanes. Row boundaries divide cumulative
rows plus nonzeros across the actual OpenMP team. Jacobi keeps the team
between sweeps. The default grain is 32768 lane-weighted terms per worker.
The factor solve applies the existing dependency schedule and falls back to
serial traversal for narrow levels. Calls from active parallel regions use
one worker per call. Ensure that different calls own distinct outputs.

For optional symmetric reordering use
`amgcl::adapter::reorder<amgcl::reorder::cache_order<2>> transform(A);`
with `amgcl/adapter/reorder.hpp` and `amgcl/reorder/cache_order.hpp`.
The first template argument preserves contiguous groups of unknowns within
each cell. The others specify rows per window and scalar row entries per
cache line, defaulting to 64 and 8. Use 1 for the last argument with eight
interleaved doubles. Apply the permutation to each lane separately.
The heuristic scores original, breadth-first and reversed degree-sorted
traversals by distinct input lines per window. It retains the original
on a tie. This proxy excludes alignment, hardware effects and setup costs.
A changed ordering can change preconditioner convergence.

## Verification

```sh
g++ -std=c++17 -O3 -march=native -fopenmp -I. tests/test_host_batch.cpp -o /tmp/host_batch
OMP_NUM_THREADS=4 /tmp/host_batch
OMP_NUM_THREADS=1 /tmp/host_batch --timing
```

The correctness tests cover real FP32 and FP64, irregular and empty rows,
odd and even sweeps, strict triangular factors and reordered matrix action.
They passed with GCC 14.2 without OpenMP and with one, two, four and
dynamically adjusted workers on one logical CPU. The compiler reported
64-byte vectorization of the eight-lane FP64 accumulation loop.

The timing case uses 8192 rows, seven periodic stencil entries per row
and eight FP64 vectors on one logical CPU. Three invocations in ABBA order
gave six samples per path. These are wall-time medians on a shared host.

| Work | Independent builtin CSR | Interleaved |
|---|---:|---:|
| 24 sets of eight products | 15.801 ms | 6.988 ms |
| Eight damped Jacobi solves including residual checks | 102.277 ms | 48.354 ms |

Both layouts reached a maximum relative residual of 7.77627e-9 in 144
sweeps from zero, checking every eight sweeps against 1e-8. Timings
exclude setup, allocation and layout conversion. No multicore scaling,
production CFD solve, reordering speedup or end-to-end AMG speedup was
measured in this experiment.

## Independent triangular dependencies

The optional fifth constructor argument to host_batch<K>::triangular
enables inspection of both strict factors. With at least two workers the
inspector finds the greatest common divisor of every dependency distance
in both factors. When the divisor is at least the team size, rows of
different residues cannot depend on each other. Each worker owns a range
of residues for both sweeps. It can begin its own backward sweep without
waiting for unrelated rows. For diagonal factors every row is independent.
For an insufficient divisor the existing schedule and its serial fallback
still apply. Inspection is disabled by default.

    using Batch = amgcl::backend::host_batch<8>;
    Batch::triangular solve(L, U, inverse_diagonal, 32768, true);
    solve.solve(interleaved_rhs);

Build tests/host_sweep.cpp with GCC -O3 -march=native -fopenmp -std=c++17.
The manufactured factors connect rows separated by one eighth of the
row count for the large tests. Their dependencies favor independent
sweeps. The triangular timer includes validation, schedule construction
and sixteen solves, each with a fresh copy of the same input. The Jacobi
timer includes true residual checks every eight sweeps. The repeated
variant invokes one sweep per call. The persistent variant requests
eight. All runs reached a relative residual below 6.5e-10 in 40 sweeps.
The triangular tests compared all components to independent forward and
backward substitutions with tolerance 1e-13.

Medians in milliseconds on a shared VM, six samples per method with
forward and reverse order. One thread was used for the 2048-row
single-RHS triangular test at every requested team size.

| Rows | RHS | Threads | Jacobi repeated / persistent | Triangular serial / level / independent |
|---|---:|---:|---:|---:|
| 262144 | 1 | 1 | 97.04 / 106.23 | 25.57 / 28.73 / 28.72 |
| 65536 | 8 | 1 | 71.78 / 78.27 | 26.91 / 24.04 / 22.16 |
| 262144 | 1 | 2 | 106.85 / 56.09 | 29.63 / 61.77 / 21.45 |
| 65536 | 8 | 2 | 43.03 / 58.52 | 25.32 / 33.12 / 17.7 |
| 262144 | 1 | 3 | 127.48 / 101.84 | 40.17 / 85.44 / 36.96 |
| 65536 | 8 | 3 | 84.07 / 92.85 | 13.11 / 53.67 / 21.15 |
| 262144 | 1 | 4 | 131.94 / 76.87 | 38.48 / 115.03 / 51.86 |
| 65536 | 8 | 4 | 87.68 / 113.96 | 21.11 / 86.92 / 27.34 |
| 262144 | 1 | 8 | 259.95 / 194.13 | 34.2 / 239.13 / 52.29 |
| 65536 | 8 | 8 | 114.76 / 100.15 | 14.01 / 121.5 / 36.84 |

The independent option beat level scheduling on all measured parallel
teams for these factors. Serial still won several comparisons including
both eight-thread cases. At one thread the triangular implementations
use the same serial loop. These measurements do not justify a default
policy change. Additional tests covered different lower and upper
distances, coprime distances, diagonal factors, an incomplete final
strip, dynamic teams and compilation without OpenMP.

## Per-lane squared residuals

When only norms are needed, call
`auto rr = op.residual_squares(A,b,x);` and take the square root of
each entry. This optional CPU kernel computes b - A x in the input
precision and accumulates squares in double precision. The result
is unscaled. As with a direct dot product, extreme magnitudes may
underflow or overflow. Partial sums are combined in worker order.
Changing team size can change rounding. The original residual and
solver interfaces are unchanged.

The FP32 and FP64 tests compared against an explicit residual with
irregular and empty rows. Serial and fixed and dynamic OpenMP runs
passed for requested teams of 1, 2, 4 and 8. The timing probes used
GCC -O3 -march=native -DNDEBUG -fopenmp -std=c++17 on one guest,
consecutive CPU placement and passive waiting. Each launch used
ABBA BAAB order, five launches and 20 samples per method in all.
The baseline is host_batch::residual from 036c5d0 followed by a
serial sum of squares for each lane.

Each matrix sample times five FP64 checks with b formed from
x[i] = sin(0.012 i) and the iterate set to 0.97 x. All lane sums
agreed to relative tolerance 1e-11. The first launch alone showed
three slowdowns. The following medians retain that launch. These
are kernel times, excluding matrix input and RHS construction.

| Threads | Matrix | RHS | Separate ms | Fused ms | Change |
|---:|---|---:|---:|---:|---:|
| 1 | cfd1 | 1 | 7.55 | 6.62 | -12.2% |
| 1 | cfd1 | 8 | 23.91 | 21.56 | -9.8% |
| 1 | cfd2 | 1 | 13.43 | 12.52 | -6.8% |
| 1 | cfd2 | 8 | 40.25 | 38.52 | -4.3% |
| 1 | parabolic_fem | 1 | 29.19 | 26.38 | -9.6% |
| 1 | parabolic_fem | 8 | 132.18 | 109.0 | -17.5% |
| 4 | cfd1 | 1 | 3.51 | 3.06 | -12.8% |
| 4 | cfd1 | 8 | 10.31 | 9.19 | -10.8% |
| 4 | cfd2 | 1 | 7.24 | 5.87 | -18.9% |
| 4 | cfd2 | 8 | 17.55 | 15.03 | -14.3% |
| 4 | parabolic_fem | 1 | 14.82 | 11.88 | -19.8% |
| 4 | parabolic_fem | 8 | 76.66 | 60.07 | -21.6% |
| 8 | cfd1 | 1 | 3.77 | 3.33 | -11.8% |
| 8 | cfd1 | 8 | 8.9 | 8.64 | -3.0% |
| 8 | cfd2 | 1 | 7.26 | 6.54 | -9.9% |
| 8 | cfd2 | 8 | 15.27 | 12.97 | -15.1% |
| 8 | parabolic_fem | 1 | 14.29 | 11.74 | -17.8% |
| 8 | parabolic_fem | 8 | 51.64 | 36.66 | -29.0% |

In the Jacobi probe both methods used the host_sweep.cpp stencil,
eight sweeps per call and a cached squared RHS norm. The new path
sums the per-lane results for the same combined stopping test.
Times include the entire solve and checks. All 480 solves needed
40 sweeps, matched the reference solution within 1e-13 and had
relative residual below 6.5e-10.

| Threads | Rows | RHS | Separate ms | Fused ms | Change |
|---:|---:|---:|---:|---:|---:|
| 1 | 2048 | 1 | 0.22 | 0.21 | -4.7% |
| 1 | 262144 | 1 | 54.84 | 59.87 | 9.2% |
| 1 | 65536 | 8 | 27.84 | 25.44 | -8.7% |
| 2 | 2048 | 1 | 0.22 | 0.21 | -5.8% |
| 2 | 262144 | 1 | 35.92 | 34.3 | -4.5% |
| 2 | 65536 | 8 | 24.13 | 21.57 | -10.6% |
| 4 | 2048 | 1 | 0.22 | 0.21 | -7.0% |
| 4 | 262144 | 1 | 21.72 | 20.71 | -4.7% |
| 4 | 65536 | 8 | 16.71 | 14.3 | -14.4% |
| 8 | 2048 | 1 | 0.22 | 0.21 | -4.2% |
| 8 | 262144 | 1 | 26.31 | 30.26 | 15.0% |
| 8 | 65536 | 8 | 24.48 | 21.22 | -13.3% |

The two slowdowns on 262144 rows prompted a separate timed breakdown
with 32 solves per method per team. At one thread the checks fell
from 6.26 to 4.65 ms and total from 51.07 to 49.71 ms. At eight
threads checks fell from 4.14 to 2.82 ms and total from 28.05 to
25.58 ms. The slowdown did not repeat. Both probes perform the same
40 sweeps, which dominate the timing. These measurements support
the norm kernel, with uncertain single-RHS end-to-end gains.
