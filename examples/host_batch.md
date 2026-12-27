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
