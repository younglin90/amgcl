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
