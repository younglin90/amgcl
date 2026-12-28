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

## Eight-column product throughput

Build tests/host_products.cpp with -O3 -march=native -DNDEBUG -std=c++17
-fopenmp -DAMGCL_NO_BOOST and pass a square Matrix Market matrix. In
each sample the same eight FP64 right-hand sides are used twelve times,
with the previous output scaled by 0.25 after the first product.
The reference uses eight independent builtin SpMV calls per repetition.
The alternative is the interleaved host_batch product already available
at 2cd6821. Every output entry matched to 1e-11 times one plus its
absolute reference value. Each row reports medians over four samples
per layout in ABBA BAAB order with pinned CPUs and passive waiting.

The rates count two operations per nonzero per RHS and measure the
product loop alone. Total time also includes allocation and packing
of the interleaved inputs and outputs and unpacking the final result.
Both methods start with preallocated independent vectors. File input,
shared input generation, result verification and deallocation are
excluded. These are throughput measurements for repeated products.
They do not imply a speedup for one application or one RHS.

| Matrix | Workers | Independent GFLOP/s | Batch GFLOP/s | Independent ms | Batch ms | Change |
|---|---:|---:|---:|---:|---:|---:|
| cfd1 | 1 | 2.49 | 5.17 | 140.91 | 71.12 | -49.5% |
| cfd2 | 1 | 2.33 | 4.71 | 254.75 | 138.96 | -45.5% |
| parabolic_fem | 1 | 1.32 | 2.07 | 535.42 | 393.02 | -26.6% |
| cfd1 | 4 | 5.73 | 15.21 | 61.30 | 24.83 | -59.5% |
| cfd2 | 4 | 4.67 | 15.78 | 127.03 | 39.34 | -69.0% |
| parabolic_fem | 4 | 2.62 | 5.33 | 268.82 | 161.52 | -39.9% |
| cfd1 | 8 | 6.93 | 20.58 | 50.67 | 18.55 | -63.4% |
| cfd2 | 8 | 4.82 | 21.85 | 123.08 | 31.36 | -74.5% |
| parabolic_fem | 8 | 2.95 | 7.43 | 239.05 | 115.58 | -51.6% |

## Zero-start and checked Jacobi sweeps

For a zero initial guess, `op.jacobi_zero(A,inv,b,x,tmp,steps,omega)`
does not read the initial contents of either work vector. With zero
steps it clears x. Otherwise it computes the first update directly
from the inverse diagonal and b and uses one team across the sweeps.
As with jacobi, odd counts exchange the storage of x and tmp.
Use finite data and an appropriate damping factor.

`auto rr = op.jacobi_check(A,inv,b,x,tmp,omega);` returns squared
residual norms **at x**. It also writes one further Jacobi update
into tmp. Keep x on convergence. To continue for four sweeps,
swap x with tmp and run three ordinary sweeps. Do not count the
speculative update if it is discarded. The result vector tmp must
be distinct from the input vectors. These are opt-in operations.

Compile tests/host_zero.cpp with GCC -O3 -march=native -DNDEBUG
-fopenmp -DAMGCL_NO_BOOST -std=c++17 and supply a square SPD Matrix
Market input with a positive diagonal. Use passive waiting, close
binding and one worker per consecutive virtual CPU starting at zero.
The driver compares independent single sweeps (A), four sweeps per
team (B) and a zero start with checked continuation (C). Each sample
includes initialization, sweeps and stopping checks. Input, common
matrix setup, RHS formation, workspace allocation and comparison of
the final vectors are outside the timer.

Case 0 runs four smoothing sweeps on the original matrix. Case 1
adds twice the absolute off-diagonal row sum to each diagonal as
a manufactured convergence test. It checks the worst relative
residual across lanes every four steps against 1e-8. This is not
a convergence result for the original system.

With fixed damping 0.7 the original cfd1 and cfd2 had single-RHS
relative residuals of 25.24 and 57.91 after four steps in all three
paths. The driver bounds damping by 1.6 divided by the infinity
norm of D^(-1/2) A D^(-1/2), where D is the positive diagonal.
This bounds the eigenvalues of the symmetrically scaled SPD matrix
and hence those of the similar Jacobi-scaled operator. With the
same bound in all paths, damping fell to 0.17937 and 0.18160,
respectively. The residuals fell to 0.206 and 0.168. For parabolic_fem
the cap remained 0.7. This choice is confined to the benchmark.

The first implementation only skipped the zero product. It lost
time against B in seven of 18 manufactured solve cases. Sharing the
residual product with the next step cut the number of products from
25 to 20 for a 20-step solve and from 40 to 32 for 32 steps. A final
speculative vector update is included. All times below are medians.
The first four samples per mode showed a 6.3% slowdown vs B for
one-thread cfd2 with eight RHS and 2.6% for eight-thread cfd1 with
one RHS on case 1. If either A or B beat C, we repeated the entire
matrix and thread combination twice and retained all samples.
The change column compares C with B. Solutions were compared
componentwise to 1e-12.

| Matrix | Workers | Case | RHS | Samples/mode | Steps | Worst relative residual | A ms | B ms | C ms | Change |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| cfd1 | 1 | 0 | 1 | 12 | 4 | 0.206016 | 7.81 | 7.38 | 6.17 | -16.4% |
| cfd1 | 1 | 0 | 8 | 12 | 4 | 0.181121 | 31.58 | 32.07 | 26.02 | -18.9% |
| cfd1 | 1 | 1 | 1 | 12 | 20 | 4.62564e-09 | 40.75 | 40.39 | 33.39 | -17.3% |
| cfd1 | 1 | 1 | 8 | 12 | 20 | 4.51314e-09 | 169.95 | 159.18 | 143.05 | -10.1% |
| cfd2 | 1 | 0 | 1 | 12 | 4 | 0.167667 | 15.20 | 15.48 | 12.59 | -18.7% |
| cfd2 | 1 | 0 | 8 | 12 | 4 | 0.195442 | 54.08 | 51.38 | 42.03 | -18.2% |
| cfd2 | 1 | 1 | 1 | 12 | 20 | 3.17852e-09 | 76.38 | 78.92 | 64.92 | -17.7% |
| cfd2 | 1 | 1 | 8 | 12 | 20 | 3.08066e-09 | 254.37 | 251.01 | 228.78 | -8.9% |
| parabolic_fem | 1 | 0 | 1 | 4 | 4 | 0.0604731 | 33.09 | 31.24 | 24.71 | -20.9% |
| parabolic_fem | 1 | 0 | 8 | 4 | 4 | 0.0489013 | 160.28 | 161.87 | 132.84 | -17.9% |
| parabolic_fem | 1 | 1 | 1 | 4 | 32 | 1.30792e-09 | 261.84 | 272.27 | 255.99 | -6.0% |
| parabolic_fem | 1 | 1 | 8 | 4 | 32 | 1.28609e-09 | 1219.32 | 1210.70 | 1069.55 | -11.7% |
| cfd1 | 4 | 0 | 1 | 4 | 4 | 0.206016 | 3.32 | 3.40 | 2.65 | -22.2% |
| cfd1 | 4 | 0 | 8 | 4 | 4 | 0.181121 | 10.60 | 10.38 | 7.80 | -24.9% |
| cfd1 | 4 | 1 | 1 | 4 | 20 | 4.62564e-09 | 17.83 | 17.56 | 13.93 | -20.7% |
| cfd1 | 4 | 1 | 8 | 4 | 20 | 4.51314e-09 | 49.07 | 48.13 | 38.71 | -19.6% |
| cfd2 | 4 | 0 | 1 | 4 | 4 | 0.167667 | 8.91 | 7.90 | 5.16 | -34.7% |
| cfd2 | 4 | 0 | 8 | 4 | 4 | 0.195442 | 20.86 | 16.58 | 14.30 | -13.8% |
| cfd2 | 4 | 1 | 1 | 4 | 20 | 3.17852e-09 | 30.80 | 29.76 | 23.57 | -20.8% |
| cfd2 | 4 | 1 | 8 | 4 | 20 | 3.08066e-09 | 85.19 | 83.37 | 69.05 | -17.2% |
| parabolic_fem | 4 | 0 | 1 | 4 | 4 | 0.0604731 | 16.23 | 16.96 | 11.76 | -30.6% |
| parabolic_fem | 4 | 0 | 8 | 4 | 4 | 0.0489013 | 68.16 | 71.24 | 57.65 | -19.1% |
| parabolic_fem | 4 | 1 | 1 | 4 | 32 | 1.30792e-09 | 105.72 | 102.41 | 82.64 | -19.3% |
| parabolic_fem | 4 | 1 | 8 | 4 | 32 | 1.28609e-09 | 523.01 | 500.78 | 458.09 | -8.5% |
| cfd1 | 8 | 0 | 1 | 12 | 4 | 0.206016 | 3.71 | 3.46 | 3.20 | -7.4% |
| cfd1 | 8 | 0 | 8 | 12 | 4 | 0.181121 | 10.28 | 9.02 | 7.81 | -13.5% |
| cfd1 | 8 | 1 | 1 | 12 | 20 | 4.62564e-09 | 21.44 | 16.57 | 14.93 | -9.9% |
| cfd1 | 8 | 1 | 8 | 12 | 20 | 4.51314e-09 | 47.48 | 43.92 | 34.19 | -22.2% |
| cfd2 | 8 | 0 | 1 | 12 | 4 | 0.167667 | 7.62 | 7.74 | 6.35 | -18.0% |
| cfd2 | 8 | 0 | 8 | 12 | 4 | 0.195442 | 14.23 | 12.38 | 11.59 | -6.4% |
| cfd2 | 8 | 1 | 1 | 12 | 20 | 3.17852e-09 | 36.45 | 36.22 | 29.62 | -18.2% |
| cfd2 | 8 | 1 | 8 | 12 | 20 | 3.08066e-09 | 76.84 | 70.08 | 61.67 | -12.0% |
| parabolic_fem | 8 | 0 | 1 | 4 | 4 | 0.0604731 | 14.27 | 13.75 | 12.66 | -7.9% |
| parabolic_fem | 8 | 0 | 8 | 4 | 4 | 0.0489013 | 58.97 | 57.45 | 50.27 | -12.5% |
| parabolic_fem | 8 | 1 | 1 | 4 | 32 | 1.30792e-09 | 103.70 | 100.43 | 95.68 | -4.7% |
| parabolic_fem | 8 | 1 | 8 | 4 | 32 | 1.28609e-09 | 459.54 | 467.41 | 351.35 | -24.8% |

A separate control compiled the unmodified B kernel from 2cd6821
under a different class name alongside C. We ran ABBA BAAB, with A
denoting the previous kernel in this control only. Three eight-worker
cases showed increases on the first launch (15.9% on cfd2 scalar and
9.6% on parabolic_fem eight-RHS smoothing, 2.9% on cfd1 eight-RHS
shifted solve). We reran all eight-worker cases twice. Including
the initial observations, 240 smoothing samples and 240 solve samples
matched on steps and reported residuals. Across the 18 configurations
per case, C reduced median smoothing time by 3.4–34.2% and manufactured
solve time by 11.3–30.2%. This compares the combination of team reuse
and saved matrix products with a kernel that already reused teams.
Team reuse by itself did not consistently beat separate calls.

## Synchronization cost in triangular solves

The optional sixth constructor argument of host_batch<K>::triangular
sets a minimum average work per worker per dependency level. Its default
of zero retains the previous level selection test. Work in each direction
is K times the sum of rows and strict nonzeros. Both directions must
pass. When the forward schedule already fails, the backward schedule is
no longer built. Independent residue strips do not have per-level
barriers and bypass this additional threshold.

    using Batch = amgcl::backend::host_batch<8>;
    Batch::triangular factors(L, U, inverse_diagonal, 32768, true, 32768);
    x = b;
    factors.solve(x);

A separate experiment read b directly during the forward solve.
On parabolic_fem it was 18.9% slower with one worker and eight RHS
after twelve samples per implementation. That change was withheld.
Both measured versions below copy b into x and use the existing
in-place kernels.

### Factor systems from pressure matrices

Compile tests/host_triangular.cpp with GCC -O3 -march=native -fopenmp
-std=c++17 -DNDEBUG -DAMGCL_NO_BOOST and pass the original matrix path.
The driver compares a copy followed by the existing in-place solve
with the same operations using a threshold of 32768. For the revision
comparison we compiled the original host_batch class from 93e1179
under a separate name in the same driver. The run order was ABBA BAAB.
Threads were pinned to consecutive virtual CPUs with passive waiting.

Let D be the diagonal of A. The lower factor is I plus the strict lower
part of A scaled on the right by inverse D. The upper factor is D plus
the strict upper part. Each trial constructs a known right-hand side
from this product and checks the relative residual of the product
for every lane after eight applications. Each output also matched
the reference solve to absolute tolerance 1e-12. Times include
validation, schedule setup and all eight solves. Building the factors,
forming the RHS and independently checking the result are excluded.
This measures symmetric Gauss-Seidel factor solves, not convergence
of a Krylov solver for the original A.

At four and eight workers the lower and upper schedules each had
4340 levels on cfd1, 4357 on cfd2 and seven on parabolic_fem.
For cfd1 at eight workers, the scalar work per worker per level was
27.35. Multiplying by eight lanes raised this to 218.8, just above
the previous heuristic of 200. Taking this path incurred 8680 team
barriers per solve. The optional 32768 threshold avoids these barriers
on both cfd systems and keeps the parallel schedule on parabolic_fem
where even a single lane provides 37504 work units per worker per
level at eight workers.

The old / new columns give medians in milliseconds. We repeated all
unchanged team sizes twice, including cases where the team was
already serial. In particular the first four samples showed 11.5%
higher total time on cfd1 for one lane at eight requested threads
and 21.2% on parabolic_fem at the same settings. All observations
are included. The single-worker runs never enter schedule selection.
Their timing variation should not be attributed to this threshold.

| Matrix | Requested | RHS | Actual workers | Samples/version | Worst relative residual | Setup ms | Total ms | Change |
|---|---:|---:|---|---:|---:|---|---|---:|
| cfd1 | 1 | 1 | 1 / 1 | 12 | 2.42e-16 | 1.64 / 1.57 | 16.64 / 17.04 | +2.4% |
| cfd1 | 1 | 8 | 1 / 1 | 12 | 2.05e-16 | 1.66 / 1.54 | 39.86 / 41.71 | +4.7% |
| cfd1 | 4 | 1 | 1 / 1 | 12 | 2.42e-16 | 5.02 / 3.25 | 21.64 / 18.02 | -16.7% |
| cfd1 | 4 | 8 | 4 / 1 | 4 | 2.05e-16 | 5.68 / 3.30 | 1555.34 / 28.16 | -98.2% |
| cfd1 | 8 | 1 | 1 / 1 | 12 | 2.42e-16 | 5.92 / 4.33 | 22.22 / 21.57 | -2.9% |
| cfd1 | 8 | 8 | 8 / 1 | 4 | 2.05e-16 | 6.62 / 3.28 | 5671.52 / 30.89 | -99.5% |
| cfd2 | 1 | 1 | 1 / 1 | 12 | 1.95e-16 | 2.37 / 2.51 | 35.18 / 30.99 | -11.9% |
| cfd2 | 1 | 8 | 1 / 1 | 12 | 1.98e-16 | 2.27 / 2.78 | 80.21 / 78.51 | -2.1% |
| cfd2 | 4 | 1 | 1 / 1 | 12 | 1.95e-16 | 11.02 / 5.88 | 40.19 / 33.63 | -16.3% |
| cfd2 | 4 | 8 | 4 / 1 | 4 | 1.98e-16 | 12.63 / 5.80 | 1698.19 / 57.54 | -96.6% |
| cfd2 | 8 | 1 | 1 / 1 | 12 | 1.95e-16 | 10.79 / 4.80 | 37.14 / 30.95 | -16.7% |
| cfd2 | 8 | 8 | 8 / 1 | 4 | 1.98e-16 | 9.92 / 4.68 | 3067.72 / 50.38 | -98.4% |
| parabolic_fem | 1 | 1 | 1 / 1 | 12 | 1.56e-16 | 2.83 / 2.87 | 47.33 / 50.92 | +7.6% |
| parabolic_fem | 1 | 8 | 1 / 1 | 12 | 1.48e-16 | 2.72 / 2.52 | 194.07 / 211.10 | +8.8% |
| parabolic_fem | 4 | 1 | 4 / 4 | 12 | 1.56e-16 | 25.86 / 24.47 | 80.32 / 80.92 | +0.7% |
| parabolic_fem | 4 | 8 | 4 / 4 | 12 | 1.48e-16 | 26.70 / 25.42 | 209.27 / 214.01 | +2.3% |
| parabolic_fem | 8 | 1 | 8 / 8 | 12 | 1.56e-16 | 26.09 / 27.52 | 103.29 / 81.66 | -20.9% |
| parabolic_fem | 8 | 8 | 8 / 8 | 12 | 1.48e-16 | 26.95 / 24.08 | 203.09 / 184.05 | -9.4% |

The four changed team sizes reduced total time by 96.6–99.5%.
At four or eight requested workers the scalar cfd cases selected
serial execution in both versions but avoided an unused backward
schedule, reducing setup time. No speedup is claimed for the
unchanged parallel layouts, which varied from -20.9% to +2.3%.
The threshold is optional because barrier cost depends on the runtime,
waiting policy and available CPUs. Fixed and dynamic OpenMP tests at
1/2/4/8 threads and the serial build also checked a forced serial
fallback and independent strips with a maximal threshold.
