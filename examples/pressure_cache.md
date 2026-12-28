# Cache ordering and host matrix products

Compile tests/pressure_cache.cpp with GCC -O2 -std=c++17 -DNDEBUG -fopenmp
and run with a symmetric Matrix Market input. Set OMP_WAIT_POLICY=PASSIVE
and pin one or four threads. The original pressure problem and its
permuted copy use equal tolerances. The timer includes order selection,
permutation, hierarchy construction, solution and inverse permutation.
Check the residual on the original matrix after timing.

Mean of two observations per case in forward then reverse order on a
shared virtual machine. The last column is a separate microbenchmark.
It includes the operator constructor, output allocation and 32 FP64
matrix products, using native CSR, weighted CSR and automatic selection.
The automatic choice here was SELL. Matrix products use the original
ordering in all three modes. Product errors were below 1e-12 relative
to the original CSR reference.

| Matrix | Threads | Iterations original / reordered | Total s original / reordered | 32 products with setup ms native / weighted / automatic |
|---|---:|---:|---:|---:|
| cfd1 | 1 | 49 / 60 | 2.110 / 2.526 | 83.4 / 78.2 / 69.1 |
| cfd2 | 1 | 67 / 80 | 5.743 / 5.900 | 121.8 / 360.1 / 139.6 |
| parabolic_fem | 1 | 8 / 3 | 2.216 / 1.810 | 241.8 / 417.3 / 180.7 |
| cfd1 | 4 | 50 / 78 | 3.484 / 4.819 | 126.8 / 86.2 / 91.7 |
| cfd2 | 4 | 69 / 80 | 6.999 / 7.524 | 152.0 / 148.0 / 142.4 |
| parabolic_fem | 4 | 8 / 3 | 2.494 / 2.181 | 214.8 / 300.4 / 444.1 |

The number of distinct input-vector lines per window, summed over all
64-row windows, fell from 80,228 to 66,096 on cfd1, from 96,394 to
94,602 on cfd2 and from 563,772 to 229,425 on parabolic_fem.
Both cfd matrices required more solver iterations after breadth-first
ordering. Reverse degree ordering improved the parabolic_fem solve.
The cache score alone cannot predict the effect of changing the order
of incomplete elimination or aggregation. Pressure solves keep the
input order by default. The product timings are sensitive to scheduling,
including a 0.600 s weighted CSR outlier on cfd2 with one thread.

## Single RHS SIMD and solver convergence

The following separate FP64 CG experiment compares native CSR and
sliced SELL for the outer operator only. Inputs are sorted 32-bit
column CSR. The AMG preconditioner always uses CSR with smoothed
aggregation, a coarse threshold of 500, SPD pivot retry and adaptive
ILU damping capped at 12 estimates. The load is A times 1+sin(0.013 i).
Each policy starts at zero with a new preconditioner. All 24 original
CSR relative residuals passed 1e-8. Total includes operator conversion
and setup. Each pair is CSR / SELL, mean seconds over two ABBA samples
on a shared virtual machine using GCC -O3 with OpenMP passive waiting.

| Matrix | Threads | Iterations | Solve s | Total s |
|---|---:|---:|---:|---:|
| cfd1 | 1 | 79 / 79 | 1.787 / 1.618 | 2.160 / 1.965 |
| parabolic_fem | 1 | 13 / 13 | 0.745 / 0.729 | 2.419 / 2.234 |
| cfd2 | 1 | 182 / 182 | 5.982 / 5.486 | 6.608 / 6.016 |
| cfd1 | 4 | 76 / 79 | 1.456 / 1.842 | 2.849 / 2.425 |
| parabolic_fem | 4 | 13 / 13 | 0.908 / 0.732 | 2.420 / 1.854 |
| cfd2 | 4 | 182 / 182 | 7.838 / 8.055 | 9.843 / 10.038 |

Reproduce the solver comparison with tests/pressure_simd.cpp and a
Matrix Market file. Format 1 is native and 3 is sliced. The four-thread
cfd2 totals also include concurrent compiler activity. These short runs
do not establish a timing win.

To isolate the three extra cfd1 iterations at four threads, reuse one
AMG hierarchy for CSR, portable SELL, SIMD SELL and their reverse order.
Both CSR and portable SELL took 76 iterations with relative residual
8.95486e-9. AVX-512 SELL took 79 with 7.16947e-9. In a diagnostic build
replacing the explicit vector fused multiply-adds with multiply followed
by add and compiling with -ffp-contract=off, SIMD SELL returned to 76
and 8.95486e-9. The shift is consistent with rounding in CG from fused
products. Changing storage alone reproduced the CSR result. There is
no basis here for disabling FMA globally or for switching every CG solve
to SELL.

## Separate multiply and add trial

A follow-up used two builds of pressure_simd at f5e0d03 with the
experimental exact-zero retry. GCC used -O3 -ffp-contract=off, passive
waiting, one thread per pinned CPU and no Boost. One build kept the
explicit fused intrinsics. The other replaced the four FP32 and FP64
AVX2 and AVX-512 fmadd implementations in sell_simd.hpp with the
corresponding add(mul(a,b),c). Each build ran native, sliced, sliced,
native from scratch. All 48 solves passed the original residual check.
Values are means in seconds including setup. Each pair lists CSR / SELL.

| Matrix | Threads | Steps fused build | Steps separate build | Total fused build | Total separate build |
|---|---:|---:|---:|---:|---:|
| cfd1 | 1 | 79 / 79 | 79 / 79 | 1.1190 / 1.0892 | 1.1798 / 1.0501 |
| cfd1 | 4 | 76 / 79 | 76 / 76 | 0.7283 / 0.7835 | 0.6758 / 0.7348 |
| cfd2 | 1 | 182 / 182 | 182 / 182 | 3.7793 / 3.4279 | 3.5940 / 3.2057 |
| cfd2 | 4 | 182 / 182 | 182 / 182 | 2.5530 / 2.5950 | 2.6324 / 2.7975 |
| parabolic_fem | 1 | 13 / 13 | 13 / 13 | 1.0451 / 0.9856 | 1.0299 / 1.0183 |
| parabolic_fem | 4 | 13 / 13 | 13 / 13 | 0.6176 / 0.5318 | 0.5099 / 0.5797 |

Separate operations matched the printed CSR residuals in every case.
The three extra steps disappeared at four threads on cfd1, yet SELL
still took more total time than the matching CSR build in all three
four-thread tests. Even the CSR control varied between builds.
The SIMD kernel change was withheld.

## Optional minimum locality improvement

The overload `cache_order<>::get(A, order, min_saving)` takes a fraction
from zero to one. For example, 0.25 only permits permutations eliminating
at least one quarter of the initial line touches. The existing two-argument
API still selects any strict improvement. This filter cannot predict
convergence from cache behavior. It leaves the pressure default unchanged.

Use `pressure_cache input.mtx --guard` after building as above. The six
zero-start solves use original / unrestricted / filtered / filtered /
unrestricted / original order. The 0.25 threshold is an experimental
setting selected after the earlier three-matrix study. It rejects the
small locality gains on cfd1 and cfd2 and accepts the reverse degree
order on parabolic_fem. This is an in-sample check.

Two sweeps with different CPU placements, passive OpenMP and GCC 14.2
on a shared virtual host. Four samples per method per row. Time includes
permutation search, matrix assembly for selected orders, setup, solve
and inverse permutation. Verification uses the original input system.

| Matrix | Threads | Iterations original / unrestricted / filtered | Median total s in the same order | Worst true residual |
|---|---:|---:|---:|---:|
| cfd1 | 1 | 49 / 60 / 49 | 4.2998 / 4.2757 / 3.5689 | 9.43301e-09 |
| cfd1 | 4 | 50 / 78 / 50 | 7.2430 / 9.3346 / 7.0259 | 7.38646e-09 |
| cfd2 | 1 | 67 / 80 / 67 | 7.7151 / 9.7379 / 7.8460 | 9.92986e-09 |
| cfd2 | 4 | 69 / 80 / 69 | 11.9539 / 19.8599 / 14.8354 | 9.2381e-09 |
| parabolic_fem | 1 | 8 / 3 / 3 | 2.8395 / 2.2422 / 1.6706 | 7.41382e-09 |
| parabolic_fem | 4 | 8 / 3 / 3 | 3.7243 / 3.6167 / 2.8831 | 7.41382e-09 |

The filtered medians improved over unrestricted ordering on all six
layouts. All 72 solves passed the true residual check. The cfd1 and cfd2
iteration increases were eliminated. Both policies chose the same
parabolic_fem permutation, so its timing difference shows host noise.
For cfd2 the filtered path still took longer than skipping the search
entirely. These results support opt-in filtering of an existing ordering
request only. They do not justify enabling automatic reordering by default.

## SIMD across output components

The aligned dense-block path now stores the entries of each small
block by column. For a given input component the kernel broadcasts
one scalar and accumulates independent output components. Each scalar
output retains its original input order. Six fixed widths allow GCC
to vectorize this loop (16 and 32 byte vectors observed). The packer
also reserves the index arrays and sizes value storage once. Thus the
total change includes allocation and layout effects. The format selector,
ordinary CSR and scalar SELL kernels are unchanged.

We compared dd32b0c (A) to the new block operator (B) on one shared VM.
Each row is four independent processes, two per arm, with arithmetic
means in seconds. FP64 CG used an identity preconditioner, tolerance
1e-9, at most 300 steps and a zero initial guess. Total starts before
packing and includes solver construction and solve. It excludes generation,
input and the independent residual check against the unpacked CSR.
Use the same driver from this revision with both header trees, e.g.

```sh
g++ -std=c++17 -I"$TREE" -O3 -march=native -ffp-contract=off -fopenmp -DNDEBUG -DAMGCL_NO_BOOST tests/pressure_block_simd.cpp -o bench
export OMP_WAIT_POLICY=PASSIVE
OMP_NUM_THREADS=4 OMP_PROC_BIND=true OMP_PLACES='{0},{1},{2},{3}' ./bench 4 grid 28
OMP_NUM_THREADS=1 taskset -c 3 ./bench 2 matrix cfd1.mtx
```

### Shifted seven-point diffusion on 28 cubed cells

ABBA order with contraction disabled. The one-thread runs used CPU 0.
The two driver modes were originally compiled separately.

| Width | Threads | Rows | Steps | Worst true relative residual | Pack s A / B | Solve s A / B | Total s A / B | Change |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 2 | 1 | 43904 | 54 | 6.432024032e-10 | 0.02643 / 0.01352 | 0.13559 / 0.04229 | 0.16202 / 0.05581 | -65.6% |
| 3 | 1 | 65856 | 56 | 9.527102627e-10 | 0.03077 / 0.02160 | 0.09601 / 0.05706 | 0.12678 / 0.07865 | -38.0% |
| 4 | 1 | 87808 | 58 | 7.110870278e-10 | 0.07222 / 0.03666 | 0.14427 / 0.09445 | 0.21649 / 0.13111 | -39.4% |
| 5 | 1 | 109760 | 59 | 7.923066495e-10 | 0.09714 / 0.06764 | 0.30857 / 0.16462 | 0.40570 / 0.23226 | -42.8% |
| 6 | 1 | 131712 | 60 | 9.110359999e-10 | 0.12816 / 0.08847 | 0.46879 / 0.35361 | 0.59695 / 0.44208 | -25.9% |
| 8 | 1 | 175616 | 63 | 7.833026665e-10 | 0.34716 / 0.15424 | 1.08158 / 0.73924 | 1.42874 / 0.89348 | -37.5% |
| 2 | 4 | 43904 | 54 | 6.432023964e-10 | 0.01664 / 0.00937 | 0.08951 / 0.06740 | 0.10616 / 0.07676 | -27.7% |
| 3 | 4 | 65856 | 56 | 9.527102701e-10 | 0.02838 / 0.02324 | 0.14724 / 0.08922 | 0.17562 / 0.11246 | -36.0% |
| 4 | 4 | 87808 | 58 | 7.11087028e-10 | 0.11660 / 0.03817 | 0.18215 / 0.12911 | 0.29875 / 0.16729 | -44.0% |
| 5 | 4 | 109760 | 59 | 7.923066656e-10 | 0.08232 / 0.06378 | 0.29951 / 0.19140 | 0.38183 / 0.25518 | -33.2% |
| 6 | 4 | 131712 | 60 | 9.110359966e-10 | 0.12065 / 0.08579 | 0.29567 / 0.23861 | 0.41632 / 0.32440 | -22.1% |
| 8 | 4 | 175616 | 63 | 7.833026771e-10 | 0.35570 / 0.24200 | 0.60377 / 0.45015 | 0.95947 / 0.69214 | -27.9% |

### Coupled systems derived from three sparse operators

ABBA order on one thread with contraction disabled. These are manufactured
systems. We diagonally scale each operator on both sides by the inverse
square roots of its diagonal, add 0.2 I and take the Kronecker product
with a small dense SPD matrix. Neither these loads nor the grid loads
are production CFD histories.

| Width | Source | Rows | Steps | Worst true relative residual | Pack s A / B | Solve s A / B | Total s A / B | Change |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 2 | cfd1 | 141312 | 61 | 9.506843938e-10 | 0.21779 / 0.15216 | 1.07669 / 0.90803 | 1.29448 / 1.06019 | -18.1% |
| 4 | cfd1 | 282624 | 65 | 8.684264715e-10 | 1.45539 / 0.77223 | 3.45234 / 2.38628 | 4.90773 / 3.15851 | -35.6% |
| 2 | cfd2 | 246880 | 65 | 9.435179217e-10 | 0.49299 / 0.28259 | 2.50666 / 1.55357 | 2.99964 / 1.83616 | -38.8% |
| 4 | cfd2 | 493760 | 69 | 8.310032002e-10 | 2.75314 / 1.68387 | 7.36198 / 5.10196 | 10.11512 / 6.78582 | -32.9% |
| 2 | parabolic_fem | 1051650 | 34 | 5.920474758e-10 | 0.66506 / 0.47203 | 1.99178 / 1.65528 | 2.65685 / 2.12732 | -19.9% |
| 4 | parabolic_fem | 2103300 | 36 | 8.244887424e-10 | 3.23533 / 2.17959 | 5.87200 / 3.78033 | 9.10732 / 5.95992 | -34.6% |

### Native contraction control

We removed `-ffp-contract=off` and repeated the grid comparison in BAAB
order on CPU 0 with the combined driver. Fused multiply-add decisions
can change the last digits of the residual.

| Width | Threads | Rows | Steps | Worst true relative residual | Pack s A / B | Solve s A / B | Total s A / B | Change |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 2 | 1 | 43904 | 54 | 6.432024095e-10 | 0.01955 / 0.02077 | 0.05626 / 0.04831 | 0.07580 / 0.06908 | -8.9% |
| 3 | 1 | 65856 | 56 | 9.527102687e-10 | 0.02826 / 0.05007 | 0.09902 / 0.06317 | 0.12727 / 0.11323 | -11.0% |
| 4 | 1 | 87808 | 58 | 7.110870307e-10 | 0.05655 / 0.03888 | 0.14956 / 0.09416 | 0.20611 / 0.13303 | -35.5% |
| 5 | 1 | 109760 | 59 | 7.923066526e-10 | 0.17147 / 0.05989 | 0.24875 / 0.14832 | 0.42022 / 0.20821 | -50.5% |
| 6 | 1 | 131712 | 60 | 9.110360031e-10 | 0.10883 / 0.08796 | 0.51338 / 0.21929 | 0.62221 / 0.30725 | -50.6% |
| 8 | 1 | 175616 | 63 | 7.833026738e-10 | 0.31592 / 0.16028 | 0.97465 / 0.76456 | 1.29058 / 0.92485 | -28.3% |

All 96 timed solves matched steps within layout, and the independent
residuals were below 1e-9. With contraction disabled the printed residuals
also matched within each layout. Mean total decreased in each block of
four, though individual measurements varied. These data do not establish
a speedup for scalar matrices, different compilers or unseen processors.
The block test also compares products and residuals against CSR for
all widths with empty rows and nonzero accumulation coefficients.
