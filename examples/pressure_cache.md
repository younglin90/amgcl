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
