# Chebyshev smoother in a single pass over the matrix

A Chebyshev smoother of degree 5 multiplies by the same matrix five times. When
the matrix does not fit into the cache, it is read from the memory each time.
With `block_rows` the smoother computes all of the products in a single pass:

    precond.relax.type=chebyshev precond.relax.block_rows=1024

A thread computes the first product for a block of 1024 rows, and does the next
one for the rows with all of their neighbors ready, while these rows are still in
the cache. Each thread has its own range of rows. The rows next to the borders of
the ranges depend on the other threads and are computed last. This is the idea of
the [matrix power kernels of RACE](https://arxiv.org/abs/2309.02228), but the rows
are not reordered. The results have the same bits as without the option.

The usual order is used when

- the bandwidth is too large for the number of threads, or there are fewer blocks
  than threads;
- the number of threads has changed since the setup;
- the matrix is distributed with MPI, or the backend is not `builtin` or one of
  the `builtin_sell` backends;
- `kind=4` is used together with `optimal`.

## Solution time

CG with smoothed aggregation, degree 5, tolerance 1e-8, 4-core Xeon virtual
machine with 2 MB of L2 cache per core. Time of the solution in ms for two
interleaved runs, without and with `block_rows=1024`. The time of the same binary
varies by up to 14%, and by more in a few runs. The number of iterations is the
same.

| Problem | Preconditioner | Threads | Usual | Blocked | Change of the mean |
|---|---|---:|---:|---:|---:|
| Poisson 128^3 | `builtin_sell_bf16<float>` | 1 | 3266, 3334 | 2454, 2493 | -25% |
| Poisson 128^3 | `builtin_sell_bf16<float>` | 4 | 715, 772 | 737, 657 | -6%, noise |
| Poisson 180^3 | `builtin_sell_bf16<float>` | 4 | 3241, 3068 | 2704, 3082 | -8%, noise |
| Poisson 2000^2 | `builtin_sell_bf16<float>` | 4 | 1422, 1527 | 999, 1071 | -30% |
| Poisson 128^3 | `builtin_sell<float>` | 4 | 1031, 912 | 925, 757 | -13% |
| Poisson 128^3 | `builtin<float>`, 32-bit columns | 1 | 6022, 6042 | 5585, 5695 | -6% |
| Poisson 128^3 | `builtin<float>`, 32-bit columns | 2 | 3521, 3584 | 3179, 3208 | -10% |
| Poisson 128^3 | `builtin<float>`, 32-bit columns | 4 | 1937, 1674 | 1671, 1580 | -10% |
| Poisson 128^3 | `builtin<double>` | 4 | 2001, 2129 | 1793, 1827 | -12% |
| Poisson 2000^2 | `builtin<float>`, 32-bit columns | 4 | 3062, 3448 | 2401, 2695 | -22% |
| Poisson 64^3 | `builtin<float>`, 32-bit columns | 4 | 146, 133 | 174, 168 | +23% |
| Poisson 64^3 | `builtin_sell_bf16<float>` | 4 | 60, 65 | 68, 83 | +21% |

The matrices of the last two problems fit into the cache, and the solution takes
longer. The gain is also small in 3D on 4 threads, where the rows of several
grid layers have to stay in the cache. So the option is off by default. The setup
time does not change within the noise, and there is one more vector per level
(8 MB for 128^3 and 18 MB for 2000^2 unknowns).

More than 4 cores, NUMA machines and matrices from real cases were not tested.
