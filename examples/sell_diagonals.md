# Diagonals in the SELL format

The `builtin_sell` backends store 16 (single precision) or 8 (double precision)
consecutive rows together. On a mesh with a regular numbering the first nonzeros
of these rows are usually in consecutive columns, and so are the second ones, and
so on. Such a chunk is now stored by diagonals:

- there is one 32-bit column per diagonal instead of one column per nonzero;
- the elements of the vector are loaded, and not gathered one by one;
- the rows that do not have a nonzero on some of the diagonals get a zero there.

This is chosen for each chunk separately, when it takes less memory than the
16-bit columns, so there is nothing to set. The other chunks, and the matrices
with an irregular numbering, are stored as before. The nonzeros of a row are added
in the same order, so the results have the same bits. As with the padding used
before, infinite elements of the vector may give NaNs in other rows of the chunk.

## Matrix-vector product

Best of 30 products in ms, 4-core Xeon virtual machine with AVX-512, before / after:

| Matrix | Values | 1 thread | 4 threads | Bytes per nonzero |
|---|---|---:|---:|---:|
| 7-point, 128^3 | double | 20.6 / 15.1 | 5.0 / 3.0 | 11.5 / 9.8 |
| 7-point, 128^3 | bfloat16 | 10.0 / 4.6 | 1.31 / 0.62 | 5.1 / 3.2 |
| 27-point, 100^3 | double | 32.0 / 20.8 | 8.8 / 6.8 | 10.8 / 9.1 |
| 27-point, 100^3 | bfloat16 | 17.0 / 8.0 | 4.5 / 0.95 | 4.5 / 2.6 |
| 7-point, 100^3, shuffled in groups of 5000 | double | 9.6 / 9.7 | 1.41 / 1.35 | 11.6 / 11.6 |
| 7-point, 100^3, shuffled in groups of 5000 | bfloat16 | 3.4 / 2.9 | 0.70 / 0.69 | 5.1 / 5.1 |

The conversion of the 7-point matrix with 128^3 rows to `bfloat16` takes 38 instead
of 26 ms on 4 threads, and 131 instead of 92 ms on 1 thread. The times are the same
within the noise for the other matrices.

## Whole solver

CG with smoothed aggregation and SPAI0, tolerance 1e-8, median of 3 interleaved
runs, ms. The number of iterations and the residuals are the same.

| Problem | Preconditioner | Threads | Setup | Solution | Preconditioner, MB |
|---|---|---:|---:|---:|---:|
| Poisson 128^3 | `builtin_sell_bf16<float>` | 4 | 606 / 655 | 480 / 416 | 244 / 206 |
| Poisson 128^3 | `builtin_sell_bf16<float>` | 1 | 1877 / 1924 | 1762 / 1393 | 244 / 206 |
| Poisson 128^3 | `builtin_sell<float>` | 4 | 683 / 678 | 549 / 461 | 328 / 292 |
| Poisson 2000^2 | `builtin_sell_bf16<float>` | 4 | 644 / 715 | 731 / 636 | 353 / 306 |

The setup times of the same binary vary by up to 14%. The copying of the matrices
alone, which is the only part that has changed, takes 10 to 35 ms more for 128^3
unknowns on 4 threads.
More than 4 cores, AVX2 processors without AVX-512 and matrices from real cases
were not measured.
