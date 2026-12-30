# Memory used by the setup

The peak of the memory in the AMG setup is usually reached when the coarse
operator R A P is computed on the finest level. The product A P used to be
saved for that, and it is larger than A itself with smoothed aggregation.

## Triple product

`amgcl::backend::product(R, A, P)` computes the rows of A P in order and only
keeps those that are used by the next rows of the result. Each thread has its
own ring buffer, see `amgcl/detail/triple_product.hpp`. All coarsenings that
use the Galerkin operator call it with the builtin matrices. There is nothing to
switch on.

* The result has the same bits as with two separate products.
* The buffers hold about as many rows as the bandwidth of the matrix. When the
  rows needed at the same time add up to more than half of the matrix, for
  example with randomly ordered unknowns, two products are computed as before.
* Above 16 threads the products use another algorithm, so nothing changes there.
* `amg::rebuild()` still saves A P in order to skip the symbolic part, and the
  distributed matrices have their own product.

Peak of the resident memory during the setup, without the input arrays, for
smoothed aggregation with 4 threads. Setup times are medians of 3 runs with 5 setups each on a shared
virtual machine where the times of the same binary differ by up to 10%.

| Problem | Backend | Setup before / after ms | Peak before / after MB |
|---|---|---:|---:|
| Poisson 128^3, SPAI0 | builtin, double | 775 / 799 | 1244 / 912 |
| Poisson 128^3, SPAI0 | builtin_sell_bf16, float | 762 / 783 | 1005 / 821 |
| Recirculating flow 128^3, Pe 10, ILU0 | builtin, double | 1516 / 1490 | 1263 / 1201 |
| Poisson 96^3, SPAI0 | builtin, double | 351 / 351 | 490 / 386 |
| Poisson 96^3, SPAI0 | builtin_sell_bf16, float | 368 / 410 | 418 / 352 |
| Recirculating flow 96^3, Pe 10, ILU0 | builtin, double | 554 / 553 | 603 / 528 |

With ILU0 the finished hierarchy takes almost as much as the peak.

The product alone on the finest level, median of 5:

| Problem | Threads | Two products ms | Triple product ms |
|---|---:|---:|---:|
| Poisson 96^3 | 1 | 281 | 226 |
| Poisson 96^3 | 4 | 100 | 82 |
| Recirculating flow 128^3, Pe 1e4 | 4 | 259 | 192 |
| Poisson 96^3, rows shuffled in blocks of 5000 | 4 | 209 | 144 |
| Poisson 96^3, random order | 4 | 266 | 266, two products |

More than 4 cores, matrices from real cases and NUMA machines were not tested.

## Order of the operations on a level

The relaxation and the backend copies of the matrices used to be created before
the coarse operator. They are now created after it, when its buffers are already
released, and each of the matrices in the CRS format is released as soon as its
backend copy is ready. This matters for the backends with their own storage,
and for ILU. The hierarchy does not change.

Poisson with SPAI0 and recirculating flow (Pe 10) with ILU0, 128^3, 4 threads.
The columns are the version without any of the changes, with the triple product,
and with both.

| Problem | Backend | Peak MB |
|---|---|---:|
| Poisson | builtin, double | 1244 / 912 / 904 |
| Poisson | builtin_sell_bf16, float | 1007 / 821 / 675 |
| Flow | builtin, double | 1296 / 1201 / 1174 |
| Flow | builtin_sell, float | 1212 / 997 / 783 |
