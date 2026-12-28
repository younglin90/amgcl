# Distributed breadth-first repartitioning

In mpi::partition::communication<B>::params set sparse_frontier to true
on all ranks for setup graphs with a wide halo and many BFS rounds.
The default remains false. All other search and acceptance limits apply.
A round sends only the offsets of ghosts discovered for the first time.
Their owners mark the corresponding local rows. Each ghost needs at most
one offset per traversal. Sorting offsets by peer and position keeps the
order of first visits identical to the dense flag scan. Empty messages
still match posted receives. The method uses MPI tag 1004 during setup.
The extra state includes one byte per ghost, a vector of changed offsets
and per-neighbor receive statuses.

Use one OpenMP thread per rank and a symmetric Matrix Market input.

    mpicxx -std=c++17 -O2 -DNDEBUG -fopenmp -I. tests/mpi_pressure_repartition.cpp -o repart
    python3 tests/mpi_bench_host.py -n 4 ./repart parabolic_fem.mtx

The benchmark runs original row ranges, 128 rounds, 2048 rounds and
2048 sparse rounds, then in reverse. Negative trial IDs denote sparse
rounds. Columns give trial ID, acceptance, halo before and after, rows
moved, iterations, true relative residual, partition and total seconds.
The timer starts after input and local CSR extraction. It includes
distributed matrix construction, search, accepted permutations, AMG
setup, CG and the inverse solution map. A separate residual check uses
the original distributed matrix. This experiment starts from consecutive
row ranges without the centralized pressure_order or coarse pressure
policy used in mpi_pressure_modes.

The small regression compares permutation CSR indices exactly at
1/2/3/4/8 ranks, including empty ranks and disconnected components.
The large tests use one shared VM and two observations per variant.
All times are arithmetic means of the rank maxima in seconds.

| parabolic_fem ranks | Halo before / after | Rows moved | Iterations original / dense / sparse | Partition dense / sparse | Total original / dense / sparse |
|---|---:|---:|---:|---:|---:|
| 2 | 525825 / 1536 | 259328 | 20 / 10 / 10 | 1.847 / 1.506 | 6.273 / 2.939 / 2.698 |
| 4 | 1313125 / 4100 | 391817 | 16 / 11 / 11 | 8.946 / 2.572 | 7.717 / 10.405 / 3.389 |
| 8 | 1816378 / 8471 | 459211 | 17 / 12 / 12 | 48.578 / 24.962 | 9.616 / 50.428 / 27.765 |

At 128 rounds the original layout remained in place. At 2048 the sparse
protocol reduced the cost of the accepted search in all three runs. On
eight ranks both searches still cost more than an unreordered one-shot
solve. MPI synchronization on this host is expensive and mean guest
steal during the eight-rank run was about 56%. The larger round budget
and sparse protocol are opt-in.

For cfd1 and cfd2 at four ranks the default cut fraction did not trigger
repartitioning. All modes took 93 and 218 iterations respectively.
No timing improvement can be attributed to the protocol in those cases.
The largest true relative residual across all 40 solves was 9.72e-9.

## Avoiding the intermediate communication pattern

A trial replacing frontier reductions and prefix scans with an all-gather
on up to eight ranks was withheld. The 2048-round sparse search on
parabolic_fem changed median total time by +3.31%, -0.47% and +3.98%
at two, four and eight ranks relative to 8891eb8.

The selected implementation instead calls the existing distributed
three-factor product for J * (A * I). This preserves multiplication
order and bypasses the construction of a communication pattern for
the intermediate matrix. The final distribution is unchanged. On
connected and disconnected path tests, the new result matched the
two-product reference exactly for local and remote CSR pointers,
indices and values. Tests included zero-row ranks and ran at 1, 2,
3, 4, 8 and 9 ranks on a single guest.

For a focused run, compile tests/mpi_pressure_repartition.cpp against
either set of headers with GCC -O2 -DNDEBUG -fopenmp -std=c++17.
Use one pinned worker per rank with passive waiting.

    python3 tests/mpi_bench_host.py --pin-threads -n 4 ./repart parabolic_fem.mtx --sparse
    python3 tests/mpi_bench_host.py --pin-threads -n 4 ./repart cfd2.mtx --price-migration

Both switches run two sparse 2048-round trials. The original driver
sequence remains available without switches. The first comparison
used the original driver with just those two sparse trials, before
adding the switches. The second enables the search whenever there is
a cut and charges one remote entry per moved row in the existing
score. It leaves the minimum savings and load limits unchanged.
Neither the forced search nor the migration price is a new default.

### Comparison with 8891eb8

Medians include matrix construction, partition selection, vector
remapping, AMG construction and CG through recovery of the original
solution. Each sample uses the maximum rank time. File input and
the independent residual check are excluded. Times are in seconds,
old / new. The triple series uses the ordinary cut threshold, priced
uses the migration charge above. The last column counts launches with
at most 5% CPU steal across both builds, out of all launches. All
samples are retained. All 176 solves matched on partition decision,
halo, rows moved, iterations and reported original-system residual.

| Matrix | Ranks | Series | Solves/build | Accepted | Steps | Relative residual | Partition | Total | Change | Low steal |
|---|---:|---|---:|---:|---:|---:|---|---|---:|---|
| cfd1 | 2 | priced | 4 | 0 | 83 | 9.46341e-09 | 0.0657 / 0.0711 | 1.1000 / 0.9490 | -13.7% | 3/4 |
| cfd1 | 4 | priced | 4 | 0 | 93 | 8.80025e-09 | 0.0609 / 0.0503 | 0.6628 / 0.6332 | -4.5% | 3/4 |
| cfd1 | 4 | triple | 10 | 0 | 93 | 8.80025e-09 | 0.0043 / 0.0044 | 0.6606 / 0.6592 | -0.2% | 7/10 |
| cfd1 | 8 | priced | 12 | 0 | 94 | 8.77686e-09 | 0.0406 / 0.0407 | 0.4218 / 0.4474 | +6.1% | 4/12 |
| cfd2 | 2 | priced | 4 | 0 | 141 | 9.88225e-09 | 0.0820 / 0.0814 | 2.2458 / 2.1767 | -3.1% | 3/4 |
| cfd2 | 4 | priced | 4 | 0 | 218 | 9.71599e-09 | 0.0593 / 0.0554 | 2.0654 / 1.9982 | -3.3% | 4/4 |
| cfd2 | 4 | triple | 10 | 0 | 218 | 9.71599e-09 | 0.0083 / 0.0063 | 2.1303 / 2.1534 | +1.1% | 8/10 |
| cfd2 | 8 | priced | 4 | 0 | 197 | 9.94137e-09 | 0.0770 / 0.0412 | 1.4767 / 1.0418 | -29.5% | 3/4 |
| parabolic_fem | 2 | priced | 4 | 1 | 10 | 5.94626e-09 | 0.7486 / 0.7821 | 1.4276 / 1.3976 | -2.1% | 2/4 |
| parabolic_fem | 2 | triple | 8 | 1 | 10 | 5.94626e-09 | 0.9087 / 0.7502 | 1.6012 / 1.4425 | -9.9% | 7/8 |
| parabolic_fem | 4 | priced | 4 | 1 | 11 | 2.36089e-09 | 0.8845 / 0.7204 | 1.2612 / 1.0974 | -13.0% | 4/4 |
| parabolic_fem | 4 | triple | 8 | 1 | 11 | 2.36089e-09 | 0.8522 / 0.7151 | 1.2528 / 1.0977 | -12.4% | 6/8 |
| parabolic_fem | 8 | priced | 4 | 1 | 12 | 2.09896e-09 | 0.6047 / 0.5329 | 0.8769 / 0.7554 | -13.9% | 0/4 |
| parabolic_fem | 8 | triple | 8 | 1 | 12 | 2.09896e-09 | 0.6218 / 0.5219 | 0.8808 / 0.7745 | -12.1% | 4/8 |

Forcing a search on cfd2 at four ranks with zero migration cost
reduced halo from 8789 to 7543 by moving 28410 rows. Both versions
missed tolerance at 300 steps (2.86468e-7). Charging for migration
rejected the move and restored 218 steps and 9.71599e-9. The ordinary
cut threshold skips this search. Halo alone does not predict CG work.

### Layout comparison within the new build

The full forward/reverse sequence on parabolic_fem contains 56 solves
including the 128-round control. There are two samples per layout at
one rank and four per layout elsewhere. Dense and sparse searches
returned the same iteration counts and reported residuals. Only
multi-rank cases changed layout. The one-rank time differences indicate
measurement variation including run order.

| Ranks | Halo before / after | Steps before / after | Relative residual before / after | Original s | Dense s | Sparse s |
|---:|---|---|---|---:|---:|---:|
| 1 | 0 / 0 | 14 / 14 | 3.04315e-9 / 3.04315e-9 | 1.4997 | 1.4150 | 1.2318 |
| 2 | 525825 / 1536 | 20 / 10 | 7.52682e-9 / 5.94626e-9 | 3.0866 | 1.9064 | 1.4696 |
| 4 | 1313125 / 4100 | 16 / 11 | 5.6667e-9 / 2.36089e-9 | 2.5965 | 1.8613 | 1.0247 |
| 8 | 1816378 / 8471 | 17 / 12 | 4.38089e-9 / 2.09896e-9 | 2.0608 | 1.9726 | 0.8182 |

The sparse layout comparison includes the effect of changing the
preconditioner. The smaller 9.9–12.4% gains in the triple series
isolate the implementation change at fixed layout. The results apply
to this pinned single guest and do not supersede slower runs on
other hosts.

### Control for separate process variation

For the two positive deltas, an instrumented driver evaluated both
products in one binary in ABBA BAAB order, repeated over three launches
(12 samples per method per case). At eight ranks on cfd1 with migration
pricing, median partition time went from 0.03118 to 0.02701 s and total
from 0.36931 to 0.36388 s. Both rejected the move and used 94 steps.
At four ranks on cfd2 without a forced search the changed function
was skipped entirely, yet total varied from 2.07588 to 2.04763 s.
Both took 218 steps. The separate-process slowdowns did not reproduce.
There is no evidence of a reliable total speedup for rejected or skipped
moves.

## Migration lower bound experiment

A trial based on 841efcc rejected a permutation before constructing
the inverse and triple product if the migration term alone was at
least the current communication score or strictly above the inclusive
savings budget. The remaining communication cost is nonnegative.
Unit checks at 1/2/4/8 ranks covered sparse and full searches, an
expensive move, the savings boundary and a valid permutation.

The FP64 pressure driver used the sparse 2048-round forced search
described above, with and without the bound, in ABBA order. Each
launch made two solves. These are medians of four observations per
mode. Time covers the maximum rank as above. Initial and candidate
runs used the same charge. A pruned trial did not construct the new
layout and therefore could not report a new halo. Decisions, moved
rows and iterations matched the full search. CPU placement differed
between charge groups and the host was shared. Do not compare
absolute times across groups.

### One remote entry per moved row

| Matrix | Ranks | Pruned | Accepted | Moved rows | Steps | Worst residual | Partition s A / B | Total s A / B |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| cfd1 | 2 | False | 0 | 26712 | 83 | 9.46341e-09 | 0.7600 / 1.0755 | 9.0477 / 10.4428 |
| cfd2 | 2 | False | 0 | 9480 | 141 | 9.88225e-09 | 0.8088 / 1.0948 | 17.1245 / 21.6433 |
| parabolic_fem | 2 | False | 1 | 259328 | 10 | 5.94626e-09 | 3.9449 / 3.7914 | 7.6874 / 7.4619 |
| cfd1 | 4 | False | 0 | 47197 | 93 | 8.80025e-09 | 0.7006 / 0.7358 | 7.5258 / 6.9671 |
| cfd2 | 4 | False | 0 | 28410 | 218 | 9.71599e-09 | 0.7481 / 0.7044 | 21.5365 / 22.9912 |
| parabolic_fem | 4 | False | 1 | 391817 | 11 | 2.36089e-09 | 5.8553 / 5.5951 | 8.1916 / 7.7657 |

### Four remote entries per moved row

| Matrix | Ranks | Pruned | Accepted | Moved rows | Steps | Worst residual | Partition s A / B | Total s A / B |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| cfd1 | 2 | True | 0 | 26712 | 83 | 9.46341e-09 | 0.3086 / 0.0302 | 2.9215 / 2.3372 |
| cfd2 | 2 | True | 0 | 9480 | 141 | 9.88225e-09 | 0.2271 / 0.0543 | 6.5103 / 6.5931 |
| parabolic_fem | 2 | False | 1 | 259328 | 10 | 5.94626e-09 | 1.4911 / 1.2887 | 3.1572 / 2.8028 |

At charge four, cfd2 partition time fell but the initial total rose.
Adding a reverse BAAB block and retaining both blocks gave median
partition 0.2293 / 0.0533 s and total 7.3292 / 6.8484 s over eight
observations per mode. In all, 80 pressure solves passed the original
system residual check. No candidate was pruned at charge one and
total time increased for three such groups. The bound is withheld.
A fixed charge does not calibrate migration for a changing workload.
