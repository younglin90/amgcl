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
