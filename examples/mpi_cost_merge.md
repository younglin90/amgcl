# Optional MPI coarse-grid merge cost model

Set `p.repart.message_cost` to a positive finite value to enable the model.
The default zero uses the original row threshold and domain mapping.
Use identical parameters on all ranks. The model operates during AMG
setup, before the coarse matrix is moved to its solve backend.

For a first-order alpha-beta communication model, estimate a local time per
nonzero t, per-peer latency L and inverse bandwidth in seconds per exchanged
vector entry B. Express all costs in equivalent nonzeros:

    p.repart.message_cost = L / t;
    p.repart.value_cost = B / t;
    p.active_communicators = true;

The last setting is independent and only supported by standard cycles with
rebuild disabled. The supplied rates are calibration inputs and are not
automatically measured. Recalibrate when changing node topology or backend.
Do not assume the synthetic test values are suitable for real cases.

1. Apply the existing enable and minimum-row guards. Keep the requested
   target_rows or shrink_ratio when determining the number of bins.
2. Assign contiguous ranges by weighted midpoint using rows plus nonzeros.
   A whole domain moves together. Empty ranks stay empty.
3. Estimate current peak work from local rows, NNZ and both send and receive
   neighbor lists. Charge one message plus the actual vector length for
   each peer, using unique ghost entries rather than cut nonzeros.
4. Estimate merged peak work by removing internal halo exchanges and
   summing the retained traffic and arithmetic on each leader. Charge each
   displaced rank's vector transfer twice per cycle, amortized over two
   coarse applications. Keep the original mapping unless the new peak
   estimate is strictly smaller.

`merge.cost(A)` returns the collective before and after estimates.
`merge.is_needed(A)` evaluates them only after the row guards. Explicit
`merge(A)` constructs the mapping without consulting the decision.
Estimation adds two scalar-list allgathers per eligible setup level and
mapping adds one more allgather when accepted. Metadata is linear in
communicator size per rank. No solve-time collectives are added by the model.
External halo messages shared by several merged domains are counted
separately. Cache effects, transfer sparsity, setup amortization, contention
and changes in solver iteration counts are outside the estimate.

## Validation

    mpicxx -std=c++17 -O1 -fopenmp -I. tests/test_mpi_cost_merge.cpp -o cost_test
    OMP_NUM_THREADS=1 mpiexec -n 4 ./cost_test

Use 1, 2, 4 and 8 ranks. The test distinguishes diagonal and dense graphs,
checks weighted boundaries for an imbalanced four-rank case, and solves a
32 by 32 Poisson problem. Output columns are rank count, model enabled,
active communicators, iterations, true relative residual and maximum total
seconds. Hierarchical CG reductions use logical pairs of ranks. This does
not constitute a multi-node performance test.
