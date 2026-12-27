# Distributed graph reordering for pressure matrices

`amgcl/mpi/partition/communication.hpp` supplies an opt-in setup policy.
Call it collectively with identical options on a square distributed CSR
whose row and column partitions agree. Retain the original host CSR with
global remote columns until selection has finished. Every rank keeps its
own rows, the normal halo, local frontier arrays and the distributed trial
operators. No rank needs a replicated input matrix or a global permutation.

```cpp
using Policy = amgcl::mpi::partition::communication<Backend>;
Policy::params p;
p.max_rounds = 128;
p.halo_cost = 2;
p.message_cost = 50;
p.migration_cost = 0.1;
Policy policy(p);
auto plan = policy.select(*A);
if (plan) {
    // Allocate f and y for plan.reordered->loc_rows(), x for A->loc_rows().
    plan.J->move_to_backend();
    plan.I->move_to_backend();
    amgcl::backend::spmv(1., *plan.J, b, 0., f);
    // Build and run the solver on plan.reordered with f, obtaining y.
    amgcl::backend::spmv(1., *plan.I, y, 0., x);
}
```

Keep the current layout if the returned plan is empty. For an existing
distributed partitioner such as ParMETIS or PT-Scotch, pass its valid
permutation matrix to `policy.evaluate(*A, partitioner(*A))` instead.
The matrix must use the same communicator and original row layout.
The caller must also move any problem-specific near-nullspace vectors.
The API trusts external permutations and does not check their bijectivity.

## Search and selection

A candidate search starts only when the directed remote nonzero fraction
reaches the configured threshold. The distributed BFS follows outgoing
edges, exchanging one discovery flag per ghost in reverse. Rank-local
frontiers receive consecutive indices by exclusive scan. A new component
starts at the smallest remaining global row. Reaching the round cap before
all vertices have been numbered abandons the candidate. The BFS preserves
the number of rows assigned to every rank, including empty ranks.

For each trial permutation I, the policy constructs J = Iᵀ and J A I using
distributed sparse products. It measures the actual post-move edge cut,
total distinct imported vector entries summed across receiving ranks,
number of directed neighbor messages, and maximum rank nonzeros. It accepts
a trial only if neither cut nor halo grows, the configured peak work bound
holds, and the weighted communication savings clear the threshold after
the migration penalty. Costs are heuristic equivalents of an off-rank
nonzero. Message counts assume one message per neighbor per sweep.

As the fifth template parameter of mpi::amg, the policy tests each eligible
coarse operator. Grouped scalar columns with block_size greater than one
retain the identity mapping. A rejected trial returns identity to the
existing AMG interface. That interface may still apply the identity
products or recompute accepted products. The standalone path avoids
recomputing the accepted matrix. Selection itself costs distributed products
and multiple synchronization rounds and should be amortized over many solves.
The graph traversal uses one row at a time as a vertex and is intended for
scalar pressure matrices. It does not optimize weights, guarantee balanced
ILU dependencies, or predict network congestion.

## Checks

Build tests/test_mpi_communication.cpp with MPI and run at 1, 2, 3 and 4
ranks. Manufactured interleaved line graphs exercise exact halo and cut
counts, a disconnected case, an empty rank, rejected migrations, bounded
search, vector transformation and independent residuals on the original
operator. External partitioners, full-scale CFD and multi-node runs require
separate validation.
