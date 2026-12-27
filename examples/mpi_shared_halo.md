# MPI shared-memory halo for real built-in vectors

Use MPI 3 or newer. Compile all translation units in the executable with
`-DAMGCL_MPI_SHARED_HALO`. Ordinary communication remains the default.
For a distributed matrix with built-in real scalar vectors, enable the route
collectively after creating backend storage, before the first multiply.

```cpp
A.move_to_backend();
A.cpat().enable_shared_halo(0, 16u * 1024 * 1024);
```

The first argument is an optional upper bound on ranks per shared group.
Zero uses the whole MPI shared-memory domain. A positive limit splits each
domain in communicator rank order. The second argument caps shared payload
bytes **per rank**, including two slots per local outgoing value. The default
cap is unlimited. If any rank in a group would exceed its cap, all traffic in
that group uses persistent MPI requests. Account for the aggregate memory of
all ranks, MPI bookkeeping, and other windows when choosing the cap. Allocation
failure is subject to the MPI error handler. Singleton groups and groups
without shared sends skip window allocation. Windows without the unified
memory model fall back to MPI.

Call the method once per communication pattern, with the same group limit on
all ranks. Every rank, even an isolated one, must perform the same ordered
sequence of exchanges. Complete each exchange before starting the next.
Patterns copied after setup share the transport and require serialized use.
Destroy all copies collectively before MPI finalization.

The sender packs local values into its shared window, calls MPI_Win_sync and
starts a group-wide nonblocking barrier. Each rank computes the local product
while publication and persistent cross-group messages progress. Once the
barrier completes, readers synchronize and copy from the published slot.
The next barrier ensures that slot is safe to reuse two exchanges later.
The additional barrier can increase costs on unbalanced ranks. Measure setup
and full solve time on the target system before selecting this path.

`A.cpat().shared_send_count()` reports values sent through shared memory per
exchange on the current rank. Subtract this from `A.cpat().send.count()` for
the remaining MPI traffic. Explicit setup exchanges and reverse exchanges
retain their original point-to-point route.

Run `tests/test_mpi_shared_halo.cpp` at 1, 2, 4 and 8 ranks. The test checks
float and double values, one-way neighbors, delayed readers, sparse products,
residuals, and forced fallback. Group size two exercises simultaneous local
and MPI traffic on one host with at least four ranks. This emulates the
routing split only. It cannot measure inter-node performance.
