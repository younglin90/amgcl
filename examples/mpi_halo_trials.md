## Local MPI halo trials against a175f0a

All tests used GCC 14.2, Open MPI 5.0.7, one OpenMP thread per rank,
-O3 -march=native -DNDEBUG -std=c++17 -DAMGCL_NO_BOOST -fopenmp,
and a shared virtual host with CPU steal. Rank i was pinned to vCPU i
for the timed runs. Transport is FP64 BiCGStab with identity and
64-bit local indices in tests/mpi_transport.cpp. Pressure is
tests/mpi_pressure_modes.cpp, adaptive damping 1. Times are medians
of maximum rank total times including setup. The actual residual is
recomputed against the distributed operator. Neither timing window
includes file reading or external verification.

### Priority 4. Pack contiguous halos as spans

The initial trial kept AMGCL_MPI_DIRECT_HOST_HALO enabled on both
sides. It used bulk copies for contiguous runs of 64 or more entries.
All 48 transport solves matched in iterations and printed true residual.
On 256 x 256 x 8 the measured median dropped 13.7% at two ranks and
36.8% at four. On the 100-cubed grid four ranks slowed 38.0%.
The distributed SpMV suite passed at 1, 2, 3, 4 and 8 ranks. The 8-rank
functional check used four vCPUs, so it provides no scaling evidence.

The revised candidate allowed bulk copies only if every run had at
least 4096 entries and the send count was at least a quarter of the
input length. Short or irregular lists retained indexed gathering.
Independent packing checks with two vector types, changing input
buffers, three layer counts, four face sizes and contiguous or gapped
indices passed. In the table A is direct host reception as on master
and B is the revised packing code. Each row is ABBA, two solves per
arm. A 100-cubed transport problem has too small a halo to activate
the revised path. Its nonzero timing changes illustrate the noise.

| Problem | Ranks | Steps | True residual | A / B total s | Change |
|---|---:|---:|---:|---:|---:|
| 256x256x8 | 4 | 21 | 9.37739e-10 | 0.6979 / 0.4181 | -40.1% |
| 256x256x8 | 2 | 21 | 9.37739e-10 | 0.5856 / 0.9130 | +55.9% |
| 320x320x8 | 4 | 22 | 8.98201e-10 | 1.3633 / 1.5436 | +13.2% |
| 320x320x8 | 2 | 22 | 8.98201e-10 | 1.2956 / 1.0744 | -17.1% |
| 100x100x100 | 4 | 24 | 8.80126e-10 | 0.8476 / 0.7971 | -6.0% |
| 100x100x100 | 2 | 24 | 8.80126e-10 | 1.3481 / 1.1458 | -15.0% |
| cfd1 | 2 | 83 | 9.46341e-09 | 1.8061 / 1.8379 | +1.8% |
| parabolic_fem | 2 | 10 | 5.17839e-09 | 3.4623 / 2.6899 | -22.3% |
| cfd2 | 2 | 141 | 9.88225e-09 | 10.3783 / 7.8770 | -24.1% |

Both pressure and transport iteration counts and displayed residuals
matched for every paired launch. The 256 x 256 x 8 two-rank result
reversed across batches, even though this case took the span path in
both candidates. The timing variability is too large to establish a gain.
Keep the original packer and leave priority 4 open.

### Priorities 3 and 5. Post receives before the gather

A separate point-to-point trial split one MPI_Startall call into
receive and send calls for host exchanges with at least 4096 outgoing
values. It posted persistent receives before packing the send buffer.
The local product stayed between the send launch and MPI_Waitall.
A PMPI wrapper measured the rank maximum of cumulative MPI_Waitall
and MPI_Startall separately over the driver, including validation.
These cumulative times are not additive parts of the reported total.
The baseline is the standard host staging path. Each row is ABBA.

| Problem | Ranks | Steps | True residual | Total s | Waitall s | Startall s | Total change |
|---|---:|---:|---:|---:|---:|---:|---:|
| 256x256x8 | 4 | 21 | 9.37739e-10 | 2.7444 / 2.5630 | 1.3765 / 1.5940 | 0.0046 / 0.0051 | -6.6% |
| 256x256x8 | 2 | 21 | 9.37739e-10 | 1.5389 / 1.4359 | 0.5306 / 0.5698 | 0.0028 / 0.0004 | -6.7% |
| 100x100x100 | 4 | 24 | 8.80126e-10 | 1.8688 / 1.8786 | 0.6449 / 0.7252 | 0.0027 / 0.0016 | +0.5% |
| 100x100x100 | 2 | 24 | 8.80126e-10 | 2.0638 / 1.5468 | 0.4875 / 0.3105 | 0.0007 / 0.0010 | -25.1% |

All 16 solves matched in printed true residual, maximum error and
iterations. The peak steal fraction across pinned CPUs during each
launch ranged from 20.7% to 40.5%. The split doubled Startall calls
and increased cumulative Waitall in three of four comparisons.
Posting receives sooner did not consistently hide communication.
Keep both changes local. Priorities 3, 4 and 5 remain open.
