# AMGCL optimization tracking

Baseline 7c4255ae8af39560683946eb2d5d9e85b1f9a0e6. Open includes prior
implementations pending audit and comparison. Verified requires a build,
correctness checks and matched performance evidence. A hardware dependency
does not count as a pass.

## Remaining work by primary dependency

Each open priority appears once, under its main pending check.
Twenty-six tasks have verified coverage below. Three cover measurement
and regression detection. Two cover the Schwarz implementations on
the tested transport grids. Two cover MPI reordering on the tested
single host. Six cover pressure tuning on the tested CPU matrices.
Three cover CPU batch products, residual norms and Jacobi sweeps.
Two cover triangular scheduling and serial dispatch.
One covers MPI rank sensitivity on the tested cfd1 splits.
One covers distributed spectral estimation on the tested pressure systems.
One covers adaptive interface damping on the tested pressure splits.
One covers MPI pipelined BiCGStab on two transport grids and Schwarz tests.
Two cover pipelined CG and collective fusion on the tested MPI layouts.
One covers filtering CPU cache permutations on three matrices.
One covers SIMD on aligned dense CPU blocks.
A row can have additional dependencies
in the evidence table. These counts are
neither a count of running jobs nor a certification of completion.

| Next check | Count | Priorities | Work outstanding |
|---|---:|---|---|
| Physical hardware | 15 | 11, 29, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52, 59 | Run on physical GPUs, a visible NUMA topology or multiple hosts as applicable. |
| Production data | 5 | 53, 54, 55, 56, 57 | Check real transient loads and updates against the manufactured tests. |
| Regression or no gain | 5 | 3, 9, 12, 25, 32 | Improve or reject the candidate that lost time or iterations, or failed to reduce total time. |
| Policy refinement | 2 | 10, 27 | Select the policy and include its selection cost in the comparison. |
| Timing unresolved | 7 | 4, 5, 18, 34, 35, 40, 58 | Repeat matched timing where noise or workload sensitivity obscured the result. |

## Evidence by priority

| Priority | Scope | State | Evidence or dependency |
|---:|---|---|---|
| 1 | MPI phase profiling | Verified | Three matrices at 1/2/4/8 ranks, 48 solves, 24 profiles. Phase shares and weighted waits reproduce level totals. See optimization_benchmarks.md for wait attribution. |
| 2 | Benchmark controls and host interference | Verified | Explicit placement passed all ten local layouts. 336 solves with CPU steal recorded, noisy baseline rejected in a live test. See mpi_transport.md. NUMA remains separate under 29 and 42. |
| 3 | Halo and interior SpMV overlap | In progress | Existing local SpMV overlaps exchange. Direct receive path tested on 1/2/4/8. Polling tested on 1M transport and three pressure cases. Eight-rank pressure regressed. Experimental patch withheld. |
| 4 | Halo packing and message aggregation | In progress | Optional direct builtin receive. Point-to-point and neighbor tests passed. Two receive allocation variants withheld after 72 solves with mixed timings on 2/4/8 ranks. See mpi_host_controls.md. |
| 5 | Wait and synchronization reduction | In progress | PMPI profiles show heavy wait at 4/8 ranks. Adaptive wait reduced observed cfd1 and cfd2 medians at eight ranks. High interference and a negative control prevent attribution. Trial withheld. |
| 6 | Global reduction fusion | Verified | Pipelined CG startup and local updates fused. PMPI blocking reductions fell from 4 to 3 per multi-rank solve and from 2 to 0 on one rank. 480 timed grid solves. See mpi_pipeline.md. |
| 7 | Pipelined CG | Verified | Ratio-guided terminal wait. 440 one-shot and 160 reused solves matched steps and displayed residuals. At eight ranks total medians fell 10.9%, 3.6% and 6.0%. The cfd2 four-rank local preconditioner failed in both versions. Distributed damping and the later adaptive interface option under 15 recovered convergence. Small timing differences remain unresolved. See mpi_pipeline.md. |
| 8 | Pipelined BiCGStab | Verified | 558 timed transport solves. Four-rank 1M total fell 23.0% against the old pipeline and 10.5% against standard. Standard remains faster at eight ranks on 1M and in the pooled Schwarz tests. See mpi_transport.md. |
| 9 | Active coarse communicators | In progress | Three CFD matrices in ABBA order. Two slowdowns at eight ranks. See optimization_benchmarks.md. |
| 10 | Cost-aware rank merging | In progress | Opt-in message and value cost model. A two-leader cfd1 trial reduced waiting on ranks with no coarse rows. A 12-solve comparison rejected all proposed merges at charge 4096. Automatic selection remains open. See optimization_benchmarks.md. |
| 11 | Hierarchical MPI | In progress | Existing hierarchical dot tested on one host. Multi-node pending. |
| 12 | Weighted load balancing | In progress | METIS weighted by rows and nonzeros, nine pressure configurations. Seven observed total times increased. Default unchanged. |
| 13 | Rank sensitivity of convergence | Verified | Opt-in pressure interpolation on a single host. With the original cfd1 load, 2/4/8 ranks changed from 83/92/94 to 83/83/85 steps. Four and eight ranks took 9.8% and 5.8% less total time. No iteration increases across 404 guarded solves. No speed claim for unchanged weights or the second trigonometric load at eight ranks. See optimization_benchmarks.md. |
| 14 | Distributed spectral estimation | Verified | Optional short_power for distributed_spd_ilu0. Guarded growth check preserved the late-mode tests and avoided iteration increases in 424 solves. Primary cfd1 at 2/4/8 ranks used 83/92/94 vs 89/96/99 steps. Placement sensitivity and single-rank control in mpi_distributed_ilu.md. |
| 15 | Adaptive damping | Verified | Opt-in adaptive_spd_ilu0. Four-rank cfd2 CG fell from 221 to 180 steps and total time fell 18.6%. Pipelined CG now converges there. Three loads, 364 solves including controls. Four-rank cfd1 timing unresolved. See mpi_distributed_ilu.md. |
| 16 | Overlapping Schwarz | Verified | Direct subdomain CSR assembly. Full overlap retained all iteration counts against d880c20. Restricted corrections took six steps on both grids at 1/2/4/8 ranks. Summed corrections and zero-width owners checked. See mpi_transport.md. |
| 17 | Selective overlap | Verified | Asymmetric selection matched the Thomas reference. Selective setup and total medians decreased on all 12 tested selective combinations versus d880c20 after repeats. The overlap threshold remains an explicit choice. See mpi_transport.md. |
| 18 | Adaptive pivot repair | In progress | Fixed-count retry restored five cfd2 conditions. The other 13 matched in iterations. Opt-in exact zero recovery restored six blocked CPU cases. 168 real CPU runs and 12 real MPI solves preserved convergence. Four-thread cfd1 median block ratio 1.0655 for retry. Schedule reuse and prefix skipping trial 1.0405 against retry. Early termination lost time on four-thread cfd2 CG. Restoring contiguous rows reduced mean total in 7/18 conditions over 72 solves. Both trials withheld. See pressure_retry_trials.md. |
| 19 | Coarse correction | Verified | Follow-up K decision checks skipped eight redundant pilots and preserved pilot steps. Mean total fell on three matrices at 1/4 threads, with 88 actual solves. See pressure_tuner.md. |
| 20 | Coarse solver selection | Verified | Opt-in elimination of equivalent direct thresholds preserved candidate steps and reduced mean total at 1/4 threads. Separate direct vs smoother checks passed on the same three matrices at one thread. See pressure_tuner.md. |
| 21 | Operator complexity | Verified | Tested equality and rejection at the complexity cap. Sharing repeated rejections reduced median time by 44.9–64.8% on three matrices at 1/4 threads. See pressure_tuner.md. |
| 22 | Interpolation sparsification | Verified | FP32/64 reference checks and row sums passed. At the same 1% threshold revised filtering matched steps and lowered first-transfer CPU time and mean total on three one-thread matrices. Aggressive dropping can hurt convergence. See pressure_tuner.md. |
| 23 | Adaptive smoothing | Verified | Both policies matched pilot steps with and without hierarchy reuse at 1/4 threads. Calibration fell in all six cases. Total was variable on four-thread cfd2. See pressure_tuner.md for the same-binary control. |
| 24 | Cycle choice | Verified | Opt-in setup sharing across V, limited W and K. All 96 solves passed, pilot steps matched and mean total fell on three matrices at 1/4 threads. One-thread cfd1 calibration rose 3.5%. See pressure_tuner.md. |
| 25 | Graph partitioning | In progress | Opt-in BFS and candidate comparison. METIS reduced cfd1 off-rank entries by 72% at eight ranks with five fewer iterations. Timing did not improve. See optimization_benchmarks.md. |
| 26 | Distributed reordering | Verified | Exact local and remote CSR comparison at 1/2/3/4/8/9 ranks where a move applies. Fixed-layout sparse total down 9.9–12.4% at 2/4/8 ranks on parabolic_fem. See mpi_frontier.md. |
| 27 | Dynamic repartitioning | In progress | Migration charge rejected a cfd2 move that missed tolerance at 300 steps. A migration bound passed 80 solves but never pruned at unit cost. Mixed total times, trial withheld. A payload-based charge with an eight-product horizon passed 1/2/4/8-rank unit tests. Its end-to-end comparison and changing-load calibration remain open. See mpi_frontier.md. |
| 28 | Communication volume objective | Verified | On parabolic_fem the eight-rank halo fell from 1816378 to 8471, steps from 17 to 12 and total from 2.061 to 0.818 s. All three distributed sizes improved on this guest. Forced low-cut search remains experimental under 27. |
| 29 | NUMA placement | In progress | Strict rank-local placement planner tested with a synthetic map and live MPI. See mpi_host_controls.md. Hardware binding unverified. |
| 30 | Cache-aware ordering | Verified | Optional minimum locality saving. In 72 solves, the 25% filter avoided iteration increases on cfd1 and cfd2 and preserved the parabolic_fem gain. Median totals below unrestricted ordering at 1/4 threads. No default change or claim against skipping search. See pressure_cache.md. |
| 31 | SpMV bandwidth | Verified | Interleaving eight FP64 vectors reduced time for twelve products including conversion by 26.6–74.5% over independent CSR on three matrices at 1/4/8 threads. Single-vector results in pressure_cache.md. See host_batch.md. |
| 32 | Local index compression | In progress | Checked local narrowing and storage donation tests passed. Slower 10M total in two-rank trials. Conversion and row split variants withheld. See mpi_transport.md. |
| 33 | Vector fusion | Verified | Optional fused residual squares reduced kernel medians in 18 CPU cases. All Jacobi checks passed. Two total-time slowdowns did not repeat under phase timing. See host_batch.md. |
| 34 | RAP workspace reuse | In progress | Five operators, 240 solves. Rebuild time fell in 8 of 10 conditions but total fell in 5. Eager first-rebuild storage withheld. Narrow markers increased cfd1 total in a 72-solve follow-up. See optimization_benchmarks.md. |
| 35 | MPI and OpenMP tuning | In progress | Three matrices, 21 combinations, 336 matched solves and 24 follow-ups. Calibration requires 12 to 53 future solves in the measured searches. Optional future-solve bound tested on three matrices and 49,152 simulated searches. See mpi_host_controls.md. Eight-rank cfd2 timing unresolved. See mpi_transport.md. |
| 36 | OpenMP team reuse | Verified | Zero start and checked continuation with persistent sweeps matched old steps and residuals. Three matrices at 1/4/8 threads, one and eight RHS. Original smoothing and manufactured solves timed separately. See host_batch.md. |
| 37 | Triangular solve scheduling | Verified | Optional per-level work threshold avoided 8680 or 8714 barriers per factor solve on cfd1 and cfd2, retaining parallel parabolic_fem. Factor residuals below 2.5e-16. See host_batch.md. |
| 38 | Small-level serial dispatch | Verified | Optional exclusive session cutoff tested on three vortex grids, 144 integrations at four and eight workers. Same iteration counts. Larger grid avoided the two-worker cap. See cfd_sequence.md.for timing limits. |
| 39 | SIMD | Verified | Aligned dense CPU blocks of width 2/3/4/5/6/8. All 96 timed solves matched steps and passed the CSR residual check. Mean total fell in 24 of 24 comparisons. Scalar SELL trial withheld after four-thread regressions. See pressure_cache.md. |
| 40 | Thread load balancing | In progress | Weighted partition tested including dynamic teams. 24 four-thread CG solves with cached partitions matched iterations. The parabolic_fem solve median increased. A separate weighted dense-block trial on two irregular systems preserved steps in 192 solves but lost median total time at width 6 on the smaller system. Independent baseline comparison pending. See pressure_retry_trials.md. |
| 41 | Shared memory halo | In progress | Opt-in shared windows, MPI fallback, 1/2/4/8 passed. Multi-node untested. |
| 42 | CPU topology | In progress | Sibling, incomplete node and affinity checks passed. Strict mode rejects hidden topology. No physical topology visible. |
| 43 | GPU AMG setup | Local trial | Region-constrained device setup passed virtual H100. Physical testing pending. |
| 44 | GPU sparse formats | Local trial | Virtual cuSPARSE, SELL and CSR fallback PCG passed on 64 and 120 rows. Physical verification pending. |
| 45 | GPU kernel fusion | Local trial | Fused device residual tested in simulation. Physical timing pending. |
| 46 | GPU triangular solves | Local trial | cuSPARSE cached descriptors passed host-emulated FP32/64 tests. Simulated ILU-PCG passed on 64 and 120 rows. Physical timing pending. |
| 47 | CUDA Graph | Local trial | Eight three-level V-cycle replays matched ordinary FP32/64 runs in simulation. Hardware pending. |
| 48 | CUDA-aware MPI | In progress | Virtual CUDA staging pass 1/2/4/8. Direct physical path blocked. |
| 49 | Multi-GPU | In progress | Simulated CUDA MPI ranks tested. Multiple physical GPUs required. |
| 50 | GPU coarse placement | Local trial | 36 simulated coarse placement solves passed. Hardware transfer cost unknown. |
| 51 | Level precision | Local trial | Mixed coarse precision passed simulator tests. Real GPU verification pending. |
| 52 | Residual-triggered precision recovery | Local trial | Residual-triggered fallback passed simulated checks. Real GPU verification pending. |
| 53 | Hierarchy reuse | In progress | Five SuiteSparse operators plus 576 manufactured variable-density projections across four policies. See cfd_sequence.md. |
| 54 | Partial rebuild | In progress | Three partial updates after one lagged step passed on five operators. Production updates pending. |
| 55 | Warm starts and recycling | In progress | Retained history plus partial updates reduced cfd1 iterations from 248 to 143 and cfd2 from 341 to 253. Taylor–Green 256 by 256 reduced iterations from 224 to 138. A 60-update projection regression covers both equilibration settings. Storage and vector fusion trial withheld after mixed total times. Production loads pending. |
| 56 | Nonsymmetric CFD | In progress | Five real operators with manufactured loads tested. See nonsymmetric_direct.md. Production CFD validation pending. |
| 57 | Coupled flow systems | In progress | Four preconditioners passed at 6912 DOF. Schur workspace comparison reached 76800 DOF. Setup fell but passive four-thread totals did not improve. Pivoted solves also passed on ex40 and Goodwin_127 with manufactured loads. See coupled_flow.md and nonsymmetric_direct.md. |
| 58 | Million to ten-million row systems | In progress | 24 further 1M and 10M solves passed numerical checks at two ranks. Both 10M candidates lost time. See mpi_transport.md for timing limits. |
| 59 | Multi-node 16/32/64 ranks | In progress | Placement validation and 2-rank smoke passed. Single-host rejected in full mode. 16/32/64 ranks on distinct hosts pending. |
| 60 | CI regression checks | Verified | CPU and two-rank pressure CI against 7c4255a passed at 7c9c1bd. Synthetic failing drivers confirmed rejection of bad residuals, time and iterations. All five hosted jobs and pressure checks passed on 9efb4a3 and a25e72d. Five CI jobs and the baseline pressure regression passed on 9721ffe. The same checks passed on a1192ef and 8108a93. |

## Follow-up MPI trials

- 3–5 remain open. In [100 paired transport and pressure solves](mpi_halo_trials.md),
  halo packing and early receive posting preserved iteration counts and
  displayed residuals but timing reversed in repeat trials. Neither
  experimental implementation was adopted.
- 41 and 59 now have [shared route checks](mpi_multihost.md) and paired
  ordinary vs shared transport timing. Single-host tests at 1/2/4/8 ranks
  do not satisfy the physical multi-host requirement.
- 35 has an optional [second-pass filter](mpi_host_controls.md) for the
  layout search. The eight-rank cfd2 timing uncertainty remains open.

## CFD input replay

Priorities 53–56 now have an ABBA driver for chronological Matrix Market
operator and load pairs. Static controls with the supplied parabolic_fem
and sherman5 right-hand sides passed the external residual checks.
See [cfd_sequence.md](cfd_sequence.md) for timing, controls and limitations.
Actual production time histories are still outstanding.

## Reproduction and outstanding checks

Use test_reuse_kernels --timing to compare six Galerkin updates and residual
norms on 500,000 rows. The uncached and cached paths are run in ABBA order.
Independent stencil formulas check every updated coarse-matrix value, residual
and norm. With one thread the full-product pair took 0.910/0.274 s versus
0.140/0.129 s for reuse. Four-thread observations were 0.568/0.450 versus
0.531/0.145 s. Fused norms took 0.027/0.030 versus 0.072/0.028 s with one
thread and 0.046/0.037 versus 0.075/0.035 s with four. These are kernel
timings on a shared VM, with substantial variance.

The CPU and MPI checks in tests/pressure_regression.py used six pairs per
grid against 7c4255a. Solver iterations agreed on cube (4 CPU, 8 MPI) and
duct (4 CPU, 9 MPI). Timing was inconclusive in all four comparisons, with
relative MAD between 27% and 50%. Recheck on isolated workers. The candidate
was built before the SPD pivot floor experiment. Preserve the baseline SHA
and rebuild after header changes.

## Resume after e2a3097

The last accepted kernel is the aligned CPU block product. Preserve
unpublished accelerator trials separately. The following experiments
remain outside master.

* 40. For a chain of W cubed cells with a shifted graph Laplacian
  (shift 2), connect the first quarter to neighbors up to 24 indices
  away within that quarter. Use the dense coupling and load from
  pressure_block_simd. Compare static block rows with cuts weighted by
  scalar row and nonzero counts, rounded down to complete block rows.
  Use the same cuts for packing and execution. At W=20, width 6,
  two-thread median total increased from 0.33899 to 0.35269 s and
  four-thread from 0.34055 to 0.44141 s. At W=22 the corresponding
  totals fell from 0.44902 to 0.38579 s and 0.48462 to 0.24572 s.
  These are ABBA then BAAB within one build. Check the independent
  baseline runs against e2a3097 before any adoption.
* 27. Test the same decision with and without screening before
  transpose and triple product. Charge the index and value bytes of
  all entries on moved rows divided by eight times the scalar size.
  Reject early only when this lower bound cannot satisfy the strict
  improvement and inclusive savings tests. Compare decisions, moved
  entries, iterations, residuals and total times at two and four ranks
  on cfd1, cfd2 and parabolic_fem. No completed timing comparison was
  confirmed before the executor disconnected.

## FP64 duct pressure timing follow-up

The following Ubuntu 24.04 pressure jobs used GCC -O2 and one thread
for the CPU driver. Times are per-arm medians. Change is the median
of paired candidate/reference ratios minus one. The last column gives
the relative median absolute deviation of the ratios.

| Run | Reference | Reference s | Candidate s | Paired change | Relative MAD |
|---|---|---:|---:|---:|---:|
| [4575a54](https://github.com/younglin90/amgcl/actions/runs/52331093684) | 7c4255a | 0.3187870 | 0.3281055 | 2.59% | 0.46% |
| [a6ee9da](https://github.com/younglin90/amgcl/actions/runs/52330977874) | 7c4255a | 0.3325815 | 0.3407475 | 2.22% | 0.31% |
| [e2a3097](https://github.com/younglin90/amgcl/actions/runs/52329431802) | 1ff2894 | 0.2801415 | 0.2805330 | -0.01% | 0.69% |
| [1ff2894](https://github.com/younglin90/amgcl/actions/runs/52328810919) | 7c4255a | 0.2507850 | 0.2496465 | -0.18% | 3.19% |
| [3ec8770](https://github.com/younglin90/amgcl/actions/runs/52322954265) | 9d99c9f | 0.2777700 | 0.2848535 | 2.40% | 2.05% |

Each run retained four iterations and met the 1e-8 residual check.
Revisions 4575a54 and a6ee9da have identical headers and show a small
slowdown relative to 7c4255a. The isolated block SIMD change gave a near-zero change in this scalar test.
The pressure_single driver uses smoothed_aggregation and the builtin
CSR operator. Commit 3ec8770 moved construction of P to a helper,
so the tentative prolongation and aggregation data are released
before the transpose in the default path. This is a candidate for
a controlled comparison. Causality is unverified. The earlier
1ff2894 comparison also contains that change and did not reproduce
the slowdown. Keep the timing issue open until the allocation and
transpose costs can be isolated.

Across the 20 consecutive pressure workflows from f08c979 through
4575a54, all 80 CPU and two-rank MPI comparisons on cube and duct
reported matching median iteration counts and within-budget timings.
Ten workflows used 7c4255a and ten used other references. The timing
gate allows small increases. These jobs do not certify performance
on the three large input matrices. The next CPU check should time
setup, transpose and solve separately on a fixed worker with the
same matrix and alternating builds.
