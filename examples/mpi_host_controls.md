# Single-host Open MPI controls

On Linux with Open MPI and util-linux taskset, run from the repository root:

    python3 tests/mpi_bench_host.py -n 4 --threads 1 --cpus 0,1,2,3 ./mpi_pressure_modes cfd1.mtx 1 2

Choose the CPU list from the allowed affinity mask. Each rank receives a
different group of CPUs in list order. For example two threads and CPUs
0,2,4,6 place rank zero on 0 and 2, rank one on 4 and 6. These are logical
IDs. They do not establish physical core isolation or NUMA locality.
The launcher restricts execution to localhost, fixes OpenMP thread counts,
uses passive waiting, disables dynamic teams and sets OpenBLAS to one thread.

Each JSON record contains the command, selected groups, exit code, output
lines and elapsed seconds for the entire job. Use the solver's own timings
for setup and solve comparisons. The Linux guest steal field is measured
per logical CPU as the change in /proc/stat field eight divided by the
change in the sum of fields one through eight. This excludes duplicated
guest counters. It spans launch to exit, including input. Missing CPUs or
invalid deltas are omitted. Steal is time the virtual CPU did not receive
from its host scheduler. Do not subtract it from the solver time or count
it as network latency. Retain unsuccessful and noisy trials in reports.

Validation on the development host included two accounting tests, a
two-rank two-thread affinity probe returning [0,2] and [4,6], and 1/2/4/8
rank solves on a million-cell transport system. One eight-rank sample
reported 61–72% steal over its launch window. No NUMA topology or
multi-node placement was available in this guest.

## Skipping ineligible second trials

Use `mpi_layout.py --prune` with the same workers, baseline rank count
and steal limit as a full run. Selection requires two valid samples and
a saving greater than 10% on both passes. A failed or noisy candidate
cannot qualify. When a candidate misses the first gain test, defer its
second launch until the baseline has two samples. If the baseline fails,
run those deferred candidates so the fastest valid fallback is still
available. A noisy baseline still invalidates the search. The default
remains a complete forward and reverse sweep.

An exhaustive replay of three layouts with each trial set to failure,
8, 9 or 10 seconds and each of the three possible baselines matched
the original choices or failures in 12,288 searches. It skipped 14,208
of 73,728 launches. This checks selection for fixed inputs. A new run
can observe different host interference and choose a different layout.

Live checks used the same a175f0a pressure driver for each arm, GCC 14.2
-O2, Open MPI on two virtual CPUs, passive waiting, baseline two ranks
and one thread each, with one rank and two threads as the alternative.
Each search tried both layouts on its first pass. All selected two ranks.

| Matrix | Iterations at 1 / 2 ranks | Worst true residual | Full / pruned launches | Full / pruned calibration seconds |
|---|---:|---:|---:|---:|
| cfd1 | 76 / 83 | 9.464e-9 | 4 / 3 | 12.667 / 8.193 |
| cfd2 | 182 / 141 | 9.952e-9 | 4 / 3 | 33.338 / 21.641 |
| parabolic_fem | 14 / 10 | 5.179e-9 | 4 / 3 | 14.930 / 12.457 |

Each retained layout matched the full search at the same rank count in
iterations and printed residual. This is one search per arm per matrix
with peak CPU steal up to 36.7%. The reduction in launch count follows
from the eligibility test. Calibration seconds include process startup
and I/O and do not imply a faster individual solver. Eight-rank cfd2
timing remains unresolved.

## Optional NUMA-local search

Pass `--numa-local` to mpi_layout.py to exclude sibling hardware threads
and rank groups spanning NUMA nodes. The launcher keeps the same ordered
CPU set across trials, within the caller's affinity. It uses the first
allowed CPU of each package/core pair in node order. Choose a baseline
that fits this set. For example, with two nodes of four cores each,
eight workers and a baseline of two ranks allow two, four and eight
ranks. A one-rank baseline cannot fit on one of these nodes. The option
fails when topology is unavailable or inconsistent. It controls CPU
placement only. It cannot establish where memory pages were allocated.

Synthetic topology tests cover missing or ambiguous nodes, inconsistent
sibling information, partial nodes and insufficient physical cores.
A live MPI smoke test on 4096 rows used four logical CPUs and a synthetic
two-node map for the placement planner. Only the unrestricted run tried
one rank. Both runs selected four ranks. At two and four ranks both
reported seven steps, with true residuals 1.396e-9 and 7.937e-10 or less.
Searches took 5.284 and 2.974 seconds over six and four launches,
respectively. This is a launch-count check on one VM. It does not measure
physical NUMA locality. The real topology was hidden and strict mode
rejected it as expected.

## Optional limit for a short sequence

Pass `--future-solves N` to mpi_layout.py when N more solves of
the same type are planned after calibration. This mode includes
pruning and times the baseline twice first. It spends at least two
launches to check the reference. It cannot guarantee an upper time
limit because the duration of the next solve is unknown.

With a valid baseline, let B be its median seconds and E elapsed
calibration time, including launcher and input. Stop trying new
layouts when E/N reaches B. After observing a first candidate time
T, a two-pass median can never be smaller than T/2. Skip that
candidate's second launch when E/N reaches B minus T/2 or the first
time failed the original 10% gain rule. The final winner must also
recover calibration cost over the planned sequence. A failed
baseline allows a full fallback comparison. A noisy baseline
invalidates the search. Without the flag the old order, gain test
and reporting are unchanged.

For deterministic observations, three layouts, all three baselines,
two observations per layout drawn from failure or 8, 9, 10 seconds,
N in 2, 4, 8, 80 and a fixed charge of ten seconds per launch gave
49,152 simulations. At the same elapsed charge, decisions and
failures matched evaluating every observation with the repayment
rule. The bounded simulation omitted 65,808 of 294,912 launches.
This checks the bound, without assuming real launches take ten seconds.

A live comparison on 3ec8770 used mpi_pressure_modes.cpp, GCC -O2,
FP64 adaptive ILU CG, Open MPI, passive waiting, CPUs 0 and 1,
one baseline rank with two threads or two single-threaded ranks.
A used `--prune`, B used `--future-solves 2`, in ABBA order.
Time pairs are means of two observations per arm. Calibration is
measured. The last column adds twice the winning layout's measured
median to calibration and is a projection only. All measurements
were retained, including high CPU steal. Two reference launches
already consume the short horizon under these conditions.

| Matrix | Launches ABBA | Selected ranks ABBA | Steps at 1 / 2 ranks | Worst true residual | Calibration s A / B | Projected s A / B |
|---|---|---|---|---:|---:|---:|
| parabolic_fem | 3/2/2/4 | 1/1/1/2 | 14 / 10 | 5.17839e-09 | 28.9325 / 19.9731 | 35.5448 / 32.0355 |
| cfd1 | 4/2/2/4 | 2/1/1/2 | 76 / 83 | 9.46341e-09 | 23.3531 / 11.4233 | 29.6250 / 19.6639 |
| cfd2 | 3/2/2/4 | 1/1/1/2 | 182 / 141 | 9.95135e-09 | 41.1632 / 26.2636 | 59.7381 / 47.9955 |

The savings here come from fewer calibration launches. A different
rank count can change the number of iterations. For example, on
parabolic_fem one rank takes 14 steps and two ranks take 10. This
option does not change the numerical solver or establish a speedup
for a single solve. Eight-rank timings remain open.

### Measured follow-up

We then executed each winning command twice in the same ABBA order.
All 34 calibration solves and 24 follow-up solves met 1e-8. For each
matrix and fixed layout, step counts matched across launches. The
last timing adds measured calibration to elapsed time for the two
follow-up launches, including launcher and file input. These were
separate launches after the calibration experiment. The inner time
column counts only the two solver-reported totals. Values are means
per arm.

| Matrix | All steps A / B | Two inner totals s A / B | All elapsed s A / B | Worst follow-up residual |
|---|---:|---:|---:|---:|
| parabolic_fem | 67.0000 / 56.0000 | 4.0761 / 3.6688 | 39.0545 / 28.4204 | 5.17839e-09 |
| cfd1 | 484.0000 / 304.0000 | 4.3912 / 4.3809 | 30.5306 / 18.3869 | 9.46341e-09 |
| cfd2 | 898.5000 / 728.0000 | 12.9434 / 15.4399 | 58.1359 / 45.0605 | 9.95135e-09 |

On cfd2 the bounded mode kept the one-rank reference for both launches
of the search, whereas one of the two controls selected two ranks.
The one-rank layout needed 182 steps versus 141 at two ranks. Mean
inner total rose 19.3% while the measured short workload fell 22.5%.
The change is opt-in. These results do not justify selecting the same
layout for a longer sequence.

## Direct host receive storage

Both arms used the direct persistent receive path with
`AMGCL_MPI_DIRECT_HOST_HALO`. The baseline A was dd32b0c. B omitted
the unused receive staging vector for the builtin host backend. This
saves one vector of remote values, but leaves the message count, bytes
on the wire and the actual receive target unchanged. A second trial
tested for nonempty neighbor lists instead of reading the last
receive offset on each call.

Each table uses independent ABBA launches of `tests/mpi_pressure_modes.cpp`
with arguments `matrix.mtx 1 1`, GCC -O2, OpenMP, C++17, NDEBUG and
AMGCL_NO_BOOST, one thread per rank pinned to the corresponding
logical CPU on one shared VM. Times are arithmetic means of two
launches per arm. Setup includes partition preparation, total includes
setup and FP64 CG, both use the slowest rank and exclude file input
and external residual verification. The rank counts refer to processes
on one host. These runs do not measure network scaling.

### Remote count from receive offsets

| Matrix | Ranks | Steps | Worst true relative residual | Setup s A / B | Total s A / B |
|---|---:|---:|---:|---:|---:|
| parabolic_fem | 2 | 10 | 5.17839e-09 | 0.71272 / 0.75864 | 1.15003 / 1.28872 |
| cfd1 | 2 | 83 | 9.46341e-09 | 0.37572 / 0.36897 | 1.60269 / 1.64677 |
| cfd2 | 2 | 141 | 9.88225e-09 | 0.62589 / 0.54432 | 4.35577 / 4.42049 |
| parabolic_fem | 4 | 11 | 5.41506e-09 | 0.73736 / 0.63951 | 1.08665 / 1.00409 |
| cfd1 | 4 | 92 | 9.8264e-09 | 0.34500 / 0.34107 | 1.50378 / 1.32146 |
| cfd2 | 4 | 221 | 9.79511e-09 | 0.84803 / 0.54375 | 6.31733 / 4.93197 |
| parabolic_fem | 8 | 11 | 7.4641e-09 | 0.87863 / 0.98462 | 1.71267 / 1.73298 |
| cfd1 | 8 | 94 | 9.31264e-09 | 1.15309 / 0.99346 | 4.65188 / 4.73920 |
| cfd2 | 8 | 198 | 9.87634e-09 | 1.24960 / 1.33448 | 12.88660 / 12.89710 |

### Neighbor check on the hot path

| Matrix | Ranks | Steps | Worst true relative residual | Setup s A / B | Total s A / B |
|---|---:|---:|---:|---:|---:|
| parabolic_fem | 2 | 10 | 5.17839e-09 | 0.73540 / 1.39658 | 1.35981 / 2.12369 |
| cfd1 | 2 | 83 | 9.46341e-09 | 0.53859 / 0.46339 | 1.83336 / 2.11420 |
| cfd2 | 2 | 141 | 9.88225e-09 | 0.65743 / 0.74149 | 5.15693 / 5.44658 |
| parabolic_fem | 4 | 11 | 5.41506e-09 | 0.59180 / 0.93151 | 1.01796 / 1.55641 |
| cfd1 | 4 | 92 | 9.8264e-09 | 0.48460 / 0.43516 | 2.00775 / 1.57839 |
| cfd2 | 4 | 221 | 9.79511e-09 | 0.49908 / 0.51688 | 5.33196 / 5.44032 |
| parabolic_fem | 8 | 11 | 7.4641e-09 | 1.00782 / 0.86224 | 1.76484 / 1.53187 |
| cfd1 | 8 | 94 | 9.31264e-09 | 1.17924 / 1.13360 | 5.18637 / 5.17188 |
| cfd2 | 8 | 198 | 9.87634e-09 | 1.08471 / 1.12268 | 12.40945 / 12.47135 |

The first variant reduced mean total time only at four ranks. The
second retained the two-rank slowdowns and failed to reproduce two
of the three four-rank gains. All 72 solves matched iterations and
cut counts within each layout and met the residual tolerance.
Setup varied substantially even across control launches. With only
two samples per arm and shared CPU time, the observed differences
cannot be attributed to allocation cost alone. Neither change was
adopted.
