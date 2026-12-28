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
