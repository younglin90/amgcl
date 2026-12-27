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
