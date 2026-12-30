# Triangular solves with fewer barriers

With several threads, the incomplete factors are solved with a level schedule.
On structured grids the levels consist of blocks of rows, and are processed
quickly. The coarse levels of the hierarchy have no such blocks. There are
hundreds of short levels with a barrier after each, and the threads mostly wait.

`precond.relax.solve.balanced=true` replaces those by steps in which each thread
gets its own set of rows, including rows that depend on each other. The method
follows GrowLocal (Boehnlein and others, 2025, arXiv 2503.05408), except that
the steps are built in a single pass. The option is off by default. It works
with ilu0, iluk, ilup, ilut and ilu0_chow_patel for the builtin backend.

* The solution has the same bits, so the iterations do not change.
* Both schedules are timed during the setup, and the faster one is used.
* The setup takes longer. Use the option when the same preconditioner is applied
  many times: several right-hand sides, lagged setup, or many iterations.

Whole solves in double precision with SA and ILU0 on a shared virtual machine
with 4 cores. Medians over 2 to 7 runs with 5 solves and 3 setups each, in ms. The medians of
the runs of the same binary vary by up to 10%.

| Problem | Threads | Iterations | Setup off / on | Solve off / on |
|---|---:|---:|---:|---:|
| Recirculating flow 112^3, Pe 10, BiCGStab | 4 | 11 | 786 / 881 | 1355 / 1255 |
| Recirculating flow 112^3, Pe 1e4, BiCGStab | 4 | 14 | 872 / 1026 | 1995 / 1881 |
| 15-point stencil 72^3, rows shuffled in blocks of 5000, CG | 2 | 46 | 403 / 559 | 1941 / 1652 |
| 15-point stencil 72^3, rows shuffled in blocks of 5000, CG | 4 | 46 | 195 / 386 | 1216 / 1186 |
| 15-point stencil 72^3, rows shuffled in blocks of 100, CG | 4 | 44 | 169 / 285 | 775 / 788, levels kept |

One triangular solve on the second level of the 128^3 flow problem with Pe 1e4
(402225 rows, 4.5M nonzeros) with 4 threads, for the lower and the upper factor:

| Schedule | Barriers | Solve ms | Schedule ms, both |
|---|---:|---:|---:|
| Levels | 1572 | 5.0 / 5.4 | |
| GrowLocal as published, trials with growing steps | 171 / 180 | 4.5 / 3.4 | 497 |
| Single pass, used here | 242 / 244 | 4.2 / 4.6 | 152 |

The published algorithm is meant for many cores and was reported to be 1.42
times faster than the point-to-point level schedule on 22 cores. More than 4
cores were not tested here.
