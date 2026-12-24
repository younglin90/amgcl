Distributed (MPI) solvers
=========================

The distributed versions of the components are located in the ``amgcl::mpi``
namespace and in the ``amgcl/mpi`` folder. The matrix is distributed between the
MPI processes by continuous chunks of rows, see :doc:`/tutorial/poisson3DbMPI`.

Available components
--------------------

=================  ============================================================
Iterative solvers  All of the solvers from :doc:`iter_solvers`
Preconditioners    AMG, single-level relaxation, dummy, nested solver, CPR,
                   CPR (DRS), Schur pressure correction, block preconditioner,
                   subdomain deflation
Coarsening         ``aggregation``, ``smoothed_aggregation``,
                   ``smoothed_aggr_emin``, ``ruge_stuben``, ``lair``,
                   ``as_scalar``
Relaxation         All of the smoothers from :doc:`relaxation`
Direct solvers     ``skyline_lu``, ``eigen_splu``, ``pastix``, ``cudss``
Coupled solvers    ``mpi::make_solver``, ``mpi::make_block_solver``,
                   ``mpi::deflated_solver``
Null-space         ``mpi::coarsening::rigid_body_modes``
Repartitioning     ``merge``, ``parmetis``, ``ptscotch``
=================  ============================================================

The Gauss-Seidel smoother is hybrid: the unknowns of the other processes are
exchanged once before each sweep, and the sweep itself is local. The incomplete
factorizations and SPAI-1 only use the local (diagonal) block of the matrix. The
number of iterations may thus slightly depend on the number of processes.

Performance considerations
--------------------------

* A global reduction gets more expensive with the number of processes. The table
  shows the number of reductions per matrix-vector product:

  ================  =================  =====================================
  Solver            Default            With the option
  ================  =================  =====================================
  CG                3                  1 (``single_reduction``)
  MINRES            3
  BiCGStab          2
  BiCGStab(L)       (2L+1)/2L
  GMRES, LGMRES,    j+2 on the j-th    2 (``cgs2``)
  FGMRES            step of the cycle
  IDR(s)            (2s+3)/(s+1)
  Richardson        1
  ================  =================  =====================================

  The options are disabled by default, because those need more vector
  operations, and may be slower when the communication is cheap.

* The matrix of the coarsest level is gathered to a single process and is solved
  there, unless the direct solver is distributed (PaStiX). All other processes
  have to wait, so on a large number of processes it may be reasonable to reduce
  ``coarse_enough`` (3000 by default), or to replace the direct solver with the
  smoother (``direct_coarse=false``). A smaller coarsest level means more levels,
  and hence more messages per iteration.

* The Chebyshev smoother needs a halo exchange for each degree of the polynomial.

* ``ruge_stuben`` and ``lair`` coarsen slower than ``smoothed_aggregation``, and
  so need more messages per iteration.
