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
                   ``quality_aggregation``, ``line_aggregation``,
                   ``as_scalar``
Relaxation         All of the smoothers from :doc:`relaxation`
Direct solvers     ``skyline_lu``, ``eigen_splu``, ``pastix`` (5 or 6),
                   ``cudss``
Coupled solvers    ``mpi::make_solver``, ``mpi::make_block_solver``,
                   ``mpi::deflated_solver``, ``mpi::adaptive_solver``
Null-space         ``mpi::coarsening::rigid_body_modes``
Repartitioning     ``merge``, ``parmetis``, ``ptscotch``
=================  ============================================================

The Gauss-Seidel smoother is hybrid: the unknowns of the other processes are
exchanged once before each sweep, and the sweep itself is local. The incomplete
factorizations and SPAI-1 only use the local (diagonal) block of the matrix, and the line relaxation
cuts the lines at the boundaries between the processes. The
number of iterations may thus slightly depend on the number of processes.

Performance considerations
--------------------------

The defaults of the distributed solvers are chosen so that the solution scales
with the number of processes:

* A global reduction gets more expensive with the number of processes. The table
  shows the number of reductions per iteration:

  ================  =================  =====================================
  Solver            Default            With the option disabled
  ================  =================  =====================================
  CG                1                  3 (``single_reduction``)
  MINRES            2
  BiCGStab          2                  4 (``fewer_reductions``)
  BiCGStab(L)       (2L+1)/L
  GMRES, LGMRES,    at most 2          j+2 on the j-th step of the cycle
  FGMRES                               (``cgs2``)
  IDR(s)            (2s+3)/(s+1)
  Richardson        1
  ================  =================  =====================================

  The options are disabled by default in the shared memory solvers, because those
  need more vector operations. It may also make sense to disable the options when
  the number of processes is small and the local problems are large.

* The coarsest level is replicated on all of the processes by the ``skyline_lu``
  direct solver. The processes share the work on the factorization, and the
  solution needs a single collective operation. With enough processes, each of
  those only keeps its own rows of the inverse matrix, otherwise the triangular
  solution is repeated by each of the processes. The latter is why the default
  value of ``coarse_enough`` is 1000 (divided by the block size) instead of 3000
  used in the shared memory. Set ``direct.inverse`` to ``true`` to use the inverse
  matrix with a few processes too. Its setup is more expensive, so this only pays
  off when the preconditioner is reused for dozens of right-hand sides. The
  ``eigen_splu`` and ``cudss`` solvers gather the problem on a single process.

* The setup stage reuses the known row and column partitions of the matrices, so
  that most of the new matrices need a single collective operation, and
  ``transpose()`` does not need any. When the partitions are known in user code,
  pass those to the constructor of ``distributed_matrix`` (see
  ``row_partition()`` and ``col_partition()``). Use ``product(A, B, C)`` instead
  of ``product(A, *product(B, C))`` when the intermediate matrix is not needed.

* The aggregation-based coarsenings look for the independent set in the square of
  the connectivity graph by default, and each process waits for its neighbors of
  higher rank. Set ``precond.coarsening.aggr.mis2`` to ``true`` in order to
  exchange only the values for the adjacent variables instead. The hierarchy, and
  so the number of iterations, does not depend on the number of processes in this
  case, as long as the smoother does not, and the global order of the unknowns
  stays the same. The hierarchy is usually cheaper, but may take more iterations
  for diffusion problems, as it is the case in the shared memory.

* The coarse levels are merged to a smaller number of processes, so that the
  number of messages does not grow when the local domains get tiny. This is
  controlled by the parameters of the ``merge`` repartitioner:

  ``enable`` (true)
    Enables the merging.
  ``min_per_proc`` (200)
    Merge the domains of a coarse level when there are fewer rows per process on
    average. Larger values make sense for the slow networks or for the GPU
    backends.
  ``shrink_ratio`` (8)
    The number of consecutive processes that are merged into one.

  The graph partitioners (``parmetis``, ``ptscotch``) are only applied to the
  coarse levels when their ``shrink`` parameter is enabled.

* The Chebyshev smoother needs a halo exchange for each degree of the polynomial,
  and the F-F-C Jacobi one needs an exchange for each of its three sweeps.

* ``ruge_stuben``, ``lair``, and ``quality_aggregation`` coarsen slower than
  ``smoothed_aggregation``, and so need more messages per iteration.

* The K-cycle and the kappa-cycle (see :ref:`amg-cycles`) visit the coarse levels
  several times. The K-cycle also needs at most two global reductions per visit.
  Set ``precond.cycle.kappa`` to 2 or 3 to limit the number of the visits.
