Preconditioners
===============

Aside from the AMG, AMGCL implements preconditioners for some common problem
types. For example, there is a Schur complement pressure correction
preconditioner for Navie-Stokes type problems, or CPR preconditioner for
reservoir simulations. Also, it is possible to use single level relaxation
method as a preconditioner.

General preconditioners
^^^^^^^^^^^^^^^^^^^^^^^

These preconditioners do not take the origin or structure of matrix into
account, and may be useful both on their own, as well as building blocks for
the composite preconditioners.

AMG
---

.. cpp:class:: template <class Backend, template <class> class Coarsening, template <class> class Relax> \
               amgcl::amg

   .. rubric:: Include ``<amgcl/amg.hpp>``

   AMG is one the most effective methods for the solution of large sparse
   unstructured systems of equations, arising, for example, from discretization
   of PDEs on unstructured grids [TrOS01]_. The method may be used
   as a black-box solver for various computational problems, since it does not
   require any information about the underlying geometry.
   
   The three template parameters allow the user to select the exact components
   of the method:
   
   - The :doc:`Backend <backends>` to transfer the constructed hierarchy to,
   - The :doc:`Coarsening <coarsening>` strategy for the hierarchy construction, and
   - The :doc:`Relaxation <relaxation>` scheme (smoother to use during the solution phase).

   .. cpp:type:: typename Backend::params backend_params

      The backend parameters

   .. cpp:type:: typename Backend::value_type value_type

      The value type of the system matrix

   .. cpp:type:: typename amgcl::math::scalar_of<value_type>::type scalar_type

      The scalar type corresponding to the value type. For example, when the
      value type is ``std::complex<double>``, then the scalar type is
      ``double``.

   .. cpp:type:: Coarsening<Backend> coarsening_type

      The coarsening class instantiated for the specified backend

   .. cpp:type:: Relax<Backend> relax_type

      The relaxation class instantiated for the specified backend

   .. cpp:class:: params 

      The AMG parameters. The coarsening and the relaxation parameters are
      encapsulated as part of the AMG parameters.

      .. cpp:type:: typename coarsening_type::params coarsening_params
         
         The type of the coarsening parameters

      .. cpp:type:: typename relax_type::params relax_params

         The type of the relaxation parameters

      .. cpp:member:: coarsening_params coarsening

         The coarsening parameters

      .. cpp:member:: relax_params relax

         The relaxation parameters

      .. cpp:member:: unsigned coarse_enough = Backend::direct_solver::coarse_enough()

         Specifies when a hierarchy level is coarse enough to be solved
         directly. If the number of variables at the level is lower than this
         threshold, then the hierarchy construction is stopped and the linear
         system is solved directly at this level. The default value comes from
         the direct solver class defined as part of the backend. 
         
      .. cpp:member:: bool direct_coarse = true

         Use direct solver at the coarsest level.  When set, the coarsest level
         is solved with a direct solver.  Otherwise a smoother is used as a
         solver. This may be useful when the system is singular, but is still
         possible to solve with an iterative solver.

      .. cpp:member:: unsigned max_levels = std::numeric_limits<unsigned>::max()

         The maximum number of levels.  If this number is reached even when the
         size of the last level is greater that ``coarse_enough``, then the
         hierarchy construction is stopped. The coarsest level will not be
         solved directly, but will use a smoother.

      .. cpp:member:: amgcl::level_sweeps npre = 1

         The number of pre-relaxations. This is either a single number, or a
         list with the values for the first levels, starting from the finest one.
         The last value is used on the rest of the levels.

         The coarse levels take only a part of the work, so the additional sweeps
         there are relatively cheap. With SPAI-0 this reduces the number of
         iterations of the pressure or diffusion problems, and on stretched meshes
         also the solution time::

             precond.npre=1,2 precond.npost=1,2

         or ``prm.precond.npre = prm.precond.npost = {1, 2}`` in the code. The two
         values should be the same when the solver needs a symmetric
         preconditioner (such as the conjugate gradients method). Problems with
         dominating convection may stop converging with additional sweeps of a
         diagonal relaxation.

      .. cpp:member:: amgcl::level_sweeps npost = 1

         The number of post-relaxations, set in the same way as ``npre``.

      .. cpp:member:: unsigned ncycle = 1

         The shape of AMG cycle (1 for V-cycle, 2 for W-cycle, etc). The
         relaxation is a part of the repeated cycle, and the finest level is
         visited ``ncycle`` times as well. This makes the value of 2 twice as
         expensive as the W-cycle available with ``cycle.type=kappa``.

      .. cpp:member:: amgcl::cycle_params cycle

         The kind of the cycle, see :ref:`below <amg-cycles>`.

      .. cpp:member:: unsigned pre_cycles = 1

         The number of cycles to make as part of preconditioning.

      .. cpp:member:: bool allow_rebuild = false

         Keep transfer operator matrices (:math:`P` and :math:`R`) in internal
         format to allow for quick rebuild of the hierarchy. See
         :cpp:func:`amgcl::amg::rebuild()`.

   .. cpp:function:: template <class Matrix> \
                     void rebuild(const Matrix &A, const backend_params &bprm = backend_params())

      Rebuild the hierarchy using the new system matrix.
      Requires ``allow_rebuild`` to be set in parameters.
      The transfer operators created during the initial setup are reused in
      order to create the coarse system matrices:
      :math:`A_c^{\text{new}} = R A^{new} P`.

.. _amg-cycles:

Multigrid cycles
^^^^^^^^^^^^^^^^

.. cpp:class:: amgcl::cycle_params

   The parameters allow to solve the coarse problems more accurately than the
   V-cycle does. Only the coarse levels are visited more often, so this is
   relatively cheap. The number of iterations usually grows slower with the size
   of the problem, but each of the iterations takes more time.

   .. cpp:member:: amgcl::cycle_kind::type type = standard

      ``standard``
         The shape of the cycle is defined by ``ncycle`` parameter of the AMG.
         The rest of the parameters below have no effect.
      ``kappa``
         The coarse problem is solved twice: the second solve continues from the
         solution found by the first one [AvYa22]_. The preconditioner is a fixed
         linear operator. It is not symmetric with ``kappa=2``, even when the
         matrix is.
      ``krylov``
         The K-cycle [NoVa08]_. The two solves serve as search directions for a
         flexible Krylov method. This is more robust, but **the preconditioner
         is not a fixed linear operator** and is only suitable for some of the
         solvers, see below.

      ``ncycle`` should be equal to 1 with the last two types.

   .. cpp:member:: unsigned kappa = 0

      Defines how often the coarse levels are visited. The first solve on a
      coarse level has the same value of ``kappa``, and the second one has
      ``kappa - 1``. So the value of 1 stands for the V-cycle, 2 for the F-cycle,
      and the number of levels in the hierarchy (or more) for the W-cycle. Values
      between those are cheaper than the W-cycle when there are many levels.

      Zero is the W-cycle with limited cost: the second solve is skipped on the
      levels that are not coarse enough, so that the work per cycle on level
      :math:`i` does not exceed :math:`2 \cdot 0.75^i` of the work on the finest
      level.

   .. cpp:member:: double tol = 0.25

      Skip the second solve when the relative residual of the coarse problem is
      below the value after the first one. Only used with the K-cycle.

   .. cpp:member:: bool galerkin = true

      Make the residual of the coarse problem orthogonal to the search
      directions, instead of minimizing the residual. Only used with the K-cycle.

The K-cycle is supposed to be used with
:cpp:class:`amgcl::solver::fgmres`, which allows the preconditioner to change
between iterations. :cpp:class:`amgcl::solver::bicgstab` with the right
preconditioning (the default), :cpp:class:`amgcl::solver::idrs` and
:cpp:class:`amgcl::solver::richardson` have also reached the requested accuracy
in the tests. Other solvers should be avoided:

- :cpp:class:`amgcl::solver::bicgstabl` reports convergence, but the solution is
  wrong. :cpp:class:`amgcl::solver::verified_solver` (``solver.verify = true``)
  finds this out and restores the accuracy, but takes several times more
  iterations;
- :cpp:class:`amgcl::solver::gmres` and :cpp:class:`amgcl::solver::lgmres` need
  about twice as many iterations;
- :cpp:class:`amgcl::solver::cg` converges slower than ``fgmres``, unless
  ``solver.flexible = true`` is set. With that, it is the best choice for the
  symmetric positive definite problems, as it does not need to store the basis.

Example (runtime parameters)::

    solver.type = fgmres
    precond.coarsening.type = quality_aggregation
    precond.relax.type = ilu0
    precond.cycle.type = krylov

The K-cycle is mostly useful with
:cpp:class:`amgcl::coarsening::quality_aggregation`. It also works with any other
coarsening. In the distributed memory each visit to a coarse level needs up to two
global reductions, and the number of the visits grows with the number of levels.
Setting ``kappa`` to 2 or 3 limits that.

Single-level relaxation
-----------------------

.. cpp:class:: template <class Backend, template <class> class Relax> \
               amgcl::relaxation::as_preconditioner

   .. rubric:: Include ``<amgcl/relaxation/as_preconditioner.hpp>``

   Allows to use a :doc:`relaxation <relaxation>` method as a standalone
   preconditioner.

   .. cpp:type:: Relax<backend> smoother;

      The relaxation class instantiated for the specified backend

   .. cpp:type:: typename smoother::params params

      The relaxation params are inherited as the parameters for the
      preconditioner

Dummy
-----

.. cpp:class:: template <class Backend> \
               amgcl::preconditioner::dummy

   .. rubric:: Include ``<amgcl/preconditioner/dummy.hpp>``

   The dummy preconditioner, equivalent to an identity matrix. May be used to
   test the convergence of unpreconditioned iterative solvers.

   .. cpp:class:: params

      There are no parameters

Composite preconditioners
^^^^^^^^^^^^^^^^^^^^^^^^^

The preconditioners in this section take the into account the block structure
of the system and properties of the individual blocks. Most often the
preconditioners are used for the solution of saddle point or Stokes-like
systems, where the system matrix may be represented in the following form:

.. math::
   :label: saddle_point_eq

    \begin{pmatrix}
        A & B_1^T \\
        B_2 & C
    \end{pmatrix}
    \begin{pmatrix}
        u \\ p
    \end{pmatrix}
    =
    \begin{pmatrix}
        b_u \\ b_p
    \end{pmatrix}

CPR
---

.. cpp:class:: template <class PPrecond, class SPrecond> \
               amgcl::preconditioner::cpr

   .. rubric:: Include ``<amgcl/preconditioner/cpr.hpp>``

   The Constrained Pressure Residual (CPR) preconditioner [Stue07]_. The CPR
   preconditioners are based on the idea that coupled system solutions are
   mainly determined by the solution of their elliptic components (i.e.,
   pressure). Thus, the procedure consists of extracting and accurately solving
   pressure subsystems. Residuals associated with this solution are corrected
   with an additional preconditioning step that recovers part of the global
   information contained in the original system.

   The template parameters ``PPrecond`` and ``SPrecond`` for the CPR
   preconditioner specify which preconditioner to use with the pressure
   subblock (the :math:`C` matrix in :eq:`saddle_point_eq`), and with the
   complete system.

   The system matrix should be ordered by grid nodes, so that the pressure and
   suturation/concentration unknowns belonging to the same grid node are
   compactly located together in the vector of unknowns. The pressure should be
   the first unknown in the block of unknowns associated with a grid node.

   .. cpp:class:: params

      The CPR preconditioner parameters

      .. cpp:type:: typename SPrecond::value_type value_type

         The value type of the system matrix

      .. cpp:type:: typename PPrecond::params pprecond_params

         The type of the pressure preconditioner parameters

      .. cpp:type:: typename SPrecond::params sprecond_params

         The type of the global preconditioner parameters

      .. cpp:member:: pprecond_params pprecond

         The pressure preconditioner parameters

      .. cpp:member:: sprecond_params sprecond

         The global preconditioner parameters

      .. cpp:member:: int block_size = 2
      
         The number of unknowns associated with each grid node. The default
         value is 2 when the system matrix has scalar value type. Otherwise,
         the block size of the system matrix value type is used.

      .. cpp:member:: size_t active_rows = 0

         When non-zero, only unknowns below this number are considered to be
         pressure. May be used when a system matrix contains unstructured tail
         block (for example, the unknowns associated with wells).

      .. cpp:member:: bool pressure_residual = false

         Only compute the residual of the pressure equations after the first
         stage. The rows of these equations are stored as a separate matrix,
         which has ``block_size`` times fewer values than the system matrix,
         and replaces the product with that one. The result only differs by the
         rounding errors.

   .. cpp:function:: template <class Matrix> \
                     void rebuild(const Matrix &K, const backend_params &bprm = backend_params())

      Rebuild the preconditioner using the new values of the system matrix.
      The pressure matrix and the transfer operator are computed again, and
      both of the nested preconditioners are updated. See
      :ref:`rebuild-composite`.

   .. cpp:function:: template <class Matrix> \
                     void partial_update(const Matrix &K, bool update_transfer_ops = true, const backend_params &bprm = backend_params())

      Create the global preconditioner, and optionally the transfer operator,
      for the new values of the system matrix. The pressure preconditioner
      stays as it was, together with the pressure matrix it was built from.
      This is cheaper than ``rebuild()``, but the pressure part is getting out
      of date.

CPR (DRS)
---------

.. cpp:class:: template <class PPrecond, class SPrecond> \
               amgcl::preconditioner::cpr_drs

   .. rubric:: Include ``<amgcl/preconditioner/cpr.hpp>``

   The Constrained Pressure Residual (CPR) preconditioner with weighted dynamic
   row sum (WDRS) [Grie14]_, [BrCC15]_.

   The template parameters ``PPrecond`` and ``SPrecond`` for the CPR WDRS
   preconditioner specify which preconditioner to use with the pressure
   subblock (the :math:`C` matrix in :eq:`saddle_point_eq`), and with the
   complete system.

   The system matrix should be ordered by grid nodes, so that the pressure and
   suturation/concentration unknowns belonging to the same grid node are
   compactly located together in the vector of unknowns. The pressure should be
   the first unknown in the block of unknowns associated with a grid node.

   .. cpp:class:: params

      The CPR preconditioner parameters

      .. cpp:type:: typename SPrecond::value_type value_type

         The value type of the system matrix

      .. cpp:type:: typename PPrecond::params pprecond_params

         The type of the pressure preconditioner parameters

      .. cpp:type:: typename SPrecond::params sprecond_params

         The type of the global preconditioner parameters

      .. cpp:member:: pprecond_params pprecond

         The pressure preconditioner parameters

      .. cpp:member:: sprecond_params sprecond

         The global preconditioner parameters

      .. cpp:member:: int block_size = 2
      
         The number of unknowns associated with each grid node. The default
         value is 2 when the system matrix has scalar value type. Otherwise,
         the block size of the system matrix value type is used.

      .. cpp:member:: size_t active_rows = 0

         When non-zero, only unknowns below this number are considered to be
         pressure. May be used when a system matrix contains unstructured tail
         block (for example, the unknowns associated with wells).

      .. cpp:member:: bool pressure_residual = false

         Only compute the residual of the pressure equations after the first
         stage. The rows of these equations are stored as a separate matrix,
         which has ``block_size`` times fewer values than the system matrix,
         and replaces the product with that one. The result only differs by the
         rounding errors.

      .. cpp:member:: double eps_dd = 0.2

         Controls the severity of the violation of diagonal dominance. See
         [Grie14]_ for more details.

      .. cpp:member:: double eps_ps = 0.02

         Controls the pressure/saturation coupling. See [Grie14]_ for more
         details.

      .. cpp:member:: std::vector<double> weights

         The weights for the weighted DRS method. See [BrCC15]_ for more
         details.

   .. cpp:function:: template <class Matrix> \
                     void rebuild(const Matrix &K, const backend_params &bprm = backend_params())

      Rebuild the preconditioner using the new values of the system matrix.
      The pressure matrix and the transfer operator are computed again, and
      both of the nested preconditioners are updated. See
      :ref:`rebuild-composite`.

   .. cpp:function:: template <class Matrix> \
                     void partial_update(const Matrix &K, bool update_transfer_ops = true, const backend_params &bprm = backend_params())

      Create the global preconditioner, and optionally the transfer operator,
      for the new values of the system matrix. The pressure preconditioner
      stays as it was, together with the pressure matrix it was built from.
      This is cheaper than ``rebuild()``, but the pressure part is getting out
      of date.

CPTR
----

.. cpp:class:: template <class EPrecond, class SPrecond> \
               amgcl::preconditioner::cptr

   .. rubric:: Include ``<amgcl/preconditioner/cptr.hpp>``

   The Constrained Pressure-Temperature Residual (CPTR) preconditioner
   [CrCW20]_, [RJLW20]_ is an extension of the CPR for problems where the
   pressure is not the only unknown with an elliptic nature, such as
   non-isothermal multiphase flows with a strong heat conduction. The first
   :math:`m` unknowns of each cell, :math:`e`, are left in the reduced system

   .. math::

      B_{ee} = A_{ee} - D_{es} D_{ss}^{-1} A_{se}

   where :math:`s` are the remaining unknowns, and :math:`D_{es}, D_{ss}` are the
   diagonal (cell-wise) blocks of the system matrix. The number of the elliptic
   unknowns is set by the value type of the ``EPrecond`` backend, and
   ``SPrecond`` is the global preconditioner with either block or scalar values:

   .. code-block:: cpp

      // Pressure, temperature, saturation in each of the cells:
      typedef amgcl::backend::builtin<amgcl::static_matrix<double, 3, 3>> SBackend;
      typedef amgcl::backend::builtin<amgcl::static_matrix<double, 2, 2>> EBackend;

      typedef amgcl::make_solver<
          amgcl::preconditioner::cptr<
              amgcl::amg<EBackend, amgcl::coarsening::smoothed_aggregation, amgcl::relaxation::ilu0>,
              amgcl::relaxation::as_preconditioner<SBackend, amgcl::relaxation::ilu0>
              >,
          amgcl::solver::bicgstab<SBackend>
          > Solver;

      Solver solve(amgcl::adapter::block_matrix<SBackend::value_type>(A));

   **When to use it.** With a strong conduction the number of iterations is
   several times smaller than that of the CPR. When the temperature is mostly
   advected, :cpp:class:`cpr_drs` is the better choice: the reduced system is
   hard for smoothed aggregation then, and the solution may diverge.
   :cpp:class:`amgcl::coarsening::aggregation` in ``EPrecond`` works in both
   cases, and needs more iterations when the conduction is strong.

   **MPI.** ``amgcl::mpi::cptr`` (``<amgcl/mpi/cptr.hpp>``) has the same
   parameters. A cell should have all of its unknowns in the same process, and
   ``active_rows`` is the number of the local rows that belong to the cells.

   .. cpp:class:: params

      .. cpp:member:: typename EPrecond::params eprecond

         Parameters of the preconditioner for the elliptic unknowns

      .. cpp:member:: typename SPrecond::params sprecond

         Parameters of the global preconditioner

      .. cpp:member:: int block_size

         The number of unknowns in a cell. The elliptic ones go first. Only has to be
         set when the system matrix has scalar values; the default is :math:`m + 1`
         in this case.

      .. cpp:member:: size_t active_rows = 0

         When non-zero, only the first ``active_rows`` rows of the matrix belong to the
         cells, and the rest is left to the global preconditioner.

   .. cpp:function:: template <class Matrix> \
                     void rebuild(const Matrix &K, const backend_params &bprm = backend_params())

      Rebuild the preconditioner using the new values of the system matrix. See
      :ref:`rebuild-composite`.

Schur Pressure Correction
-------------------------

.. cpp:class:: template <class USolver, class PSolver> \
               amgcl::preconditioner::schur_pressure_correction

   .. rubric:: Include ``<amgcl/preconditioner/schur_pressure_correction.hpp>``

   The system :eq:`saddle_point_eq` may be rewritten as

   .. math::

      \begin{pmatrix}
          A & B_1^T \\
          0 & S
      \end{pmatrix}
      \begin{pmatrix}
          u \\ p
      \end{pmatrix}
      =
      \begin{pmatrix}
          b_u \\ b_p - B_2 A^{-1} b_u
      \end{pmatrix}

   where :math:`S = C - B_2 A^{-1} B_1^T` is the Schur complement. The Schur
   complement pressure correction preconditioner uses this representation and
   an approximation to the Schur complement matrix in order to decouple the
   pressure and the velocity parts of the system [ElHS08]_.

   The two template parameters for the method, ``USolver`` and ``PSolver``,
   specify the :doc:`preconditioned solvers <coupled_solvers>` for the
   :math:`A` and :math:`S` blocks.

   .. cpp:class:: params

      The parameters for the Schur pressure correction preconditioner

      .. cpp:type:: typename USolver::params usolver_params

         The type of the USolver parameters

      .. cpp:type:: typename PSolver::params psolver_params

         The type of the PSolver parameters

      .. cpp:member:: usolver_params usolver

         The USolver parameters

      .. cpp:member:: psolver_params psolver

         The PSolver parameters

      .. cpp:member:: std::vector<char> pmask

         The indicator vector, containing 1 for pressure unknowns, and 0
         otherwise.

      .. cpp:member:: int type = 1

         The variant of the block preconditioner to use.

         - When ``type = 1``:

           .. math::

              \begin{aligned}
              S p &= b_p - B_2 A^{-1} b_u \\
              A u &= b_u - B_1^T p
              \end{aligned}

         - When ``type = 2``:

           .. math::

              \begin{aligned}
              S p &= b_p \\
              A u &= b_u - B_1^T p
              \end{aligned}

         - When ``type = 3``:

           .. math::

              \begin{aligned}
              A u &= b_u \\
              -S p &= b_p
              \end{aligned}

           This block-diagonal variant is symmetric positive definite when the
           system matrix is symmetric, :math:`A` is positive definite, and both
           nested solvers are fixed symmetric operators (for example, a single
           application of AMG with
           :cpp:class:`amgcl::solver::preonly`). It is intended for
           :cpp:class:`amgcl::solver::minres`. Use ``adjust_p = 1`` for
           steady-state Stokes problems, and ``adjust_p = 2`` when :math:`A` is
           dominated by the mass matrix ((small time steps).

      .. cpp:member:: bool approx_schur = false

         When set, approximate :math:`A^{-1}` as :math:`\mathrm{diag}(A)^{-1}`
         during computation of the matrix-less Schur complement when solving
         the :math:`Sp=b_p` system. Otherwise, the full solve using ``USolver``
         is used.

      .. cpp:member:: int adjust_p = 1

         Adjust the matrix used to construct the preconditioner for the Schur
         complement system.

         - When ``adjust_p = 0``, use the unmodified :math:`C` matrix;
         - When ``adjust_p = 1``, use :math:`C - \mathrm{diag}(B_2 \mathrm{diag}(A)^{-1} B_1^T)`;
         - When ``adjust_p = 2``, use :math:`C - B_2 \mathrm{diag}(A)^{-1} B_1^T`.

         The default value is 0 in the MPI version of the preconditioner.

      .. cpp:member:: bool simplec_dia = true

         When set, use :math:`\frac{1}{\sum_j \|A_{i,j}\|}` instead of
         :math:`\mathrm{diag}(A)^{-1}` as the approximation for :math:`A^{-1}`
         (similar to the SIMPLEC algorithm).

      .. cpp:member:: int verbose = 0

         - When ``verbose >= 1``, show the number of iterations and the relative
           residual achieved after each nested solve.
         - When ``verbose >= 2``, save the :math:`A` and :math:`C` submatrices as
           ``Kuu.mtx`` and ``Kpp.mtx``.

   .. cpp:function:: template <class Matrix> \
                     void rebuild(const Matrix &K, const backend_params &bprm = backend_params())

      Rebuild the preconditioner using the new values of the system matrix.
      The subblocks of the matrix are extracted again, and both of the nested
      solvers are updated. See :ref:`rebuild-composite`.

Pressure transform
------------------

.. cpp:class:: template <class Precond> \
               amgcl::preconditioner::pressure_transform

   .. rubric:: Include ``<amgcl/preconditioner/pressure_transform.hpp>``

   A monolithic preconditioner for coupled velocity-pressure systems, such as
   the Stokes and Oseen problems or a linearized low Mach number flow:

   .. math::

      \begin{bmatrix} A & B_1^T \\ B_2 & C \end{bmatrix}
      \begin{bmatrix} u \\ p \end{bmatrix} =
      \begin{bmatrix} b_u \\ b_p \end{bmatrix}

   The change of the unknowns :math:`u = v - D^{-1} B_1^T p` with
   :math:`D = dia(A)` results in the matrix [Nota17]_

   .. math::

      \begin{bmatrix}
      A & (I - A D^{-1}) B_1^T \\
      B_2 & C - B_2 D^{-1} B_1^T
      \end{bmatrix}

   which is suitable for AMG, since the pressure block is not empty anymore.
   All of the unknowns are solved for at once, as opposed to the block
   preconditioners with separate solvers for the velocity and the pressure. Each
   kind of the unknowns should be coarsened on its own, see
   :cpp:class:`amgcl::coarsening::unknown_based`:

   .. code-block:: cpp

      typedef amgcl::backend::builtin<double> Backend;

      typedef amgcl::make_solver<
          amgcl::preconditioner::pressure_transform<
              amgcl::amg<
                  Backend,
                  amgcl::coarsening::unknown_based<
                      amgcl::coarsening::smoothed_aggregation>::type,
                  amgcl::relaxation::ilu0
                  >
              >,
          amgcl::solver::fgmres<Backend>
          > Solver;

      Solver::params prm;
      prm.precond.pmask = pmask;                 // 1 for the pressure, 0 for the rest
      prm.precond.precond.coarsening.kind = kind;  // e.g. 0, 1, 2 for the velocities, 3 for the pressure

      Solver solve(A, prm);

   **When to use it.** The number of iterations almost does not depend on the
   size of the grid and on the time step, so this pays off for stationary
   problems and for large time steps. With small time steps
   :cpp:class:`schur_pressure_correction` with ``adjust_p = 2`` and
   ``approx_schur = true`` converges fast as well, and is cheaper. The transformed
   matrix has 1.4 to 3 times more nonzeros than the original one.

   ILU(0) is the best relaxation for the finite volume and the staggered
   discretizations. Unsmoothed aggregation (:cpp:class:`coarsening::aggregation`)
   needs more iterations, but takes less memory and a shorter setup. Try SPAI-0
   when ILU(0) fails, as it happened with Taylor-Hood finite elements, and with
   the staggered grid when the convection was strong.

   **MPI.** ``amgcl::mpi::pressure_transform``
   (``<amgcl/mpi/pressure_transform.hpp>``) and
   ``amgcl::mpi::coarsening::unknown_based``
   (``<amgcl/mpi/coarsening/unknown_based.hpp>``) have the same parameters, where
   ``pmask`` and ``kind`` describe the local unknowns. ILU(0) only works with the
   local part of the matrix, and suffers from small domains on the coarse levels
   more than usual. The following settings keep the number of iterations close to
   that of a single process:

   .. code-block:: cpp

      typedef amgcl::mpi::make_solver<
          amgcl::mpi::pressure_transform<
              amgcl::mpi::amg<
                  Backend,
                  amgcl::mpi::coarsening::unknown_based<
                      amgcl::mpi::coarsening::smoothed_aggregation>::type<Backend>,
                  amgcl::mpi::relaxation::ilu0<Backend>
                  >
              >,
          amgcl::mpi::solver::fgmres<Backend>
          > Solver;

      prm.precond.precond.coarsening.aggr.mis2 = true;
      prm.precond.precond.repart.min_per_proc = 2000;

   .. cpp:class:: params

      .. cpp:member:: typename Precond::params precond

         The parameters of the preconditioner for the transformed matrix

      .. cpp:member:: std::vector<char> pmask

         Nonzero for the pressure unknowns. The runtime interface is the same as
         that of the :cpp:class:`schur_pressure_correction` (``pmask_size`` with
         either ``pmask`` or ``pmask_pattern``).

   .. cpp:function:: template <class Matrix> \
                     void rebuild(const Matrix &K, const backend_params &bprm = backend_params())

      Rebuild the preconditioner using the new values of the system matrix. See
      :ref:`rebuild-composite`.

Multilevel ILU
--------------

.. cpp:class:: template <class Backend> \
               amgcl::preconditioner::multilevel_ilu

   .. rubric:: Include ``<amgcl/preconditioner/multilevel_ilu.hpp>``

   A multilevel incomplete LU factorization for general matrices, such as saddle
   point problems and matrices with zeros on the diagonal, where the single-level
   factorizations and AMG fail. Nothing has to be known about the unknowns. The
   matrix is scaled and reordered, and the unknowns with bad pivots are deferred
   to the next level. The method follows the ideas of [ChGJ21]_:

   .. code-block:: cpp

      typedef amgcl::backend::builtin<double> Backend;

      typedef amgcl::make_solver<
          amgcl::preconditioner::multilevel_ilu<Backend>,
          amgcl::solver::fgmres<Backend>
          > Solver;

      Solver::params prm;
      prm.solver.M = 60;

      Solver solve(A, prm);

   **When to use it.** This is a fallback for hard problems. The setup takes much
   longer than that of ILU(0) or AMG, and both the setup and the solution are
   serial for the most part, so use the other preconditioners as long as those
   converge. A direct solver may be faster for small and two-dimensional problems;
   the memory of the multilevel ILU is limited by ``fill``, and it is much cheaper
   in three dimensions. Increase ``fill`` when the convergence is slow.

   Only the ``builtin`` backends with scalar values are supported. The class is
   not available for MPI.

   .. cpp:class:: params

      .. cpp:member:: double tau = 1e-2

         Drop tolerance

      .. cpp:member:: double fill = 5

         Limit for the number of nonzeros in a row of U or a column of L, relative to
         that of the system matrix

      .. cpp:member:: double cond = 5

         Limit for the inverses of the scaled pivots, and for the estimated norms of
         the inverse factors. The unknowns above the limit are deferred.

      .. cpp:member:: unsigned dense_enough = 500

         The Schur complement of this size is factorized as a dense matrix

      .. cpp:member:: unsigned sym_levels = 2

         The number of levels where a matrix with a symmetric nonzero pattern is reordered
         symmetrically. Otherwise the rows are permuted to get large values on the diagonal.

.. _rebuild-composite:

Rebuilding a composite preconditioner
-------------------------------------

The CPR and the Schur pressure correction preconditioners, including their
distributed versions, may be updated when the values of the system matrix
change and its nonzero pattern does not. This is usual for time stepping and
for Newton iterations:

.. code-block:: cpp

    typedef amgcl::make_solver<
        amgcl::preconditioner::cpr<
            amgcl::amg<PBackend, amgcl::coarsening::smoothed_aggregation, amgcl::relaxation::spai0>,
            amgcl::relaxation::as_preconditioner<SBackend, amgcl::relaxation::ilu0>
            >,
        amgcl::solver::bicgstab<SBackend>
        > Solver;

    Solver::params prm;
    prm.precond.pprecond.allow_rebuild = true;

    Solver solve(A, prm);
    solve(rhs, x);

    // ... assemble the new values of A ...

    solve.precond().rebuild(A);
    solve(rhs, x);

Everything that depends on the values of the matrix is computed again. What is
reused depends on the nested preconditioners:

- AMG with ``allow_rebuild`` set keeps its transfer operators, see
  :cpp:func:`amgcl::amg::rebuild()`. The option is on by default with the
  ``builtin`` backend, and has to be set for the MPI version of AMG. The
  convergence may get worse after large changes of the matrix, in which case a
  new preconditioner should be created;
- nested solvers (``make_solver`` and ``make_block_solver``) and the runtime
  preconditioners follow the rule for the preconditioner they contain;
- any other preconditioner, including the single-level relaxation and AMG
  without ``allow_rebuild``, is created anew. The result is the same as after a
  complete setup, and so is the cost.

A changed nonzero pattern results in ``std::runtime_error``, thrown by each of
the processes in the case of MPI, and the preconditioner stays as it was. A new
preconditioner should be created then. Note that the explicitly stored zeros are
a part of the pattern.
