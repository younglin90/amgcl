Coupling Solvers with Preconditioners
=====================================

These classes provide a convenient way to couple an iterative solver and a
preconditioner. This may be used both for convenience and as a building block
for a composite :doc:`preconditioner <preconditioners>`.

make_solver
-----------

.. cpp:class:: template <class Precond, class IterSolver> \
               amgcl::make_solver

   .. rubric:: Include ``<amgcl/make_solver.hpp>``

   The class has two template parameters: ``Precond`` and ``IterSolver``, which
   specify the preconditioner and the iterative solver to use. During
   construction of the class, instances of both components are constructed and
   are ready to use as a whole.

   .. cpp:type:: typename Backend::params backend_params

      The backend parameters

   .. cpp:type:: typename Backend::value_type value_type

      The value type of the system matrix

   .. cpp:type:: typename amgcl::math::scalar_of<value_type>::type scalar_type

      The scalar type corresponding to the value type. For example, when the
      value type is ``std::complex<double>``, then the scalar type is
      ``double``.

   .. cpp:class:: params

      The coupled solver parameters

      .. cpp:member:: typename Precond::params precond

         The preconditioner parameters

      .. cpp:member:: IterSolver::params solver

         The iterative solver parameters

   .. cpp:function:: template <class Matrix> \
                     make_solver(const Matrix &A, \
                                 const params &prm = params(), \
                                 const backend_params &bprm = backend_params())

      The constructor

   .. cpp:function:: template <class Matrix, class VectorRHS, class VectorX> \
                     std::tuple<size_t, scalar_type> operator()( \
                         const Matrix &A, const VectorRHS &rhs, VectorX &x) const

      Computes the solution for the given system matrix ``A`` and the
      right-hand side ``rhs``.  Returns the number of iterations made and
      the achieved residual as a ``std::tuple``. The solution vector
      ``x`` provides initial approximation on input and holds the computed
      solution on output.
      
      The system matrix may differ from the matrix used during
      initialization. This may be used for the solution of non-stationary
      problems with slowly changing coefficients. There is a strong chance
      that a preconditioner built for a time step will act as a reasonably
      good preconditioner for several subsequent time steps [DeSh12]_.

   .. cpp:function:: template <class VectorRHS, class VectorX> \
                     std::tuple<size_t, scalar_type> operator()( \
                         const VectorRHS &rhs, VectorX &x) const

      Computes the solution for the given right-hand side ``rhs``.
      Returns the number of iterations made and the achieved residual as a
      ``std::tuple``. The solution vector ``x`` provides initial
      approximation on input and holds the computed solution on output.

   .. cpp:function:: const Precond& precond() const

      Returns reference to the constructed preconditioner

   .. cpp:function:: const IterSolver& solver() const

      Returns reference to the constructed iterative solver

make_block_solver
-----------------

.. cpp:class:: template <class Precond, class IterSolver> \
               amgcl::make_block_solver

   .. rubric:: Include ``<amgcl/make_block_solver.hpp>``

   Creates coupled solver which targets a block valued backend, but may be
   initialized with a scalar system matrix, and used with scalar vectors.

   The scalar system matrix is transparently converted to the block-valued on
   using the :cpp:func:`amgcl::adapter::block_matrix` adapter in the class
   constructor, and the scalar vectors are reinterpreted to the block-valued
   ones upon application.

   This class may be used as a building block in a composite preconditioner,
   when one (or more) of the subsystems has block values, but has to be
   computed as a scalar matrix.

   The interface is the same as that of :cpp:class:`amgcl::make_solver`.

deflated_solver
---------------

.. cpp:class:: template <class Precond, class IterSolver> \
               amgcl::deflated_solver

   .. rubric:: Include ``<amgcl/deflated_solver.hpp>``

   Creates preconditioned deflated solver. Deflated Krylov subspace methods are
   supposed to solve problems with large jumps in the coefficients on layered
   domains. It appears that the convergence of a deflated solver is independent
   of the size of the jump in the coefficients. The specific variant of the
   deflation method used here is A-DEF2 from [TNVE09]_.

   .. cpp:type:: typename Backend::params backend_params

      The backend parameters

   .. cpp:type:: typename Backend::value_type value_type

      The value type of the system matrix

   .. cpp:type:: typename amgcl::math::scalar_of<value_type>::type scalar_type

      The scalar type corresponding to the value type. For example, when the
      value type is ``std::complex<double>``, then the scalar type is
      ``double``.

   .. cpp:class:: params

      The deflated solver parameters

      .. cpp:member:: int nvec = 0

         The number of deflation vectors

      .. cpp:member:: scalar_type *vec = nullptr

         .. close the*

         The deflation vectors stored as a [nvec x n] matrix in row-major order

      .. cpp:member:: typename Precond::params precond

         The preconditioner parameters

      .. cpp:member:: IterSolver::params solver

         The iterative solver parameters

adaptive_solver
---------------

.. cpp:class:: template <class Solver> \
               amgcl::adaptive_solver

   .. rubric:: Include ``<amgcl/adaptive_solver.hpp>``

   Solves a sequence of linear systems, such as the ones from the time steps or
   the Newton iterations, and chooses when to set up the preconditioner again.
   The solution always uses the current matrix, only the preconditioner may be
   older. ``Solver`` is an instance of :cpp:class:`amgcl::make_solver`:

   .. code-block:: cpp

      typedef amgcl::make_solver<
          amgcl::amg<Backend, amgcl::coarsening::smoothed_aggregation, amgcl::relaxation::ilu0>,
          amgcl::solver::bicgstab<Backend>
          > Solver;

      amgcl::adaptive_solver<Solver>::params prm;
      prm.solver.solver.tol = 1e-6;

      amgcl::adaptive_solver<Solver> solve(prm);

      for(int step = 0; step < nsteps; ++step) {
          // ... assemble A and rhs ...
          std::tie(iters, error) = solve(A, rhs, x);
      }

   The preconditioner gets worse when the matrix changes, and the solutions get
   more expensive. With the cost :math:`T` of the setup and the costs
   :math:`t_1, t_2, \ldots` of the solutions since then, the average cost of a
   solution is

   .. math::

      c_m = \frac{T + t_1 + \ldots + t_m}{m}.

   As long as :math:`t_m < c_{m-1}`, the average decreases, and it pays off to
   keep the preconditioner. The first solution that costs more than the average
   before it means that it is time to renew the preconditioner. This is the usual
   rule for the replacement of an equipment that gets more expensive to operate.
   It is optimal up to that last solution when :math:`t_m` does not decrease, and
   the number of the solutions that would have been the best is used for the next
   preconditioners. The costs are measured, so there are no thresholds to be tuned
   for the problem or for the machine.

   The preconditioners that support that are rebuilt between the complete setups:
   AMG with ``allow_rebuild``, CPR, and the Schur pressure correction (see
   :ref:`rebuild-composite`). A rebuild is cheaper than a setup, but the result
   may be worse, so the complete setup is made when the solutions after a
   rebuild cost more than the average since the last setup.

   **When this helps.** The setup should take a noticeable part of the time, and
   the matrices should change slowly. When the setup is cheap compared to the
   solution, or when the matrix changes a lot from step to step, a new
   preconditioner for each of the matrices is as good or better. The measured
   times have some noise, and an unnecessary setup from time to time is the price
   of that.

   The decisions depend on the measured time, and so may be different in each
   run of the program. The solutions then differ within the tolerance of the
   iterative solver. Set ``setup_cost`` for the runs that have to be repeated
   exactly.

   In the distributed version, ``amgcl::mpi::adaptive_solver`` from
   ``<amgcl/mpi/adaptive_solver.hpp>``, the first argument of the constructor is
   the MPI communicator. The processes use the longest of their times, so that the
   decisions are the same. AMG needs ``allow_rebuild`` to be set there.

   .. cpp:class:: params

      .. cpp:member:: typename Solver::params solver

         The parameters of the solver

      .. cpp:member:: amgcl::setup_schedule::params schedule

         The parameters of the decisions, see :cpp:class:`amgcl::setup_schedule`

      .. cpp:member:: double setup_cost = 0

         The cost of a complete setup in iterations. When positive, the costs
         are counted in iterations instead of time.

      .. cpp:member:: double rebuild_cost = 0

         The cost of a rebuild in iterations. Only used together with
         ``setup_cost``.

      .. cpp:member:: double patience = 2

         Give up on the old preconditioner in the middle of a solution when it
         takes more than ``patience`` times the work of a complete setup and a
         solution after it. The preconditioner is set up then, and the
         iterations continue from the current approximation. The same is done
         when the solver breaks down or reaches the maximum number of
         iterations. Zero disables the limit.

   .. cpp:function:: adaptive_solver(const params &prm = params(), const backend_params &bprm = backend_params())

   .. cpp:function:: template <class Matrix, class VectorRHS, class VectorX> \
                     std::tuple<size_t, scalar_type> operator()(const Matrix &A, const VectorRHS &rhs, VectorX &&x)

      Solves the system. Returns the number of iterations and the achieved
      residual. The matrix is copied, unless a shared pointer to the matrix in
      the internal format is given. The size and the nonzero pattern of the
      matrix may change, which results in a complete setup when that is needed.

   .. cpp:function:: const report& last() const

      What was done for the last solution: ``action`` (``setup_action::reuse``,
      ``rebuild``, or ``setup``), the times ``setup`` and ``solve`` in seconds, and
      ``repeated``, which is set if the old preconditioner has failed.

   .. cpp:function:: void reset()

      Requests a complete setup before the next solution.

setup_schedule
--------------

.. cpp:class:: amgcl::setup_schedule

   .. rubric:: Include ``<amgcl/setup_schedule.hpp>``

   The decisions of :cpp:class:`amgcl::adaptive_solver` on their own. The class
   only needs to know the costs, and may be used with any other solver:

   .. code-block:: cpp

      amgcl::setup_schedule plan;

      for(int step = 0; step < nsteps; ++step) {
          auto action = plan.next();
          if (action == amgcl::setup_action::setup) {
              // Create the preconditioner ...
              plan.renewed(action, seconds);
          } else if (action == amgcl::setup_action::rebuild) {
              // Rebuild the preconditioner ...
              plan.renewed(action, seconds);
          }
          // Solve the system ...
          plan.solved(seconds);
      }

   .. cpp:class:: params

      .. cpp:member:: bool rebuild = true

         Use the rebuild between the complete setups.

      .. cpp:member:: size_t max_reuse = 0

         Renew the preconditioner after this number of solutions at the latest.
         Zero means no limit.

      .. cpp:member:: size_t max_trust = 16

         The known best number of solutions is used for the next 1, 2, 4, ...
         ``max_trust`` preconditioners before it is checked again. This is also
         the largest number of rebuilds in a row.
