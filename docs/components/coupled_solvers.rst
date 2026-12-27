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

online_solver
-------------

.. cpp:class:: template <class Solver> \
               amgcl::online_solver

   .. rubric:: Include ``<amgcl/online_solver.hpp>``

   The best solver configuration depends on the problem, on its size, and on
   the hardware, and may change during a non-stationary simulation. This class
   takes several configurations of the same ``Solver`` (an instance of
   :cpp:class:`amgcl::make_solver`), measures the time each of those takes for
   the actual systems, including the setup, and uses the fastest one:

   .. code-block:: cpp

      typedef amgcl::make_solver<
          amgcl::runtime::preconditioner<Backend>,
          amgcl::runtime::solver::wrapper<Backend>
          > Solver;

      // The first configuration should be the most reliable one.
      std::vector<Solver::params> configs = {prm0, prm1, prm2};

      amgcl::online_solver<Solver> solve(configs);

      for(int step = 0; step < nsteps; ++step) {
          // Update A and rhs ...
          solve.setup(A);
          std::tie(iters, error) = solve(rhs, x);
      }

   See ``examples/online_solver.cpp`` for the complete program.

   **How it works.** Each configuration is tried once, in the given order. After
   that the one with the smallest expected time is used. The other ones are tried
   again from time to time, because the problem may change; the repeated trials
   take no more than the ``explore`` fraction of the total time, and slow
   configurations are tried less often than those that are nearly as good as the
   best one. The expected time is the median of the three latest measurements.

   Learning from the solution times during the simulation was proposed in
   [KJWC25]_ and [HWDL26]_. The rule used here is simpler than the bandit
   algorithms from these works. It relies on the fact that the times are not very
   noisy, and it needs far fewer systems to pay for the trials when there are
   just a few configurations.

   **Failures.** When a configuration does not converge, throws an exception, or
   takes too long (see ``trial_limit`` and ``solve_limit``), the system is solved
   again from the same initial approximation with the best of the other
   configurations. The time lost is attributed to the configuration that has
   failed, and it is tried again after a pause that doubles with each failure.
   If all of the configurations fail, then the class behaves as the last one of
   them: returns the result that has not converged, or throws an exception.
   Errors in the parameters (``std::logic_error`` and property tree errors) are
   always passed to the caller.

   **When to use it.** The initial trials cost about as much as solving one
   system with each of the configurations, and a slow configuration costs up to
   ``trial_limit`` times the best solution on top of its setup. This pays off
   for sequences of at least several dozens of systems. It does not make sense

   * for a short sequence of systems;
   * when it is already known which configuration is the best;
   * when all of the configurations take about the same time.

   Four to six configurations that are really different is a reasonable number.
   The configurations should have the same tolerance and preconditioning side,
   otherwise the least accurate one has an advantage. ``maxiter`` should be large
   enough for each of the systems to converge, since reaching it is a failure.

   For nonsymmetric problems with convection consider the following
   configurations of the BiCGStab solver:

   ==========================  =========================================================
   Preconditioner              Parameters
   ==========================  =========================================================
   Smoothed aggregation with   ``precond.coarsening.type=smoothed_aggregation``,
   ILU(0)                      ``precond.coarsening.aggr.symmetrize=true``,
                               ``precond.relax.type=ilu0``
   The same with larger        as above and ``precond.coarsening.aggr.mis2=true``
   aggregates (not with MPI)
   Smoothed aggregation with   ``precond.coarsening.type=smoothed_aggregation``,
   SPAI(0)                     ``precond.coarsening.aggr.symmetrize=true``,
                               ``precond.relax.type=spai0``
   ILU(0) alone, may win when  ``precond.class=relaxation``, ``precond.type=ilu0``
   the time step is small
   ==========================  =========================================================

   Add :cpp:class:`amgcl::coarsening::lair` when there are many cores or the
   convection dominates. With four cores it was slower than the above.

   For the symmetric positive definite problems use the CG solver, and consider
   ``smoothed_aggregation`` with ``spai0``, ``damped_jacobi``, ``chebyshev``,
   ``ilu0``, and ``ruge_stuben`` with ``spai0``.

   .. cpp:type:: typename Solver::params config

      Parameters of a single configuration

   .. cpp:class:: params

      .. cpp:member:: double explore = 0.03

         The fraction of the total time that may be spent on the repeated trials.
         Zero means that the configurations are not tried again.

      .. cpp:member:: double trial_limit = 2

         A trial is stopped when its solution phase takes this many times longer
         than the expected solution with the best known configuration. Zero means
         no limit.

      .. cpp:member:: double solve_limit = 5

         The same for the best configuration, but relative to the second best.
         This avoids doing ``maxiter`` iterations when the problem has changed so
         that the configuration diverges.

      .. cpp:member:: unsigned keep = 2

         The number of the configurations that may be set up at the same time.
         Only matters when several systems with the same matrix are solved. The
         memory for the hierarchies is proportional to this number. When each of
         the systems has its own matrix, there is a single hierarchy at a time.

      .. cpp:member:: unsigned solves_per_setup = 0

         The expected number of solves after each call to :cpp:func:`setup`. The
         time of the setup is divided by this number when the configurations are
         compared. Zero means it is guessed from the previous calls.

   .. cpp:function:: online_solver(const std::vector<config> &configs, \
                         const params &prm = params(), \
                         const backend_params &bprm = backend_params())

      The constructor

   .. cpp:function:: template <class Matrix> \
                     void setup(const Matrix &A)

      Sets the new system matrix. The preconditioner is built by the next
      solution, when the configuration is known. The matrix is copied, unless it
      is given as a ``std::shared_ptr<build_matrix>``.

   .. cpp:function:: template <class VectorRHS, class VectorX> \
                     std::tuple<size_t, scalar_type> operator()( \
                         const VectorRHS &rhs, VectorX &x)

      Solves the system with the matrix given to :cpp:func:`setup`. May be called
      several times. In this case the preconditioner is reused, and a
      configuration with an expensive setup and a fast solution may win.

   .. cpp:function:: template <class Matrix, class VectorRHS, class VectorX> \
                     std::tuple<size_t, scalar_type> operator()( \
                         const Matrix &A, const VectorRHS &rhs, VectorX &x)

      Solves the system with another matrix, but uses the preconditioner for the
      matrix given to :cpp:func:`setup`. It is up to the caller to decide when
      the preconditioner has to be updated.

   .. cpp:function:: std::shared_ptr<build_matrix> system_matrix_ptr() const

      The matrix given to :cpp:func:`setup`. With the builtin backend it may be
      used together with :cpp:class:`amgcl::initial_guess`:

      .. code-block:: cpp

         solve.setup(A);
         guess(*solve.system_matrix_ptr(), rhs, x);
         std::tie(iters, error) = solve(rhs, x);
         guess.update(x);

   .. cpp:function:: const report& last() const

      Describes the last solution: which configuration was used (``config``),
      which one was used first (``first``), how many have failed before that
      (``failures``) and why (``error``), and the time of the setup (``setup``)
      and of the solution (``solve``) in seconds.

   .. cpp:function:: const std::vector<size_t>& choices() const

      The configurations that solved each of the systems so far.

   .. cpp:function:: void replay(const std::vector<size_t> &sequence)

      Use the given configurations for the next systems. The rule itself does not
      use random numbers, but the measured times are different in each run. This
      function allows to repeat a run given its :cpp:func:`choices`.

.. cpp:class:: template <class Solver> \
               amgcl::mpi::online_solver

   .. rubric:: Include ``<amgcl/mpi/online_solver.hpp>``

   The same for the distributed solvers (:cpp:class:`amgcl::mpi::make_solver`).
   The first argument of the constructor is the MPI communicator, and
   :cpp:func:`setup` takes the local strip of the matrix with global column
   numbers.

   The time of the slowest process is used, and all of the processes make the
   same choice. This needs several global reductions per system. A
   failure is handled when all of the processes notice it, as is the case for
   the lack of convergence or a breakdown of an iterative solver. An exception
   that is thrown by some of the processes during the setup may lead to a
   deadlock, as it does without this class. The strip of the matrix is stored in
   addition to the matrices of the hierarchy.

