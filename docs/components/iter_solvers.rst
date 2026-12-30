Iterative Solvers
=================

An iterative solver is a Krylov subspace method that may be combined with a
:doc:`preconditioner <preconditioners>` in order to solve the linear system.

All iterative solvers in AMGCL have two template parameters, ``Backend`` and
``InnerProduct``.  The ``Backend`` template parameter specifies the
:doc:`backend <backends>` to target, and the ``InnerProduct`` parameter is used
to select the implementation of the inner product to use with the solver. The
correct implementation should be automatically selected by the library
depending on whether the solver is used in a shared or distributed memory
setting.

All solvers provide similar interface described below:

.. cpp:function:: constructor( \
                  size_t n, \
                  const params &prm = params(), \
                  const backend_params &bprm = backend_params())

   The solver constructor. Takes the size of the system to solve, the solver
   parameters and the backend parameters.

.. cpp:function:: template <class Matrix, class Precond, class VectorRHS, class VectorX> \
                  std::tuple<size_t, scalar_type> operator()( \
                      const Matrix &A, \
                      const Precond &P, \
                      const VectorRHS &rhs, \
                      const VectorX &x)

   Computes the solution for the given system matrix ``A`` and the right-hand
   side ``rhs``.

   Returns the number of iterations made and the achieved
   relative residual as a ``std::tuple<size_t,scalar_type>``. The solution
   vector ``x`` provides initial approximation on input and holds the computed
   solution on output.

.. cpp:function:: template <class Precond, class VectorRHS, class VectorX> \
                  std::tuple<size_t, scalar_type> operator()( \
                      const Precond &P, \
                      const VectorRHS &rhs, \
                      const VectorX &x)

   Computes the solution for the given right-hand side ``rhs``. The matrix that
   was used to create the preconditioner ``P`` is used as the system
   matrix.

   Returns the number of iterations made and the achieved
   relative residual as a ``std::tuple<size_t,scalar_type>``. The solution
   vector ``x`` provides initial approximation on input and holds the computed
   solution on output.


AMGCL implementats the following iterative solvers:

CG
--

.. cpp:class:: template <class Backend, class InnerProduct = amgcl::detail::default_inner_product> \
               amgcl::solver::cg

   .. rubric:: Include ``<amgcl/solver/cg.hpp>``

   The Conjugate Gradient method is an effective method for symmetric positive
   definite systems. It is probably the oldest and best known of the
   nonstationary methods [Barr94]_, [Saad03]_.

   .. cpp:type:: typename Backend::value_type value_type

      The value type of the system matrix

   .. cpp:type:: typename amgcl::math::scalar_of<value_type>::type scalar_type

      The scalar type corresponding to the value type. For example, when the
      value type is ``std::complex<double>``, then the scalar type is
      ``double``.

   .. cpp:class:: params

      The solver parameters.

      .. cpp:member:: size_t maxiter = 100

         The maximum number of iterations

      .. cpp:member:: scalar_type tol = 1e-8

         Target relative residual error :math:`\varepsilon = \frac{||f - Ax||}{|| f ||}`

      .. cpp:member:: scalar_type abstol = std::numeric_limits<scalar_type>::min()

         Target absolute residual error :math:`\varepsilon = ||f - Ax||`

      .. cpp:member:: bool single_reduction = false

         Use the version of the method that computes all inner products of an
         iteration with a single global reduction (Chronopoulos and Gear)
         instead of three. Enabled by default in the distributed solvers.

      .. cpp:member:: bool flexible = false

         Make the new search direction conjugate to the last one explicitly:
         :math:`\beta = -(s_{k+1}, A p_k) / (p_k, A p_k)` instead of
         :math:`\beta = (r_{k+1}, s_{k+1}) / (r_k, s_k)`. The former does not
         rely on the preconditioner being a fixed symmetric operator, so it may
         be used with the K-cycle, or with relaxation that is not symmetric
         (such as a single sweep of Gauss-Seidel per level), where the usual
         formula may need several times more iterations or fail. Costs one more
         inner product, but no global reductions. ``single_reduction`` has no
         effect together with this one.

      .. cpp:member:: bool energy_norm = false

         Stop by the energy norm of the error. ``tol`` is then the target for
         :math:`||x - x^*||_A / ||x^*||_A`, and the estimate of this value is
         returned instead of the relative residual. The residual may be a poor
         measure of the error for the problems with jumps of the coefficients or
         stretched grids. The estimate is found from the coefficients of the
         method [MePT21]_, and takes one or two more iterations to become
         available. It is usually somewhat larger than the actual error, but this
         is not guaranteed. The matrix and the preconditioner should be symmetric
         positive definite. ``single_reduction`` has no effect together with this
         one.

      .. cpp:member:: bool ns_search = false

         Ignore the trivial solution ``x=0`` when the RHS is zero.
         Useful when searching for the null-space vectors of the system.

      .. cpp:member:: bool verbose = false

         Output the current iteration number and relative residual during
         solution.

BiCGStab
--------

.. cpp:class:: template <class Backend, class InnerProduct = amgcl::detail::default_inner_product> \
               amgcl::solver::bicgstab

   .. rubric:: Include ``<amgcl/solver/bicgstab.hpp>``

   The BiConjugate Gradient Stabilized method (BiCGStab) was developed to solve
   nonsymmetric linear systems while avoiding the often irregular convergence
   patterns of the Conjugate Gradient Squared method [Barr94]_.

   .. cpp:type:: typename Backend::value_type value_type

      The value type of the system matrix

   .. cpp:type:: typename amgcl::math::scalar_of<value_type>::type scalar_type

      The scalar type corresponding to the value type. For example, when the
      value type is ``std::complex<double>``, then the scalar type is
      ``double``.

   .. cpp:class:: params

      The solver parameters.

      .. cpp:member:: bool check_after = false

         Always do at least one iteration

      .. cpp:member:: amgcl::preconditioner::side::type pside = amgcl::preconditioner::side::right

         Preconditioner kind (left/right)

      .. cpp:member:: size_t maxiter = 100

         The maximum number of iterations

      .. cpp:member:: scalar_type tol = 1e-8

         Target relative residual error :math:`\varepsilon = \frac{||f - Ax||}{|| f ||}`

      .. cpp:member:: scalar_type abstol = std::numeric_limits<scalar_type>::min()

         Target absolute residual error :math:`\varepsilon = ||f - Ax||`

      .. cpp:member:: bool fewer_reductions = false

         Use the version of the method with two global reductions per iteration
         instead of four. Needs two more local inner products. Enabled by default
         in the distributed solvers.

      .. cpp:member:: bool ns_search = false

         Ignore the trivial solution ``x=0`` when the RHS is zero.
         Useful when searching for the null-space vectors of the system.

      .. cpp:member:: bool verbose = false

         Output the current iteration number and relative residual during
         solution.

BiCGStab(L)
-----------

.. cpp:class:: template <class Backend, class InnerProduct = amgcl::detail::default_inner_product> \
               amgcl::solver::bicgstabl

   .. rubric:: Include ``<amgcl/solver/bicgstabl.hpp>``

   This is a generalization of the BiCGStab method [SlDi93]_, [Fokk96]_. For
   :math:`L=1`, this algorithm coincides with BiCGStab. In some situations it
   may be profitable to take :math:`L>2`. Although the steps of BiCGStab(L) are
   more expensive for larger L, numerical experiments indicate that, in certain
   situations, due to a faster convergence, for instance, BiCGStab(4) performs
   better than BiCGStab(2).

   .. cpp:type:: typename Backend::value_type value_type

      The value type of the system matrix

   .. cpp:type:: typename amgcl::math::scalar_of<value_type>::type scalar_type

      The scalar type corresponding to the value type. For example, when the
      value type is ``std::complex<double>``, then the scalar type is
      ``double``.

   .. cpp:class:: params

      The solver parameters.

      .. cpp:member:: int L = 2

         The order of the method

      .. cpp:member:: scalar_type delta = 0

         Threshold used to decide when to refresh computed residuals.

      .. cpp:member:: bool convex = true

         Use a convex function of the MinRes and OR polynomials after the BiCG
         step instead of default MinRes

      .. cpp:member:: amgcl::preconditioner::side::type pside = amgcl::preconditioner::side::right

         Preconditioner kind (left/right)

      .. cpp:member:: size_t maxiter = 100

         The maximum number of iterations

      .. cpp:member:: scalar_type tol = 1e-8

         Target relative residual error :math:`\varepsilon = \frac{||f - Ax||}{|| f ||}`

      .. cpp:member:: scalar_type abstol = std::numeric_limits<scalar_type>::min()

         Target absolute residual error :math:`\varepsilon = ||f - Ax||`

      .. cpp:member:: bool ns_search = false

         Ignore the trivial solution ``x=0`` when the RHS is zero.
         Useful when searching for the null-space vectors of the system.

      .. cpp:member:: bool verbose = false

         Output the current iteration number and relative residual during
         solution.

GMRES
-----

.. cpp:class:: template <class Backend, class InnerProduct = amgcl::detail::default_inner_product> \
               amgcl::solver::gmres

   .. rubric:: Include ``<amgcl/solver/gmres.hpp>``

   The Generalized Minimal Residual method is an extension of MINRES (which is
   only applicable to symmetric systems) to unsymmetric systems. Like MINRES,
   it generates a sequence of orthogonal vectors, but in the absence of
   symmetry this can no longer be done with short recurrences; instead, all
   previously computed vectors in the orthogonal sequence have to be retained.
   For this reason, “restarted” versions of the method are used [Barr94]_.

   .. cpp:type:: typename Backend::value_type value_type

      The value type of the system matrix

   .. cpp:type:: typename amgcl::math::scalar_of<value_type>::type scalar_type

      The scalar type corresponding to the value type. For example, when the
      value type is ``std::complex<double>``, then the scalar type is
      ``double``.

   .. cpp:class:: params

      The solver parameters.

      .. cpp:member:: int M = 30

         The number of iterations before restart

      .. cpp:member:: amgcl::preconditioner::side::type pside = amgcl::preconditioner::side::right

         Preconditioner kind (left/right)

      .. cpp:member:: size_t maxiter = 100

         The maximum number of iterations

      .. cpp:member:: scalar_type tol = 1e-8

         Target relative residual error :math:`\varepsilon = \frac{||f - Ax||}{|| f ||}`

      .. cpp:member:: scalar_type abstol = std::numeric_limits<scalar_type>::min()

         Target absolute residual error :math:`\varepsilon = ||f - Ax||`

      .. cpp:member:: bool cgs2 = false

         Orthogonalize the basis with the classical Gram-Schmidt process with
         reorthogonalization instead of the modified one. Needs at most
         two global reductions per iteration for any size of the basis, but up to
         twice the number of vector operations. These take fewer passes over
         the memory with the builtin backend, so the process may also be faster
         for the systems with block values. Enabled by default in the
         distributed solvers.

      .. cpp:member:: bool ns_search = false

         Ignore the trivial solution ``x=0`` when the RHS is zero.
         Useful when searching for the null-space vectors of the system.

      .. cpp:member:: bool verbose = false

         Output the current iteration number and relative residual during
         solution.

"Loose" GMRES (LGMRES)
----------------------

.. cpp:class:: template <class Backend, class InnerProduct = amgcl::detail::default_inner_product> \
               amgcl::solver::lgmres

   .. rubric:: Include ``<amgcl/solver/lgmres.hpp>``

   The residual vectors at the end of each restart cycle of restarted GMRES
   often alternate direction in a cyclic fashion, thereby slowing convergence.
   LGMRES is an implementation of a technique for accelerating the convergence
   of restarted GMRES by disrupting this alternating pattern. The new algorithm
   resembles a full conjugate gradient method with polynomial preconditioning,
   and its implementation requires minimal changes to the standard restarted
   GMRES algorithm [BaJM05]_.

   .. cpp:type:: typename Backend::value_type value_type

      The value type of the system matrix

   .. cpp:type:: typename amgcl::math::scalar_of<value_type>::type scalar_type

      The scalar type corresponding to the value type. For example, when the
      value type is ``std::complex<double>``, then the scalar type is
      ``double``.

   .. cpp:class:: params

      The solver parameters.

      .. cpp:member:: unsigned K = 3

         Number of vectors to carry between inner GMRES iterations.  According
         to [BaJM05]_, good values are in the range of 1-3.  However, if you
         want to use the additional vectors to accelerate solving multiple
         similar problems, larger values may be beneficial.

      .. cpp:member:: bool always_reset = true

         Reset augmented vectors between solves.  If the solver is used to
         repeatedly solve similar problems, then keeping the augmented vectors
         between solves may speed up subsequent solves.  This flag, when set,
         resets the augmented vectors at the beginning of each solve.

      .. cpp:member:: int M = 30

         The number of iterations before restart

      .. cpp:member:: amgcl::preconditioner::side::type pside = amgcl::preconditioner::side::right

         Preconditioner kind (left/right)

      .. cpp:member:: size_t maxiter = 100

         The maximum number of iterations

      .. cpp:member:: scalar_type tol = 1e-8

         Target relative residual error :math:`\varepsilon = \frac{||f - Ax||}{|| f ||}`

      .. cpp:member:: scalar_type abstol = std::numeric_limits<scalar_type>::min()

         Target absolute residual error :math:`\varepsilon = ||f - Ax||`

      .. cpp:member:: bool ns_search = false

         Ignore the trivial solution ``x=0`` when the RHS is zero.
         Useful when searching for the null-space vectors of the system.

      .. cpp:member:: bool cgs2 = false

         Orthogonalize the basis with the classical Gram-Schmidt process with
         reorthogonalization instead of the modified one. Needs at most
         two global reductions per iteration for any size of the basis, but up to
         twice the number of vector operations. These take fewer passes over
         the memory with the builtin backend, so the process may also be faster
         for the systems with block values. Enabled by default in the
         distributed solvers.

      .. cpp:member:: bool verbose = false

         Output the current iteration number and relative residual during
         solution.

Flexible GMRES (FGMRES)
-----------------------

.. cpp:class:: template <class Backend, class InnerProduct = amgcl::detail::default_inner_product> \
               amgcl::solver::fgmres

   .. rubric:: Include ``<amgcl/solver/fgmres.hpp>``

   Often, the application of the preconditioner P is a result of some
   unspecified computation, possibly another iterative process. In such cases,
   it may well happen that P is not a constant operator. The preconditioned
   iterative solvers may not converge if P is not constant. There are a number
   of variants of iterative procedures developed in the literature that can
   accommodate variations in the preconditioner, i.e., that allow the
   preconditioner to vary from step to step. Such iterative procedures are
   called “flexible” iterations. The method implements flexible variant of the
   GMRES algorithm [Saad03]_.

   .. cpp:type:: typename Backend::value_type value_type

      The value type of the system matrix

   .. cpp:type:: typename amgcl::math::scalar_of<value_type>::type scalar_type

      The scalar type corresponding to the value type. For example, when the
      value type is ``std::complex<double>``, then the scalar type is
      ``double``.

   .. cpp:class:: params

      The solver parameters.

      .. cpp:member:: int M = 30

         The number of iterations before restart

      .. cpp:member:: size_t maxiter = 100

         The maximum number of iterations

      .. cpp:member:: scalar_type tol = 1e-8

         Target relative residual error :math:`\varepsilon = \frac{||f - Ax||}{|| f ||}`

      .. cpp:member:: scalar_type abstol = std::numeric_limits<scalar_type>::min()

         Target absolute residual error :math:`\varepsilon = ||f - Ax||`

      .. cpp:member:: bool cgs2 = false

         Orthogonalize the basis with the classical Gram-Schmidt process with
         reorthogonalization instead of the modified one. Needs at most
         two global reductions per iteration for any size of the basis, but up to
         twice the number of vector operations. These take fewer passes over
         the memory with the builtin backend, so the process may also be faster
         for the systems with block values. Enabled by default in the
         distributed solvers.

      .. cpp:member:: bool ns_search = false

         Ignore the trivial solution ``x=0`` when the RHS is zero.
         Useful when searching for the null-space vectors of the system.

      .. cpp:member:: bool verbose = false

         Output the current iteration number and relative residual during
         solution.

Sketched GMRES
--------------

.. cpp:class:: template <class Backend, class InnerProduct = amgcl::detail::default_inner_product> \
               amgcl::solver::sketched_gmres

   .. rubric:: Include ``<amgcl/solver/sketched_gmres.hpp>``

   A variant of the flexible GMRES that does not orthogonalize the basis
   completely. A new basis vector is only made orthogonal to the ``k`` previous
   ones, and the coefficients of the solution are found from a small least
   squares problem for the random sketches of the vectors [NaTr24]_, [GuPe25]_.
   The number of iterations is close to the one of
   :cpp:class:`amgcl::solver::fgmres` with the same ``M``, and the
   preconditioner may change between the iterations as well, but

   - the cost of the vector operations does not grow with the size of the basis,
   - an iteration needs a single global reduction (of ``sketch`` numbers),
   - the memory for the basis is about a half of what FGMRES needs.

   The solver returns the true residual. It should be preferred to GMRES and
   FGMRES with the backends that keep the vectors in the host memory
   (``builtin``, ``builtin_sell``), including the distributed ones. The time is
   usually close to the one of :cpp:class:`amgcl::solver::bicgstab`, which needs
   less memory, but does not allow the preconditioner to change. With other
   backends the constructor throws an exception.

   .. cpp:class:: params

      The solver parameters.

      .. cpp:member:: int M = 50

         The number of iterations before restart. The memory for the basis is
         allocated when it is needed for the first time.

      .. cpp:member:: int k = 2

         The number of the previous basis vectors to orthogonalize against

      .. cpp:member:: int sketch = 0

         The number of rows in the sketch. Should be several times larger than
         ``M``. ``4 * (M + 1)`` is used when the parameter is zero.

      .. cpp:member:: int s_step = 1

         The number of iterations that share a global reduction. The convergence
         is only checked after the reductions, and the basis is not as good, so
         this may add a few iterations. It is worth trying when the reductions
         take a large part of the time, that is, with cheap preconditioners on
         many processes.

      .. cpp:member:: scalar_type shift = 1

         With ``s_step > 1``, the shift of the preconditioned matrix that is used
         to generate the basis. Should be close to the center of its spectrum,
         which is one for the usual preconditioners.

      .. cpp:member:: size_t maxiter = 100

         The maximum number of iterations

      .. cpp:member:: scalar_type tol = 1e-8

         Target relative residual error :math:`\varepsilon = \frac{||f - Ax||}{|| f ||}`

      .. cpp:member:: scalar_type abstol = std::numeric_limits<scalar_type>::min()

         Target absolute residual error :math:`\varepsilon = ||f - Ax||`

      .. cpp:member:: bool ns_search = false

         Ignore the trivial solution ``x=0`` when the RHS is zero.
         Useful when searching for the null-space vectors of the system.

      .. cpp:member:: bool verbose = false

         Output the current iteration number and relative residual during
         solution.

IDR(s)
------

.. cpp:class:: template <class Backend, class InnerProduct = amgcl::detail::default_inner_product> \
               amgcl::solver::idrs

   .. rubric:: Include ``<amgcl/solver/idrs.hpp>``

   This is a very stable and efficient IDR(s) variant as described in [GiSo11]_.
   The Induced Dimension Reduction method, IDR(s), is a robust and efficient
   short-recurrence Krylov subspace method for solving large nonsymmetric
   systems of linear equations.

   IDR(s) compared to  BI-CGSTAB/BiCGStab():

   - Faster.
   - More robust.
   - More flexible. 

   .. cpp:type:: typename Backend::value_type value_type

      The value type of the system matrix

   .. cpp:type:: typename amgcl::math::scalar_of<value_type>::type scalar_type

      The scalar type corresponding to the value type. For example, when the
      value type is ``std::complex<double>``, then the scalar type is
      ``double``.

   .. cpp:class:: params

      The solver parameters.

      .. cpp:member:: unsigned s = 4

         Dimension of the shadow space in IDR(s).

      .. cpp:member:: scalar_type omega = 0.7

         Computation of omega.

         - If omega = 0, a standard minimum residual step is performed.
         - If omega > 0, omega is increased if the cosine of the angle between Ar and r < omega.

      .. cpp:member:: bool smoothing = false

         Specifies if residual smoothing must be applied.

      .. cpp:member:: bool replacement = false

         Residual replacement.  Determines the residual replacement strategy.
         If true, the recursively computed residual is replaced by the true
         residual.

      .. cpp:member:: size_t maxiter = 100

         The maximum number of iterations

      .. cpp:member:: scalar_type tol = 1e-8

         Target relative residual error :math:`\varepsilon = \frac{||f - Ax||}{|| f ||}`

      .. cpp:member:: scalar_type abstol = std::numeric_limits<scalar_type>::min()

         Target absolute residual error :math:`\varepsilon = ||f - Ax||`

      .. cpp:member:: bool ns_search = false

         Ignore the trivial solution ``x=0`` when the RHS is zero.
         Useful when searching for the null-space vectors of the system.

      .. cpp:member:: bool verbose = false

         Output the current iteration number and relative residual during
         solution.

MINRES
------

.. cpp:class:: template <class Backend, class InnerProduct = amgcl::detail::default_inner_product> \
               amgcl::solver::minres

   .. rubric:: Include ``<amgcl/solver/minres.hpp>``

   The Minimal Residual method [PaSa75]_ solves symmetric (Hermitian) systems,
   which are allowed to be indefinite. It minimizes the same residual as GMRES
   does, but uses short recurrences, so that the memory requirements and the
   cost of an iteration do not grow with the number of iterations.

   The preconditioner has to be a fixed symmetric (Hermitian) positive definite
   operator, even when the system matrix is indefinite. The solver throws an
   exception when it finds that the preconditioner is not positive definite.
   For the saddle point problems, use
   :cpp:class:`amgcl::preconditioner::schur_pressure_correction` with ``type =
   3``. MINRES is not applicable to nonsymmetric systems, such as linearized
   Navier-Stokes equations with implicit convection.

   .. cpp:type:: typename Backend::value_type value_type

      The value type of the system matrix

   .. cpp:type:: typename amgcl::math::scalar_of<value_type>::type scalar_type

      The scalar type corresponding to the value type. For example, when the
      value type is ``std::complex<double>``, then the scalar type is
      ``double``.

   .. cpp:class:: params

      The solver parameters.

      .. cpp:member:: size_t maxiter = 100

         The maximum number of iterations

      .. cpp:member:: scalar_type tol = 1e-8

         Target relative residual error :math:`\varepsilon = \frac{||f - Ax||}{|| f ||}`

      .. cpp:member:: scalar_type abstol = std::numeric_limits<scalar_type>::min()

         Target absolute residual error :math:`\varepsilon = ||f - Ax||`

      .. cpp:member:: bool ns_search = false

         Ignore the trivial solution ``x=0`` when the RHS is zero.
         Useful when searching for the null-space vectors of the system.

      .. cpp:member:: bool verbose = false

         Output the current iteration number and relative residual during
         solution.

Richardson iteration
--------------------

.. cpp:class:: template <class Backend, class InnerProduct = amgcl::detail::default_inner_product> \
               amgcl::solver::richardson

   .. rubric:: Include ``<amgcl/solver/richardson.hpp>``

   The preconditioned Richardson iterative method

   .. math:: x^{i+1} = x^{i} + \omega P(f - A x^{i})

   .. cpp:type:: typename Backend::value_type value_type

      The value type of the system matrix

   .. cpp:type:: typename amgcl::math::scalar_of<value_type>::type scalar_type

      The scalar type corresponding to the value type. For example, when the
      value type is ``std::complex<double>``, then the scalar type is
      ``double``.

   .. cpp:class:: params

      The solver parameters.

      .. cpp:member:: scalar_type damping = 1.0

         The damping factor :math:`\omega`

      .. cpp:member:: size_t maxiter = 100

         The maximum number of iterations

      .. cpp:member:: scalar_type tol = 1e-8

         Target relative residual error :math:`\varepsilon = \frac{||f - Ax||}{|| f ||}`

      .. cpp:member:: scalar_type abstol = std::numeric_limits<scalar_type>::min()

         Target absolute residual error :math:`\varepsilon = ||f - Ax||`

      .. cpp:member:: bool ns_search = false

         Ignore the trivial solution ``x=0`` when the RHS is zero.
         Useful when searching for the null-space vectors of the system.

      .. cpp:member:: bool verbose = false

         Output the current iteration number and relative residual during
         solution.

PreOnly
-------

.. cpp:class:: template <class Backend, class InnerProduct = amgcl::detail::default_inner_product> \
               amgcl::solver::preonly

   .. rubric:: Include ``<amgcl/solver/preonly.hpp>``

   Only apply the preconditioner once. This is not very useful as a standalone
   solver, but may be used in composite preconditioners as a nested solver, so
   that the composite preconditioner itself remains linear and may be used with
   a non-flexible iterative solver.

   .. cpp:type:: typename Backend::value_type value_type

      The value type of the system matrix

   .. cpp:type:: typename amgcl::math::scalar_of<value_type>::type scalar_type

      The scalar type corresponding to the value type. For example, when the
      value type is ``std::complex<double>``, then the scalar type is
      ``double``.

   .. cpp:class:: params

      The solver parameters.

Checking the true residual
--------------------------

Most of the iterative solvers find the residual by recurrence. It drifts away from
the true one when the convergence is irregular, or when the tolerance is close to
the precision of the computations. With a preconditioner that is not a fixed linear
operator, some of the solvers report convergence when the solution is completely
wrong.

.. cpp:class:: template <class Solver> \
               amgcl::solver::verified_solver

   .. rubric:: Include ``<amgcl/solver/verified_solver.hpp>``

   Computes the residual after ``Solver`` has converged, and starts it again from
   the current approximation when the residual is larger than required. This goes
   on as long as the residual is reduced at least twice each time. The returned
   error is the true relative residual, so a value above the tolerance does mean
   that the solution is not accurate enough. The number of iterations is the total
   one.

   Costs one matrix-vector product and one vector (two when the solver is started
   again). The parameters are the same as for ``Solver``:

   .. code-block:: cpp

      typedef amgcl::make_solver<
          AMG,
          amgcl::solver::verified_solver< amgcl::solver::bicgstabl<Backend> >
          > Solver;

   With the runtime interface (including the distributed one), set
   ``solver.verify = true`` for any of the solvers.
