Several right-hand sides
========================

A segregated flow solver has the same matrix for each of the velocity
components, and an ensemble of simulations may share the pressure matrix. It is
faster to solve such systems at once than one after another: the matrices of the
hierarchy are read from the memory once for all of the right-hand sides, the
products are vectorized over these, and the inner products of all of the systems
need a single global reduction [PlTA26]_.

.. code-block:: cpp

   #include <amgcl/backend/builtin_multi.hpp>
   #include <amgcl/solver/multi_bicgstab.hpp>

   // Four right-hand sides.
   typedef amgcl::backend::builtin_multi<double, 4, int> SBackend;
   typedef amgcl::backend::builtin_multi<float,  4, int> PBackend;

   typedef amgcl::make_solver<
       amgcl::amg<
           PBackend,
           amgcl::coarsening::smoothed_aggregation,
           amgcl::relaxation::ilu0
           >,
       amgcl::solver::multi_bicgstab<SBackend>
       > Solver;

   Solver solve(std::tie(n, ptr, col, val));

   // f[i](k) is the element i of the right-hand side k.
   typedef amgcl::static_matrix<double, 1, 4> row;
   amgcl::backend::numa_vector<row> f(n), x(n);

   SBackend::matrix A(std::tie(n, ptr, col, val));
   std::tie(iters, error) = solve(A, f, x);     // error is the largest one
   auto errors = solve.solver().errors();       // errors(k)

Each of the systems is solved by the usual method with its own coefficients, so
the solutions and the numbers of iterations are the same (up to the rounding
errors) as with the separate solutions. A system that has converged is not
changed any more, but the work per iteration stays the same until all of the
systems are solved. So the systems should be similar in difficulty.

The operations with four or eight right-hand sides are vectorized best, but there
is a gain with three velocity components as well. The solution is zero for a zero
right-hand side, so there may be less systems than ``K``.

The gain is large with the incomplete factorizations, where the triangular
solutions take most of the time. For a convection-diffusion problem with
:math:`96^3` unknowns, smoothed aggregation, ILU(0), and four threads, the
solution takes 1.8 times less than with the separate solutions with three
right-hand sides, 2.2 times less with four, and 3.1 times less with eight.

With the simple smoothers, such as SPAI(0), the vectors take most of the memory
traffic, and separate solutions with the
:cpp:class:`amgcl::backend::builtin_sell_bf16` backend for the preconditioner are
about as fast, or faster. Use those instead.

.. cpp:class:: template <class ValueType, int K, class ColumnType = ptrdiff_t, class PointerType = ColumnType> \
               amgcl::backend::builtin_multi

   .. rubric:: Include ``<amgcl/backend/builtin_multi.hpp>``

   The builtin backend with vectors that hold ``K`` values for each of the
   unknowns. The matrices are the same as in the builtin backend. Works with
   all of the coarsening schemes and relaxations for scalar values in the host
   memory. The K-cycle (``cycle.type = krylov``) and block values are not
   supported.

.. cpp:class:: template <class Backend, class InnerProduct = amgcl::solver::detail::default_inner_product> \
               amgcl::solver::multi_cg

   .. rubric:: Include ``<amgcl/solver/multi_cg.hpp>``

   Conjugate gradients, for the symmetric positive definite matrices.

   .. cpp:class:: params

      .. cpp:member:: size_t maxiter = 100

         The maximum number of iterations.

      .. cpp:member:: scalar_type tol = 1e-8

         Target relative residual error for each of the systems.

      .. cpp:member:: scalar_type abstol = std::numeric_limits<scalar_type>::min()

         Target absolute residual error for each of the systems.

      .. cpp:member:: bool verbose = false

         Output the current iteration number and the largest relative residual.

   .. cpp:function:: const coef_type& errors() const

      The relative residuals of each of the systems after the last solution.

.. cpp:class:: template <class Backend, class InnerProduct = amgcl::solver::detail::default_inner_product> \
               amgcl::solver::multi_bicgstab

   .. rubric:: Include ``<amgcl/solver/multi_bicgstab.hpp>``

   BiCGStab with right preconditioning. When the recurrences of a system break
   down, these are started anew from the current residual. The interface is the
   same as above.

With MPI, use ``amgcl::mpi::solver::multi_cg`` or
``amgcl::mpi::solver::multi_bicgstab`` together with ``amgcl::mpi::amg`` for the
``builtin_multi`` backend.
