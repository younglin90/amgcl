Initial guess for non-stationary problems
=========================================

The systems solved at the consecutive steps of a non-stationary problem are
similar. The usual way to use this is to start the iterations from the solution
at the previous step. :cpp:class:`amgcl::initial_guess` keeps several of the
previous solutions, and finds their combination that is the best initial
approximation for the current system [Fisc98]_, [AuCW21]_, [GuKR24]_. The smoother the
solution changes in time, the more iterations this saves. The accuracy of the
solution is still controlled by the iterative solver.

.. code-block:: cpp

   #include <amgcl/initial_guess.hpp>

   typedef amgcl::backend::builtin<double> Backend;

   // Momentum: nonsymmetric matrix that is different at each step.
   amgcl::initial_guess<Backend> guess_u(n);

   // Pressure: symmetric positive definite matrix that stays the same.
   amgcl::initial_guess<Backend>::params prm;
   prm.symmetric = true;
   prm.constant_matrix = true;
   amgcl::initial_guess<Backend> guess_p(n, prm);

   for(int step = 0; step < nsteps; ++step) {
       // Assemble A and f for the momentum equation ...
       guess_u(A, f, u);                            // sets u
       std::tie(iters, error) = solve_u(A, f, u);
       guess_u.update(u);                           // remembers u

       // Assemble the right-hand side g for the pressure equation ...
       guess_p(solve_p.system_matrix(), g, p);
       std::tie(iters, error) = solve_p(g, p);
       guess_p.update(p);
   }

A separate instance is needed for each of the sequences, for example, for each
of the velocity components when those are solved for one by one.

.. cpp:class:: template <class Backend, class InnerProduct = amgcl::solver::detail::default_inner_product> \
               amgcl::initial_guess

   .. rubric:: Include ``<amgcl/initial_guess.hpp>``

   With the previous solutions :math:`x_1, x_2, \ldots` (the last one goes
   first), the initial approximation is :math:`x = x_1 + V y`, where the columns of
   :math:`V` are :math:`x_1, x_1 - x_2, x_2 - x_3, \ldots`, so that any
   combination of the solutions is possible. By default, :math:`y` minimizes the
   residual :math:`||f - A x||`, which is then never larger than the residuals of
   both the last solution and the zero initial approximation, up to the rounding
   errors. For the symmetric positive definite matrices :math:`y` minimizes the
   energy norm of the error. The products :math:`A V` are computed with the
   current matrix, so the matrix may change between the steps.

   The vectors from the null-space of the matrix are not used, so a problem with
   the pure Neumann boundary conditions does not need a special treatment.

   The class uses the same operations as the iterative solvers do, and works with
   any backend and value type.

   .. cpp:class:: params

      .. cpp:member:: unsigned M = 8

         Maximum number of the solutions to keep. It must be positive and
         its square must fit in an unsigned integer.

      .. cpp:member:: bool affine = false

         Fix the coefficient of :math:`x_1` in the difference basis to one.
         The correction then lies in the span of the last at most :math:`M-1`
         differences. For example, set ``M = 9`` for eight differences.
         This preserves a linear constraint shared by the stored solutions,
         such as a fixed nonzero boundary value. With one solution the guess
         is that solution unchanged. The last solution remains an admissible
         guess, but the zero vector may no longer be admissible. Use
         ``reset()`` when the prescribed constraints change.

      .. cpp:member:: bool symmetric = false

         The matrix is symmetric (or Hermitian) positive definite. A matrix that
         is negative definite, such as the discrete Laplacian without the change
         of the sign, is fine too.

      .. cpp:member:: bool constant_matrix = false

         The matrix stays the same, so that the products computed for the
         previous systems may be reused. If the matrix changes once in a while,
         call :cpp:func:`matrix_changed()` when this happens.

      .. cpp:member:: scalar_type eps

         A vector is not used if it almost depends on the ones already used:
         when the squared sine of the angle between the vector and their span is
         at most ``eps``. The threshold must be in [0, 1]. The default is about ``2e-12`` in double precision, and
         ``6e-6`` in single precision.

   .. cpp:function:: initial_guess(size_t n, \
                                   const params &prm = params(), \
                                   const backend_params &bprm = backend_params(), \
                                   const InnerProduct &inner_product = InnerProduct())

      Takes the size of the system. The vectors are allocated when those are
      first needed.

   .. cpp:function:: template <class Matrix, class VectorRHS, class VectorX> \
                     unsigned operator()(const Matrix &A, const VectorRHS &rhs, VectorX &x)

      Computes the initial approximation ``x``. Returns the number of vectors in
      the combination. When there are no previous solutions, returns zero and
      leaves ``x`` as it was. The same happens, and the history is dropped, if
      the last solution contains invalid (infinite or NaN) values.

   .. cpp:function:: template <class Vector> void update(const Vector &x)

      Adds the solution of the last system to the history.

   .. cpp:function:: void matrix_changed()

      Tells that the matrix is not the same any more. Only needed with
      ``constant_matrix``.

   .. cpp:function:: void reset()

      Forgets all of the solutions. Makes sense when the solution is about to
      change abruptly.

   .. cpp:function:: unsigned size() const

      Returns the number of solutions in the history.

Costs
-----

=============================  =======================  =========================
Parameters                     Matrix-vector products   Vectors to store
=============================  =======================  =========================
default                        M                        M (2M+1 when the matrix or
                                                        the vectors are not in the
                                                        shared memory)
``symmetric``                  M                        M (M+2)
``constant_matrix``            2                        2M-1 (2M+1)
both                           2                        M (M+2)
=============================  =======================  =========================

In addition, there are up to :math:`M(M+3)/2` inner products, or about
:math:`3M` with ``constant_matrix``. With the builtin backend all of this takes a
single pass over the matrix and the vectors.

This does not pay off when the solution is not smooth in time (for example, the
right-hand side is dominated by noise), when just a couple of cheap iterations
are needed anyway, or with a single system. Compare the solution time including
the time of the projection. The number of iterations alone may be misleading.

The iterations stop as soon as the tolerance is reached. A solver that used to
overshoot the tolerance with its last iteration may do so less with the better
initial approximation, so the tolerance itself should be adequate.

Distributed memory
------------------

Use the inner product for the distributed vectors. The size is the local one:

.. code-block:: cpp

   #include <amgcl/mpi/inner_product.hpp>

   typedef amgcl::initial_guess<Backend, amgcl::mpi::inner_product> Guess;
   Guess guess(n_loc, Guess::params(), Backend::params(), amgcl::mpi::inner_product(comm));

   guess(solve.system_matrix(), rhs, x);

A single global reduction is needed for any ``M``, plus a halo exchange for each
of the matrix-vector products.
