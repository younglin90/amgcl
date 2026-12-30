Relaxation
==========

A relaxation method or a smoother is used on each level of the AMG hierarchy
during solution phase.

The initial guess for the first pre-relaxation sweep of a V-cycle is equal to
zero, so its residual is equal to the right-hand side. A relaxation class may
take advantage of this by providing the ``apply_pre_zero(A, rhs, x, tmp)``
method, which should ignore the input value of ``x``. It is used in place of
``apply_pre()`` for that sweep, and saves a matrix-vector product (with a halo
exchange when MPI is used) on each level. The method is optional. All of the
relaxations below except for Gauss-Seidel and F-F-C Jacobi provide it.

Damped Jacobi
-------------

.. cpp:class:: template <class Backend> \
               amgcl::relaxation::damped_jacobi

   .. rubric:: Include ``<amgcl/relaxation/damped_jacobi.hpp>``

   The damped Jacobi relaxation

   .. cpp:class:: params

      Damped Jacobi relaxation parameters

      .. cpp:type:: typename Backend::value_type value_type

         The value type of the system matrix

      .. cpp:type:: typename amgcl::math::scalar_of<value_type>::type scalar_type

         The scalar type corresponding to the value type. For example, when the
         value type is ``std::complex<double>``, then the scalar type is
         ``double``.

      .. cpp:member:: scalar_type damping = 0.72

         The damping factor


F-F-C Jacobi
------------

.. cpp:class:: template <class Backend> \
               amgcl::relaxation::fc_jacobi

   .. rubric:: Include ``<amgcl/relaxation/fc_jacobi.hpp>``

   Jacobi sweeps over the fine points of the C/F splitting followed by the ones
   over the coarse points (in the reverse order for the pre-relaxation). This is
   the companion of the reduction-based coarsening
   (:cpp:class:`amgcl::coarsening::lair`), where the coarse correction is
   accurate at the coarse points, and has to be extended to the fine ones. It is
   intended for the post-relaxation, and is used with ``npre=0``, ``npost=1``.
   With zero initial guess and ``npre=0`` the V-cycle also skips the computation
   of the residual before the restriction.

   The coarsening has to provide the C/F splitting, which is only done by
   ``lair``. The levels that are not coarsened any further use ``f_sweeps``
   sweeps of the usual Jacobi relaxation. A sweep only visits the rows it
   updates with the builtin backend, and computes the complete residual with the
   others.

   The distributed version (``<amgcl/mpi/relaxation/fc_jacobi.hpp>``) gives the
   same results for any number of MPI processes.

   .. cpp:class:: params

      F-F-C Jacobi relaxation parameters

      .. cpp:member:: unsigned f_sweeps = 2

         Number of sweeps over the fine points

      .. cpp:member:: unsigned c_sweeps = 1

         Number of sweeps over the coarse points

      .. cpp:member:: scalar_type damping = 1.0

         The damping factor

Gauss-Seidel
------------

.. cpp:class:: template <class Backend> \
               amgcl::relaxation::gauss_seidel

   .. rubric:: Include ``<amgcl/relaxation/gauss_seidel.hpp>``

   The Gauss-Seidel relaxation. The relaxation is only available for the
   backends where the matrix supports row-wise iteration over its non-zero
   values.

   .. cpp:class:: params

      Gauss-Seidel relaxation parameters

      .. cpp:member:: bool serial = false

         Use the serial version of the algorithm

Chebyshev
---------

.. cpp:class:: template <class Backend> \
               amgcl::relaxation::chebyshev

   .. rubric:: Include ``<amgcl/relaxation/chebyshev.hpp>``

   Chebyshev iteration is an iterative method for the solution of a system of
   linear equations, and unlike Jacobi, it is not a stationary method. However,
   it does not require inner products like many other nonstationary methods
   (most Krylov methods). These inner products can be a performance bottleneck
   on certain distributed memory architectures. Furthermore, Chebyshev
   iteration is, like Jacobi, easier to parallelize than for instance
   Gauss–Seidel smoothers. The Chebyshev iteration requires some information
   about the spectrum of the matrix. For symmetric matrices, it needs an upper
   bound for the largest eigenvalue and a lower bound for the smallest
   eigenvalue [GhKK12]_.

   .. cpp:class:: params

      Chebyshev relaxation parameters

      .. cpp:member:: unsigned degree = 5
         
         The degree of Chebyshev polynomial

      .. cpp:member:: float higher = 1.0

         The highest eigen value safety upscaling.
         use boosting factor for a more conservative upper bound estimate [ABHT03]_.

      .. cpp:member:: float lower = 1.0/30

         Lowest-to-highest eigen value ratio.

      .. cpp:member:: int power_iters = 0

         The number of power iterations to apply for the spectral radius
         estimation. When 0, use Gershgorin disk theorem to estimate
         the spectral radius.

      .. cpp:member:: bool scale = false

         Scale the system matrix

      .. cpp:member:: int kind = 1

         The kind of the Chebyshev polynomials (1 or 4). The fourth-kind
         polynomials only need the upper bound for the spectrum, and the
         ``lower`` parameter is ignored in this case. See `J. Lottes, Optimal
         polynomial smoothers for multigrid V-cycles
         <https://arxiv.org/abs/2202.08830>`_.

      .. cpp:member:: bool optimal = false

         Use the coefficients that minimize the bound for the convergence rate
         of the V-cycle for a symmetric positive definite matrix [Lott23]_
         [DDFM25]_. For the first kind the ``lower`` parameter is replaced with
         the value that only depends on the degree. For the fourth kind the
         corrections get additional weights, and the degree should not exceed 8.

      .. cpp:member:: bool l1 = false

         Scale the system matrix with the sums of the absolute values in its rows,
         as in the :math:`\ell_1`-Jacobi method [BFKY11]_. The spectrum of a
         scaled symmetric positive definite matrix is bounded by one, so the
         spectral radius is not estimated, and ``scale`` and ``power_iters``
         are ignored. With MPI this also means that there are no global
         reductions during the setup. ``degree=1`` gives the
         :math:`\ell_1`-Jacobi method.

      .. cpp:member:: int block_rows = 0

         Compute the whole polynomial in a single pass over the matrix, with
         this number of rows at once (1024 is a good value). The result has the
         same bits. Only used for matrices with a small bandwidth, and not with
         MPI, on a GPU, or with ``optimal`` for the fourth kind. Makes the
         solution faster when the matrix does not fit into the cache, and slower
         when it does. See ``examples/chebyshev_blocking.md``.

   Together the two parameters make the smoother robust for matrices with the
   values of the diagonal that differ a lot, as on meshes stretched towards the
   walls or with jumping coefficients, where the default parameters need many
   iterations or fail::

       precond.relax.type=chebyshev precond.relax.degree=2
       precond.relax.optimal=true precond.relax.l1=true

   On strongly stretched meshes, and for the matrices with positive off-diagonal
   values where SPAI-0 is not convergent (such as elasticity), this may also be
   faster than SPAI-0. The latter remains the better choice for the rest of the
   problems, since a polynomial of degree two takes twice as many matrix-vector
   products per cycle.
   The method is not suitable for matrices with dominating convection.


Incomplete LU relaxation
------------------------

The incomplete LU factorization process computes a sparse lower triangular
matrix :math:`L` and a sparse upper triangular matrix :math:`U` so that the
residual matrix :math:`R = LU - A` satisfies certain constraints, such as
having zero entries in some locations. The relaxations in this section use
various approaches to computation of the triangular factors :math:`L` and
:math:`U`, but share the triangular system solution implementation required
in order to apply the relaxation. The parameters for the triangular solution
algorithm are defined as follows:

.. cpp:class:: template <class Backend> \
               amgcl::relaxation::detail::ilu_solve

   For the builtin OpenMP backend the incomplete triangular
   factors are solved using the OpenMP-parallel level scheduling
   approach. When the levels are too small to be split between the threads
   (this is common for coarse levels of the AMG hierarchy), the factors are
   solved by a single thread. For real values, the rows of a level are
   processed eight at once, so that a compiler may use SIMD instructions for
   these. It helps to enable the instruction set of the CPU, for example with
   ``-march=native``. The factors are stored with 32-bit indices, regardless
   of the index type of the backend, unless the matrix is too large for that.

   For the GPGPU backends, the triangular factors are solved approximately,
   using multiple damped Jacobi iterations [ChPa15]_.

   .. cpp:class:: params

      .. cpp:member:: bool serial = (number of threads < 2)

         Use the serial version of the algorithm. This parameter is only
         used with the :cpp:class:`amgcl::backend::builtin` backend. The other
         version works with a single thread as well. It is faster there for
         matrices on structured grids, but takes more time to set up.

      .. cpp:member:: unsigned iters = 2

         The number of Jacobi iterations to approximate the triangular
         system solution. This parameter is only used with GPGPU backends.
      
      .. cpp:member:: scalar_type damping = 1.0

         The damping factor for the triangular solve approximation. This
         parameter is only used with GPGPU backends.

ILU0
^^^^
.. cpp:class:: template <class Backend> \
               amgcl::relaxation::ilu0

   .. rubric:: Include ``<amgcl/relaxation/ilu0.hpp>``

   The incomplete LU factorization with zero fill-in [Saad03]_. The zero
   pattern for the triangular factors :math:`L` and :math:`U` is taken to be
   exactly the zero pattern of the system matrix :math:`A`.

   With OpenMP, the factorization is parallelized using the level scheduling
   approach when that is expected to pay off. The factors do not depend on the
   number of threads.

   When the factorization only changes the diagonal of the matrix, as with the
   5- and 7-point stencils on structured grids, the relaxation in the
   :cpp:class:`amgcl::backend::builtin` backend computes the residual together
   with the triangular solutions. This gives the same result up to rounding
   errors with fewer passes over the matrix. It applies to the parallel
   version of the solver with the default value of the damping factor, unless
   ``AMGCL_DETERMINISTIC_REDUCTIONS`` is defined. The relaxation then uses its
   own copy of the matrix, so the changes made to the values of the matrix after
   the setup have no effect on it.

   .. cpp:class:: params

      ILU0 relaxation parameters

      .. cpp:type:: typename Backend::value_type value_type

         The value type of the system matrix

      .. cpp:type:: typename amgcl::math::scalar_of<value_type>::type scalar_type

         The scalar type corresponding to the value type. For example, when the
         value type is ``std::complex<double>``, then the scalar type is
         ``double``.

      .. cpp:member:: scalar_type damping = 1.0

         The damping factor

      .. cpp:member:: int damping_iters = 0

         A positive value enables a per-level estimate for real scalar
         :cpp:class:`amgcl::backend::builtin` systems. Use this for symmetric
         positive definite matrices with positive ILU pivots and exact
         triangular solves (``solve.iters = 0``). The matrix is not checked
         for symmetry or positive definiteness.

         At setup, apply power iteration to :math:`(LU)^{-1} A` this many
         times and limit the relaxation factor to
         :math:`\min(\mathrm{damping}, 1.5 / \hat\rho)`, where
         :math:`\hat\rho` is the last norm growth factor. The estimate
         can underestimate the largest eigenvalue. The margin below 2 is
         heuristic and does not guarantee convergence. Each step costs one
         matrix-vector product and one application of the ILU factors.
         Two temporary vectors are allocated during setup. This option affects
         smoothing, not the standalone triangular solve. With the default of
         zero the specified damping is used unchanged.

      .. cpp:member:: typename amgcl::relaxation::detail::ilu_solve<Backend>::params solve

         The parameters for the triangular factor solver. With the
         :cpp:class:`amgcl::backend::builtin` backend and several threads,
         ``solve.balanced = true`` reduces the number of synchronizations
         on the levels where the rows of the matrix do not form blocks. The
         results are the same, the solution is faster, and the setup is longer.


ILUK
^^^^

.. cpp:class:: template <class Backend> \
               amgcl::relaxation::iluk

   .. rubric:: Include ``<amgcl/relaxation/iluk.hpp>``

   The ILU(k) relaxation.

   The incomplete LU factorization with the level of fill-in [Saad03]_. The
   accuracy of the ILU0 incomplete factorization may be insufficient to yield
   an adequate rate of convergence. More accurate incomplete LU factorizations
   are often more efficient as well as more reliable. These more accurate
   factorizations will differ from ILU(0) by allowing some fill-in. Thus,
   ILUK(k) keeps the 'k-th order fill-ins' [Saad03]_.

   The ILU(1) factorization results from taking the zero pattern for triangular
   factors to be the zero pattern of the product :math:`L_0 U_0` of the factors
   :math:`L_0`, :math:`U_0` obtained from ILU(0). This process is repeated to
   obtain the higher level of fill-in factorizations.

   .. cpp:class:: params

      ILUK relaxation parameters

      .. cpp:type:: typename Backend::value_type value_type

         The value type of the system matrix

      .. cpp:type:: typename amgcl::math::scalar_of<value_type>::type scalar_type

         The scalar type corresponding to the value type. For example, when the
         value type is ``std::complex<double>``, then the scalar type is
         ``double``.

      .. cpp:member:: int k = 1

         The level of fill-in

      .. cpp:member:: scalar_type damping = 1.0

         The damping factor

      .. cpp:member:: typename amgcl::relaxation::detail::ilu_solve<Backend>::params solve

         The parameters for the triangular factor solver

ILUP
^^^^

.. cpp:class:: template <class Backend> \
               amgcl::relaxation::ilup

   .. rubric:: Include ``<amgcl/relaxation/ilup.hpp>``

   The ILUP(k) relaxation.

   This variant of the ILU relaxation is similar to ILUK, but differs in the
   way the zero pattern for the triangular factors is determined. Instead of
   the recursive definition using the product :math:`LU` of the factors from
   the previous level of fill-in, ILUP uses the powers of the boolean matrix
   :math:`S` sharing the zero pattern with the system matrix :math:`A`
   [MiKu03]_. ILUP(0) coinsides with ILU0, ILUP(1) has the same zero pattern as
   :math:`S^2`, etc.

   .. cpp:class:: params

      ILUP relaxation parameters

      .. cpp:type:: typename Backend::value_type value_type

         The value type of the system matrix

      .. cpp:type:: typename amgcl::math::scalar_of<value_type>::type scalar_type

         The scalar type corresponding to the value type. For example, when the
         value type is ``std::complex<double>``, then the scalar type is
         ``double``.

      .. cpp:member:: int k = 1

         The level of fill-in

      .. cpp:member:: scalar_type damping = 1.0

         The damping factor

      .. cpp:member:: typename amgcl::relaxation::detail::ilu_solve<Backend>::params solve

         The parameters for the triangular factor solver

ILUT
^^^^

.. cpp:class:: template <class Backend> \
               amgcl::relaxation::ilut

   .. rubric:: Include ``<amgcl/relaxation/ilut.hpp>``

   The :math:`\mathrm{ILUT}(p,\tau)` relaxation.

   Incomplete factorizations which rely on the levels of fill are blind to
   numerical values because elements that are dropped depend only on the
   structure of A. This can cause some difficulties for realistic problems that
   arise in many applications. A few alternative methods are available which
   are based on dropping elements in the Gaussian elimination process according
   to their magnitude rather than their locations. With these techniques, the
   zero pattern P is determined dynamically.

   A generic ILU algorithm with threshold can be derived from the IKJ version
   of Gaussian elimination by including a set of rules for dropping small
   elements.  In the factorization :math:`\mathrm{ILUT}(p,\tau)`, the following rule is
   used:

   1. an element is dropped (i.e., replaced by zero) if it is less than the
      relative tolerance :math:`\tau_i` obtained by multiplying :math:`\tau` by
      the original 2-norm of the i-th row.
   2. Only the :math:`p l_i` largest elements are kept in the :math:`L` part of the
      row and the :math:`p u_i` largest elements in the :math:`U` part of the row
      in addition to the diagonal element, which is always kept. :math:`l_i`
      and :math:`u_i` are the number of nonzero elements in the i-th row of the
      system matrix :math:`A` below and above the diagonal.

   .. cpp:class:: params

      ILUT relaxation parameters

      .. cpp:type:: typename Backend::value_type value_type

         The value type of the system matrix

      .. cpp:type:: typename amgcl::math::scalar_of<value_type>::type scalar_type

         The scalar type corresponding to the value type. For example, when the
         value type is ``std::complex<double>``, then the scalar type is
         ``double``.

      .. cpp:member:: scalar_type p = 2

         The fill factor

      .. cpp:member:: scalar_type tau = 1e-2

         The minimum magnitude of non-zero elements relative to the current row norm.

      .. cpp:member:: scalar_type damping = 1.0

         The damping factor

      .. cpp:member:: typename amgcl::relaxation::detail::ilu_solve<Backend>::params solve

         The parameters for the triangular factor solver

Sparse Approximate Inverse relaxation
-------------------------------------

Sparse approximate inverse (SPAI) smoothers based on the SPAI algorithm by
Grote and Huckle [GrHu97]_. The SPAI algorithm computes an approximate inverse
:math:`M` explicitly by minimizing :math:`I - MA` in the Frobenius norm. Both
the computation of :math:`M` and its application as a smoother are inherently
parallel. Since an effective sparsity pattern of :math:`M` is in general
unknown a priori, the computation cost can be greately reduced by choosing an a
priori sparsity pattern for :math:`M`. For SPAI-0 and SPAI-1 the sparsity
pattern of :math:`M` is fixed: :math:`M` is diagonal for SPAI-0, whereas for
SPAI-1 the sparsity pattern of :math:`M` is that of :math:`A` [BrGr02]_.

SPAI0
^^^^^

.. cpp:class:: template <class Backend> \
               amgcl::relaxation::spai0

   .. rubric:: Include ``<amgcl/relaxation/spai0.hpp>``

   The SPAI-0 variant of the sparse approximate inverse smother [BrGr02]_.

   .. cpp:class:: params

      .. cpp:member:: scalar_type l1_limit = 1.9

         The upper bound for the spectral radius of :math:`MA`. The smoother is
         only convergent for a symmetric positive definite matrix when the
         spectral radius is below two, which may not be the case for
         hexahedral finite elements on flat cells or for 3D elasticity. With a
         positive value the diagonal of :math:`M` is reduced in the rows where
         :math:`|m_{ii}| \sum_j |a_{ij}|` is larger than the limit, as in the
         :math:`l_1`-Jacobi method [BFKY11]_. The other rows are not changed.
         Zero disables the limit. This is the default for block values, where
         the smoother is damped enough by the norm of the blocks.

SPAI1
^^^^^

.. cpp:class:: template <class Backend> \
               amgcl::relaxation::spai1

   .. rubric:: Include ``<amgcl/relaxation/spai1.hpp>``

   The SPAI-1 variant of the sparse approximate inverse smother [BrGr02]_.

   .. cpp:class:: params

      The SPAI-1 has no parameters

Line relaxation
---------------

.. cpp:class:: template <class Backend> \
               amgcl::relaxation::line

   .. rubric:: Include ``<amgcl/relaxation/line.hpp>``

   Damped Jacobi relaxation over lines. The variables are joined into lines along
   the strongest connections of the matrix, and a tridiagonal system is solved for
   each of the lines. The other variables are relaxed with SPAI-0. The lines are
   solved in parallel, in groups of 16 for the scalar values to make use of the
   vector instructions. A sweep takes less time than that of ILU0.

   This is for the strongly stretched meshes, and works best together with
   :cpp:class:`amgcl::coarsening::line_aggregation`. Without lines in the matrix it
   is the same as SPAI-0. Only for the backends that work in the host memory. Do
   not use it with ``builtin_sell_bf16``. For dominating convection ILU0 is faster.
   In the distributed version (``<amgcl/mpi/relaxation/line.hpp>``) the lines are cut
   by the boundaries between the processes.

   .. cpp:class:: params

      .. cpp:member:: double damping = 0.8

         The damping factor for the lines. It is reduced automatically for the
         lines with large positive elements outside of them.

      .. cpp:member:: float strength = 2

         A connection may be a part of a line when it is stronger than the
         connections outside of the line by this factor.

Factorized Sparse Approximate Inverse relaxation
------------------------------------------------

.. cpp:class:: template <class Backend> \
               amgcl::relaxation::fsai

   .. rubric:: Include ``<amgcl/relaxation/fsai.hpp>``

   The inverse of the matrix is approximated with the product :math:`M = U L`
   of an upper and a lower triangular matrices [KoYe93]_. The pattern of the
   factors is taken from the triangles of the system matrix. Each row of
   :math:`L` and column of :math:`U` is found from a small dense problem
   independently of the others. The matrix may be nonsymmetric [MaFJ26]_. For a
   symmetric matrix the approximate inverse is symmetric as well.

   The factors are applied with matrix-vector products. A sweep takes about
   twice the work of a SPAI-0 sweep, the same as ILU0, but there are no
   triangular systems to solve. The distributed version,
   ``amgcl::mpi::relaxation::fsai``, includes the connections between the
   processes and gives the same result for any number of those, while ILU0
   ignores the connections and needs more iterations when the number of processes
   grows.

   The setup takes longer than that of ILU0 or SPAI-0. So the method is useful
   when the same preconditioner is applied to several right-hand sides, or when
   there are many processes with small subdomains::

       precond.relax.type=fsai

   For a single process and dominating convection ILU0 is the better choice. For
   symmetric positive definite problems compare it with the Chebyshev relaxation
   with ``l1=true``.

   .. cpp:class:: params

      .. cpp:member:: unsigned max_row = 10

         The maximum number of the off-diagonal elements in a row of :math:`L` and
         in a column of :math:`U`. Only the largest elements of the system matrix
         are included in the pattern when its rows are longer than that. The setup
         cost grows as the third power of this number.

      .. cpp:member:: double damping = 0.8

         The damping factor. Symmetric positive definite problems usually need
         fewer iterations with the value of 1, but with dominating convection
         that may diverge.

Scalar to Block convertor
-------------------------

.. cpp:class:: template <class BlockBackend, template <class> class Relax> \
               amgcl::relaxation::as_block
    
   .. rubric:: Include ``<amgcl/relaxation/as_block.hpp>``

   Wrapper for the specified relaxation. Converts the input matrix from scalar
   to block format before constructing an amgcl smoother. See the
   :doc:`/tutorial/Nullspace` tutorial.

   .. cpp:class:: template <class Backend>
                  type

      The resulting relaxation class.
