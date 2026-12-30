Coarsening Strategies
=====================

A coarsening strategy defines various options for creating coarse systems in
the AMG hierarchy. A coarsening strategy takes the system matrix :math:`A` at
the current level, and returns prolongation operator :math:`P` and the
corresponding restriction operator :math:`R`.

Ruge-Stuben
-----------

.. cpp:class:: template <class Backend> \
               amgcl::coarsening::ruge_stuben

   .. rubric:: Include ``<amgcl/coarsening/ruge_stuben>``

   The classic Ruge-Stuben coarsening with direct interpolation [Stue99]_.

   .. cpp:class:: params

      .. cpp:member:: float eps_strong = 0.25

         Parameter :math:`\varepsilon_{str}` defining strong couplings.
         
         Variable :math:`i` is defined to be strongly negatively coupled to
         another variable, :math:`j`, if

         .. math::

            -a_{ij} \geq \varepsilon_{str}\max\limits_{a_{ik}<0}|a_{ik}|\quad
            \text{with fixed} \quad 0 < \varepsilon_{str} < 1.

         In practice, a value of :math:`\varepsilon_{str}=0.25` is usually
         taken.
      

      .. cpp:member:: bool do_trunc = true

         Prolongation operator truncation.
         Interpolation operators, and, hence coarse operators may increase
         substantially towards coarser levels. Without truncation, this may
         become too costly. Truncation ignores all interpolatory connections
         which are smaller (in absolute value) than the largest one by a
         factor of :math:`\varepsilon_{tr}`. The remaining weights are rescaled
         so that the total sum remains unchanged. In practice, a value of
         :math:`\varepsilon_{tr}=0.2` is usually taken.

      .. cpp:member:: float eps_trunc = 0.2

         Truncation parameter :math:`\varepsilon_{tr}`.

Classical coarsening with distance-two interpolation
----------------------------------------------------

.. cpp:class:: template <class Backend> \
               amgcl::coarsening::classical

   .. rubric:: Include ``<amgcl/coarsening/classical.hpp>``

   The coarse points are selected with a parallel independent set algorithm
   (PMIS), and the fine points are interpolated from the coarse ones at the
   distance of up to two (the matrix-matrix based extended interpolation, MM-ext;
   Li, Sjogreen, Yang, *A new class of AMG interpolation methods based on
   matrix-matrix multiplications*, SIAM J. Sci. Comput. 43, 2021). The setup is
   completely parallel, in contrast to
   :cpp:class:`amgcl::coarsening::ruge_stuben`, and gives the same operators for
   any number of threads. Supports real scalar values. There is no distributed
   version.

   .. cpp:class:: params

      .. cpp:member:: float eps_strong = 0.25

         Strength threshold. The connection is strong when :math:`-a_{ij} \geq
         \varepsilon_{str} \max_{k \neq i}(-a_{ik})`, for a positive diagonal.

      .. cpp:member:: unsigned aggressive_levels = 0

         Number of the levels, starting from the finest one, where the splitting
         is applied twice. This leaves several times less coarse points, and
         makes the hierarchy smaller, at the cost of more iterations.

      .. cpp:member:: unsigned max_elements = 3

         Largest number of nonzeros in a row of the interpolation. The largest
         weights are kept and rescaled. No limit when zero.

      .. cpp:member:: float eps_trunc = 0

         Remove the interpolation weights that are less than the largest one in
         the row by this factor.

   Smoothed aggregation is usually faster. This coarsening may be faster for
   stretched grids with jumps in the coefficients, and may have a shorter
   solution phase for matrices with many nonzeros per row. For
   convection-dominated problems on unstructured grids it is faster than smoothed
   aggregation, but :cpp:class:`amgcl::coarsening::lair` with the drop tolerances
   set is faster still. It works well with a cheap relaxation::

       precond.coarsening.type=classical
       precond.relax.type=spai0

   ``max_elements=2`` makes the setup cheaper still, and suits matrices with many
   nonzeros per row. The number of iterations then grows with the size of the
   problem. A large value of ``aggressive_levels`` (all levels) needs the least
   memory.

Coarsening along the lines of strong connections
------------------------------------------------

.. cpp:class:: template <class Backend> \
               amgcl::coarsening::line_aggregation

   .. rubric:: Include ``<amgcl/coarsening/line_aggregation.hpp>``

   Smoothed aggregation for the meshes with strongly stretched cells, such as
   the layers of flat cells next to a wall. The variables are joined into lines
   along the strongest connections of the matrix. On the finest level each line is
   split into segments, which are longer where the cells are flatter, so that the
   coarse problem is nearly isotropic. The interpolation in the lines is linear.
   The variables outside of the lines and the coarser levels are treated in the
   same way as in :cpp:class:`amgcl::coarsening::smoothed_aggregation`, and the
   operators are the same when there are no lines in the matrix. The outcome does
   not depend on the number of threads.

   The relaxation has to solve the problem along the lines. Use
   :cpp:class:`amgcl::relaxation::line` for diffusion::

       solver.type=cg
       precond.coarsening.type=line_aggregation
       precond.relax.type=line

   and ILU0 for the problems with convection or with block values::

       solver.type=bicgstab
       precond.coarsening.type=line_aggregation
       precond.relax.type=ilu0
       precond.npre=0

   The preconditioner should not use ``builtin_sell_bf16`` with these settings:
   the values rounded to 16 bits are not accurate enough for the strongest
   connections, and the number of iterations grows several times.

   The distributed version (``<amgcl/mpi/coarsening/line_aggregation.hpp>``) has
   the same parameters. Each process coarsens its own part of the lines, so the
   mesh should be partitioned along the lines when this is possible, for example
   with the strength of the connections as the weights of the edges.

   .. cpp:class:: params

      Has the parameters of
      :cpp:class:`amgcl::coarsening::smoothed_aggregation`, and

      .. cpp:member:: float strength = 2

         A connection may be a part of a line when it is stronger than the
         connections outside of the line by this factor.

      .. cpp:member:: float ratio = 3

         The larger values make the segments longer.

      .. cpp:member:: unsigned line_levels = 1

         Number of the finest levels where the lines are looked for.

      .. cpp:member:: float min_part = 0.05

         The smallest part of the variables that has to be in the lines. Smoothed
         aggregation is used otherwise.

Local approximate ideal restriction (lAIR)
------------------------------------------

.. cpp:class:: template <class Backend> \
               amgcl::coarsening::lair

   .. rubric:: Include ``<amgcl/coarsening/lair.hpp>``

   Reduction-based coarsening for nonsymmetric (convection-dominated) problems
   (Manteuffel, Muenzenmaier, Ruge, Southworth, *Nonsymmetric reduction-based
   algebraic multigrid*, SIAM J. Sci. Comput. 41, 2019). The restriction is
   computed from small dense systems around each of the coarse points, and is
   not the transpose of the interpolation. The coarse matrices are nonsymmetric
   even if the system matrix is symmetric, so the method should not be used
   with the CG solver. Supports scalar, complex, and block value types. The
   distributed version (``<amgcl/mpi/coarsening/lair.hpp>``) constructs the same
   operators for any number of MPI processes.

   .. cpp:class:: params

      .. cpp:member:: float eps_strong = 0.25

         Strength threshold for the C/F splitting and the interpolation. The
         connection is strong when :math:`|a_{ij}| \geq \varepsilon_{str}
         \max_{k \neq i}|a_{ik}|`.

      .. cpp:member:: float eps_restrict = 0.05

         Strength threshold for the restriction.

      .. cpp:member:: unsigned degree = 1

         Maximum distance (1 or 2) between a coarse point and the fine points
         that contribute to its row of the restriction. Distance 2 improves the
         convergence, but makes the setup and the coarse matrices more
         expensive, especially in 3D.

      .. cpp:member:: bool one_point = false

         Interpolate from the strongest coarse neighbor only. This is cheaper
         and sufficient for advection-dominated problems.

      .. cpp:member:: float drop_r = 0

         Drop tolerance for the restriction. An entry is removed when
         :math:`|r_{ij}| < \varepsilon_R \max_k|r_{ik}|`. The coarse point of the
         row is always kept.

      .. cpp:member:: float drop_a = 0

         Drop tolerance for the coarse matrices. An off-diagonal entry is removed
         and added to the diagonal, which preserves the row sums, when
         :math:`|a_{ij}| < \varepsilon_A \max_k|a_{ik}|`. ``rebuild()`` keeps the
         set of the removed entries selected during its first call, unless one of
         them exceeds ten times the tolerance.

      .. cpp:member:: float dominance = 0

         Share of the fine points, for example 0.1, that are moved to the coarse
         set after the splitting. These are the points with the largest ratio of
         the off-diagonal entries to the diagonal one in :math:`A_{FF}`
         (Dargaville et al., arXiv:2408.08262, 2024). This reduces the number of
         iterations for convection-dominated problems on unstructured grids. The
         setup becomes more expensive, so it pays off when the hierarchy is used
         for several solutions. Not useful for uniform grids.

   The method converges best when combined with the F-F-C Jacobi relaxation
   (:cpp:class:`amgcl::relaxation::fc_jacobi`) after the coarse correction, and
   no relaxation before it. Removal of the small entries reduces the operator
   complexity, and is necessary with the larger values of ``eps_strong``. For
   example, the following runtime parameters are suitable for
   convection-dominated problems::

       precond.coarsening.type=lair
       precond.coarsening.drop_r=0.05
       precond.coarsening.drop_a=0.01
       precond.relax.type=fc_jacobi
       precond.npre=0

   When both convection and diffusion are significant (the cell Peclet number is
   about 10), ``eps_strong=0.5`` together with ``one_point=true`` may be faster.
   Do not use these two for diffusion-dominated problems.

Aggregation-based coarsening
----------------------------

The aggregation-base class of coarsening methods split the nodes at the fine
grid into disjoint sets of nodes, the so-called aggregates that act as nodes on
the coarse grid. The prolongation operators are then built by first
constructing a tentative prolongator using the knowledge of zero energy modes
of the principal part of the differential operator with natural boundary
conditions (e.g., near null-space vectors, or rigid body modes for elasticity).
In case of smoothed aggregation the prolongation operator is then smoothed by a
carefully selected iteration.

All of the aggregation based methods take the aggregation and the nullspace
parameters:

.. cpp:class:: amgcl::coarsening::pointwise_aggregates

   Pointwise aggregation. When the system matrix has a block structure, it is
   converted to a poinwise matrix (single value per block), and the aggregates
   are created for this reduced matrix instead.

   .. cpp:class:: params

      The aggregation parameters.

      .. cpp:member:: float eps_strong = 0.08

         Parameter :math:`\varepsilon_{strong}` defining strong couplings.
         Connectivity is defined in a symmetric way, that is, two variables
         :math:`i` and :math:`j` are considered to be connected to each other
         if :math:`\frac{a_{ij}^2}{a_{ii}a_{jj}} > \varepsilon_{strong}` with
         fixed :math:`0 < \varepsilon_{strong} < 1`.

      .. cpp:member:: bool symmetrize = true

         Replace :math:`|a_{ij}|` with :math:`(|a_{ij}| + |a_{ji}|) / 2` in the
         definition above [BMMR10]_. When the matrix is not symmetric, a
         variable may be strongly connected to another one, but not the other
         way around. This is always so for the upwind discretization of a
         convection-dominated problem. The aggregates are small in this case,
         the coarse matrices are expensive, and the solver takes many
         iterations or does not converge. The option usually solves this. Only
         the choice of the connections is affected: the system matrix does not
         change. When :math:`a_{ji}` is not stored in the matrix,
         :math:`|a_{ij}|` is used as is. The parameter is also supported by the
         distributed (MPI) coarsening, and during the setup on a GPU.

         The option is enabled by default. The outcome is the same for symmetric
         matrices, but the setup takes about 10% longer. Set the parameter to
         ``false`` (``precond.coarsening.aggr.symmetrize=false`` at runtime) for
         symmetric matrices when this matters, or in order to get the aggregates
         that were used before the option was introduced.

      .. cpp:member:: float eps_signed = 0

         Threshold for the signed definition of the strong connections. When
         positive, :math:`i` and :math:`j` are considered to be connected if
         :math:`-a_{ij} \geq \varepsilon_{signed} \max_{k \neq i}(-a_{ik})`, or if
         :math:`-a_{ji} \geq \varepsilon_{signed} \max_{k \neq j}(-a_{jk})`,
         assuming that the diagonal is positive. The ``eps_strong`` and
         ``symmetrize`` parameters are not used in this case. The positive
         off-diagonal elements are never strong, and the threshold is the same
         on all levels.

         This works much better than the default for hexahedral finite elements
         on stretched grids, where the coarsening should only be performed in
         the direction of the short edges. The threshold should be greater than
         0.25 there: 0.32 is a good value [SiTS26]_. The gains are smaller for
         tetrahedral elements. The relaxation should be robust as well, for
         example :cpp:class:`amgcl::relaxation::gauss_seidel`,
         :cpp:class:`amgcl::relaxation::chebyshev`, or
         :cpp:class:`amgcl::relaxation::ilu0`. With ``block_size`` greater than
         one, the traces of the blocks are used. The parameter is also
         supported by the distributed (MPI) coarsening, and during the setup on
         a GPU.

      .. cpp:member:: bool parallel = false

         Find the aggregates in parallel. The variables are split into wide
         blocks, and each of the blocks is aggregated separately. This makes the
         setup faster, but the aggregates are not the same as in the serial
         version: there are slightly more of them, and the number of iterations
         may change. The aggregates are the same for any number of OpenMP threads
         above one. The serial version is used with a single thread, for small
         matrices, and when the connected variables are numbered far from each
         other.

      .. cpp:member:: bool mis2 = false

         Build the aggregates around a maximal independent set of distance two
         [BeDO12]_ instead of using the greedy algorithm. The aggregates are
         larger, and the coarse matrices are cheaper. This may considerably
         reduce the number of iterations for convection-dominated problems,
         especially together with the :cpp:class:`amgcl::relaxation::ilu0`
         relaxation, but usually takes more iterations for diffusion (Poisson,
         elasticity) problems. The aggregates do not depend on the number of
         OpenMP threads, and are the same as the ones found during the setup on
         a GPU. The algorithm is always parallel, so the ``parallel`` parameter
         has no effect when this one is set. The distributed (MPI) version of
         the algorithm finds the same aggregates no matter how the matrix is
         split between the processes, see :doc:`mpi`.

      .. cpp:member:: int block_size = 1

         The block size in case the system matrix has a block structure.

.. cpp:class:: amgcl::coarsening::nullspace_params

   The nullspace parameters.

   .. cpp:member:: int cols = 0

      The number of near nullspace vectors.

   .. cpp:member:: std::vector<double> B

      The near nullspace vectors. The vectors are represented as columns of a
      2D matrix stored in row-major order.
      
Aggregation
^^^^^^^^^^^

.. cpp:class:: template <class Backend> \
               amgcl::coarsening::aggregation

   .. rubric:: Include ``<amgcl/coarsening/aggregation.hpp>``

   The non-smoothed aggregation coarsening [Stue99]_.

   .. cpp:class:: params

      The aggregation coarsening parameters

      .. cpp:member:: amgcl::coarsening::pointwise_aggregates::params aggr;

         The aggregation parameters

      .. cpp:member:: amgcl::coarsening::nullspace_params nullspace

         The near nullspace parameters
      
      .. cpp:member:: float over_interp = 1.5

         Over-interpolation factor :math:`\alpha` [Stue99]_.  In case of
         aggregation coarsening, coarse-grid correction of smooth error, and by
         this the overall convergence, can often be substantially improved by
         using "over-interpolation", that is, by multiplying the actual
         correction (corresponding to piecewise constant interpolation) by some
         factor :math:`\alpha > 1`. Equivalently, this means that the
         coarse-level Galerkin operator is re-scaled by :math:`1/\alpha`:

         .. math::
         
            I_h^HA_hI_H^h \to \frac{1}{\alpha}I_h^HA_hI_H^h.

Aggregation with quality control
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. cpp:class:: template <class Backend> \
               amgcl::coarsening::quality_aggregation

   .. rubric:: Include ``<amgcl/coarsening/quality_aggregation.hpp>``

   The non-smoothed aggregation where the variables are joined into pairs, and the
   pairs are joined into quadruples, as long as the quality of the aggregates is
   good enough [NaNo12]_, [Nota12]_. The quality bounds the convergence rate of
   the two-grid method, provided that the symmetric part :math:`(A + A^T) / 2` of
   the matrix is diagonally dominant. This is the case for the first order upwind
   schemes on uniform grids, for example. The coarsening still works for other
   matrices, but there is no guarantee.

   The coarse matrices are as sparse as the system matrix, but there are more
   levels than with the smoothed aggregation. **Use this coarsening with the
   K-cycle** (``precond.cycle.type=krylov``) and a suitable solver, see
   :ref:`amg-cycles`. The number of iterations then depends weakly on the size of
   the problem and on the Peclet number. An iteration is more expensive than the
   one with the smoothed aggregation, so this may only pay off for strongly
   convection-dominated problems.

   The aggregates do not depend on the number of OpenMP threads. The near
   nullspace vectors are not supported. The aggregates are always found on the
   host. The distributed version
   (``<amgcl/mpi/coarsening/quality_aggregation.hpp>``) does not let the
   aggregates cross the boundaries between the processes.

   .. cpp:class:: params

      .. cpp:member:: amgcl::coarsening::quality_aggregates::params aggr

         The aggregation parameters

         ``quality`` (10)
            The highest acceptable value of the aggregate quality, should be
            greater than 2. Smaller values make the aggregates better, but
            smaller. The value is doubled (up to four times) on the levels where
            less than a quarter of the variables could be eliminated.
         ``npass`` (2)
            Number of the pairwise aggregation passes. An aggregate has at most
            :math:`2^{npass}` variables.
         ``ratio`` (4)
            Stop the passes when the number of nonzeros in the matrix is reduced
            by this factor.
         ``block_size`` (1)
            The block size in case the system matrix has a block structure. Each
            of the blocks is replaced by its trace, which is a heuristic.

      .. cpp:member:: float over_interp = 1.0

         Over-interpolation factor, see :cpp:class:`amgcl::coarsening::aggregation`.
         It does not matter with the K-cycle. Values of 1.5 to 2 may help with the
         V-cycle.

Smoothed Aggregation
^^^^^^^^^^^^^^^^^^^^
.. cpp:class:: template <class Backend> \
               amgcl::coarsening::smoothed_aggregation

   .. rubric:: Include ``<amgcl/coarsening/smoothed_aggregation.hpp>``

   The smoothed aggregation coarsening [VaMB96]_.

   .. cpp:class:: params

      The smoothed aggregation coarsening parameters

      .. cpp:member:: amgcl::coarsening::pointwise_aggregates::params aggr;

         The aggregation parameters

      .. cpp:member:: amgcl::coarsening::nullspace_params nullspace

         The near nullspace parameters
      
      .. cpp:member:: float relax = 1.0

         The relaxation factor :math:`r`.
         Used as a scaling for the damping factor :math:`\omega`.
         When ``estimate_spectral_radius`` is set, then

         .. math::
            
            \omega = r * (4/3) / \rho.

         where :math:`\rho` is the spectral radius of the system matrix.
         Otherwise

         .. math::
            
            \omega = r * (2/3).
        
         The tentative prolongation :math:`\tilde P` from the non-smoothed
         aggregation is improved by smoothing to get the final prolongation
         matrix :math:`P`. Simple Jacobi smoother is used here, giving the
         prolongation matrix

         .. math::

            P = \left( I - \omega D^{-1} A^F \right) \tilde P.

         Here :math:`A^F = (a_{ij}^F)` is the filtered matrix given by

         .. math::
         
            \begin{aligned}
            a_{ij}^F &= \begin{cases}
            a_{ij} \quad \text{if} \; j \in N_i\\
            0 \quad \text{otherwise}
            \end{cases}, \quad \text{if}\; i \neq j, \\
            \quad a_{ii}^F &= a_{ii} - \sum\limits_{j=1,j\neq i}^n
            \left(a_{ij} - a_{ij}^F \right),
            \end{aligned}

         where :math:`N_i` is the set of variables strongly coupled to
         variable :math:`i`, and :math:`D` denotes the diagonal of :math:`A^F`.

      .. cpp:member:: bool estimate_spectral_radius = false

         Estimate the matrix spectral radius.  This usually improves the
         convergence rate and results in faster solves, but costs some time
         during setup.

      .. cpp:member:: int power_iters = 0

         The number of power iterations to apply for the spectral radius
         estimation. Use Gershgorin disk theorem when ``power_iters = 0``.

      .. cpp:member:: bool distributed_lumping = false

         The weak connections in the definition of :math:`A^F` above are lumped
         to the diagonal. This may make the diagonal small, or even change its
         sign, when the sum of the weak connections is negative. With this
         option such a sum is distributed between all of the remaining elements
         of the row in proportion to their magnitudes [SiTS26]_. This preserves
         the signs, and does not change the sum over the row. The option is a
         safeguard for large values of the strength thresholds, and seldom
         makes any difference with the recommended ones.

Smoothed Aggregation with Energy Minimization
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. cpp:class:: template <class Backend> \
               amgcl::coarsening::smoothed_aggr_emin

   .. rubric:: Include ``<amgcl/coarsening/smoothed_aggr_emin.hpp>``

   The smoothed aggregation with energy minimization coarsening [SaTu08]_.

   .. cpp:class:: params

      The smoothed aggregation with energy minimization coarsening parameters

      .. cpp:member:: amgcl::coarsening::pointwise_aggregates::params aggr;

         The aggregation parameters

      .. cpp:member:: amgcl::coarsening::nullspace_params nullspace

         The near nullspace parameters

Block to Scalar convertor
-------------------------

.. cpp:class:: template <template <class> class Coarsening> \
               amgcl::coarsening::as_scalar
    
   .. rubric:: Include ``<amgcl/coarsening/as_scalar.hpp>``

   Wrapper for the specified coarsening. Converts the input matrix from block
   to scalar format, applies the base coarsening, converts the resulting
   transfer operators back to block format. See the
   :doc:`/tutorial/Nullspace` tutorial.

   .. cpp:class:: template <class Backend>
                  type

      The resulting coarsening class.

Unknown-based coarsening
------------------------

.. cpp:class:: template <template <class> class Coarsening> \
               amgcl::coarsening::unknown_based

   .. rubric:: Include ``<amgcl/coarsening/unknown_based.hpp>``

   Wrapper for the specified coarsening for systems of equations. The base
   coarsening gets the part of the matrix that couples the unknowns of the same
   kind (for example, the pressure, or a velocity component), so that different
   kinds are never mixed by the transfer operators. The coarse matrix is computed
   for the complete matrix. The unknowns may be stored in any order, and may be
   located at different points of the grid. Requires a matrix with scalar values.
   ``amgcl::mpi::coarsening::unknown_based`` is the distributed version, where
   ``kind`` describes the local unknowns.

   .. cpp:class:: template <class Backend> \
                  type

      The resulting coarsening class.

      .. cpp:class:: params

         The parameters of the base coarsening, and

         .. cpp:member:: std::vector<int> kind

            The kind of each of the unknowns of the system matrix. All of the
            unknowns have the same kind when empty. The runtime interface takes
            ``kind_size`` with either ``kind`` (a pointer to ``int``) or
            ``kind_pattern``, which is ``%m`` for ``m`` interleaved kinds, or
            ``<n1,n2,...`` with the numbers where the next kind starts.
