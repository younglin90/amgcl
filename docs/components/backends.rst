Backends
========

A backend in AMGCL is a class that binds datatypes like matrix and vector with
parallel primitives like matrix-vector product, linear combination of vectors,
or inner product computation. The backend system is implemented using free
functions and partial template specializations, which allows to decouple the
implementation of common parallel primitives from the specific datatypes used
in the supported backends. This makes it possible to adopt third-party or
user-defined datatypes for use within AMGCL without any modification of the
core library code. 

Algorithm setup in AMGCL is performed using internal data structures. As soon
as the setup is completed, the necessary objects (mostly matrices and vectors)
are transferred to the backend datatypes. Solution phase of the algorithms is
expressed in terms of the predefined parallel primitives which makes it
possible to switch parallelization technology (such as OpenMP_, CUDA_, or
OpenCL_) simply by changing the backend template parameter of the algorithm.
For example, the norm of the residual :math:`\epsilon = ||f - Ax||` in AMGCL is
computed with ``amgcl::backend::residual()`` and
``amgcl::backend::inner_product()`` primitives:

.. code-block:: cpp

    backend::residual(f, A, x, r);
    auto e = sqrt(backend::inner_product(r, r));

.. _OpenMP: https://www.openmp.org/
.. _OpenCL: https://www.khronos.org/opencl/
.. _CUDA: https://developer.nvidia.com/cuda-toolkit

Consecutive operations that share some of the vectors may be combined with
``amgcl::backend::fuse()``:

.. code-block:: cpp

    namespace fused = amgcl::backend::fused;

    // r = f - A x, e2 = (r, r)
    backend::fuse(
        fused::residual(f, A, x, r),
        fused::dot(e2, r, r));

The builtin backend processes the vectors in small blocks here, so that ``r``
is loaded from the main memory once. The result is the same as with the
separate calls (up to rounding when the compiler generates FMA instructions). The
rest of the backends apply the operations one after
another. A vector multiplied by a matrix should not be changed by the
operations in the same call. The iterative solvers and the Chebyshev smoother
use this internally.

The backends currenly supported by AMGCL are listed below.

OpenMP (builtin) backend
------------------------


.. cpp:class:: template <class ValueType> \
                amgcl::backend::builtin

    Include ``<amgcl/backend/builtin.hpp>``.

    This is the bultin backend that does not have any external dependencies and
    uses OpenMP_-parallelization for its primitives. As with any backend in
    AMGCL, it is defined with a :doc:`value type <value_types>` template
    parameter, which specifies the type of the system matrix elements. The
    backend is also used internally by AMGCL during construction phase, and so
    moving the constructed datatypes (matrices and vectors) to the backend has
    no overhead.  The backend has no parameters (the ``params`` subtype is an
    empty struct).

    .. cpp:class:: params

OpenMP (builtin) hybrid backend
-------------------------------


.. cpp:class:: template <class ScalarType, class BlockType> \
                amgcl::backend::builtin_hybrid

    Include ``<amgcl/backend/builtin_hybrid.hpp>``.

    The hybrid builtin backend uses the scalar value type to build the
    hierarchy in the same way the builtin backend does. But before the
    constructed matrices are moved to the backend, they are converted to the
    block-wise format in order to improve the solution performance. This is
    especially helpful when a set of near null-space vectors is provided to the
    AMG preconditioner. In this case it is impossible to use block value type
    during the preconditioner construction, but the matrices still have
    block-wise structure.

    See :doc:`Using near null-space vectors </tutorial/Nullspace>` and issue
    `#215 <https://github.com/ddemidov/amgcl/issues/215>`_ for more details.


    Similar to the builtin backend, the hybrid builtin backend has no
    parameters.

    .. cpp:class:: params

OpenMP (builtin) backend with SELL matrices
-------------------------------------------

.. cpp:class:: template <class ValueType> \
                amgcl::backend::builtin_sell

    Include ``<amgcl/backend/builtin_sell.hpp>``.

    The hierarchy is built in the same way as with the builtin backend, but the
    matrices are then copied to the sliced ELLPACK (SELL) format. Each group of
    16 (single precision) or 8 (double precision) consecutive rows is stored
    column-wise, so that several rows are multiplied at once with the vector
    instructions. The column numbers take 16 bits each, plus 32 bits for each
    group of 16 (8) nonzeros, or 32 bits where that is not possible. Where the
    column numbers of consecutive rows only differ by one, as with regular
    meshes, only the 32 bits for each group are stored, and the vector is loaded
    and not gathered, see ``examples/sell_diagonals.md``. The results
    are the same as with the builtin backend, up to rounding. This only affects
    the solution phase, and is most useful with the relaxations based on the
    matrix-vector product, such as SPAI-0, damped Jacobi, or Chebyshev. The
    triangular solves of the incomplete LU smoothers are not changed.

    The backend uses AVX-512 or AVX2 when those are supported by the processor.
    With GCC and Clang this is found at run time, and no special compiler
    options are required. With MSVC the instruction set is chosen with the
    ``/arch`` option. A portable version, which has about the same speed as the
    builtin backend, is used in all other cases. Scalar matrices and those with
    values of the ``amgcl::static_matrix`` type are vectorized.

    The vectors are shared with the builtin backend, and the two backends may
    be combined. For example, with a single precision preconditioner:

    .. code-block:: cpp

        typedef amgcl::backend::builtin_sell<double> SBackend;
        typedef amgcl::backend::builtin_sell<float>  PBackend;

        typedef amgcl::make_solver<
            amgcl::amg<
                PBackend,
                amgcl::coarsening::smoothed_aggregation,
                amgcl::relaxation::spai0
                >,
            amgcl::solver::cg<SBackend>
            > Solver;

        Solver solve(A, prm);

        // Double precision matrix for the iterative solver:
        amgcl::backend::sell<double> A_d(A);
        solve(A_d, f, x);

    As opposed to the builtin backend, the matrices are copied, so
    ``precond.allow_rebuild`` has to be set in order to use ``rebuild()``. The
    number of columns (times the block size) of the local matrix should be less
    than :math:`2^{31}`.

    The backend has no parameters.

    .. cpp:class:: params

.. cpp:class:: template <class ValueType> \
                amgcl::backend::builtin_sell_bf16

    Include ``<amgcl/backend/builtin_sell.hpp>``.

    Same as ``amgcl::backend::builtin_sell``, but the elements of the matrices
    are rounded to the ``bfloat16`` format: the 16 higher bits of a single
    precision number, with 8 significant bits. The range is the same as with the
    single precision, so the matrices do not need any scaling. The vectors have
    the usual precision.

    This backend is only suitable for a preconditioner. The matrices take about
    two thirds of the memory needed for the single precision ones, and the number
    of iterations may grow slightly. The system matrix stored by the
    preconditioner is rounded as well, so the iterative solver has to be given
    the exact one.
    ``solve(f, x)`` does not compile in this case:

    .. code-block:: cpp

        typedef amgcl::backend::builtin_sell<double>     SBackend;
        typedef amgcl::backend::builtin_sell_bf16<float> PBackend;

        // Solver is defined as above.
        Solver solve(A, prm);

        amgcl::backend::sell<double> A_d(A);
        solve(A_d, f, x);

NVIDIA CUDA backend
-------------------

.. cpp:class:: template <class ValueType, class DirectSolver = amgcl::solver::cuda_skyline_lu<ValueType>, class Col = int, class Ptr = Col> \
                amgcl::backend::cuda

   Include ``<amgcl/backend/cuda.hpp>``.

   The backend uses the NVIDIA CUDA_ technology for the parallelization of its
   primitives. It depends on the Thrust_ and cuSPARSE_ libraries. The code
   using the backend has to be compiled with NVIDIA's nvcc_ compiler. The user
   needs to initialize the cuSPARSE_ library with a call to the
   `cusparseCreate()` function and pass the returned handle to AMGCL in the
   backend parameters.

   The value type is either a scalar (``float`` or ``double``), or a square
   ``amgcl::static_matrix``. The vectors are always stored as
   ``thrust::device_vector`` of scalars. Scalar matrix-vector products are
   performed by cuSPARSE_. Products with block-valued matrices, and those where
   the matrix and the vectors have different precision, use the kernels provided
   by the backend, so a single precision preconditioner may be combined with a
   double precision solver.

   ``Col`` and ``Ptr`` are the types of the column indices and of the row
   pointers. The default 32bit types are the most efficient. ``Ptr`` should be
   set to a 64bit type when a matrix has more than :math:`2^{31}-1` nonzeros.

   The coarsest level is solved on the CPU by default. Setting ``DirectSolver``
   to ``amgcl::solver::cudss<ValueType>`` (include ``<amgcl/solver/cudss.hpp>``)
   keeps the solution on the GPU with the help of the cuDSS_ library.

   .. cpp:class:: params

      The backend parameters

      .. cpp:member:: cusparseHandle_t cusparse_handle         

         cuSPARSE_ handle created with the `cusparseCreate()`_ function.

.. _Thrust: https://docs.nvidia.com/cuda/thrust/index.html
.. _cuSPARSE: https://docs.nvidia.com/cuda/cusparse/index.html
.. _cuDSS: https://docs.nvidia.com/cudss/index.html
.. _nvcc: https://docs.nvidia.com/cuda/cuda-compiler-driver-nvcc/index.html
.. _cusparseCreate(): https://docs.nvidia.com/cuda/cusparse/index.html#cusparseCreate

AMD HIP backend
---------------

.. cpp:class:: template <class ValueType, class DirectSolver = amgcl::solver::hip_skyline_lu<ValueType>, class Col = int, class Ptr = Col> \
                amgcl::backend::hip

   Include ``<amgcl/backend/hip.hpp>``.

   The backend uses the AMD ROCm_/HIP_ technology for the parallelization of its
   primitives on AMD GPUs. It depends on the rocThrust_ and hipSPARSE_ libraries
   (the HIP analogues of Thrust and cuSPARSE), and the code using the backend has
   to be compiled with AMD's hipcc_ compiler. The user needs to initialize the
   hipSPARSE_ library with a call to the `hipsparseCreate()` function and pass the
   returned handle to AMGCL in the backend parameters.

   .. cpp:class:: params

      The backend parameters

      .. cpp:member:: hipsparseHandle_t hipsparse_handle

         hipSPARSE_ handle created with the `hipsparseCreate()` function.

.. _ROCm: https://rocm.docs.amd.com/
.. _HIP: https://rocm.docs.amd.com/projects/HIP/
.. _rocThrust: https://rocm.docs.amd.com/projects/rocThrust/
.. _hipSPARSE: https://rocm.docs.amd.com/projects/hipSPARSE/
.. _hipcc: https://rocm.docs.amd.com/projects/HIPCC/

AMG setup on the GPU
--------------------

.. cpp:class:: template <class Backend> amgcl::backend::device_setup

   Include ``<amgcl/backend/device_setup.hpp>`` after the header of the backend.

   By default, the AMG hierarchy is constructed on the CPU and is then moved to
   the GPU. This adapter for the :cpp:class:`amgcl::backend::cuda` and
   :cpp:class:`amgcl::backend::hip` backends constructs the hierarchy in the GPU
   memory instead. The adapter should be used as the backend of the
   preconditioner. The iterative solver uses the original backend:

   .. code-block:: cpp

      #include <amgcl/backend/cuda.hpp>
      #include <amgcl/backend/device_setup.hpp>

      typedef amgcl::backend::cuda<double> Backend;
      typedef amgcl::make_solver<
          amgcl::amg<
              amgcl::backend::device_setup<Backend>,
              amgcl::coarsening::smoothed_aggregation,
              amgcl::relaxation::spai0
              >,
          amgcl::solver::cg<Backend>
          > Solver;

   The scalar and block value types, mixed precision, and the runtime interface
   are supported. The following components have GPU implementations:

   =============================  ==============================================
   Component                      Implementation
   =============================  ==============================================
   Aggregates                     On the GPU, unless ``aggr.block_size`` is
                                  greater than one, or near nullspace vectors are
                                  provided
   ``smoothed_aggregation``       On the GPU
   ``aggregation``                On the GPU
   Other coarsenings              The transfer operators are constructed on the
                                  CPU
   Galerkin operator              On the GPU for all coarsenings
   ``spai0``, ``damped_jacobi``,  On the GPU
   ``chebyshev``
   Other relaxations              On the CPU
   Direct solver                  See ``DirectSolver`` parameter of the backend
   =============================  ==============================================

   The components that are not available on the GPU are transparently
   constructed on the CPU, which involves moving the matrices between the CPU
   and the GPU.

   The greedy aggregation algorithm used on the CPU is sequential. The GPU
   version builds the aggregates around the nodes of a distance-2 maximal
   independent set [BeDO12]_. The number of iterations and the operator
   complexity are about the same as those of the CPU version when the unknowns
   are numbered in an arbitrary order. The CPU version may need
   fewer iterations on structured grids with the lexicographical numbering,
   especially for anisotropic problems.

   The matrix may be provided in any format supported by AMGCL, in which case it
   is copied to the GPU. If the matrix has been assembled on the GPU already, a
   shared pointer to ``amgcl::backend::device_csr<double>`` may be used to avoid
   the copy. The columns should be sorted within each of the rows, and the
   matrix should not be modified while the solver is in use:

   .. code-block:: cpp

      thrust::device_vector<int>    ptr, col;
      thrust::device_vector<double> val;

      auto A = std::make_shared<amgcl::backend::device_csr<double>>(
          n, n, val.size(), ptr.begin(), col.begin(), val.begin());

      Solver solve(A, prm, bprm);

   The hierarchy may be quickly updated for a new matrix with
   ``solve.precond().rebuild(A, bprm)``. The transfer operators and the sparsity
   patterns are reused in this case. The matrices are not duplicated for this
   purpose, so that ``precond.allow_rebuild`` is enabled by default.

   The adapter requires CUDA 11 or later. It is not supported by the distributed
   (MPI) solvers.

.. [BeDO12] Bell, Nathan, Steven Dalton, and Luke N. Olson. "Exposing
   fine-grained parallelism in algebraic multigrid methods." SIAM Journal on
   Scientific Computing 34.4 (2012): C123-C152.

VexCL backend
-------------

.. cpp:class:: template <class ValueType> \
                amgcl::backend::vexcl

   Include ``<amgcl/backend/vexcl.hpp>``.

   The backend uses the VexCL_ library for the implementation of its
   primitives. VexCL_ provides OpenMP, OpenCL, or CUDA parallelization,
   selected at compile time with a preprocessor definition. The user has to
   initialize the VexCL_ context and pass it to AMGCL via the backend
   parameter.

   .. cpp:class:: params

      The backend parameters

      .. cpp:member:: std::vector<vex::backend::command_queue> q

         VexCL command queues identifying the compute devices in the compute
         context.

      .. cpp:member:: bool fast_matrix_setup = true

         Transform the CSR matrices into the internal VexCL format on the
         GPU. This is faster, but temporarily requires more memory on the GPU.

.. _VexCL: https://github.com/ddemidov/vexcl

VexCL hybrid backend
--------------------

.. cpp:class:: template <class ScalarType, class BlockType> \
                amgcl::backend::vexcl_hybrid

   Include ``<amgcl/backend/vexcl.hpp>``.

   The hybrid VexCL backend, similar to the hybrid OpenMP backend, uses scalar
   value type during the method setup, and converts the constructed matrices to
   block-wise format before moving them to the backend.

   .. cpp:class:: params

      The backend parameters

      .. cpp:member:: std::vector<vex::backend::command_queue> q

         VexCL command queues identifying the compute devices in the compute
         context.

      .. cpp:member:: bool fast_matrix_setup = true

         Transform the CSR matrices into the internal VexCL format on the
         GPU. This is faster, but temporarily requires more memory on the GPU.

ViennaCL backend
----------------

.. cpp:class:: template <class Matrix> \
                amgcl::backend::viennacl

   Include ``<amgcl/backend/viennacl.hpp>``.

   The backend uses the ViennaCL_ library for the implementation of its
   primitives. ViennaCL_ is a free open-source linear algebra library for
   computations on many-core architectures (GPUs, MIC) and multi-core CPUs. The
   library is written in C++ and supports CUDA, OpenCL, and OpenMP (including
   switches at runtime). The template parameter for the backend specifies
   ViennaCL_ matrix class to use.  Possible choices are
   ``viannacl::compressed_matrix<T>``, ``viennacl::ell_matrix<T>``, and
   ``viennacl::hyb_matrix<T>``. The backend has no runtime parameters.

   .. cpp:class:: params

      The backend parameters

.. _ViennaCL: http://viennacl.sourceforge.net/

Eigen backend
-------------

.. cpp:class:: template <class ValueType> \
                amgcl::backend::eigen

   Include ``<amgcl/backend/eigen.hpp>``.

   The backend uses Eigen_ library datatypes for implementation of its
   primitives. It could be useful in case the user already works with the
   Eigen_ library, for example, to assemble the linear system to be solved with
   AMGCL. AMGCL also provides an Eigen :doc:`matrix adapter <adapters>`, so
   that Eigen matrices may be transparently used with AMGCL solvers.

   .. cpp:class:: params

      The backend parameters

.. _Eigen: http://eigen.tuxfamily.org

Blaze backend
-------------

.. cpp:class:: template <class ValueType> \
                amgcl::backend::blaze

   Include ``<amgcl/backend/blaze.hpp>``.

   The backend uses Blaze_ library datatypes for implementation of its
   primitives. It could be useful in case the user already works with the
   Blaze_ library, for example, to assemble the linear system to be solved with
   AMGCL.

   .. cpp:class:: params

      The backend parameters

.. _Blaze: https://bitbucket.org/blaze-lib/blaze
