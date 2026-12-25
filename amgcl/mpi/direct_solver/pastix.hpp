#ifndef AMGCL_MPI_DIRECT_SOLVER_PASTIX_HPP
#define AMGCL_MPI_DIRECT_SOLVER_PASTIX_HPP

/*
The MIT License

Copyright (c) 2012-2022 Denis Demidov <dennis.demidov@gmail.com>

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
*/

/**
\file   amgcl/mpi/direct_solver/pastix.hpp
\author Denis Demidov <dennis.demidov@gmail.com>
\brief  Wrapper for PaStiX distributed sparse solver.

Both PaStiX 5 and PaStiX 6 (6.3 or newer) are supported.
See https://gitlab.inria.fr/solverstack/pastix
*/

// PaStiX 6 keeps most of its headers in a subfolder.
#ifndef AMGCL_PASTIX_VERSION
#  if defined(__has_include)
#    if __has_include(<pastix/config.h>)
#      define AMGCL_PASTIX_VERSION 6
#    endif
#  endif
#  ifndef AMGCL_PASTIX_VERSION
#    define AMGCL_PASTIX_VERSION 5
#  endif
#endif

#ifdef _OPENMP
#  include <omp.h>
#endif

#include <algorithm>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include <amgcl/util.hpp>
#include <amgcl/backend/builtin.hpp>
#include <amgcl/mpi/util.hpp>
#include <amgcl/mpi/direct_solver/solver_base.hpp>

#if AMGCL_PASTIX_VERSION >= 6
#  include <pastix.h>
#  include <spm.h>
#  if SPM_VERSION_MAJOR < 1 || (SPM_VERSION_MAJOR == 1 && SPM_VERSION_MINOR < 2)
#    error PaStiX 6.3 or newer is required!
#  endif
#else
extern "C" {
#include <pastix.h>
}
#endif

namespace amgcl {
namespace mpi {
namespace direct {

/// Provides distributed direct solver interface for pastix solver.
/**
 * The matrix is solved on a single process when Distrib is false. Otherwise it
 * is distributed so that each process gets about max_rows_per_process rows.
 * The latter needs PaStiX 6 to be built with MPI support (PASTIX_WITH_MPI).
 * Without it, the matrix is always solved on a single process. The distributed
 * solver only uses several threads per process when MPI is initialized with
 * MPI_THREAD_MULTIPLE (see mpi::init_thread).
 *
 * PaStiX 5 only works with matrices with a symmetric sparsity pattern.
 *
 * \sa https://gitlab.inria.fr/solverstack/pastix, \cite Henon2002
 */
template <typename value_type, bool Distrib=false>
class pastix : public solver_base< value_type, pastix<value_type, Distrib> > {
    public:
        static_assert(
                 std::is_same<value_type, float >::value ||
                 std::is_same<value_type, double>::value,
                 "Unsupported value type for pastix solver"
                );

        typedef backend::crs<value_type> build_matrix;

        struct params {
            int max_rows_per_process;

            params()
                : max_rows_per_process(50000)
            {}

#ifndef AMGCL_NO_BOOST
            params(const boost::property_tree::ptree &p)
                : AMGCL_PARAMS_IMPORT_VALUE(p, max_rows_per_process)
            {
                check_params(p, {"max_rows_per_process"});
            }

            void get(boost::property_tree::ptree &p, const std::string &path) const {
                AMGCL_PARAMS_EXPORT_VALUE(p, path, max_rows_per_process);
            }
#endif
        };

        /// Constructor.
        template <class Matrix>
        pastix(communicator comm, const Matrix &A,
                const params &prm = params()) : prm(prm), pastix_data(0)
        {
            static_cast<Base*>(this)->init(comm, A);
        }

        static size_t coarse_enough() {
            return 10000;
        }

        int comm_size(int n) const {
#if AMGCL_PASTIX_VERSION >= 6 && !defined(PASTIX_WITH_MPI)
            // The library is not able to use more than one process.
            (void)n;
            return 1;
#else
            return Distrib ? (n + prm.max_rows_per_process - 1) / prm.max_rows_per_process : 1;
#endif
        }

#if AMGCL_PASTIX_VERSION >= 6
        pastix(const pastix&) = delete;
        pastix& operator=(const pastix&) = delete;

        void init(communicator C, const build_matrix &A) {
#ifdef PASTIX_WITH_MPI
            MPI_Comm comm = C;
#else
            const int comm = 0;
#endif
            // Initialize parameters with default values:
            pastixInitParam(iparm, dparm);

#ifdef NDEBUG
            iparm[IPARM_VERBOSE        ] = PastixVerboseNot;
#else
            iparm[IPARM_VERBOSE        ] = PastixVerboseYes;
#endif
            iparm[IPARM_FACTORIZATION  ] = PastixFactLU;
            // The matrix in the CSR format is its transpose in the CSC format:
            iparm[IPARM_TRANSPOSE_SOLVE] = PastixTrans;
            iparm[IPARM_THREAD_NBR     ] = num_threads(C);
            // The multithreaded version of Scotch binds the calling thread to a
            // core, which slows down everything that runs after the setup.
            iparm[IPARM_SCOTCH_MT      ] = 0;

            // By default, the threads of each process are bound to the same first
            // cores of the node. Leave the placement to MPI and OpenMP instead.
            std::vector<int> unbound(iparm[IPARM_THREAD_NBR], -1);
            pastixInitWithAffinity(&pastix_data, comm, iparm, dparm, unbound.data());

            nrows = A.nrows;

            spmInitDist(&spm, comm);

            spm.mtxtype    = SpmGeneral;
            spm.flttype    = std::is_same<value_type, float>::value ? SpmFloat : SpmDouble;
            spm.fmttype    = SpmCSC;
            spm.baseval    = 0;
            spm.n          = A.nrows;
            spm.nnz        = A.nnz;
            spm.dof        = 1;
            spm.replicated = C.size == 1;

            spmUpdateComputedFields(&spm);
            spmAlloc(&spm);

            std::copy(A.ptr, A.ptr + A.nrows + 1, spm.colptr);
            std::copy(A.col, A.col + A.nnz, spm.rowptr);
            std::copy(A.val, A.val + A.nnz, static_cast<value_type*>(spm.values));

            if (C.size > 1) {
                std::vector<int> domain = C.exclusive_sum(nrows);
                for(int i = 0; i < nrows; ++i)
                    spm.loc2glob[i] = domain[C.rank] + i;
            }

            // PaStiX needs sorted columns and a symmetric pattern:
            spmatrix_t fixed;
            if (spmCheckAndCorrect(&spm, &fixed)) {
                spmExit(&spm);
                spm = fixed;
            }

            check(pastix_task_analyze(pastix_data, &spm), "analysis");
            check(pastix_task_numfact(pastix_data, &spm), "factorization");

            // PaStiX refers to the distribution of the matrix during the
            // solution, but has its own copy of the values.
            std::free(spm.values);
            spm.values = NULL;
        }

        /// Cleans up internal PaStiX data.
        ~pastix() {
            if (pastix_data) {
                pastixFinalize(&pastix_data);
                spmExit(&spm);
            }
        }

        /// Solves the problem for the given right-hand side.
        /**
         * \param rhs The right-hand side.
         * \param x   The solution.
         */
        template <class Vec1, class Vec2>
        void solve(const Vec1 &rhs, Vec2 &x) const {
            for(int i = 0; i < nrows; ++i) x[i] = rhs[i];
            check(pastix_task_solve(pastix_data, nrows, 1, &x[0], nrows), "solution");
        }
    private:
        typedef solver_base< value_type, pastix<value_type, Distrib> > Base;
        params prm;

        int nrows;

        // Pastix internal data.
        mutable pastix_data_t *pastix_data;

        // Pastix parameters
        pastix_int_t iparm[IPARM_SIZE];
        double       dparm[DPARM_SIZE];

        // The (transposed) matrix
        spmatrix_t spm;

        static int num_threads(communicator comm) {
#ifdef _OPENMP
            if (comm.size > 1) {
                // The threads of a distributed solver exchange messages.
                int provided;
                MPI_Query_thread(&provided);
                if (provided < MPI_THREAD_MULTIPLE) return 1;
            }
            return omp_get_max_threads();
#else
            (void)comm;
            return 1;
#endif
        }

        static void check(int rc, const char *stage) {
            if (rc != PASTIX_SUCCESS)
                throw std::runtime_error(std::string("PaStiX error during ")
                        + stage + ": " + std::to_string(rc));
        }
#else
        void init(communicator C, const build_matrix &A) {
            comm = C;
            nrows = A.nrows;
            ptr.assign(A.ptr, A.ptr + A.nrows + 1);
            col.assign(A.col, A.col + A.nnz);
            val.assign(A.val, A.val + A.nnz);

            row.resize(nrows);
            perm.resize(nrows);

            if (!Distrib) inv_perm.resize(nrows);

            std::vector<int> domain = comm.exclusive_sum(nrows);

            // PaStiX needs 1-based matrices:
            for(pastix_int_t &p : ptr) ++p;
            for(pastix_int_t &c : col) ++c;

            for(int i = 0, j = domain[comm.rank]; i < nrows; ++i)
                row[i] = ++j;

            // Initialize parameters with default values:
            iparm[IPARM_MODIFY_PARAMETER] = API_NO;
            call_pastix(API_TASK_INIT, API_TASK_INIT);

            // Factorize the matrix.
#ifdef NDEBUG
            iparm[IPARM_VERBOSE        ] = API_VERBOSE_NOT;
#else
            iparm[IPARM_VERBOSE        ] = API_VERBOSE_YES;
#endif
            iparm[IPARM_RHS_MAKING     ] = API_RHS_B;
            iparm[IPARM_SYM            ] = API_SYM_NO;
            iparm[IPARM_FACTORIZATION  ] = API_FACT_LU;
            iparm[IPARM_TRANSPOSE_SOLVE] = API_YES;
#ifdef _OPENMP
            iparm[IPARM_THREAD_NBR]      = omp_get_max_threads();
#endif
            call_pastix(API_TASK_ORDERING, API_TASK_NUMFACT);
        }

        /// Cleans up internal PaStiX data.
        ~pastix() {
            if(pastix_data) call_pastix(API_TASK_CLEAN, API_TASK_CLEAN);
        }

        /// Solves the problem for the given right-hand side.
        /**
         * \param rhs The right-hand side.
         * \param x   The solution.
         */
        template <class Vec1, class Vec2>
        void solve(const Vec1 &rhs, Vec2 &x) const {
            for(int i = 0; i < nrows; ++i) x[i] = rhs[i];
            call_pastix(API_TASK_SOLVE, API_TASK_SOLVE, &x[0]);
        }
    private:
        typedef solver_base< value_type, pastix<value_type, Distrib> > Base;
        params prm;
        amgcl::mpi::communicator comm;

        int nrows;

        // Pastix internal data.
        mutable pastix_data_t *pastix_data;

        // Pastix parameters
        mutable pastix_int_t   iparm[IPARM_SIZE];
        mutable double         dparm[DPARM_SIZE];

        std::vector<pastix_int_t> ptr;
        std::vector<pastix_int_t> col;
        std::vector<value_type>   val;

        // Local to global mapping
        std::vector<pastix_int_t> row;

        // Permutation array
        std::vector<pastix_int_t> perm;
        std::vector<pastix_int_t> inv_perm;

        void call_pastix(int beg, int end, value_type *x = NULL) const {
            iparm[IPARM_START_TASK] = beg;
            iparm[IPARM_END_TASK  ] = end;

            call_pastix(x);
        }

        void call_pastix(double *x) const {
            if (Distrib) {
                d_dpastix(&pastix_data, comm, nrows,
                        const_cast<pastix_int_t*>(&ptr[0]),
                        const_cast<pastix_int_t*>(&col[0]),
                        const_cast<double*      >(&val[0]),
                        const_cast<pastix_int_t*>(&row[0]),
                        const_cast<pastix_int_t*>(&perm[0]),
                        NULL, x, 1, iparm, dparm
                        );
            } else {
                d_pastix(&pastix_data, comm, nrows,
                        const_cast<pastix_int_t*>(&ptr[0]),
                        const_cast<pastix_int_t*>(&col[0]),
                        const_cast<double*      >(&val[0]),
                        const_cast<pastix_int_t*>(&perm[0]),
                        const_cast<pastix_int_t*>(&inv_perm[0]),
                        x, 1, iparm, dparm
                        );
            }
        }

        void call_pastix(float *x) const {
            if (Distrib) {
                s_dpastix(&pastix_data, comm, nrows,
                        const_cast<pastix_int_t*>(&ptr[0]),
                        const_cast<pastix_int_t*>(&col[0]),
                        const_cast<float*       >(&val[0]),
                        const_cast<pastix_int_t*>(&row[0]),
                        const_cast<pastix_int_t*>(&perm[0]),
                        NULL, x, 1, iparm, dparm
                        );
            } else {
                s_pastix(&pastix_data, comm, nrows,
                        const_cast<pastix_int_t*>(&ptr[0]),
                        const_cast<pastix_int_t*>(&col[0]),
                        const_cast<float*       >(&val[0]),
                        const_cast<pastix_int_t*>(&perm[0]),
                        const_cast<pastix_int_t*>(&inv_perm[0]),
                        x, 1, iparm, dparm
                        );
            }
        }
#endif
};

} // namespace direct
} // namespace mpi
} // namespace amgcl


#endif
