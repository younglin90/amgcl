#ifndef AMGCL_SOLVER_CUDSS_HPP
#define AMGCL_SOLVER_CUDSS_HPP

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
 * \file   amgcl/solver/cudss.hpp
 * \brief  Wrapper for the NVIDIA cuDSS sparse direct solver.
 */

#include <memory>
#include <type_traits>
#include <vector>

#include <amgcl/backend/cuda.hpp>
#include <amgcl/value_type/interface.hpp>
#include <amgcl/util.hpp>

#include <cudss.h>

namespace amgcl {
namespace solver {

namespace detail {

inline void cudss_check(cudssStatus_t rc, const char *file, int line) {
    if (rc != CUDSS_STATUS_SUCCESS) {
        std::ostringstream msg;
        msg << "cuDSS error " << rc << " at \"" << file << ":" << line;
        precondition(false, msg.str());
    }
}

#define AMGCL_CALL_CUDSS(rc)                                                   \
    amgcl::solver::detail::cudss_check(rc, __FILE__, __LINE__)

} // namespace detail

/// Direct solver for the CUDA backend that keeps the coarse solution on the GPU.
/**
 * Factorizes the matrix and solves the triangular systems with cuDSS, so the
 * coarse level does not need the host-device transfers of cuda_skyline_lu.
 * Block-valued matrices are expanded to the scalar format.
 *
 * Should be used as the DirectSolver parameter of the CUDA backend:
 * \code
 * typedef amgcl::backend::cuda<double, amgcl::solver::cudss<double>> Backend;
 * \endcode
 *
 * The program should be linked with the cuDSS library.
 */
template <typename ValueType>
class cudss {
    public:
        typedef ValueType value_type;
        typedef typename math::scalar_of<value_type>::type scalar_type;

        static_assert(
                std::is_same<scalar_type, float>::value ||
                std::is_same<scalar_type, double>::value,
                "Unsupported value type for cuDSS"
                );

        static size_t coarse_enough() {
            return 3000 / math::static_rows<value_type>::value;
        }

        template <class Matrix, class Params>
        cudss(std::shared_ptr<Matrix> A, const Params&)
            : n(backend::rows(*A) * B)
        {
            copy_matrix(*A);

            rhs.resize(n);
            sol.resize(n);

            AMGCL_CALL_CUDSS( cudssCreate(&s.handle) );
            AMGCL_CALL_CUDSS( cudssConfigCreate(&s.config) );
            AMGCL_CALL_CUDSS( cudssDataCreate(s.handle, &s.data) );

            const cudaDataType_t type = backend::detail::cuda_datatype<scalar_type>();

            AMGCL_CALL_CUDSS(
                    cudssMatrixCreateCsr(
                        &s.A, n, n, val.size(),
                        backend::detail::raw_data(ptr), NULL,
                        backend::detail::raw_data(col),
                        backend::detail::raw_data(val),
                        CUDA_R_32I, CUDA_R_32I, type,
                        CUDSS_MTYPE_GENERAL, CUDSS_MVIEW_FULL, CUDSS_BASE_ZERO
                        )
                    );

            AMGCL_CALL_CUDSS(
                    cudssMatrixCreateDn(
                        &s.b, n, 1, n, backend::detail::raw_data(rhs),
                        type, CUDSS_LAYOUT_COL_MAJOR
                        )
                    );

            AMGCL_CALL_CUDSS(
                    cudssMatrixCreateDn(
                        &s.x, n, 1, n, backend::detail::raw_data(sol),
                        type, CUDSS_LAYOUT_COL_MAJOR
                        )
                    );

            execute(CUDSS_PHASE_ANALYSIS);
            execute(CUDSS_PHASE_FACTORIZATION);

            // Also waits for the factorization to complete.
            int info = 0;
            size_t written = 0;
            AMGCL_CALL_CUDSS(
                    cudssDataGet(s.handle, s.data, CUDSS_DATA_INFO, &info, sizeof(info), &written)
                    );
            precondition(info == 0, "cuDSS factorization failed (singular coarse matrix?)");
        }

        template <class Vec1, class Vec2>
        void operator()(const Vec1 &f, Vec2 &x) const {
            backend::copy(f, rhs);
            execute(CUDSS_PHASE_SOLVE);
            backend::copy(sol, x);
        }

        /// Does not include the factors, which are owned by cuDSS.
        size_t bytes() const {
            return
                backend::bytes(ptr) +
                backend::bytes(col) +
                backend::bytes(val) +
                backend::bytes(rhs) +
                backend::bytes(sol);
        }

    private:
        static const int B = math::static_rows<value_type>::value;

        // Owns the cuDSS objects. Those created before an exception in the
        // constructor of the solver are released as well.
        struct state {
            cudssHandle_t handle = NULL;
            cudssConfig_t config = NULL;
            cudssData_t   data   = NULL;
            cudssMatrix_t A = NULL, b = NULL, x = NULL;

            state() {}
            state(const state&) = delete;
            state& operator=(const state&) = delete;

            ~state() {
                if (A) cudssMatrixDestroy(A);
                if (b) cudssMatrixDestroy(b);
                if (x) cudssMatrixDestroy(x);
                if (data)   cudssDataDestroy(handle, data);
                if (config) cudssConfigDestroy(config);
                if (handle) cudssDestroy(handle);
            }
        };

        size_t n;

        // The buffers should outlive the cuDSS objects, so are declared first.
        thrust::device_vector<int> ptr, col;
        thrust::device_vector<scalar_type> val;
        mutable thrust::device_vector<scalar_type> rhs, sol;

        state s;

        void execute(int phase) const {
            AMGCL_CALL_CUDSS(
                    cudssExecute(s.handle, phase, s.config, s.data, s.A, s.x, s.b)
                    );
        }

        template <class Matrix>
        void copy_matrix(const Matrix &A) {
            const size_t nb  = backend::rows(A);
            const size_t nnz = backend::nonzeros(A) * B * B;

            backend::detail::check_index_range<int, int>(n, nnz);

            std::vector<int> p, c;
            std::vector<scalar_type> v;

            p.reserve(n + 1);
            c.reserve(nnz);
            v.reserve(nnz);

            p.push_back(0);
            for(size_t i = 0; i < nb; ++i) {
                for(int k = 0; k < B; ++k) {
                    for(auto a = backend::row_begin(A, i); a; ++a) {
                        const value_type block = a.value();
                        const scalar_type *q = reinterpret_cast<const scalar_type*>(&block);

                        for(int l = 0; l < B; ++l) {
                            c.push_back(static_cast<int>(a.col()) * B + l);
                            v.push_back(q[k * B + l]);
                        }
                    }
                    p.push_back(static_cast<int>(c.size()));
                }
            }

            ptr.assign(p.begin(), p.end());
            col.assign(c.begin(), c.end());
            val.assign(v.begin(), v.end());
        }
};

} // namespace solver
} // namespace amgcl

#endif
