#ifndef AMGCL_RELAXATION_CUSPARSE_ILU0_HPP
#define AMGCL_RELAXATION_CUSPARSE_ILU0_HPP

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
 * \file   amgcl/relaxation/cusparse_ilu0.hpp
 * \author Denis Demidov <dennis.demidov@gmail.com>
 * \brief  Implementation of ILU0 smoother for CUDA backend.
 */

#include <type_traits>
#include <thrust/inner_product.h>
#include <random>
#include <vector>
#include <cmath>

#include <thrust/copy.h>
#include <thrust/device_vector.h>
#include <thrust/equal.h>
#include <cusparse_v2.h>

#include <amgcl/backend/cuda.hpp>

namespace amgcl {
namespace relaxation {

template <class Backend> struct ilu0;

namespace detail {

// The cuSPARSE factorization overwrites val. Use original coefficients
// for power iteration with a separate device input and output.
template<class T>
__global__ void ilu_power_product(int n, const int *p, const int *c,
        const T *a, const T *x, T *y, T scale) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    T sum = 0;
    for (int j=p[i]; j<p[i+1]; ++j) sum += a[j]*x[c[j]];
    y[i] = sum * scale;
}

// Works for scalar matrices with 32bit indices.
template <class Backend>
struct cusparse_ilu0 {
    typedef typename Backend::value_type value_type;
    typedef value_type real;

    struct params {
        /// Damping factor.
        float damping;
        // Positive cap enables SPD estimation. General matrices default to off.
        int damping_iters = 0;
        bool adaptive_damping = true;

        /// Keep the results of the analysis for the next matrix.
        /**
         * When the hierarchy is rebuilt for a matrix with the same sparsity
         * pattern, only the values of the factors are computed. This needs
         * more memory between the rebuilds, and has no effect before CUDA 12.1.
         */
        bool reuse_analysis = false;

        params() : damping(1) {}

#ifndef AMGCL_NO_BOOST
        params(const boost::property_tree::ptree &p)
            : AMGCL_PARAMS_IMPORT_VALUE(p, damping)
            , AMGCL_PARAMS_IMPORT_VALUE(p, damping_iters)
            , AMGCL_PARAMS_IMPORT_VALUE(p, adaptive_damping)
            , AMGCL_PARAMS_IMPORT_VALUE(p, reuse_analysis)
        {
            check_params(p, {"damping","damping_iters","adaptive_damping","reuse_analysis"});
        }

        void get(boost::property_tree::ptree &p, const std::string &path) const {
            AMGCL_PARAMS_EXPORT_VALUE(p, path, damping);
            AMGCL_PARAMS_EXPORT_VALUE(p, path, damping_iters);
            AMGCL_PARAMS_EXPORT_VALUE(p, path, adaptive_damping);
            AMGCL_PARAMS_EXPORT_VALUE(p, path, reuse_analysis);
        }
#endif
    } prm;
    int power_steps = 0;

    template<class T> static const T* start(const T *p) { return p; }
    template<class T> static auto start(const thrust::device_vector<T> &v) -> decltype(v.begin()) {
        return v.begin();
    }

    /// \copydoc amgcl::relaxation::damped_jacobi::damped_jacobi
    template <class Matrix>
    cusparse_ilu0( const Matrix &A, const params &prm, const typename Backend::params &bprm)
        : prm(prm), handle(bprm.cusparse_handle),
          n(backend::rows(A)), nnz(backend::nonzeros(A)),
          ptr(start(A.ptr), start(A.ptr) + n+1),
          col(start(A.col), start(A.col) + nnz),
          val(start(A.val), start(A.val) + nnz),
          y(n), initial_damping(prm.damping)
    {
        if (prm.reuse_analysis) pattern = host_pattern(A, 0);

        // LU decomposition
        {
            cusparseMatDescr_t descr;
            csrilu02Info_t info;

            AMGCL_CALL_CUDA( cusparseCreateMatDescr(&descr) );
            AMGCL_CALL_CUDA( cusparseSetMatIndexBase(descr, CUSPARSE_INDEX_BASE_ZERO) );
            AMGCL_CALL_CUDA( cusparseSetMatType(descr, CUSPARSE_MATRIX_TYPE_GENERAL) );

            AMGCL_CALL_CUDA( cusparseCreateCsrilu02Info(&info) );

            descr_M.reset(descr, backend::detail::cuda_deleter());
            info_M.reset(info, backend::detail::cuda_deleter());

            int buf_size;

            AMGCL_CALL_CUDA(
                    cusparseXcsrilu02_bufferSize(
                        handle, n, nnz, descr_M.get(),
                        thrust::raw_pointer_cast(&val[0]),
                        thrust::raw_pointer_cast(&ptr[0]),
                        thrust::raw_pointer_cast(&col[0]),
                        info_M.get(), &buf_size
                        )
                    );

            bufLU.resize(buf_size);

            // Analysis and incomplete factorization of the system matrix.
            int structural_zero;

            AMGCL_CALL_CUDA(
                    cusparseXcsrilu02_analysis(
                        handle,
                        n,
                        nnz,
                        descr_M.get(),
                        thrust::raw_pointer_cast(&val[0]),
                        thrust::raw_pointer_cast(&ptr[0]),
                        thrust::raw_pointer_cast(&col[0]),
                        info_M.get(),
                        CUSPARSE_SOLVE_POLICY_USE_LEVEL,
                        thrust::raw_pointer_cast(&bufLU[0])
                        )
                    );

            precondition(
                    CUSPARSE_STATUS_ZERO_PIVOT != cusparseXcsrilu02_zeroPivot(handle, info_M.get(), &structural_zero),
                    "Zero pivot in cuSPARSE ILU0"
                    );

            factorize();
        }

        if (!prm.reuse_analysis) {
            info_M.reset();
            descr_M.reset();
            thrust::device_vector<char>().swap(bufLU);
        }

        // Triangular solvers
#if CUDART_VERSION >= 11000
        const real alpha = 1;
        thrust::device_vector<value_type> t(n);

        descr_y.reset(
                backend::detail::cuda_vector_description(y),
                backend::detail::cuda_deleter()
                );

        std::shared_ptr<std::remove_pointer<cusparseDnVecDescr_t>::type> descr_t(
                backend::detail::cuda_vector_description(t),
                backend::detail::cuda_deleter()
                );

        cusparseFillMode_t fill_lower    = CUSPARSE_FILL_MODE_LOWER;
        cusparseFillMode_t fill_upper    = CUSPARSE_FILL_MODE_UPPER;
        cusparseDiagType_t diag_unit     = CUSPARSE_DIAG_TYPE_UNIT;
        cusparseDiagType_t diag_non_unit = CUSPARSE_DIAG_TYPE_NON_UNIT;

        // Triangular solver for L
        {
            descr_L.reset(
                    backend::detail::cuda_matrix_description(n, n, nnz, ptr, col, val),
                    backend::detail::cuda_deleter()
                    );

            AMGCL_CALL_CUDA(
                    cusparseSpMatSetAttribute(
                        descr_L.get(),
                        CUSPARSE_SPMAT_FILL_MODE,
                        &fill_lower,
                        sizeof(fill_lower)
                        )
                    );

            AMGCL_CALL_CUDA(
                    cusparseSpMatSetAttribute(
                        descr_L.get(),
                        CUSPARSE_SPMAT_DIAG_TYPE,
                        &diag_unit,
                        sizeof(diag_unit)
                        )
                    );


            size_t buf_size;

            cusparseSpSVDescr_t desc;
            AMGCL_CALL_CUDA( cusparseSpSV_createDescr(&desc) );
            descr_SL.reset(desc, backend::detail::cuda_deleter());

            AMGCL_CALL_CUDA(
                    cusparseSpSV_bufferSize(
                        handle,
                        CUSPARSE_OPERATION_NON_TRANSPOSE,
                        &alpha,
                        descr_L.get(),
                        descr_t.get(),
                        descr_y.get(),
                        backend::detail::cuda_datatype<real>(),
                        CUSPARSE_SPSV_ALG_DEFAULT,
                        descr_SL.get(),
                        &buf_size
                        )
                    );

            bufL.resize(buf_size);

            AMGCL_CALL_CUDA(
                    cusparseSpSV_analysis(
                        handle,
                        CUSPARSE_OPERATION_NON_TRANSPOSE,
                        &alpha,
                        descr_L.get(),
                        descr_t.get(),
                        descr_y.get(),
                        backend::detail::cuda_datatype<real>(),
                        CUSPARSE_SPSV_ALG_DEFAULT,
                        descr_SL.get(),
                        thrust::raw_pointer_cast(&bufL[0])
                        )
                    );
        }

        // Triangular solver for U
        {
            descr_U.reset(
                    backend::detail::cuda_matrix_description(n, n, nnz, ptr, col, val),
                    backend::detail::cuda_deleter()
                    );

            AMGCL_CALL_CUDA(
                    cusparseSpMatSetAttribute(
                        descr_U.get(),
                        CUSPARSE_SPMAT_FILL_MODE,
                        &fill_upper,
                        sizeof(fill_upper)
                        )
                    );

            AMGCL_CALL_CUDA(
                    cusparseSpMatSetAttribute(
                        descr_U.get(),
                        CUSPARSE_SPMAT_DIAG_TYPE,
                        &diag_non_unit,
                        sizeof(diag_non_unit)
                        )
                    );


            size_t buf_size;

            cusparseSpSVDescr_t desc;
            AMGCL_CALL_CUDA( cusparseSpSV_createDescr(&desc) );
            descr_SU.reset(desc, backend::detail::cuda_deleter());

            AMGCL_CALL_CUDA(
                    cusparseSpSV_bufferSize(
                        handle,
                        CUSPARSE_OPERATION_NON_TRANSPOSE,
                        &alpha,
                        descr_U.get(),
                        descr_y.get(),
                        descr_t.get(),
                        backend::detail::cuda_datatype<real>(),
                        CUSPARSE_SPSV_ALG_DEFAULT,
                        descr_SU.get(),
                        &buf_size
                        )
                    );

            bufU.resize(buf_size);

            AMGCL_CALL_CUDA(
                    cusparseSpSV_analysis(
                        handle,
                        CUSPARSE_OPERATION_NON_TRANSPOSE,
                        &alpha,
                        descr_U.get(),
                        descr_y.get(),
                        descr_t.get(),
                        backend::detail::cuda_datatype<real>(),
                        CUSPARSE_SPSV_ALG_DEFAULT,
                        descr_SU.get(),
                        thrust::raw_pointer_cast(&bufU[0])
                        )
                    );
        }
#else  // CUDART_VERSION >= 11000
        {
            cusparseMatDescr_t descr;

            AMGCL_CALL_CUDA( cusparseCreateMatDescr(&descr) );
            AMGCL_CALL_CUDA( cusparseSetMatIndexBase(descr, CUSPARSE_INDEX_BASE_ZERO) );
            AMGCL_CALL_CUDA( cusparseSetMatType(descr, CUSPARSE_MATRIX_TYPE_GENERAL) );
            AMGCL_CALL_CUDA( cusparseSetMatFillMode(descr, CUSPARSE_FILL_MODE_LOWER) );
            AMGCL_CALL_CUDA( cusparseSetMatDiagType(descr, CUSPARSE_DIAG_TYPE_UNIT) );

            descr_L.reset(descr, backend::detail::cuda_deleter());
        }
        {
            cusparseMatDescr_t descr;

            AMGCL_CALL_CUDA( cusparseCreateMatDescr(&descr) );
            AMGCL_CALL_CUDA( cusparseSetMatIndexBase(descr, CUSPARSE_INDEX_BASE_ZERO) );
            AMGCL_CALL_CUDA( cusparseSetMatType(descr, CUSPARSE_MATRIX_TYPE_GENERAL) );
            AMGCL_CALL_CUDA( cusparseSetMatFillMode(descr, CUSPARSE_FILL_MODE_UPPER) );
            AMGCL_CALL_CUDA( cusparseSetMatDiagType(descr, CUSPARSE_DIAG_TYPE_NON_UNIT) );

            descr_U.reset(descr, backend::detail::cuda_deleter());
        }

        // Create info structures.
        {
            csrsv2Info_t info;
            AMGCL_CALL_CUDA( cusparseCreateCsrsv2Info(&info) );
            info_L.reset(info, backend::detail::cuda_deleter());
        }
        {
            csrsv2Info_t info;
            AMGCL_CALL_CUDA( cusparseCreateCsrsv2Info(&info) );
            info_U.reset(info, backend::detail::cuda_deleter());
        }

        // Allocate scratch buffer.
        {
            int buf_size_L;
            int buf_size_U;

            AMGCL_CALL_CUDA(
                    cusparseXcsrsv2_bufferSize(
                        handle,
                        CUSPARSE_OPERATION_NON_TRANSPOSE,
                        n,
                        nnz,
                        descr_L.get(),
                        thrust::raw_pointer_cast(&val[0]),
                        thrust::raw_pointer_cast(&ptr[0]),
                        thrust::raw_pointer_cast(&col[0]),
                        info_L.get(), &buf_size_L
                        )
                    );
            AMGCL_CALL_CUDA(
                    cusparseXcsrsv2_bufferSize(
                        handle,
                        CUSPARSE_OPERATION_NON_TRANSPOSE,
                        n,
                        nnz,
                        descr_U.get(),
                        thrust::raw_pointer_cast(&val[0]),
                        thrust::raw_pointer_cast(&ptr[0]),
                        thrust::raw_pointer_cast(&col[0]),
                        info_U.get(), &buf_size_U
                        )
                    );

            buf.resize( std::max(buf_size_L, buf_size_U) );
        }

        AMGCL_CALL_CUDA(
                cusparseXcsrsv2_analysis(
                    handle,
                    CUSPARSE_OPERATION_NON_TRANSPOSE,
                    n,
                    nnz,
                    descr_L.get(),
                    thrust::raw_pointer_cast(&val[0]),
                    thrust::raw_pointer_cast(&ptr[0]),
                    thrust::raw_pointer_cast(&col[0]),
                    info_L.get(), CUSPARSE_SOLVE_POLICY_USE_LEVEL,
                    thrust::raw_pointer_cast(&buf[0])
                    )
                );

        AMGCL_CALL_CUDA(
                cusparseXcsrsv2_analysis(
                    handle,
                    CUSPARSE_OPERATION_NON_TRANSPOSE,
                    n,
                    nnz,
                    descr_U.get(),
                    thrust::raw_pointer_cast(&val[0]),
                    thrust::raw_pointer_cast(&ptr[0]),
                    thrust::raw_pointer_cast(&col[0]),
                    info_U.get(), CUSPARSE_SOLVE_POLICY_USE_LEVEL,
                    thrust::raw_pointer_cast(&buf[0])
                    )
                );
#endif // CUDART_VERSION >= 11000
        estimate_damping(A);
    }

    /// Computes the factors of a matrix with the same sparsity pattern.
    /**
     * Returns false, and does not change anything, if this is not possible. The
     * factorization should then be created from scratch.
     */
    template <class Matrix>
    bool update(const Matrix &A, const typename Backend::params &bprm) {
#if CUDART_VERSION >= 12010
        if (!info_M || bprm.cusparse_handle != handle ||
                backend::rows(A) != static_cast<size_t>(n) ||
                backend::nonzeros(A) != static_cast<size_t>(nnz) ||
                !same_pattern(A, 0)
                ) return false;

        thrust::copy(start(A.val), start(A.val) + nnz, val.begin());
        factorize();

        AMGCL_CALL_CUDA(
                cusparseSpSV_updateMatrix(handle, descr_SL.get(),
                    thrust::raw_pointer_cast(&val[0]), CUSPARSE_SPSV_UPDATE_GENERAL));
        AMGCL_CALL_CUDA(
                cusparseSpSV_updateMatrix(handle, descr_SU.get(),
                    thrust::raw_pointer_cast(&val[0]), CUSPARSE_SPSV_UPDATE_GENERAL));

        prm.damping = initial_damping;
        power_steps = 0;
        estimate_damping(A);
        return true;
#else
        (void)A; (void)bprm;
        return false;
#endif
    }

    /// \copydoc amgcl::relaxation::damped_jacobi::apply_pre
    template <class Matrix, class VectorRHS, class VectorX, class VectorTMP>
    void apply_pre(
            const Matrix &A, const VectorRHS &rhs, VectorX &x, VectorTMP &tmp
            ) const
    {
        backend::residual(rhs, A, x, tmp);
        solve(tmp);
        backend::axpby(prm.damping, tmp, 1, x);
    }

    /// Same as apply_pre() with zero initial guess.
    template <class Matrix, class VectorRHS, class VectorX, class VectorTMP>
    void apply_pre_zero(
            const Matrix &, const VectorRHS &rhs, VectorX &x, VectorTMP &tmp
            ) const
    {
        backend::copy(rhs, tmp);
        solve(tmp);
        backend::axpby(prm.damping, tmp, 0, x);
    }

    /// \copydoc amgcl::relaxation::damped_jacobi::apply_post
    template <class Matrix, class VectorRHS, class VectorX, class VectorTMP>
    void apply_post(
            const Matrix &A, const VectorRHS &rhs, VectorX &x, VectorTMP &tmp
            ) const
    {
        backend::residual(rhs, A, x, tmp);
        solve(tmp);
        backend::axpby(prm.damping, tmp, 1, x);
    }

    template <class Matrix, class VectorRHS, class VectorX>
    void apply(const Matrix &A, const VectorRHS &rhs, VectorX &x) const
    {
        backend::copy(rhs, x);
        solve(x);
    }

    size_t bytes() const {
        // This is incomplete, as cusparse structs are opaque.
        return
            backend::bytes(ptr) +
            backend::bytes(col) +
            backend::bytes(val) +
            backend::bytes(y) +
            backend::bytes(tmp) +
            backend::bytes(bufLU) +
#if CUDART_VERSION >= 11000
            backend::bytes(bufL) +
            backend::bytes(bufU)
#else
            backend::bytes(buf)
#endif
            ;
    }

    private:
        cusparseHandle_t handle;
        int n, nnz;

        thrust::device_vector<int> ptr, col;
        thrust::device_vector<value_type> val;
        mutable thrust::device_vector<value_type> y, tmp;

        // Kept after the setup when reuse_analysis is set.
        std::shared_ptr<std::remove_pointer<cusparseMatDescr_t>::type> descr_M;
        std::shared_ptr<std::remove_pointer<csrilu02Info_t>::type> info_M;
        thrust::device_vector<char> bufLU;
        float initial_damping;

#if CUDART_VERSION >= 11000
        std::shared_ptr<std::remove_pointer<cusparseSpMatDescr_t>::type> descr_L, descr_U;
        std::shared_ptr<std::remove_pointer<cusparseSpSVDescr_t>::type>  descr_SL, descr_SU;
        std::shared_ptr<std::remove_pointer<cusparseDnVecDescr_t>::type> descr_y;
        mutable thrust::device_vector<char> bufL, bufU;
#else
        std::shared_ptr<std::remove_pointer<cusparseMatDescr_t>::type> descr_L, descr_U;
        std::shared_ptr<std::remove_pointer<csrsv2Info_t>::type>  info_L, info_U;
        mutable thrust::device_vector<char> buf;
#endif

        // Replaces the values of the matrix with those of the factors.
        void factorize() {
            int numerical_zero;

            AMGCL_CALL_CUDA(
                    cusparseXcsrilu02(
                        handle,
                        n,
                        nnz,
                        descr_M.get(),
                        thrust::raw_pointer_cast(&val[0]),
                        thrust::raw_pointer_cast(&ptr[0]),
                        thrust::raw_pointer_cast(&col[0]),
                        info_M.get(),
                        CUSPARSE_SOLVE_POLICY_USE_LEVEL,
                        thrust::raw_pointer_cast(&bufLU[0])
                        )
                    );
            precondition(
                    CUSPARSE_STATUS_ZERO_PIVOT != cusparseXcsrilu02_zeroPivot(handle, info_M.get(), &numerical_zero),
                    "Zero pivot in cuSPARSE ILU0"
                    );
        }

        template <class Matrix>
        void estimate_damping(const Matrix &A) {
            precondition(prm.damping_iters >= 0, "negative CUDA ILU power count");
            if (prm.damping_iters && n) {
                precondition(prm.damping > 0 && std::isfinite(prm.damping), "invalid CUDA damping");
                cudaStream_t stream;
                AMGCL_CALL_CUDA(cusparseGetStream(handle, &stream));
                precondition(!stream, "CUDA ILU power iteration requires default stream");
                thrust::device_vector<real> a(start(A.val),start(A.val)+nnz), z(n);
                std::mt19937 gen(42);
                std::uniform_real_distribution<real> random(-1,1);
                std::vector<real> seed(n);
                for(auto &v:seed) v=random(gen);
                thrust::device_vector<real> x(seed.begin(),seed.end());
                auto norm = [&](){return std::sqrt(thrust::inner_product(
                            x.begin(),x.end(),x.begin(),real(0)));};
                real rho=norm();
                for(int k=0;k<prm.damping_iters;++k) {
                    const real old=rho;
                    ilu_power_product<<<1+(n-1)/256,256>>>(n,
                            thrust::raw_pointer_cast(ptr.data()),thrust::raw_pointer_cast(col.data()),
                            thrust::raw_pointer_cast(a.data()),thrust::raw_pointer_cast(x.data()),
                            thrust::raw_pointer_cast(z.data()),real(1)/rho);
                    precondition(cudaGetLastError()==cudaSuccess,"CUDA ILU power product failed");
                    solve(z);
                    x.swap(z);
                    rho=norm();
                    precondition(rho>0 && std::isfinite(rho),"invalid CUDA ILU power estimate");
                    ++power_steps;
                    if(prm.adaptive_damping && k>=4 &&
                            ((rho<1.4 && std::abs(rho-old)<=0.025*rho) || rho>=1.8)) break;
                }
                this->prm.damping=(std::min)(prm.damping,float(1.5/rho));
            }
        }

        // Hash of the pattern, zero when the matrix is in the device memory.
        std::uint64_t pattern = 0;

        template <class Matrix>
        static auto host_pattern(const Matrix &A, int)
            -> decltype(static_cast<bool>(*A.ptr), std::uint64_t())
        {
            return backend::detail::ordered_pattern(A);
        }

        template <class Matrix>
        static std::uint64_t host_pattern(const Matrix&, long) { return 0; }

        // The pattern of a host matrix is not sent to the device.
        template <class Matrix>
        auto same_pattern(const Matrix &A, int) const -> decltype(static_cast<bool>(*A.ptr)) {
            return pattern && pattern == backend::detail::ordered_pattern(A);
        }

        template <class Matrix>
        bool same_pattern(const Matrix &A, long) const {
            return A.ptr.size() == ptr.size() && A.col.size() == col.size() &&
                thrust::equal(A.ptr.begin(), A.ptr.end(), ptr.begin()) &&
                thrust::equal(A.col.begin(), A.col.end(), col.begin());
        }

        // The precision of the vector differs from the precision of the matrix.
        template <typename T>
        void solve(thrust::device_vector<T> &x) const {
            tmp.resize(x.size());
            thrust::copy(x.begin(), x.end(), tmp.begin());
            solve(tmp);
            thrust::copy(tmp.begin(), tmp.end(), x.begin());
        }

        void solve(thrust::device_vector<value_type> &x) const {
            value_type alpha = 1;

#if CUDART_VERSION >= 11000
            std::shared_ptr<std::remove_pointer<cusparseDnVecDescr_t>::type> descr_x(
                    backend::detail::cuda_vector_description(x),
                    backend::detail::cuda_deleter()
                    );

            // Solve L * y = x
            AMGCL_CALL_CUDA(
                    cusparseSpSV_solve(
                        handle,
                        CUSPARSE_OPERATION_NON_TRANSPOSE,
                        &alpha,
                        descr_L.get(),
                        descr_x.get(),
                        descr_y.get(),
                        backend::detail::cuda_datatype<real>(),
                        CUSPARSE_SPSV_ALG_DEFAULT,
                        descr_SL.get()
                        )
                    );

            // Solve U * x = y
            AMGCL_CALL_CUDA(
                    cusparseSpSV_solve(
                        handle,
                        CUSPARSE_OPERATION_NON_TRANSPOSE,
                        &alpha,
                        descr_U.get(),
                        descr_y.get(),
                        descr_x.get(),
                        backend::detail::cuda_datatype<real>(),
                        CUSPARSE_SPSV_ALG_DEFAULT,
                        descr_SU.get()
                        )
                    );
#else  // CUDART_VERSION >= 11000
            // Solve L * y = x
            AMGCL_CALL_CUDA(
                    cusparseXcsrsv2_solve(
                        handle,
                        CUSPARSE_OPERATION_NON_TRANSPOSE,
                        n,
                        nnz,
                        &alpha,
                        descr_L.get(),
                        thrust::raw_pointer_cast(&val[0]),
                        thrust::raw_pointer_cast(&ptr[0]),
                        thrust::raw_pointer_cast(&col[0]),
                        info_L.get(),
                        thrust::raw_pointer_cast(&x[0]),
                        thrust::raw_pointer_cast(&y[0]),
                        CUSPARSE_SOLVE_POLICY_USE_LEVEL,
                        thrust::raw_pointer_cast(&buf[0])
                        )
                    );

            // Solve U * x = y
            AMGCL_CALL_CUDA(
                    cusparseXcsrsv2_solve(
                        handle,
                        CUSPARSE_OPERATION_NON_TRANSPOSE,
                        n,
                        nnz,
                        &alpha,
                        descr_U.get(),
                        thrust::raw_pointer_cast(&val[0]),
                        thrust::raw_pointer_cast(&ptr[0]),
                        thrust::raw_pointer_cast(&col[0]),
                        info_U.get(),
                        thrust::raw_pointer_cast(&y[0]),
                        thrust::raw_pointer_cast(&x[0]),
                        CUSPARSE_SOLVE_POLICY_USE_LEVEL,
                        thrust::raw_pointer_cast(&buf[0])
                        )
                    );
#endif // CUDART_VERSION >= 11000
        }

        static cusparseStatus_t cusparseXcsrilu02_bufferSize(
                cusparseHandle_t handle,
                int m,
                int nnz,
                const cusparseMatDescr_t descrA,
                double *csrSortedValA,
                const int *csrSortedRowPtrA,
                const int *csrSortedColIndA,
                csrilu02Info_t info,
                int *pBufferSizeInBytes)
        {
            return cusparseDcsrilu02_bufferSize(
                handle, m, nnz, descrA, csrSortedValA, csrSortedRowPtrA,
                csrSortedColIndA, info, pBufferSizeInBytes);
        }

        static cusparseStatus_t cusparseXcsrilu02_bufferSize(
                cusparseHandle_t handle,
                int m,
                int nnz,
                const cusparseMatDescr_t descrA,
                float *csrSortedValA,
                const int *csrSortedRowPtrA,
                const int *csrSortedColIndA,
                csrilu02Info_t info,
                int *pBufferSizeInBytes)
        {
            return cusparseScsrilu02_bufferSize(
                handle, m, nnz, descrA, csrSortedValA, csrSortedRowPtrA,
                csrSortedColIndA, info, pBufferSizeInBytes);
        }

        static cusparseStatus_t cusparseXcsrilu02_analysis(
                cusparseHandle_t handle,
                int m,
                int nnz,
                const cusparseMatDescr_t descrA,
                const double *csrSortedValA,
                const int *csrSortedRowPtrA,
                const int *csrSortedColIndA,
                csrilu02Info_t info,
                cusparseSolvePolicy_t policy,
                void *pBuffer
                )
        {
            return cusparseDcsrilu02_analysis(
                handle, m, nnz, descrA, csrSortedValA,
                csrSortedRowPtrA, csrSortedColIndA, info, policy, pBuffer);
        }

        static cusparseStatus_t cusparseXcsrilu02_analysis(
                cusparseHandle_t handle,
                int m,
                int nnz,
                const cusparseMatDescr_t descrA,
                const float *csrSortedValA,
                const int *csrSortedRowPtrA,
                const int *csrSortedColIndA,
                csrilu02Info_t info,
                cusparseSolvePolicy_t policy,
                void *pBuffer
                )
        {
            return cusparseScsrilu02_analysis(
                handle, m, nnz, descrA, csrSortedValA,
                csrSortedRowPtrA, csrSortedColIndA, info, policy, pBuffer);
        }


        static cusparseStatus_t cusparseXcsrilu02(cusparseHandle_t handle,
                int m,
                int nnz,
                const cusparseMatDescr_t descrA,
                double *csrSortedValA_valM,
                const int *csrSortedRowPtrA,
                const int *csrSortedColIndA,
                csrilu02Info_t info,
                cusparseSolvePolicy_t policy,
                void *pBuffer
                )
        {
            return cusparseDcsrilu02(handle, m, nnz, descrA,
                    csrSortedValA_valM, csrSortedRowPtrA, csrSortedColIndA,
                    info, policy, pBuffer);
        }

        static cusparseStatus_t cusparseXcsrilu02(cusparseHandle_t handle,
                int m,
                int nnz,
                const cusparseMatDescr_t descrA,
                float *csrSortedValA_valM,
                const int *csrSortedRowPtrA,
                const int *csrSortedColIndA,
                csrilu02Info_t info,
                cusparseSolvePolicy_t policy,
                void *pBuffer
                )
        {
            return cusparseScsrilu02(handle, m, nnz, descrA,
                    csrSortedValA_valM, csrSortedRowPtrA, csrSortedColIndA,
                    info, policy, pBuffer);
        }

#if CUDART_VERSION < 11000
        static cusparseStatus_t cusparseXcsrsv2_bufferSize(
                cusparseHandle_t handle,
                cusparseOperation_t transA,
                int m,
                int nnz,
                const cusparseMatDescr_t descrA,
                double *csrSortedValA,
                const int *csrSortedRowPtrA,
                const int *csrSortedColIndA,
                csrsv2Info_t info,
                int *pBufferSizeInBytes
                )
        {
            return cusparseDcsrsv2_bufferSize(
                handle, transA, m, nnz, descrA, csrSortedValA,
                csrSortedRowPtrA, csrSortedColIndA, info, pBufferSizeInBytes);
        }

        static cusparseStatus_t cusparseXcsrsv2_bufferSize(
                cusparseHandle_t handle,
                cusparseOperation_t transA,
                int m,
                int nnz,
                const cusparseMatDescr_t descrA,
                float *csrSortedValA,
                const int *csrSortedRowPtrA,
                const int *csrSortedColIndA,
                csrsv2Info_t info,
                int *pBufferSizeInBytes
                )
        {
            return cusparseScsrsv2_bufferSize(
                handle, transA, m, nnz, descrA, csrSortedValA,
                csrSortedRowPtrA, csrSortedColIndA, info, pBufferSizeInBytes);
        }

        static cusparseStatus_t cusparseXcsrsv2_analysis(
                cusparseHandle_t handle,
                cusparseOperation_t transA,
                int m,
                int nnz,
                const cusparseMatDescr_t descrA,
                const double *csrSortedValA,
                const int *csrSortedRowPtrA,
                const int *csrSortedColIndA,
                csrsv2Info_t info,
                cusparseSolvePolicy_t policy,
                void *pBuffer
                )
        {
            return cusparseDcsrsv2_analysis(
                    handle, transA, m, nnz, descrA, csrSortedValA,
                    csrSortedRowPtrA, csrSortedColIndA, info, policy, pBuffer);
        }

        static cusparseStatus_t cusparseXcsrsv2_analysis(
                cusparseHandle_t handle,
                cusparseOperation_t transA,
                int m,
                int nnz,
                const cusparseMatDescr_t descrA,
                const float *csrSortedValA,
                const int *csrSortedRowPtrA,
                const int *csrSortedColIndA,
                csrsv2Info_t info,
                cusparseSolvePolicy_t policy,
                void *pBuffer
                )
        {
            return cusparseScsrsv2_analysis(
                    handle, transA, m, nnz, descrA, csrSortedValA,
                    csrSortedRowPtrA, csrSortedColIndA, info, policy, pBuffer);
        }

        static cusparseStatus_t cusparseXcsrsv2_solve(
                cusparseHandle_t handle,
                cusparseOperation_t transA,
                int m,
                int nnz,
                const double *alpha,
                const cusparseMatDescr_t descrA,
                const double *csrSortedValA,
                const int *csrSortedRowPtrA,
                const int *csrSortedColIndA,
                csrsv2Info_t info,
                const double *f,
                double *x,
                cusparseSolvePolicy_t policy,
                void *pBuffer
                )
        {
            return cusparseDcsrsv2_solve(
                    handle, transA, m,
                    nnz, alpha, descrA, csrSortedValA, csrSortedRowPtrA,
                    csrSortedColIndA, info, f, x, policy, pBuffer);
        }

        static cusparseStatus_t cusparseXcsrsv2_solve(
                cusparseHandle_t handle,
                cusparseOperation_t transA,
                int m,
                int nnz,
                const float *alpha,
                const cusparseMatDescr_t descrA,
                const float *csrSortedValA,
                const int *csrSortedRowPtrA,
                const int *csrSortedColIndA,
                csrsv2Info_t info,
                const float *f,
                float *x,
                cusparseSolvePolicy_t policy,
                void *pBuffer
                )
        {
            return cusparseScsrsv2_solve(
                    handle, transA, m,
                    nnz, alpha, descrA, csrSortedValA, csrSortedRowPtrA,
                    csrSortedColIndA, info, f, x, policy, pBuffer);
        }
#endif // CUDART_VERSION < 11000
};

} // namespace detail

template <class DirectSolver>
struct ilu0< backend::cuda<float, DirectSolver, int, int> >
    : detail::cusparse_ilu0< backend::cuda<float, DirectSolver, int, int> >
{
    typedef detail::cusparse_ilu0< backend::cuda<float, DirectSolver, int, int> > Base;
    using Base::Base;
};

template <class DirectSolver>
struct ilu0< backend::cuda<double, DirectSolver, int, int> >
    : detail::cusparse_ilu0< backend::cuda<double, DirectSolver, int, int> >
{
    typedef detail::cusparse_ilu0< backend::cuda<double, DirectSolver, int, int> > Base;
    using Base::Base;
};

} // namespace relaxation
} // namespace amgcl

#endif
