#ifndef AMGCL_BACKEND_CUDA_HPP
#define AMGCL_BACKEND_CUDA_HPP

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
 * \file   amgcl/backend/cuda.hpp
 * \author Denis Demidov <dennis.demidov@gmail.com>
 * \brief  CUDA backend.
 */

#include <type_traits>
#include <memory>
#include <vector>

#include <amgcl/backend/builtin.hpp>
#include <amgcl/backend/detail/mixing.hpp>
#include <amgcl/backend/detail/thrust_exec.hpp>
#include <amgcl/backend/detail/thrust_ops.hpp>
#ifdef AMGCL_GPU_FUSED_OPS
#include <amgcl/backend/detail/thrust_fused.hpp>
#endif
#include <amgcl/solver/skyline_lu.hpp>
#include <amgcl/util.hpp>

#include <thrust/device_vector.h>
#include <thrust/fill.h>
#include <thrust/copy.h>
#include <thrust/gather.h>
#include <thrust/scatter.h>
#include <thrust/for_each.h>
#include <thrust/inner_product.h>
#include <thrust/iterator/zip_iterator.h>
#include <thrust/tuple.h>
#include <cusparse_v2.h>

namespace amgcl {

namespace solver {

/** Wrapper around solver::skyline_lu for use with the CUDA backend.
 * Copies the rhs to the host memory, solves the problem using the host CPU,
 * then copies the solution back to the compute device(s).
 */
template <class T>
struct cuda_skyline_lu : solver::skyline_lu<T> {
    typedef solver::skyline_lu<T> Base;

    typedef typename math::rhs_of<T>::type rhs_type;

    mutable std::vector<rhs_type> _rhs, _x;

    template <class Matrix, class Params>
    cuda_skyline_lu(const Matrix &A, const Params&)
        : Base(*A), _rhs(backend::rows(*A)), _x(backend::rows(*A))
    { }

    template <class Vec1, class Vec2>
    void operator()(const Vec1 &rhs, Vec2 &x) const {
        backend::copy(rhs, _rhs);
        static_cast<const Base*>(this)->operator()(_rhs, _x);
        backend::copy(_x, x);
    }

    size_t bytes() const {
        return
            backend::bytes(*static_cast<const Base*>(this)) +
            backend::bytes(_rhs) +
            backend::bytes(_x);
    }
};

}

namespace backend {
namespace detail {

inline void cuda_check(cusparseStatus_t rc, const char *file, int line) {
    if (rc != CUSPARSE_STATUS_SUCCESS) {
        std::ostringstream msg;
        msg << "CUDA error " << rc << " at \"" << file << ":" << line;
        precondition(false, msg.str());
    }
}

inline void cuda_check(cudaError_t rc, const char *file, int line) {
    if (rc != cudaSuccess) {
        std::ostringstream msg;
        msg << "CUDA error " << rc << " at \"" << file << ":" << line;
        precondition(false, msg.str());
    }
}

#define AMGCL_CALL_CUDA(rc)                                                    \
    amgcl::backend::detail::cuda_check(rc, __FILE__, __LINE__)

struct cuda_deleter {
    void operator()(cusparseMatDescr_t handle) {
        AMGCL_CALL_CUDA( cusparseDestroyMatDescr(handle) );
    }

    void operator()(cusparseSpMatDescr_t handle) {
        AMGCL_CALL_CUDA( cusparseDestroySpMat(handle) );
    }

    void operator()(cusparseDnVecDescr_t handle) {
        AMGCL_CALL_CUDA( cusparseDestroyDnVec(handle) );
    }

    void operator()(cudaEvent_t handle) {
        AMGCL_CALL_CUDA( cudaEventDestroy(handle) );
    }

    void operator()(csrilu02Info_t handle) {
        AMGCL_CALL_CUDA( cusparseDestroyCsrilu02Info(handle) );
    }

#if CUDART_VERSION >= 11000
    void operator()(cusparseSpSVDescr_t handle) {
        AMGCL_CALL_CUDA( cusparseSpSV_destroyDescr(handle) );
    }
#else
    void operator()(cusparseHybMat_t handle) {
        AMGCL_CALL_CUDA( cusparseDestroyHybMat(handle) );
    }

    void operator()(csrsv2Info_t handle) {
        AMGCL_CALL_CUDA( cusparseDestroyCsrsv2Info(handle) );
    }
#endif
};


template <typename real>
cudaDataType cuda_datatype() {
    if (sizeof(real) == sizeof(float))
        return CUDA_R_32F;
    else
        return CUDA_R_64F;
}

#if CUDART_VERSION >= 11000
template <typename real>
cusparseDnVecDescr_t cuda_vector_description(thrust::device_vector<real> &x) {
    cusparseDnVecDescr_t desc;
    AMGCL_CALL_CUDA(
            cusparseCreateDnVec(
                &desc,
                x.size(),
                thrust::raw_pointer_cast(&x[0]),
                cuda_datatype<real>()
                )
            );
    return desc;
}

template <typename real>
cusparseDnVecDescr_t cuda_vector_description(const thrust::device_vector<real> &&x) {
    cusparseDnVecDescr_t desc;
    AMGCL_CALL_CUDA(
            cusparseCreateDnVec(
                &desc,
                x.size(),
                thrust::raw_pointer_cast(&x[0]),
                cuda_datatype<real>()
                )
            );
    return desc;
}

template <typename Index>
cusparseIndexType_t cuda_index_type() {
    static_assert(sizeof(Index) == 4 || sizeof(Index) == 8, "Unsupported index type");
    return sizeof(Index) == 4 ? CUSPARSE_INDEX_32I : CUSPARSE_INDEX_64I;
}

template <typename real, typename Col, typename Ptr>
cusparseSpMatDescr_t cuda_matrix_description(
        size_t nrows,
        size_t ncols,
        size_t nnz,
        thrust::device_vector<Ptr> &ptr,
        thrust::device_vector<Col> &col,
        thrust::device_vector<real> &val
        )
{
    cusparseSpMatDescr_t desc;
    AMGCL_CALL_CUDA(
            cusparseCreateCsr(
                &desc,
                nrows,
                ncols,
                nnz,
                thrust::raw_pointer_cast(&ptr[0]),
                thrust::raw_pointer_cast(&col[0]),
                thrust::raw_pointer_cast(&val[0]),
                cuda_index_type<Ptr>(),
                cuda_index_type<Col>(),
                CUSPARSE_INDEX_BASE_ZERO,
                detail::cuda_datatype<real>()
                )
            );
    return desc;
}
#endif // CUDART_VERSION >= 11000

} // namespace detail

#if CUDART_VERSION >= 11000
/// CUSPARSE matrix in CSR format.
template <typename real, typename Col = int, typename Ptr = Col>
class cuda_matrix {
    public:
        typedef real value_type;

        typedef device_csr<real, Col, Ptr> storage;

        cuda_matrix(
                size_t n, size_t m,
                const ptrdiff_t *ptr,
                const ptrdiff_t *col,
                const real      *val,
                cusparseHandle_t handle
                )
            : cuda_matrix(std::make_shared<storage>(n, m, ptr[n], ptr, col, val), handle)
        { }

        /// The matrix refers to the data in \p A instead of copying it.
        cuda_matrix(std::shared_ptr<storage> A, cusparseHandle_t handle)
            : A(A), handle(handle),
              desc(
                      detail::cuda_matrix_description(A->nrows, A->ncols, A->nnz, A->ptr, A->col, A->val),
                      backend::detail::cuda_deleter()
                  )
        { }

        void spmv(
                real alpha, thrust::device_vector<real> const &x,
                real beta,  thrust::device_vector<real>       &y
            ) const
        {
#ifdef AMGCL_GPU_CACHE_DESCRIPTORS
            // This matrix already owns one mutable SpMV workspace. Reuse
            // its vector descriptors as well, including for changing Krylov
            // buffers. The matrix dimensions fix both descriptor sizes.
            if (!xdesc) {
                xdesc.reset(detail::cuda_vector_description(
                            const_cast<thrust::device_vector<real>&>(x)),
                        backend::detail::cuda_deleter());
            } else {
                AMGCL_CALL_CUDA(cusparseDnVecSetValues(xdesc.get(),
                            const_cast<real*>(thrust::raw_pointer_cast(x.data()))));
            }
            if (!ydesc) {
                ydesc.reset(detail::cuda_vector_description(y),
                        backend::detail::cuda_deleter());
            } else {
                AMGCL_CALL_CUDA(cusparseDnVecSetValues(ydesc.get(),
                            thrust::raw_pointer_cast(y.data())));
            }

#else
            std::shared_ptr<std::remove_pointer<cusparseDnVecDescr_t>::type> xdesc(
                    detail::cuda_vector_description(const_cast<thrust::device_vector<real>&>(x)),
                    backend::detail::cuda_deleter()
                    );
            std::shared_ptr<std::remove_pointer<cusparseDnVecDescr_t>::type> ydesc(
                    detail::cuda_vector_description(y),
                    backend::detail::cuda_deleter()
                    );

#endif
            if (!ready_for_spmv) {
                size_t buf_size;

                AMGCL_CALL_CUDA(
                        cusparseSpMV_bufferSize(
                            handle,
                            CUSPARSE_OPERATION_NON_TRANSPOSE,
                            &alpha,
                            desc.get(),
                            xdesc.get(),
                            &beta,
                            ydesc.get(),
                            detail::cuda_datatype<real>(),
                            CUSPARSE_SPMV_CSR_ALG1,
                            &buf_size
                            )
                        );

                if (buf.size() < buf_size)
                    buf.resize(buf_size);

#if CUDART_VERSION >= 12040
                AMGCL_CALL_CUDA(
                        cusparseSpMV_preprocess(
                            handle,
                            CUSPARSE_OPERATION_NON_TRANSPOSE,
                            &alpha,
                            desc.get(),
                            xdesc.get(),
                            &beta,
                            ydesc.get(),
                            detail::cuda_datatype<real>(),
                            CUSPARSE_SPMV_CSR_ALG1,
                            thrust::raw_pointer_cast(buf.data())
                            )
                        );
#endif

                ready_for_spmv = true;
            }

            AMGCL_CALL_CUDA(
                    cusparseSpMV(
                        handle,
                        CUSPARSE_OPERATION_NON_TRANSPOSE,
                        &alpha,
                        desc.get(),
                        xdesc.get(),
                        &beta,
                        ydesc.get(),
                        detail::cuda_datatype<real>(),
                        CUSPARSE_SPMV_CSR_ALG1,
                        thrust::raw_pointer_cast(buf.data())
                        )
                    );
        }

        /// z = alpha * A * x + beta * w for the vectors of any precision.
        template <typename X, typename W, typename Z>
        void apply(
                double alpha, thrust::device_vector<X> const &x,
                double beta,  thrust::device_vector<W> const &w,
                thrust::device_vector<Z> &z
                ) const
        {
            detail::csr_apply<1>(A->nrows, A->ptr, A->col, A->val, alpha, x, beta, w, z);
        }

        /// Matrix data.
        storage& data() { return *A; }

        /// The values have changed, but the pattern is the same.
        /**
         * The analysis made by CUSPARSE is repeated before the next product, since
         * nothing is promised about its use with another values. The memory of
         * the work buffer stays.
         */
        void values_changed() {
            if (!ready_for_spmv) return;
            desc.reset(
                    detail::cuda_matrix_description(A->nrows, A->ncols, A->nnz, A->ptr, A->col, A->val),
                    backend::detail::cuda_deleter()
                    );
            ready_for_spmv = false;
        }

        size_t rows()     const { return A->nrows; }
        size_t cols()     const { return A->ncols; }
        size_t nonzeros() const { return A->nnz;   }
        size_t bytes()    const { return A->bytes(); }
    private:
        std::shared_ptr<storage> A;

        cusparseHandle_t handle;

        std::shared_ptr<std::remove_pointer<cusparseSpMatDescr_t>::type> desc;

        mutable thrust::device_vector<char> buf;
#ifdef AMGCL_GPU_CACHE_DESCRIPTORS
        mutable std::shared_ptr<std::remove_pointer<cusparseDnVecDescr_t>::type> xdesc, ydesc;
#endif
        mutable bool ready_for_spmv = false;

};

#else  // CUDART_VERSION >= 11000

/// CUSPARSE matrix in Hyb format.
template <typename real, typename Col = int, typename Ptr = Col>
class cuda_matrix {
    static_assert(
            std::is_same<Col, int>::value && std::is_same<Ptr, int>::value,
            "64bit indices require CUDA 11 or later"
            );
    public:
        typedef real value_type;

        cuda_matrix(
                size_t n, size_t m,
                const ptrdiff_t *ptr,
                const ptrdiff_t *col,
                const real      *val,
                cusparseHandle_t handle
                )
            : nrows(n), ncols(m), nnz(ptr[n]), handle( handle ),
              desc  ( create_description(), backend::detail::cuda_deleter() ),
              mat   ( create_matrix(),      backend::detail::cuda_deleter() )
        {
            fill_matrix(n, m, ptr, col, val);
        }

        void spmv(
                real alpha, thrust::device_vector<real> const &x,
                real beta,  thrust::device_vector<real>       &y
            ) const
        {
            spmv(alpha, x, beta, y, std::integral_constant<bool, sizeof(real) == sizeof(double)>());
        }

        void spmv(
                real alpha, thrust::device_vector<real> const &x,
                real beta,  thrust::device_vector<real>       &y,
                std::false_type
            ) const
        {
            AMGCL_CALL_CUDA(
                    cusparseShybmv(handle, CUSPARSE_OPERATION_NON_TRANSPOSE,
                        &alpha, desc.get(), mat.get(),
                        thrust::raw_pointer_cast(&x[0]), &beta,
                        thrust::raw_pointer_cast(&y[0])
                        )
                    );
        }

        void spmv(
                real alpha, thrust::device_vector<real> const &x,
                real beta,  thrust::device_vector<real>       &y,
                std::true_type
            ) const
        {
            AMGCL_CALL_CUDA(
                    cusparseDhybmv(handle, CUSPARSE_OPERATION_NON_TRANSPOSE,
                        &alpha, desc.get(), mat.get(),
                        thrust::raw_pointer_cast(&x[0]), &beta,
                        thrust::raw_pointer_cast(&y[0])
                        )
                    );
        }

        /// z = alpha * A * x + beta * w for the vectors of any precision.
        template <typename X, typename W, typename Z>
        void apply(
                double alpha, thrust::device_vector<X> const &x,
                double beta,  thrust::device_vector<W> const &w,
                thrust::device_vector<Z> &z
                ) const
        {
            detail::csr_apply<1>(nrows, ptr, col, val, alpha, x, beta, w, z);
        }

        size_t rows()     const { return nrows; }
        size_t cols()     const { return ncols; }
        size_t nonzeros() const { return nnz;   }
        size_t bytes()    const {
            return
                sizeof(int)  * (nrows + 1) +
                sizeof(int)  * nnz +
                sizeof(real) * nnz;
        }
    private:
        size_t nrows, ncols, nnz;

        cusparseHandle_t handle;

        std::shared_ptr<std::remove_pointer<cusparseMatDescr_t>::type> desc;
        std::shared_ptr<std::remove_pointer<cusparseHybMat_t>::type>   mat;

        static cusparseMatDescr_t create_description() {
            cusparseMatDescr_t desc;
            AMGCL_CALL_CUDA( cusparseCreateMatDescr(&desc) );
            AMGCL_CALL_CUDA( cusparseSetMatType(desc, CUSPARSE_MATRIX_TYPE_GENERAL) );
            AMGCL_CALL_CUDA( cusparseSetMatIndexBase(desc, CUSPARSE_INDEX_BASE_ZERO) );
            return desc;
        }

        static cusparseHybMat_t create_matrix() {
            cusparseHybMat_t mat;
            AMGCL_CALL_CUDA( cusparseCreateHybMat(&mat) );
            return mat;
        }

        void fill_matrix(size_t n, size_t m,
                const ptrdiff_t *ptr, const ptrdiff_t *col, const float *val
                )
        {
            thrust::device_vector<int>   p(ptr, ptr + n + 1);
            thrust::device_vector<int>   c(col, col + ptr[n]);
            thrust::device_vector<float> v(val, val + ptr[n]);

            AMGCL_CALL_CUDA(
                    cusparseScsr2hyb(handle, n, m, desc.get(),
                        thrust::raw_pointer_cast(&v[0]),
                        thrust::raw_pointer_cast(&p[0]),
                        thrust::raw_pointer_cast(&c[0]),
                        mat.get(), 0, CUSPARSE_HYB_PARTITION_AUTO
                        )
                    );
        }

        void fill_matrix(size_t n, size_t m,
                const ptrdiff_t *ptr, const ptrdiff_t *col, const double *val
                )
        {
            thrust::device_vector<int>    p(ptr, ptr + n + 1);
            thrust::device_vector<int>    c(col, col + ptr[n]);
            thrust::device_vector<double> v(val, val + ptr[n]);

            AMGCL_CALL_CUDA(
                    cusparseDcsr2hyb(handle, n, m, desc.get(),
                        thrust::raw_pointer_cast(&v[0]),
                        thrust::raw_pointer_cast(&p[0]),
                        thrust::raw_pointer_cast(&c[0]),
                        mat.get(), 0, CUSPARSE_HYB_PARTITION_AUTO
                        )
                    );
        }
};

#endif // CUDART_VERSION >= 11000

/// Parameters of the CUDA backend.
/** Do not depend on the value type, which allows for mixed precision. */
struct cuda_params {
    typedef cuda_params params;

    /// CUSPARSE handle.
    cusparseHandle_t cusparse_handle;

    /// Keep the device memory when only the values of a matrix have changed.
    /**
     * The hierarchy rebuild, and update_matrix(), then only copy the values if
     * the nonzero pattern is still the same. The patterns are compared by their
     * hash values.
     */
    bool reuse_pattern = false;

    cuda_params(cusparseHandle_t handle = 0) : cusparse_handle(handle) {}

#ifndef AMGCL_NO_BOOST
    cuda_params(const boost::property_tree::ptree &p)
        : AMGCL_PARAMS_IMPORT_VALUE(p, cusparse_handle),
          reuse_pattern(p.get("reuse_pattern", false))
    {
        check_params(p, {"cusparse_handle", "reuse_pattern"});
    }

    void get(boost::property_tree::ptree &p, const std::string &path) const {
        AMGCL_PARAMS_EXPORT_VALUE(p, path, cusparse_handle);
        AMGCL_PARAMS_EXPORT_VALUE(p, path, reuse_pattern);
    }
#endif
};

/// CUDA backend.
/**
 * Uses CUSPARSE for matrix operations and Thrust for vector operations.
 *
 * \param real         Value type. Either a scalar (float or double), or a
 *                     square static_matrix. Vectors are always stored as
 *                     device vectors of scalars.
 * \param DirectSolver Direct solver for the coarsest level.
 * \param Col          Type of the column indices.
 * \param Ptr          Type of the row pointers. Use a 64bit type for
 *                     matrices with more than 2^31 - 1 nonzero values.
 * \ingroup backends
 */
template <
    typename real,
    class DirectSolver = solver::cuda_skyline_lu<real>,
    typename Col = int,
    typename Ptr = Col
    >
struct cuda {
    typedef typename math::scalar_of<real>::type scalar_type;

    static_assert(
            std::is_same<scalar_type, float>::value ||
            std::is_same<scalar_type, double>::value,
            "Unsupported value type for cuda backend"
            );

    typedef real value_type;
    typedef ptrdiff_t col_type;
    typedef ptrdiff_t ptr_type;
    typedef typename std::conditional<
        math::static_rows<real>::value == 1,
        cuda_matrix<real, Col, Ptr>,
        device_block_matrix<real, Col, Ptr>
        >::type matrix;
    typedef thrust::device_vector<scalar_type> vector;
    typedef typename detail::host_to_device<real>::type matrix_diagonal;
    typedef DirectSolver direct_solver;

    struct provides_row_iterator : std::false_type {};

    /// Backend parameters.
    typedef cuda_params params;

    static std::string name() { return "cuda"; }

    /// Copy matrix from builtin backend.
    static std::shared_ptr<matrix>
    copy_matrix(std::shared_ptr< typename builtin<real>::matrix > A, const params &prm)
    {
        auto M = copy_matrix(*A, prm, std::integral_constant<bool, math::static_rows<real>::value == 1>());
#if CUDART_VERSION >= 11000
        if (prm.reuse_pattern) M->data().pattern = detail::ordered_pattern(*A);
#endif
        return M;
    }

#if CUDART_VERSION >= 11000
    /// Copies the values of A to M if the matrices have the same nonzero pattern.
    /**
     * Needs reuse_pattern to be set, also when M was created. Returns false
     * otherwise, and does not change M. A is either a host matrix or the matrix
     * on the device that M refers to.
     */
    template <class Matrix>
    static bool update_matrix(matrix &M, const Matrix &A, const params &prm) {
        return prm.reuse_pattern && detail::update_device_matrix(M, A);
    }
#endif

#if CUDART_VERSION >= 11000
    /// Create matrix that refers to the data already residing on the device.
    static std::shared_ptr<matrix>
    copy_matrix(std::shared_ptr< device_csr<real, Col, Ptr> > A, const params &prm)
    {
        auto M = share_matrix(A, prm, std::integral_constant<bool, math::static_rows<real>::value == 1>());
        A->view = M;
        return M;
    }
#endif

    /// Vector that already resides on the device.
    static std::shared_ptr<matrix_diagonal>
    copy_vector(std::shared_ptr<matrix_diagonal> x, const params&)
    {
        return x;
    }

    /// Copy vector from the host memory.
    template <class T>
    static std::shared_ptr<typename detail::host_to_device<T>::type>
    copy_vector(const std::vector<T> &x, const params&)
    {
        return detail::host_to_device<T>::get(x.data(), x.size());
    }

    /// Copy vector from builtin backend.
    template <class T>
    static std::shared_ptr<typename detail::host_to_device<T>::type>
    copy_vector(const numa_vector<T> &x, const params&)
    {
        return detail::host_to_device<T>::get(x.data(), x.size());
    }

    /// Copy vector from builtin backend.
    template <class T>
    static std::shared_ptr<typename detail::host_to_device<T>::type>
    copy_vector(std::shared_ptr< numa_vector<T> > x, const params &prm)
    {
        return copy_vector(*x, prm);
    }

    /// Copies the values of x to v if the size is the same and prm.reuse_pattern is set.
    template <class T>
    static bool update_vector(typename detail::host_to_device<T>::type &v,
            const numa_vector<T> &x, const params &prm)
    {
        return prm.reuse_pattern && detail::host_to_device<T>::update(v, x.data(), x.size());
    }

    /// Create vector of the specified size.
    static std::shared_ptr<vector>
    create_vector(size_t size, const params&)
    {
        return std::make_shared<vector>(size * math::static_rows<real>::value);
    }

    /// Create direct solver for coarse level
    static std::shared_ptr<direct_solver>
    create_solver(std::shared_ptr< typename builtin<real>::matrix > A, const params &prm)
    {
        return std::make_shared<direct_solver>(A, prm);
    }

    struct gather {
        thrust::device_vector<ptrdiff_t>  I;
        mutable thrust::device_vector<scalar_type> T;

#if defined(AMGCL_GPU_AWARE_MPI) && defined(AMGCL_CUDA_ASYNC_HALO)
        struct pack_stream {
            cudaStream_t stream = nullptr;
            cudaEvent_t ready = nullptr;
            pack_stream() {
                precondition(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking)==cudaSuccess,
                        "CUDA halo stream creation failed");
                if (cudaEventCreateWithFlags(&ready,cudaEventDisableTiming)!=cudaSuccess) {
                    cudaStreamDestroy(stream);
                    throw std::runtime_error("CUDA halo event creation failed");
                }
            }
            ~pack_stream() { cudaEventDestroy(ready); cudaStreamDestroy(stream); }
        };
        std::shared_ptr<pack_stream> pack = std::make_shared<pack_stream>();

        template<class V1, class V2>
        void start_pack(const thrust::device_vector<V1> &src, thrust::device_vector<V2> &dst) const {
            // Include earlier reads of the reusable receive buffer, even on
            // receive-only ranks. Local SpMV may now run alongside packing.
            precondition(cudaEventRecord(pack->ready,0)==cudaSuccess &&
                    cudaStreamWaitEvent(pack->stream,pack->ready,0)==cudaSuccess,
                    "CUDA halo dependency failed");
            if (!I.empty())
                thrust::gather(thrust::cuda::par_nosync.on(pack->stream),
                        I.begin(),I.end(),src.begin(),dst.begin());
        }
        void finish_pack() const {
            precondition(cudaStreamSynchronize(pack->stream)==cudaSuccess,"CUDA halo pack failed");
        }
#endif
        gather(size_t /*src_size*/, const std::vector<ptrdiff_t> &I, const params& prm)
            : I(detail::expand_index(I, math::static_rows<real>::value)), T(this->I.size())
        {
#if defined(AMGCL_GPU_AWARE_MPI) && defined(AMGCL_CUDA_ASYNC_HALO)
            cudaStream_t stream = nullptr;
            if (prm.cusparse_handle)
                precondition(cusparseGetStream(prm.cusparse_handle,&stream)==CUSPARSE_STATUS_SUCCESS &&
                        !stream, "Async halo requires default cuSPARSE stream");
#endif
        }

        template <class V1, class V2>
        void operator()(const thrust::device_vector<V1> &src, thrust::device_vector<V2> &dst) const {
            thrust::gather(I.begin(), I.end(), src.begin(), dst.begin());
        }

        template <class V>
        void operator()(const thrust::device_vector<V> &vec, std::vector<typename math::rhs_of<real>::type> &vals) const {
            thrust::gather(I.begin(), I.end(), vec.begin(), T.begin());
            backend::copy(T, vals);
        }
    };

    struct scatter {
        thrust::device_vector<ptrdiff_t>  I;

        scatter(size_t /*size*/, const std::vector<ptrdiff_t> &I, const params &)
            : I(detail::expand_index(I, math::static_rows<real>::value))
        { }

        template <class V1, class V2>
        void operator()(const thrust::device_vector<V1> &src, thrust::device_vector<V2> &dst) const {
            thrust::scatter(src.begin(), src.end(), I.begin(), dst.begin());
        }
    };

    private:
        static std::shared_ptr<matrix>
        copy_matrix(const typename builtin<real>::matrix &A, const params &prm, std::true_type) {
            return std::make_shared<matrix>(rows(A), cols(A), A.ptr, A.col, A.val, prm.cusparse_handle);
        }

        static std::shared_ptr<matrix>
        copy_matrix(const typename builtin<real>::matrix &A, const params&, std::false_type) {
            return std::make_shared<matrix>(A);
        }

#if CUDART_VERSION >= 11000
        static std::shared_ptr<matrix>
        share_matrix(std::shared_ptr< device_csr<real, Col, Ptr> > A, const params &prm, std::true_type) {
            return std::make_shared<matrix>(A, prm.cusparse_handle);
        }

        static std::shared_ptr<matrix>
        share_matrix(std::shared_ptr< device_csr<real, Col, Ptr> > A, const params&, std::false_type) {
            return std::make_shared<matrix>(A);
        }
#endif
};

template <typename T1, class D1, typename T2, class D2, typename C, typename P>
struct backends_compatible< cuda<T1, D1, C, P>, cuda<T2, D2, C, P> >
    : std::integral_constant<bool, math::static_rows<T1>::value == math::static_rows<T2>::value>
{};

namespace detail {

template <typename V, class DirectSolver, typename C, typename P>
struct scalar_vectors< cuda<V, DirectSolver, C, P> > : std::true_type {
    typedef typename math::scalar_of<V>::type scalar;
    typedef cuda<scalar,
            typename std::conditional<math::static_rows<V>::value == 1,
                DirectSolver, solver::cuda_skyline_lu<scalar>>::type,
            C, P> type;
    static const int precision = 16 * sizeof(scalar) + sizeof(scalar);
};

} // namespace detail

//---------------------------------------------------------------------------
// Backend interface implementation
//---------------------------------------------------------------------------
template < typename V >
struct bytes_impl< thrust::device_vector<V> > {
    static size_t get(const thrust::device_vector<V> &v) {
        return v.size() * sizeof(V);
    }
};

template < typename Alpha, typename Beta, typename V, typename C, typename P >
struct spmv_impl<
    Alpha, cuda_matrix<V, C, P>, thrust::device_vector<V>,
    Beta,  thrust::device_vector<V>
    >
{
    typedef cuda_matrix<V, C, P> matrix;
    typedef thrust::device_vector<V> vector;

    static void apply(Alpha alpha, const matrix &A, const vector &x,
            Beta beta, vector &y)
    {
        A.spmv(alpha, x, beta, y);
    }
};

template < typename V, typename C, typename P >
struct residual_impl<
    cuda_matrix<V, C, P>,
    thrust::device_vector<V>,
    thrust::device_vector<V>,
    thrust::device_vector<V>
    >
{
    typedef cuda_matrix<V, C, P> matrix;
    typedef thrust::device_vector<V> vector;

    static void apply(const vector &rhs, const matrix &A, const vector &x,
            vector &r)
    {
        thrust::copy(detail::kernel_policy(), rhs.begin(), rhs.end(), r.begin());
        A.spmv(-1, x, 1, r);
    }
};

// The matrix and the vectors have different precision:
template < typename Alpha, typename Beta, typename V, typename C, typename P, typename X, typename Y >
struct spmv_impl<
    Alpha, cuda_matrix<V, C, P>, thrust::device_vector<X>,
    Beta,  thrust::device_vector<Y>
    >
{
    static void apply(Alpha alpha, const cuda_matrix<V, C, P> &A, const thrust::device_vector<X> &x,
            Beta beta, thrust::device_vector<Y> &y)
    {
        A.apply(alpha, x, beta, y, y);
    }
};

template < typename V, typename C, typename P, typename F, typename X, typename R >
struct residual_impl<
    cuda_matrix<V, C, P>,
    thrust::device_vector<F>,
    thrust::device_vector<X>,
    thrust::device_vector<R>
    >
{
    static void apply(const thrust::device_vector<F> &rhs, const cuda_matrix<V, C, P> &A,
            const thrust::device_vector<X> &x, thrust::device_vector<R> &r)
    {
        A.apply(-1, x, 1, rhs, r);
    }
};

template < typename V >
struct clear_impl< thrust::device_vector<V> >
{
    typedef thrust::device_vector<V> vector;

    static void apply(vector &x)
    {
        thrust::fill(detail::kernel_policy(), x.begin(), x.end(), V());
    }
};

template <class V, class T>
struct copy_impl<V, thrust::device_vector<T> >
{
    static void apply(const V &x, thrust::device_vector<T> &y)
    {
        thrust::copy(x.begin(), x.end(), y.begin());
    }
};

template <class T, class V>
struct copy_impl<thrust::device_vector<T>, V >
{
    static void apply(const thrust::device_vector<T> &x, V &y)
    {
        thrust::copy(x.begin(), x.end(), y.begin());
    }
};

template <class T1, class T2>
struct copy_impl<thrust::device_vector<T1>, thrust::device_vector<T2> >
{
    static void apply(const thrust::device_vector<T1> &x, thrust::device_vector<T2> &y)
    {
        thrust::copy(detail::kernel_policy(), x.begin(), x.end(), y.begin());
    }
};

template < typename V >
struct inner_product_impl<
    thrust::device_vector<V>,
    thrust::device_vector<V>
    >
{
    typedef thrust::device_vector<V> vector;

    static V get(const vector &x, const vector &y)
    {
        return thrust::inner_product(detail::reduction_policy(), x.begin(), x.end(), y.begin(), V());
    }
};

template < typename A, typename B, typename V1, typename V2 >
struct axpby_impl<
    A, thrust::device_vector<V1>,
    B, thrust::device_vector<V2>
    >
{
    struct functor {
        A a;
        B b;
        functor(A a, B b) : a(a), b(b) {}

        template <class Tuple>
        __host__ __device__ void operator()( Tuple t ) const {
            using thrust::get;

            if (b)
                get<1>(t) = a * get<0>(t) + b * get<1>(t);
            else
                get<1>(t) = a * get<0>(t);
        }
    };

    static void apply(A a, const thrust::device_vector<V1> &x, B b, thrust::device_vector<V2> &y)
    {
        thrust::for_each(detail::kernel_policy(),
                thrust::make_zip_iterator(
                    thrust::make_tuple(
                        x.begin(), y.begin()
                        )
                    ),
                thrust::make_zip_iterator(
                    thrust::make_tuple(
                        x.end(), y.end()
                        )
                    ),
                functor(a, b)
                );
    }
};

template < typename A, typename B, typename C, typename V1, typename V2, typename V3 >
struct axpbypcz_impl<
    A, thrust::device_vector<V1>,
    B, thrust::device_vector<V2>,
    C, thrust::device_vector<V3>
    >
{
    struct functor {
        A a;
        B b;
        C c;

        functor(A a, B b, C c) : a(a), b(b), c(c) {}

        template <class Tuple>
        __host__ __device__ void operator()( Tuple t ) const {
            using thrust::get;

            if (c)
                get<2>(t) = a * get<0>(t) + b * get<1>(t) + c * get<2>(t);
            else
                get<2>(t) = a * get<0>(t) + b * get<1>(t);
        }
    };

    static void apply(
            A a, const thrust::device_vector<V1> &x,
            B b, const thrust::device_vector<V2> &y,
            C c,       thrust::device_vector<V3> &z
            )
    {
        thrust::for_each(detail::kernel_policy(),
                thrust::make_zip_iterator(
                    thrust::make_tuple(
                        x.begin(), y.begin(), z.begin()
                        )
                    ),
                thrust::make_zip_iterator(
                    thrust::make_tuple(
                        x.end(), y.end(), z.end()
                        )
                    ),
                functor(a, b, c)
                );
    }
};

template < typename A, typename B, typename V1, typename V2, typename V3 >
struct vmul_impl<
    A, thrust::device_vector<V1>, thrust::device_vector<V2>,
    B, thrust::device_vector<V3>
    >
{
    struct functor {
        A a;
        B b;
        functor(A a, B b) : a(a), b(b) {}

        template <class Tuple>
        __host__ __device__ void operator()( Tuple t ) const {
            using thrust::get;

            if (b)
                get<2>(t) = a * get<0>(t) * get<1>(t) + b * get<2>(t);
            else
                get<2>(t) = a * get<0>(t) * get<1>(t);
        }
    };

    static void apply(A a, const thrust::device_vector<V1> &x, const thrust::device_vector<V2> &y, B b, thrust::device_vector<V3> &z)
    {
        thrust::for_each(detail::kernel_policy(),
                thrust::make_zip_iterator(
                    thrust::make_tuple(
                        x.begin(), y.begin(), z.begin()
                        )
                    ),
                thrust::make_zip_iterator(
                    thrust::make_tuple(
                        x.end(), y.end(), z.end()
                        )
                    ),
                functor(a, b)
                );
    }
};

class cuda_event {
    public:
        cuda_event() : e(create_event(), backend::detail::cuda_deleter()) { }

        float operator-(cuda_event tic) const {
            float delta;
            cudaEventSynchronize(e.get());
            cudaEventElapsedTime(&delta, tic.e.get(), e.get());
            return delta / 1000.0f;
        }
    private:
        std::shared_ptr<std::remove_pointer<cudaEvent_t>::type> e;

        static cudaEvent_t create_event() {
            cudaEvent_t e;
            cudaEventCreate(&e);
            cudaEventRecord(e, 0);
            return e;
        }
};

struct cuda_clock {
    typedef cuda_event value_type;

    static const char* units() { return "s"; }

    cuda_event current() const {
        return cuda_event();
    }
};

} // namespace backend
} // namespace amgcl

#endif
