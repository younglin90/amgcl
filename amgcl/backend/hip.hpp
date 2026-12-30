#ifndef AMGCL_BACKEND_HIP_HPP
#define AMGCL_BACKEND_HIP_HPP

/*
The MIT License

Copyright (c) 2012-2022 Denis Demidov <dennis.demidov@gmail.com>
Copyright (c) 2026 Advanced Micro Devices, Inc.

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
 * \file   amgcl/backend/hip.hpp
 * \author Denis Demidov <dennis.demidov@gmail.com>
 * \author Jeff Daily <jeff.daily@amd.com>
 * \brief  ROCm/HIP backend.
 *
 * AMD GPU mirror of backend/cuda.hpp. Uses hipSPARSE (the cuSPARSE-compatible
 * ROCm interface) for the CSR SpMV and rocThrust for the dense vector kernels.
 * hipSPARSE exposes the same generic SpMV API as cuSPARSE, so this header
 * follows the CUDA backend structure with only the cusparse->hipsparse symbol
 * swap; rocThrust shares the thrust:: API and header paths, so the Thrust code
 * is unchanged.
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

#include <hip/hip_runtime.h>
#include <hip/library_types.h>
#include <hipsparse/hipsparse.h>

namespace amgcl {

namespace solver {

/** Wrapper around solver::skyline_lu for use with the HIP backend.
 * Copies the rhs to the host memory, solves the problem using the host CPU,
 * then copies the solution back to the compute device(s).
 */
template <class T>
struct hip_skyline_lu : solver::skyline_lu<T> {
    typedef solver::skyline_lu<T> Base;

    typedef typename math::rhs_of<T>::type rhs_type;

    mutable std::vector<rhs_type> _rhs, _x;

    template <class Matrix, class Params>
    hip_skyline_lu(const Matrix &A, const Params&)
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

inline void hip_check(hipsparseStatus_t rc, const char *file, int line) {
    if (rc != HIPSPARSE_STATUS_SUCCESS) {
        std::ostringstream msg;
        msg << "HIP error " << rc << " at \"" << file << ":" << line;
        precondition(false, msg.str());
    }
}

inline void hip_check(hipError_t rc, const char *file, int line) {
    if (rc != hipSuccess) {
        std::ostringstream msg;
        msg << "HIP error " << rc << " at \"" << file << ":" << line;
        precondition(false, msg.str());
    }
}

#define AMGCL_CALL_HIP(rc)                                                     \
    amgcl::backend::detail::hip_check(rc, __FILE__, __LINE__)

struct hip_deleter {
    // hipsparseMatDescr_t and hipsparseDnVecDescr_t are both typedef'd to void*
    // in hipSPARSE (unlike cuSPARSE, where they are distinct struct pointers),
    // so they cannot be told apart by overload. The legacy hipsparseMatDescr_t
    // (used only by the ILU0 relaxation) gets its own deleter there; here the
    // void* overload destroys a dense-vector descriptor.
    void operator()(hipsparseSpMatDescr_t handle) {
        AMGCL_CALL_HIP( hipsparseDestroySpMat(handle) );
    }

    void operator()(hipsparseDnVecDescr_t handle) {
        AMGCL_CALL_HIP( hipsparseDestroyDnVec(handle) );
    }

    void operator()(hipEvent_t handle) {
        AMGCL_CALL_HIP( hipEventDestroy(handle) );
    }

    void operator()(csrilu02Info_t handle) {
        AMGCL_CALL_HIP( hipsparseDestroyCsrilu02Info(handle) );
    }

    void operator()(hipsparseSpSVDescr_t handle) {
        AMGCL_CALL_HIP( hipsparseSpSV_destroyDescr(handle) );
    }
};


template <typename real>
hipDataType hip_datatype() {
    if (sizeof(real) == sizeof(float))
        return HIP_R_32F;
    else
        return HIP_R_64F;
}

template <typename real>
hipsparseDnVecDescr_t hip_vector_description(thrust::device_vector<real> &x) {
    hipsparseDnVecDescr_t desc;
    AMGCL_CALL_HIP(
            hipsparseCreateDnVec(
                &desc,
                x.size(),
                thrust::raw_pointer_cast(&x[0]),
                hip_datatype<real>()
                )
            );
    return desc;
}

template <typename real>
hipsparseDnVecDescr_t hip_vector_description(const thrust::device_vector<real> &&x) {
    hipsparseDnVecDescr_t desc;
    AMGCL_CALL_HIP(
            hipsparseCreateDnVec(
                &desc,
                x.size(),
                thrust::raw_pointer_cast(&x[0]),
                hip_datatype<real>()
                )
            );
    return desc;
}

template <typename Index>
hipsparseIndexType_t hip_index_type() {
    static_assert(sizeof(Index) == 4 || sizeof(Index) == 8, "Unsupported index type");
    return sizeof(Index) == 4 ? HIPSPARSE_INDEX_32I : HIPSPARSE_INDEX_64I;
}

template <typename real, typename Col, typename Ptr>
hipsparseSpMatDescr_t hip_matrix_description(
        size_t nrows,
        size_t ncols,
        size_t nnz,
        thrust::device_vector<Ptr> &ptr,
        thrust::device_vector<Col> &col,
        thrust::device_vector<real> &val
        )
{
    hipsparseSpMatDescr_t desc;
    AMGCL_CALL_HIP(
            hipsparseCreateCsr(
                &desc,
                nrows,
                ncols,
                nnz,
                thrust::raw_pointer_cast(&ptr[0]),
                thrust::raw_pointer_cast(&col[0]),
                thrust::raw_pointer_cast(&val[0]),
                hip_index_type<Ptr>(),
                hip_index_type<Col>(),
                HIPSPARSE_INDEX_BASE_ZERO,
                detail::hip_datatype<real>()
                )
            );
    return desc;
}

} // namespace detail

/// hipSPARSE matrix in CSR format.
template <typename real, typename Col = int, typename Ptr = Col>
class hip_matrix {
    public:
        typedef real value_type;

        typedef device_csr<real, Col, Ptr> storage;

        hip_matrix(
                size_t n, size_t m,
                const ptrdiff_t *ptr,
                const ptrdiff_t *col,
                const real      *val,
                hipsparseHandle_t handle
                )
            : hip_matrix(std::make_shared<storage>(n, m, ptr[n], ptr, col, val), handle)
        { }

        /// The matrix refers to the data in \p A instead of copying it.
        hip_matrix(std::shared_ptr<storage> A, hipsparseHandle_t handle)
            : A(A), handle(handle),
              desc(
                      detail::hip_matrix_description(A->nrows, A->ncols, A->nnz, A->ptr, A->col, A->val),
                      backend::detail::hip_deleter()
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
                xdesc.reset(detail::hip_vector_description(
                            const_cast<thrust::device_vector<real>&>(x)),
                        backend::detail::hip_deleter());
            } else {
                AMGCL_CALL_HIP(hipsparseDnVecSetValues(xdesc.get(),
                            const_cast<real*>(thrust::raw_pointer_cast(x.data()))));
            }
            if (!ydesc) {
                ydesc.reset(detail::hip_vector_description(y),
                        backend::detail::hip_deleter());
            } else {
                AMGCL_CALL_HIP(hipsparseDnVecSetValues(ydesc.get(),
                            thrust::raw_pointer_cast(y.data())));
            }

#else
            std::shared_ptr<std::remove_pointer<hipsparseDnVecDescr_t>::type> xdesc(
                    detail::hip_vector_description(const_cast<thrust::device_vector<real>&>(x)),
                    backend::detail::hip_deleter()
                    );
            std::shared_ptr<std::remove_pointer<hipsparseDnVecDescr_t>::type> ydesc(
                    detail::hip_vector_description(y),
                    backend::detail::hip_deleter()
                    );

#endif
            if (!ready_for_spmv) {
                size_t buf_size;

                AMGCL_CALL_HIP(
                        hipsparseSpMV_bufferSize(
                            handle,
                            HIPSPARSE_OPERATION_NON_TRANSPOSE,
                            &alpha,
                            desc.get(),
                            xdesc.get(),
                            &beta,
                            ydesc.get(),
                            detail::hip_datatype<real>(),
                            HIPSPARSE_SPMV_CSR_ALG1,
                            &buf_size
                            )
                        );

                if (buf.size() < buf_size)
                    buf.resize(buf_size);

                AMGCL_CALL_HIP(
                        hipsparseSpMV_preprocess(
                            handle,
                            HIPSPARSE_OPERATION_NON_TRANSPOSE,
                            &alpha,
                            desc.get(),
                            xdesc.get(),
                            &beta,
                            ydesc.get(),
                            detail::hip_datatype<real>(),
                            HIPSPARSE_SPMV_CSR_ALG1,
                            thrust::raw_pointer_cast(buf.data())
                            )
                        );

                ready_for_spmv = true;
            }

            AMGCL_CALL_HIP(
                    hipsparseSpMV(
                        handle,
                        HIPSPARSE_OPERATION_NON_TRANSPOSE,
                        &alpha,
                        desc.get(),
                        xdesc.get(),
                        &beta,
                        ydesc.get(),
                        detail::hip_datatype<real>(),
                        HIPSPARSE_SPMV_CSR_ALG1,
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
         * The analysis made by HIPSPARSE is repeated before the next product, since
         * nothing is promised about its use with another values. The memory of
         * the work buffer stays.
         */
        void values_changed() {
            if (!ready_for_spmv) return;
            desc.reset(
                    detail::hip_matrix_description(A->nrows, A->ncols, A->nnz, A->ptr, A->col, A->val),
                    backend::detail::hip_deleter()
                    );
            ready_for_spmv = false;
        }

        size_t rows()     const { return A->nrows; }
        size_t cols()     const { return A->ncols; }
        size_t nonzeros() const { return A->nnz;   }
        size_t bytes()    const { return A->bytes(); }
    private:
        std::shared_ptr<storage> A;

        hipsparseHandle_t handle;

        std::shared_ptr<std::remove_pointer<hipsparseSpMatDescr_t>::type> desc;

        mutable thrust::device_vector<char> buf;
#ifdef AMGCL_GPU_CACHE_DESCRIPTORS
        mutable std::shared_ptr<std::remove_pointer<hipsparseDnVecDescr_t>::type> xdesc, ydesc;
#endif
        mutable bool ready_for_spmv = false;

};

/// Parameters of the HIP backend.
/** Do not depend on the value type, which allows for mixed precision. */
struct hip_params {
    typedef hip_params params;

    /// hipSPARSE handle.
    hipsparseHandle_t hipsparse_handle;

    /// Keep the device memory when only the values of a matrix have changed.
    /**
     * The hierarchy rebuild, and update_matrix(), then only copy the values if
     * the nonzero pattern is still the same. The patterns are compared by their
     * hash values.
     */
    bool reuse_pattern = false;

    hip_params(hipsparseHandle_t handle = 0) : hipsparse_handle(handle) {}

#ifndef AMGCL_NO_BOOST
    hip_params(const boost::property_tree::ptree &p)
        : AMGCL_PARAMS_IMPORT_VALUE(p, hipsparse_handle),
          reuse_pattern(p.get("reuse_pattern", false))
    {
        check_params(p, {"hipsparse_handle", "reuse_pattern"});
    }

    void get(boost::property_tree::ptree &p, const std::string &path) const {
        AMGCL_PARAMS_EXPORT_VALUE(p, path, hipsparse_handle);
        AMGCL_PARAMS_EXPORT_VALUE(p, path, reuse_pattern);
    }
#endif
};

/// ROCm/HIP backend.
/**
 * Uses hipSPARSE for matrix operations and Thrust (rocThrust) for vector
 * operations.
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
    class DirectSolver = solver::hip_skyline_lu<real>,
    typename Col = int,
    typename Ptr = Col
    >
struct hip {
    typedef typename math::scalar_of<real>::type scalar_type;

    static_assert(
            std::is_same<scalar_type, float>::value ||
            std::is_same<scalar_type, double>::value,
            "Unsupported value type for hip backend"
            );

    typedef real value_type;
    typedef ptrdiff_t col_type;
    typedef ptrdiff_t ptr_type;
    typedef typename std::conditional<
        math::static_rows<real>::value == 1,
        hip_matrix<real, Col, Ptr>,
        device_block_matrix<real, Col, Ptr>
        >::type matrix;
    typedef thrust::device_vector<scalar_type> vector;
    typedef typename detail::host_to_device<real>::type matrix_diagonal;
    typedef DirectSolver direct_solver;

    struct provides_row_iterator : std::false_type {};

    /// Backend parameters.
    typedef hip_params params;

    static std::string name() { return "hip"; }

    /// Copy matrix from builtin backend.
    static std::shared_ptr<matrix>
    copy_matrix(std::shared_ptr< typename builtin<real>::matrix > A, const params &prm)
    {
        auto M = copy_matrix(*A, prm, std::integral_constant<bool, math::static_rows<real>::value == 1>());
        if (prm.reuse_pattern) M->data().pattern = detail::ordered_pattern(*A);
        return M;
    }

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

    /// Create matrix that refers to the data already residing on the device.
    static std::shared_ptr<matrix>
    copy_matrix(std::shared_ptr< device_csr<real, Col, Ptr> > A, const params &prm)
    {
        auto M = share_matrix(A, prm, std::integral_constant<bool, math::static_rows<real>::value == 1>());
        A->view = M;
        return M;
    }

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

        gather(size_t /*src_size*/, const std::vector<ptrdiff_t> &I, const params&)
            : I(detail::expand_index(I, math::static_rows<real>::value)), T(this->I.size())
        { }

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
            return std::make_shared<matrix>(rows(A), cols(A), A.ptr, A.col, A.val, prm.hipsparse_handle);
        }

        static std::shared_ptr<matrix>
        copy_matrix(const typename builtin<real>::matrix &A, const params&, std::false_type) {
            return std::make_shared<matrix>(A);
        }

        static std::shared_ptr<matrix>
        share_matrix(std::shared_ptr< device_csr<real, Col, Ptr> > A, const params &prm, std::true_type) {
            return std::make_shared<matrix>(A, prm.hipsparse_handle);
        }

        static std::shared_ptr<matrix>
        share_matrix(std::shared_ptr< device_csr<real, Col, Ptr> > A, const params&, std::false_type) {
            return std::make_shared<matrix>(A);
        }
};

template <typename T1, class D1, typename T2, class D2, typename C, typename P>
struct backends_compatible< hip<T1, D1, C, P>, hip<T2, D2, C, P> >
    : std::integral_constant<bool, math::static_rows<T1>::value == math::static_rows<T2>::value>
{};

namespace detail {

template <typename V, class DirectSolver, typename C, typename P>
struct scalar_vectors< hip<V, DirectSolver, C, P> > : std::true_type {
    typedef typename math::scalar_of<V>::type scalar;
    typedef hip<scalar,
            typename std::conditional<math::static_rows<V>::value == 1,
                DirectSolver, solver::hip_skyline_lu<scalar>>::type,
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
    Alpha, hip_matrix<V, C, P>, thrust::device_vector<V>,
    Beta,  thrust::device_vector<V>
    >
{
    typedef hip_matrix<V, C, P> matrix;
    typedef thrust::device_vector<V> vector;

    static void apply(Alpha alpha, const matrix &A, const vector &x,
            Beta beta, vector &y)
    {
        A.spmv(alpha, x, beta, y);
    }
};

template < typename V, typename C, typename P >
struct residual_impl<
    hip_matrix<V, C, P>,
    thrust::device_vector<V>,
    thrust::device_vector<V>,
    thrust::device_vector<V>
    >
{
    typedef hip_matrix<V, C, P> matrix;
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
    Alpha, hip_matrix<V, C, P>, thrust::device_vector<X>,
    Beta,  thrust::device_vector<Y>
    >
{
    static void apply(Alpha alpha, const hip_matrix<V, C, P> &A, const thrust::device_vector<X> &x,
            Beta beta, thrust::device_vector<Y> &y)
    {
        A.apply(alpha, x, beta, y, y);
    }
};

template < typename V, typename C, typename P, typename F, typename X, typename R >
struct residual_impl<
    hip_matrix<V, C, P>,
    thrust::device_vector<F>,
    thrust::device_vector<X>,
    thrust::device_vector<R>
    >
{
    static void apply(const thrust::device_vector<F> &rhs, const hip_matrix<V, C, P> &A,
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

class hip_event {
    public:
        hip_event() : e(create_event(), backend::detail::hip_deleter()) { }

        float operator-(hip_event tic) const {
            float delta;
            AMGCL_CALL_HIP( hipEventSynchronize(e.get()) );
            AMGCL_CALL_HIP( hipEventElapsedTime(&delta, tic.e.get(), e.get()) );
            return delta / 1000.0f;
        }
    private:
        std::shared_ptr<std::remove_pointer<hipEvent_t>::type> e;

        static hipEvent_t create_event() {
            hipEvent_t e;
            AMGCL_CALL_HIP( hipEventCreate(&e) );
            AMGCL_CALL_HIP( hipEventRecord(e, 0) );
            return e;
        }
};

struct hip_clock {
    typedef hip_event value_type;

    static const char* units() { return "s"; }

    hip_event current() const {
        return hip_event();
    }
};

} // namespace backend
} // namespace amgcl

#endif
