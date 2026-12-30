#ifndef AMGCL_SOLVER_DEVICE_DENSE_HPP
#define AMGCL_SOLVER_DEVICE_DENSE_HPP

/**
 * \file   amgcl/solver/device_dense.hpp
 * \brief  Coarse level solver for the CUDA and HIP backends that stays on the device.
 *
 * Include after either amgcl/backend/cuda.hpp or amgcl/backend/hip.hpp.
 */

#include <algorithm>
#include <cmath>
#include <memory>
#include <utility>
#include <vector>

#include <amgcl/backend/builtin.hpp>
#include <amgcl/backend/detail/thrust_ops.hpp>
#include <amgcl/util.hpp>

#include <thrust/copy.h>
#include <thrust/device_vector.h>
#include <thrust/for_each.h>
#include <thrust/iterator/counting_iterator.h>

namespace amgcl {
namespace solver {

namespace detail {

// x = A * b for a dense matrix stored by columns.
template <typename V, typename B, typename X>
struct dense_product_kernel {
    ptrdiff_t n;
    const V *a;
    const B *b;
    X       *x;

    __host__ __device__ void operator()(ptrdiff_t i) const {
        V s = V();
        for(ptrdiff_t j = 0; j < n; ++j) s += a[j * n + i] * static_cast<V>(b[j]);
        x[i] = static_cast<X>(s);
    }
};

/// Inverse of a dense n x n matrix stored by rows, in place.
/** Gauss-Jordan elimination with partial pivoting. */
inline void invert_dense(ptrdiff_t n, std::vector<double> &a) {
    std::vector<ptrdiff_t> pivot(n);

    double norm = 0;
    for(double v : a) norm = (std::max)(norm, std::abs(v));

    for(ptrdiff_t k = 0; k < n; ++k) {
        ptrdiff_t p = k;
        for(ptrdiff_t i = k + 1; i < n; ++i)
            if (std::abs(a[i * n + k]) > std::abs(a[p * n + k])) p = i;
        pivot[k] = p;

        const double d = a[p * n + k];
        precondition(std::isfinite(d) && std::abs(d) > 1e-300 && std::abs(d) > 1e-16 * norm,
                "Singular matrix on the coarsest level");

        if (p != k) std::swap_ranges(&a[k * n], &a[k * n] + n, &a[p * n]);

        double *ak = &a[k * n];
        ak[k] = 1;
        for(ptrdiff_t j = 0; j < n; ++j) ak[j] /= d;

#pragma omp parallel for if (n > 128)
        for(ptrdiff_t i = 0; i < n; ++i) {
            if (i == k) continue;
            double *ai = &a[i * n];
            const double f = ai[k];
            if (f == 0) continue;
            ai[k] = 0;
            for(ptrdiff_t j = 0; j < n; ++j) ai[j] -= f * ak[j];
        }
    }

    for(ptrdiff_t k = n; k-- > 0; )
        if (pivot[k] != k)
            for(ptrdiff_t i = 0; i < n; ++i)
                std::swap(a[i * n + k], a[i * n + pivot[k]]);
}

} // namespace detail

/// Solves the coarsest level with the explicit inverse of the matrix.
/**
 * The default solver copies the right-hand side to the host memory, and the
 * solution back to the device, on each visit to the coarsest level. This one
 * takes a single kernel (dense matrix-vector product), and does not make the
 * host wait. The matrix may be nonsymmetric, and may have block values. The
 * inverse is computed on the host during the setup.
 *
 * The memory and the work are quadratic in the size of the matrix, so the
 * default for coarse_enough is lower than that of the other direct solvers.
 *
 * \code
 * typedef amgcl::backend::cuda<double, amgcl::solver::device_dense<double>> Backend;
 * \endcode
 */
template <class T>
class device_dense {
    public:
        typedef typename math::scalar_of<T>::type scalar_type;
        static const int block_size = math::static_rows<T>::value;

        /// The solution is overwritten.
        static const bool uses_initial_guess = false;

        /// Number of rows that is small enough for the solver.
        static size_t coarse_enough() { return 512 / block_size; }

        template <class Matrix, class Params>
        device_dense(std::shared_ptr<Matrix> A, const Params&)
            : n(backend::rows(*A) * block_size)
        {
            const std::vector<scalar_type> t = invert(*A);
            inverse = thrust::device_vector<scalar_type>(t.begin(), t.end());
        }

        /// Replaces the inverse with the one of another matrix of the same size.
        template <typename V, typename C, typename P>
        bool update(const backend::crs<V, C, P> &A) {
            if (static_cast<ptrdiff_t>(backend::rows(A) * block_size) != n) return false;
            const std::vector<scalar_type> t = invert(A);
            thrust::copy(t.begin(), t.end(), inverse.begin());
            return true;
        }

        /// The vectors should not overlap.
        template <typename V1, typename V2>
        void operator()(const thrust::device_vector<V1> &rhs, thrust::device_vector<V2> &x) const {
            detail::dense_product_kernel<scalar_type, V1, V2> k = {
                n, backend::detail::raw_data(inverse),
                backend::detail::raw_data(rhs), backend::detail::raw_data(x)
            };
            thrust::for_each(backend::detail::kernel_policy(),
                    thrust::counting_iterator<ptrdiff_t>(0),
                    thrust::counting_iterator<ptrdiff_t>(n), k);
        }

        size_t bytes() const { return backend::bytes(inverse); }

    private:
        ptrdiff_t n;
        thrust::device_vector<scalar_type> inverse;

        // The inverse stored by columns.
        template <class Matrix>
        std::vector<scalar_type> invert(const Matrix &A) const {
            const int B = block_size;
            std::vector<double> a(n * n, 0.0);

            for(size_t i = 0; i < A.nrows; ++i) {
                for(auto j = A.ptr[i]; j < A.ptr[i+1]; ++j) {
                    const scalar_type *v = reinterpret_cast<const scalar_type*>(&A.val[j]);
                    for(int k = 0; k < B; ++k)
                        for(int l = 0; l < B; ++l)
                            a[(i * B + k) * n + A.col[j] * B + l] += v[k * B + l];
                }
            }

            detail::invert_dense(n, a);

            std::vector<scalar_type> t(n * n);
            for(ptrdiff_t i = 0; i < n; ++i)
                for(ptrdiff_t j = 0; j < n; ++j)
                    t[j * n + i] = static_cast<scalar_type>(a[i * n + j]);
            return t;
        }
};

} // namespace solver
} // namespace amgcl

#endif
