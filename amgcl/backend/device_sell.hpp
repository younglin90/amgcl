#ifndef AMGCL_BACKEND_DEVICE_SELL_HPP
#define AMGCL_BACKEND_DEVICE_SELL_HPP

/**
 * \file   amgcl/backend/device_sell.hpp
 * \brief  Matrices in the sliced ELLPACK format for the CUDA and HIP backends.
 *
 * Include after either amgcl/backend/cuda.hpp or amgcl/backend/hip.hpp.
 *
 * The rows are stored in slices, see M. Kreutzer, G. Hager, G. Wellein,
 * H. Fehske, A. R. Bishop, A unified sparse matrix data format for efficient
 * general sparse matrix-vector multiplication on modern processors with wide
 * SIMD units, SIAM J. Sci. Comput. 36 (2014) C401-C423. The columns are 16-bit
 * distances to the smallest column in the same position of the slice, and the
 * values may be stored with reduced precision, so that a nonzero takes 4 bytes
 * instead of 8 (float) or 12 (double).
 */

#include <cstdint>
#include <memory>
#include <type_traits>
#include <vector>

#include <amgcl/backend/builtin.hpp>
#include <amgcl/backend/detail/thrust_ops.hpp>
#include <amgcl/backend/device_setup.hpp>
#include <amgcl/util.hpp>

#include <thrust/copy.h>
#include <thrust/device_vector.h>
#include <thrust/execution_policy.h>
#include <thrust/functional.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/reduce.h>
#include <thrust/scan.h>
#include <thrust/sequence.h>
#include <thrust/sort.h>

namespace amgcl {
namespace backend {

/// 16-bit number with the range of the single precision and 8 significant bits.
/** Same as bfloat16, but may also be used in the device code. */
struct device_bfloat16 {
    uint16_t bits;

    device_bfloat16() = default;

    __host__ __device__ explicit device_bfloat16(float v) {
        word w;
        w.f = v;
        // Adding to a NaN could turn it into a zero.
        bits = static_cast<uint16_t>(v == v ? (w.u + 0x7fff + (w.u >> 16 & 1)) >> 16 : 0x7fc0);
    }

    __host__ __device__ explicit device_bfloat16(double v) : device_bfloat16(static_cast<float>(v)) {}

    __host__ __device__ operator float() const {
        word w;
        w.u = static_cast<uint32_t>(bits) << 16;
        return w.f;
    }

    private:
        union word { float f; uint32_t u; };
};

namespace detail {

static const int device_slice  = 32;  // Rows in a slice.
static const int device_window = 256; // Rows are only sorted within a window.

// The row of the matrix that is stored in the given position.
/* perm is null when the rows are not sorted. */
__host__ __device__ inline ptrdiff_t sell_row(const uint8_t *perm, ptrdiff_t k) {
    return perm ? k / device_window * device_window + perm[k] : k;
}

/// Raw pointers to the matrix data, may be passed to the device code.
/**
 * slot[s] is the number of columns in the slices before s, so that the values
 * of the slice start with slot[s] * device_slice. The columns of the slice are
 * long (32 bits or whatever the backend uses) when start[s] is negative. These
 * start with the slot ~start[s] of `wide`. Otherwise, the columns are the sums
 * of `base`, which has one element per slot, and `narrow`. Both start with the
 * slot start[s].
 */
template <typename T, typename C, typename P>
struct sell_device_view {
    ptrdiff_t      nrows;
    const P        *slot;
    const P        *start;
    const C        *base;
    const uint16_t *narrow;
    const C        *wide;
    const T        *val;
    const uint8_t  *perm;
};

// z = alpha * A * x + beta * w, with N x N blocks in A.
template <int N, typename T, typename C, typename P, typename X, typename W, typename Z, typename S>
struct sell_kernel {
    sell_device_view<T, C, P> A;
    const X *x;
    const W *w;
    Z       *z;
    S alpha, beta;

    __host__ __device__ void operator()(ptrdiff_t k) const {
        const ptrdiff_t s = k / device_slice;
        const ptrdiff_t r = k % device_slice;

        const ptrdiff_t beg   = A.slot[s];
        const ptrdiff_t width = A.slot[s+1] - beg;
        const ptrdiff_t start = A.start[s];

        S sum[N];
        for(int i = 0; i < N; ++i) sum[i] = S();

        const T *v = A.val + beg * device_slice * N * N + r;

        if (start >= 0) {
            const C        *b = A.base + start;
            const uint16_t *c = A.narrow + start * device_slice + r;
            for(ptrdiff_t j = 0; j < width; ++j)
                add(v + j * device_slice * N * N,
                        static_cast<ptrdiff_t>(b[j]) + c[j * device_slice], sum);
        } else {
            const C *c = A.wide + ~start * device_slice + r;
            for(ptrdiff_t j = 0; j < width; ++j)
                add(v + j * device_slice * N * N, c[j * device_slice], sum);
        }

        const ptrdiff_t row = sell_row(A.perm, k) * N;
        for(int i = 0; i < N; ++i) {
            // Do not touch the (possibly uninitialized) vector when beta is zero.
            if (beta != S())
                z[row + i] = static_cast<Z>(alpha * sum[i] + beta * static_cast<S>(w[row + i]));
            else
                z[row + i] = static_cast<Z>(alpha * sum[i]);
        }
    }

    __host__ __device__ void add(const T *v, ptrdiff_t c, S *sum) const {
        for(int i = 0; i < N; ++i)
            for(int l = 0; l < N; ++l)
                sum[i] += static_cast<S>(v[(i * N + l) * device_slice]) * static_cast<S>(x[c * N + l]);
    }
};

// Puts longer rows of a window first.
template <typename P>
struct sell_sort_key {
    const P *ptr;
    __host__ __device__ uint64_t operator()(ptrdiff_t i) const {
        const uint64_t len = ptr[i+1] - ptr[i];
        const uint64_t cut = UINT64_C(0xffffff);
        return static_cast<uint64_t>(i / device_window) << 24 | (cut - (len < cut ? len : cut));
    }
};

struct sell_perm_kernel {
    const ptrdiff_t *order;
    uint8_t *perm;
    __host__ __device__ void operator()(ptrdiff_t k) const {
        perm[k] = static_cast<uint8_t>(order[k] % device_window);
    }
};

// The length of the longest row of a slice.
template <typename P>
struct sell_width_kernel {
    ptrdiff_t nrows;
    const P *ptr;
    const uint8_t *perm;
    size_t *width;

    __host__ __device__ void operator()(ptrdiff_t s) const {
        size_t w = 0;
        for(ptrdiff_t k = s * device_slice, e = k + device_slice; k < e && k < nrows; ++k) {
            const ptrdiff_t i = sell_row(perm, k);
            const size_t len = ptr[i+1] - ptr[i];
            if (len > w) w = len;
        }
        width[s] = w;
    }
};

// Decides if the columns of a slice fit into 16 bits.
template <typename C, typename P>
struct sell_range_kernel {
    ptrdiff_t nrows;
    const P *ptr;
    const C *col;
    const uint8_t *perm;
    const P *slot;
    size_t *narrow;
    size_t *wide;

    __host__ __device__ void operator()(ptrdiff_t s) const {
        const ptrdiff_t width = slot[s+1] - slot[s];
        bool fits = true;
        for(ptrdiff_t j = 0; j < width && fits; ++j) {
            C lo, hi;
            sell_range(nrows, ptr, col, perm, s, j, lo, hi);
            fits = static_cast<uint64_t>(hi) - static_cast<uint64_t>(lo) < 65536;
        }
        narrow[s] = fits ? width : 0;
        wide[s]   = fits ? 0 : width;
    }

    // At least one of the rows is long enough.
    __host__ __device__ static void sell_range(
            ptrdiff_t nrows, const P *ptr, const C *col, const uint8_t *perm,
            ptrdiff_t s, ptrdiff_t j, C &lo, C &hi)
    {
        bool first = true;
        lo = hi = 0;
        for(ptrdiff_t k = s * device_slice, e = k + device_slice; k < e && k < nrows; ++k) {
            const ptrdiff_t i = sell_row(perm, k);
            if (j >= ptr[i+1] - ptr[i]) continue;
            const C c = col[ptr[i] + j];
            if (first || c < lo) lo = c;
            if (first || c > hi) hi = c;
            first = false;
        }
    }
};

template <typename P>
struct sell_start_kernel {
    const P *slot;
    const size_t *narrow;
    const size_t *wide;
    const size_t *is_wide;
    P *start;

    __host__ __device__ void operator()(ptrdiff_t s) const {
        start[s] = is_wide[s] ? ~static_cast<P>(wide[s]) : static_cast<P>(narrow[s]);
    }
};

// Copies the slice. The padding has zero values, and columns that do exist.
template <int N, typename V, typename T, typename C, typename P>
struct sell_fill_kernel {
    ptrdiff_t nrows;
    const P *ptr;
    const C *col;
    const V *val;
    const uint8_t *perm;
    const P *slot;
    const P *start;
    C        *base;
    uint16_t *narrow;
    C        *wide;
    T        *dst;

    __host__ __device__ void operator()(ptrdiff_t s) const {
        const ptrdiff_t beg   = slot[s];
        const ptrdiff_t width = slot[s+1] - beg;
        const ptrdiff_t b     = start[s];

        for(ptrdiff_t j = 0; j < width; ++j) {
            C lo, hi;
            sell_range_kernel<C, P>::sell_range(nrows, ptr, col, perm, s, j, lo, hi);
            if (b >= 0) base[b + j] = lo;

            for(ptrdiff_t r = 0; r < device_slice; ++r) {
                const ptrdiff_t k = s * device_slice + r;
                const ptrdiff_t i = k < nrows ? sell_row(perm, k) : 0;
                const bool exists = k < nrows && j < ptr[i+1] - ptr[i];
                const ptrdiff_t a = exists ? ptr[i] + j : 0;
                const C c = exists ? col[a] : lo;

                if (b >= 0)
                    narrow[(b + j) * device_slice + r] = static_cast<uint16_t>(c - lo);
                else
                    wide[(~b + j) * device_slice + r] = c;

                T *d = dst + (beg + j) * device_slice * N * N + r;
                for(int l = 0; l < N * N; ++l)
                    d[l * device_slice] = static_cast<T>(exists ? val[a * N * N + l] : V());
            }
        }
    }
};

// Overwrites the values of the row in the position k. Slots that are not used
// by the row get zeros. The flag is set when the row has other columns.
template <int N, typename V, typename T, typename C, typename P>
struct sell_update_kernel {
    sell_device_view<T, C, P> A;
    const P *ptr;
    const C *col;
    const V *val;
    T       *dst;
    int     *mismatch;

    __host__ __device__ void operator()(ptrdiff_t k) const {
        const ptrdiff_t s = k / device_slice;
        const ptrdiff_t r = k % device_slice;
        const ptrdiff_t i = sell_row(A.perm, k);

        const ptrdiff_t beg   = A.slot[s];
        const ptrdiff_t width = A.slot[s+1] - beg;
        const ptrdiff_t start = A.start[s];
        const ptrdiff_t len   = ptr[i+1] - ptr[i];

        if (len > width) { *mismatch = 1; return; }

        for(ptrdiff_t j = 0; j < width; ++j) {
            T *d = dst + (beg + j) * device_slice * N * N + r;
            if (j < len) {
                const ptrdiff_t a = ptr[i] + j;
                const ptrdiff_t c = start >= 0
                    ? static_cast<ptrdiff_t>(A.base[start + j]) + A.narrow[(start + j) * device_slice + r]
                    : static_cast<ptrdiff_t>(A.wide[(~start + j) * device_slice + r]);
                if (c != static_cast<ptrdiff_t>(col[a])) { *mismatch = 1; return; }
                for(int l = 0; l < N * N; ++l) d[l * device_slice] = static_cast<T>(val[a * N * N + l]);
            } else {
                for(int l = 0; l < N * N; ++l) d[l * device_slice] = static_cast<T>(V());
            }
        }
    }
};

} // namespace detail

/// Matrix in the sliced ELLPACK format in the device memory.
/**
 * \param real  Value type of the original matrix (a scalar or static_matrix).
 * \param Store Type used to store the (scalar) elements.
 *
 * The rows are sorted by their length within the windows of 256 rows when this
 * saves memory. A matrix is left in the CSR format when the padding would take
 * more space than the nonzeros, as may happen with a few very long rows.
 */
template <typename real, typename Store, typename Col, typename Ptr>
class device_sell_matrix {
    static_assert(
            math::static_rows<real>::value == math::static_cols<real>::value,
            "Only square blocks are supported"
            );
    public:
        typedef real value_type;
        typedef typename math::scalar_of<real>::type scalar_type;
        typedef device_csr<real, Col, Ptr> csr;
        static const int block_size = math::static_rows<real>::value;

        /// Converts the matrix. The rows should be sorted.
        explicit device_sell_matrix(std::shared_ptr<csr> A)
            : nrows(A->nrows), ncols(A->ncols), nnz(A->nnz)
        {
            const Ptr *ptr = detail::raw_data(A->ptr);
            const Col *col = detail::raw_data(A->col);

            const size_t n = (nrows + detail::device_slice - 1) / detail::device_slice;

            thrust::device_vector<size_t> width(n + 1, 0);
            size_t slots = find_width(ptr, 0, width);

            // The sorted version has a random access to the output vector.
            if (padding(slots) > 0.1) {
                thrust::device_vector<uint8_t> p(nrows);
                {
                    detail::sell_sort_key<Ptr> k = { ptr };
                    thrust::device_vector<uint64_t> key(nrows);
                    thrust::device_vector<ptrdiff_t> order(nrows);
                    thrust::transform(thrust::device,
                            thrust::counting_iterator<ptrdiff_t>(0),
                            thrust::counting_iterator<ptrdiff_t>(nrows),
                            key.begin(), k);
                    thrust::sequence(order.begin(), order.end());
                    thrust::stable_sort_by_key(key.begin(), key.end(), order.begin());
                    detail::sell_perm_kernel s = { detail::raw_data(order), detail::raw_data(p) };
                    detail::for_each_index(nrows, s);
                }

                thrust::device_vector<size_t> w(n + 1, 0);
                const size_t m = find_width(ptr, detail::raw_data(p), w);
                if (m < 0.9 * slots) {
                    slots = m;
                    width.swap(w);
                    perm.swap(p);
                }
            }

            if (padding(slots) > 1) {
                perm.clear();
                perm.shrink_to_fit();
                fallback = A;
                return;
            }

            detail::sizes_to_pointers(width, slot);

            thrust::device_vector<size_t> cn(n + 1, 0), cw(n + 1, 0);
            {
                detail::sell_range_kernel<Col, Ptr> k = {
                    static_cast<ptrdiff_t>(nrows), ptr, col, row_order(), detail::raw_data(slot),
                    detail::raw_data(cn), detail::raw_data(cw)
                };
                detail::for_each_index(n, k);
            }

            thrust::device_vector<size_t> is_wide(cw);
            thrust::exclusive_scan(cn.begin(), cn.end(), cn.begin(), size_t(0));
            thrust::exclusive_scan(cw.begin(), cw.end(), cw.begin(), size_t(0));

            start.resize(n);
            {
                detail::sell_start_kernel<Ptr> k = {
                    detail::raw_data(slot), detail::raw_data(cn), detail::raw_data(cw),
                    detail::raw_data(is_wide), detail::raw_data(start)
                };
                detail::for_each_index(n, k);
            }

            const size_t short_slots = cn.back(), long_slots = cw.back();
            base.resize(short_slots);
            narrow.resize(short_slots * detail::device_slice);
            wide.resize(long_slots * detail::device_slice);
            val.resize(slots * detail::device_slice * block_size * block_size);

            detail::sell_fill_kernel<block_size, scalar_type, Store, Col, Ptr> k = {
                static_cast<ptrdiff_t>(nrows), ptr, col, detail::raw_data(A->val), row_order(),
                detail::raw_data(slot), detail::raw_data(start),
                detail::raw_data(base), detail::raw_data(narrow), detail::raw_data(wide),
                detail::raw_data(val)
            };
            detail::for_each_index(n, k);
        }

        /// Remembers the pattern of the host matrix this one is a copy of.
        void set_pattern(std::uint64_t p) {
            pattern = p;
            if (fallback) fallback->pattern = p;
        }

        /// Copies the values of a host matrix with the known pattern.
        /**
         * The values are put in order on the host, so that only the array with
         * the elements is sent to the device. Returns false if the pattern has
         * changed, or was not set. The rows should be sorted.
         */
        template <typename C, typename P>
        bool update(const crs<real, C, P> &A) {
            if (fallback) return fallback->update(A);

            if (!pattern || nrows != A.nrows || ncols != A.ncols || nnz != A.nnz ||
                    pattern != detail::ordered_pattern(A)) return false;

            const ptrdiff_t n = slot.size() - 1;
            if (host_slot.empty()) {
                host_slot.resize(slot.size());
                host_perm.resize(perm.size());
                thrust::copy(slot.begin(), slot.end(), host_slot.begin());
                thrust::copy(perm.begin(), perm.end(), host_perm.begin());
            }

            static const int B = block_size * block_size, L = detail::device_slice;
            const uint8_t *order = host_perm.empty() ? 0 : host_perm.data();
            const scalar_type *a = reinterpret_cast<const scalar_type*>(A.val);

            std::unique_ptr<Store[]> v(new Store[val.size()]);

#pragma omp parallel for
            for(ptrdiff_t s = 0; s < n; ++s) {
                const ptrdiff_t width = host_slot[s+1] - host_slot[s];
                Store *d = v.get() + host_slot[s] * L * B;
                for(ptrdiff_t r = 0; r < L; ++r) {
                    const ptrdiff_t k = s * L + r;
                    ptrdiff_t beg = 0, len = 0;
                    if (k < static_cast<ptrdiff_t>(nrows)) {
                        const ptrdiff_t i = detail::sell_row(order, k);
                        beg = A.ptr[i];
                        len = A.ptr[i+1] - beg;
                    }
                    for(ptrdiff_t j = 0; j < width; ++j)
                        for(int l = 0; l < B; ++l)
                            d[(j * B + l) * L + r] = static_cast<Store>(
                                    j < len ? a[(beg + j) * B + l] : scalar_type());
                }
            }

            thrust::copy(v.get(), v.get() + val.size(), val.begin());
            return true;
        }

        /// Copies the values of a matrix in the device memory.
        /** Returns false if the columns differ, the values are not usable then. */
        bool update(const csr &A) {
            if (fallback) return fallback.get() == &A;
            if (nrows != A.nrows || ncols != A.ncols || nnz != A.nnz) return false;

            if (mismatch.empty()) mismatch.resize(1, 0);

            detail::sell_update_kernel<block_size, scalar_type, Store, Col, Ptr> k = {
                view(), detail::raw_data(A.ptr), detail::raw_data(A.col), detail::raw_data(A.val),
                detail::raw_data(val), detail::raw_data(mismatch)
            };
            detail::for_each_index(nrows, k);

            if (mismatch[0] == 0) return true;
            mismatch.clear();
            return false;
        }

        /// z = alpha * A * x + beta * w
        template <typename X, typename W, typename Z>
        void apply(
                double alpha, const thrust::device_vector<X> &x,
                double beta,  const thrust::device_vector<W> &w,
                thrust::device_vector<Z> &z
                ) const
        {
            if (fallback) {
                detail::csr_apply<block_size>(nrows,
                        fallback->ptr, fallback->col, fallback->val, alpha, x, beta, w, z);
                return;
            }

            typedef typename std::common_type<X, W>::type S;

            detail::sell_kernel<block_size, Store, Col, Ptr, X, W, Z, S> k = {
                view(),
                detail::raw_data(x), detail::raw_data(w), detail::raw_data(z),
                static_cast<S>(alpha), static_cast<S>(beta)
            };

            thrust::for_each(detail::kernel_policy(),
                    thrust::counting_iterator<ptrdiff_t>(0),
                    thrust::counting_iterator<ptrdiff_t>(nrows),
                    k);
        }

        size_t rows()     const { return nrows; }
        size_t cols()     const { return ncols; }
        size_t nonzeros() const { return nnz;   }

        size_t bytes() const {
            if (fallback) return fallback->bytes();
            return sizeof(Ptr) * (slot.size() + start.size())
                 + sizeof(Col) * (base.size() + wide.size())
                 + sizeof(uint16_t) * narrow.size()
                 + sizeof(Store) * val.size()
                 + perm.size();
        }

        /// Is the matrix stored in the CSR format?
        bool is_csr() const { return static_cast<bool>(fallback); }

        /// Are the rows sorted by length?
        bool is_sorted() const { return !perm.empty(); }

        /// Number of columns stored with the full precision.
        size_t long_columns() const { return wide.size(); }

    private:
        size_t nrows, ncols, nnz;

        thrust::device_vector<Ptr>      slot, start;
        thrust::device_vector<Col>      base, wide;
        thrust::device_vector<uint16_t> narrow;
        thrust::device_vector<Store>    val;
        thrust::device_vector<uint8_t>  perm;

        std::shared_ptr<csr> fallback;

        // Only used by update().
        std::uint64_t pattern = 0;
        std::vector<Ptr>     host_slot;
        std::vector<uint8_t> host_perm;
        thrust::device_vector<int> mismatch;

        detail::sell_device_view<Store, Col, Ptr> view() const {
            detail::sell_device_view<Store, Col, Ptr> v = {
                static_cast<ptrdiff_t>(nrows),
                detail::raw_data(slot), detail::raw_data(start), detail::raw_data(base),
                detail::raw_data(narrow), detail::raw_data(wide), detail::raw_data(val),
                row_order()
            };
            return v;
        }

        const uint8_t* row_order() const { return perm.empty() ? 0 : detail::raw_data(perm); }

        double padding(size_t slots) const {
            return nnz ? 1.0 * slots * detail::device_slice / nnz - 1 : 0.0;
        }

        // Returns the sum over the slices.
        size_t find_width(const Ptr *ptr, const uint8_t *p, thrust::device_vector<size_t> &width) const {
            detail::sell_width_kernel<Ptr> k = {
                static_cast<ptrdiff_t>(nrows), ptr, p, detail::raw_data(width)
            };
            detail::for_each_index(width.size() - 1, k);
            return thrust::reduce(width.begin(), width.end(), size_t(0));
        }
};

/// Adapter for the CUDA and HIP backends that keeps the matrices in the sliced ELLPACK format.
/**
 * \param Backend Either cuda<> or hip<>. The vectors are the same as in there.
 * \param Store   Type used to store the elements of the matrices. With
 *                device_bfloat16 a nonzero takes 4 bytes, but the matrices are
 *                rounded to 8 significant bits. This only makes sense for a
 *                preconditioner, and the iterative solver needs its own copy of
 *                the system matrix.
 *
 * \code
 * typedef amgcl::backend::cuda<double> SBackend;
 * typedef amgcl::backend::device_sell<
 *     amgcl::backend::cuda<float>, amgcl::backend::device_bfloat16> PBackend;
 * typedef amgcl::make_solver<
 *     amgcl::amg<PBackend, amgcl::coarsening::smoothed_aggregation, amgcl::relaxation::spai0>,
 *     amgcl::solver::cg<SBackend>
 *     > Solver;
 *
 * Solver solve(A, prm, bprm);
 * auto G = SBackend::copy_matrix(std::make_shared<
 *     amgcl::backend::builtin<double>::matrix>(A), bprm);
 * std::tie(iters, error) = solve(*G, rhs, x);
 * \endcode
 *
 * Use device_setup< device_sell<...> > in order to also construct the
 * hierarchy on the device.
 */
template <class Backend, typename Store = typename math::scalar_of<typename Backend::value_type>::type>
struct device_sell : public Backend {
    typedef typename Backend::value_type value_type;
    typedef typename Backend::params     params;

    typedef typename detail::device_matrix<Backend>::type csr;
    typedef device_sell_matrix<value_type, Store, typename csr::col_type, typename csr::ptr_type> matrix;

    static std::string name() { return Backend::name() + " (sliced ELLPACK)"; }

    static std::shared_ptr<matrix>
    copy_matrix(std::shared_ptr< typename builtin<value_type>::matrix > A, const params &prm) {
        auto M = std::make_shared<matrix>(std::make_shared<csr>(*A));
        if (detail::reuse_pattern(prm)) M->set_pattern(detail::ordered_pattern(*A));
        return M;
    }

    /// Copies the values of A to M if the matrices have the same nonzero pattern.
    /** See cuda::update_matrix(). */
    template <class Matrix>
    static bool update_matrix(matrix &M, const Matrix &A, const params &prm) {
        return detail::reuse_pattern(prm) && M.update(A);
    }

    static std::shared_ptr<matrix>
    copy_matrix(std::shared_ptr<csr> A, const params&) {
        return std::make_shared<matrix>(A);
    }
};

/// The hierarchy may be used with the vectors of the same kind of the backend.
template <class B1, typename S1, class B2, typename S2>
struct backends_compatible< device_sell<B1, S1>, device_sell<B2, S2> > : backends_compatible<B1, B2> {};

template <class B1, typename S1, class B2>
struct backends_compatible< device_sell<B1, S1>, B2 > : backends_compatible<B1, B2> {};

template <class B1, class B2, typename S2>
struct backends_compatible< B1, device_sell<B2, S2> > : backends_compatible<B1, B2> {};

template <class B1, typename S1, class B2>
struct backends_compatible< device_sell<B1, S1>, device_setup<B2> > : backends_compatible<device_sell<B1, S1>, B2> {};

template <class B1, class B2, typename S2>
struct backends_compatible< device_setup<B1>, device_sell<B2, S2> > : backends_compatible<B1, device_sell<B2, S2>> {};

template <class B, typename S>
struct approximate_matrix< device_sell<B, S> >
    : std::integral_constant<bool,
        !std::is_same<S, typename math::scalar_of<typename B::value_type>::type>::value>
{};

namespace detail {

template <class B, typename S>
struct device_matrix< device_sell<B, S> > : device_matrix<B> {};

// The matrices are converted, so nothing is shared with the setup.
template <class B, typename S>
struct solve_shares_csr< device_sell<B, S> > : std::false_type {};

template <class B, typename S>
struct scalar_vectors< device_sell<B, S> > : std::true_type {
    typedef device_sell<typename scalar_vectors<B>::type, S> type;
    static const int precision = 16 * sizeof(typename math::scalar_of<typename B::value_type>::type) + sizeof(S);
};

} // namespace detail

//---------------------------------------------------------------------------
// Backend interface implementation
//---------------------------------------------------------------------------
template <typename Alpha, typename B, typename S, typename C, typename P, typename X, typename Beta, typename Y>
struct spmv_impl<
    Alpha, device_sell_matrix<B, S, C, P>, thrust::device_vector<X>,
    Beta,  thrust::device_vector<Y>
    >
{
    static void apply(
            Alpha alpha, const device_sell_matrix<B, S, C, P> &A, const thrust::device_vector<X> &x,
            Beta beta, thrust::device_vector<Y> &y)
    {
        A.apply(alpha, x, beta, y, y);
    }
};

template <typename B, typename S, typename C, typename P, typename F, typename X, typename R>
struct residual_impl<
    device_sell_matrix<B, S, C, P>,
    thrust::device_vector<F>,
    thrust::device_vector<X>,
    thrust::device_vector<R>
    >
{
    static void apply(
            const thrust::device_vector<F> &rhs, const device_sell_matrix<B, S, C, P> &A,
            const thrust::device_vector<X> &x, thrust::device_vector<R> &r)
    {
        A.apply(-1, x, 1, rhs, r);
    }
};

} // namespace backend
} // namespace amgcl

#endif
