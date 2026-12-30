#ifndef AMGCL_RELAXATION_MULTICOLOR_DILU_HPP
#define AMGCL_RELAXATION_MULTICOLOR_DILU_HPP

/**
 * \file   amgcl/relaxation/multicolor_dilu.hpp
 * \brief  Multicolor DILU relaxation for the CUDA and HIP backends.
 *
 * Include after either amgcl/backend/cuda.hpp or amgcl/backend/hip.hpp.
 */

#include <cstdint>
#include <memory>
#include <type_traits>
#include <vector>

#include <amgcl/backend/builtin.hpp>
#include <amgcl/backend/device_setup.hpp>
#include <amgcl/backend/detail/thrust_ops.hpp>
#include <amgcl/backend/detail/thrust_setup.hpp>
#include <amgcl/util.hpp>

#include <thrust/copy.h>
#include <thrust/count.h>
#include <thrust/device_vector.h>
#include <thrust/for_each.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/reduce.h>
#include <thrust/sequence.h>
#include <thrust/sort.h>

namespace amgcl {
namespace relaxation {
namespace detail {

namespace bd = backend::detail;

// Gives a color to the uncolored nodes with the largest random priority among
// their uncolored neighbors. The color is the smallest one that is not taken
// by the neighbors, among the 64 colors that start from `base`. The nodes that
// have no free color left are postponed until the next base.
template <typename C, typename P>
struct color_kernel {
    // The matrix and its transpose
    const P *ptr[2];
    const C *col[2];
    int      patterns;
    int      base;
    const int *src;
    int       *dst;

    __host__ __device__ static bool precedes(ptrdiff_t i, ptrdiff_t j) {
        const uint64_t a = bd::hash_index(i), b = bd::hash_index(j);
        return a > b || (a == b && i > j);
    }

    __host__ __device__ void operator()(ptrdiff_t i) const {
        dst[i] = src[i];
        if (src[i] >= 0) return;

        uint64_t taken = 0;
        for(int t = 0; t < patterns; ++t) {
            for(P j = ptr[t][i]; j < ptr[t][i+1]; ++j) {
                const ptrdiff_t c = col[t][j];
                if (c == i) continue;
                const int k = src[c];
                if (k < 0) {
                    // Those with k == -2 get larger colors later.
                    if (k == -1 && precedes(c, i)) return;
                } else if (k >= base) {
                    taken |= UINT64_C(1) << (k - base);
                }
            }
        }

        for(int k = 0; k < 64; ++k) {
            if (!(taken >> k & 1)) {
                dst[i] = base + k;
                return;
            }
        }
        dst[i] = -2;
    }
};

struct color_is   { int c; __host__ __device__ bool operator()(int k) const { return k == c; } };
struct next_base  { __host__ __device__ int operator()(int k) const { return k == -2 ? -1 : k; } };

// Counts the nonzeros that have no counterpart in the transposed matrix.
template <typename C, typename P>
struct one_sided_kernel {
    const P *ptr;
    const C *col;
    __host__ __device__ size_t operator()(ptrdiff_t i) const {
        size_t n = 0;
        for(P j = ptr[i]; j < ptr[i+1]; ++j)
            if (bd::find_element(ptr, col, col[j], i) == ptr[col[j]+1]) ++n;
        return n;
    }
};

// The rows of the sweep matrix: (order[k], order[k]) is left out.
template <typename C, typename P>
struct sweep_size_kernel {
    const P *ptr;
    const C *col;
    const C *order;
    size_t  *size;
    __host__ __device__ void operator()(ptrdiff_t k) const {
        const ptrdiff_t i = order[k];
        size[k] = ptr[i+1] - ptr[i] - (bd::find_diagonal(ptr, col, i) < ptr[i+1] ? 1 : 0);
    }
};

// Copies the nonzeros with the lower colors, then the ones with the higher colors.
template <typename C, typename P, typename V>
struct sweep_fill_kernel {
    const P *ptr;
    const C *col;
    const V *val;
    const C *order;
    const int *color;
    const P *s_ptr;
    P       *s_mid;
    C       *s_col;
    V       *s_val;

    __host__ __device__ void operator()(ptrdiff_t k) const {
        const ptrdiff_t i = order[k];
        P h = s_ptr[k];
        for(int upper = 0; upper < 2; ++upper) {
            for(P j = ptr[i]; j < ptr[i+1]; ++j) {
                const C c = col[j];
                if (c == i || (color[c] > color[i]) != (upper == 1)) continue;
                s_col[h] = c;
                s_val[h] = val[j];
                ++h;
            }
            if (!upper) s_mid[k] = h;
        }
    }
};

// Inverted pivots E_i = a_ii - sum(a_ij E_j^-1 a_ji), where j has a lower color.
template <typename C, typename P, typename V>
struct dilu_pivot_kernel {
    const P *ptr;
    const C *col;
    const V *val;
    const C *order;
    const P *s_ptr;
    const P *s_mid;
    const C *s_col;
    const V *s_val;
    V       *dia;
    int     *bad;

    __host__ __device__ void operator()(ptrdiff_t k) const {
        const ptrdiff_t i = order[k];
        const P d = bd::find_diagonal(ptr, col, i);
        if (d == ptr[i+1] || val[d].is_zero()) {
            *bad = 1;
            dia[i] = V::constant_diagonal(1);
            return;
        }

        V s = val[d];
        for(P j = s_ptr[k]; j < s_mid[k]; ++j) {
            const C c = s_col[j];
            const P t = bd::find_element(ptr, col, c, i);
            if (t == ptr[c+1]) continue;
            V m = s_val[j] * (dia[c] * val[t]);
            for(int l = 0; l < int(sizeof(V) / sizeof(V::v[0])); ++l) s.v[l] -= m.v[l];
        }

        // Keep the original value in case of a breakdown.
        if (!(s.norm() > 1e-3f * val[d].norm())) s = val[d];
        dia[i] = s.inverse();
    }
};

// x_i = E_i^-1 (x_i - sum(a_ij x_j)) for the lower part,
// x_i = x_i - E_i^-1 sum(a_ij x_j)   for the upper one.
template <bool upper, int N, typename C, typename P, typename V, typename T>
struct dilu_sweep_kernel {
    const C *order;
    const P *beg;
    const P *end;
    const C *col;
    const V *val;
    const V *dia;
    T       *x;

    __host__ __device__ void operator()(ptrdiff_t k) const {
        T s[N];
        for(int i = 0; i < N; ++i) s[i] = T();

        for(P j = beg[k]; j < end[k]; ++j) {
            const T *y = x + static_cast<ptrdiff_t>(col[j]) * N;
            for(int i = 0; i < N; ++i)
                for(int l = 0; l < N; ++l)
                    s[i] += static_cast<T>(val[j].v[i * N + l]) * y[l];
        }

        const ptrdiff_t row = order[k];
        T *y = x + row * N;

        if (!upper) for(int i = 0; i < N; ++i) s[i] = y[i] - s[i];

        for(int i = 0; i < N; ++i) {
            T d = T();
            for(int l = 0; l < N; ++l) d += static_cast<T>(dia[row].v[i * N + l]) * s[l];
            if (upper) y[i] -= d; else y[i] = d;
        }
    }
};

} // namespace detail

/// Multicolor DILU smoother for the CUDA and HIP backends.
/**
 * The preconditioner has the form M = (E + L) E^-1 (E + U), where L and U are
 * the strictly triangular parts of the matrix, and the diagonal E is chosen so
 * that M and A have the same diagonal. This is the same as ILU(0) when there
 * are no triangles in the graph of the matrix.
 *
 * The unknowns are ordered by the colors of a graph coloring, so the solution
 * takes 2 * colors - 1 kernels, where the number of colors depends on the
 * stencil, but not on the size of the problem. The triangular solves with the
 * natural ordering need as many dependent steps as there are levels in the
 * graph, which is 3 n for a n^3 grid. The price is the slower convergence.
 *
 * The coloring is by M. T. Jones, P. E. Plassmann, A parallel graph coloring
 * heuristic, SIAM J. Sci. Comput. 14 (1993) 654-669. See also M. Naumov et al,
 * AmgX: A library for GPU accelerated algebraic multigrid and preconditioned
 * iterative methods, SIAM J. Sci. Comput. 37 (2015) S602-S626.
 *
 * Works with block values and with device_setup.
 *
 * \param Backend Either cuda<> or hip<>, or an adapter for those.
 * \ingroup relaxation
 */
template <class Backend>
struct multicolor_dilu {
    typedef typename Backend::value_type value_type;
    typedef typename math::scalar_of<value_type>::type scalar_type;
    typedef typename backend::detail::device_matrix<Backend>::type csr;
    static const int block_size = math::static_rows<value_type>::value;

    /// Relaxation parameters.
    struct params {
        /// Damping factor.
        scalar_type damping;

        params() : damping(1) {}

#ifndef AMGCL_NO_BOOST
        params(const boost::property_tree::ptree &p)
            : AMGCL_PARAMS_IMPORT_VALUE(p, damping)
        {
            check_params(p, {"damping"});
        }

        void get(boost::property_tree::ptree &p, const std::string &path) const {
            AMGCL_PARAMS_EXPORT_VALUE(p, path, damping);
        }
#endif
    } prm;

    /// \copydoc amgcl::relaxation::damped_jacobi::damped_jacobi
    template <class Matrix>
    multicolor_dilu(const Matrix &A, const params &prm, const typename Backend::params&)
        : prm(prm)
    {
        auto B = backend::setup_ops<csr>::create_matrix(A);
        sort_rows(*B);
        init(*B);
    }

    multicolor_dilu(const csr &A, const params &prm, const typename Backend::params&)
        : prm(prm)
    {
        // The rows of the matrices that are built on the device are sorted.
        init(A);
    }

    /// \copydoc amgcl::relaxation::damped_jacobi::apply_pre
    template <class Matrix, class VectorRHS, class VectorX, class VectorTMP>
    void apply_pre(
            const Matrix &A, const VectorRHS &rhs, VectorX &x, VectorTMP &tmp
            ) const
    {
        backend::residual(rhs, A, x, tmp);
        solve(tmp);
        backend::axpby(prm.damping, tmp, math::identity<scalar_type>(), x);
    }

    /// Same as apply_pre() with zero initial guess.
    template <class Matrix, class VectorRHS, class VectorX, class VectorTMP>
    void apply_pre_zero(
            const Matrix&, const VectorRHS &rhs, VectorX &x, VectorTMP &tmp
            ) const
    {
        backend::copy(rhs, tmp);
        solve(tmp);
        backend::axpby(prm.damping, tmp, math::zero<scalar_type>(), x);
    }

    /// \copydoc amgcl::relaxation::damped_jacobi::apply_post
    template <class Matrix, class VectorRHS, class VectorX, class VectorTMP>
    void apply_post(
            const Matrix &A, const VectorRHS &rhs, VectorX &x, VectorTMP &tmp
            ) const
    {
        apply_pre(A, rhs, x, tmp);
    }

    /// \copydoc amgcl::relaxation::damped_jacobi::apply
    template <class Matrix, class VectorRHS, class VectorX>
    void apply(const Matrix&, const VectorRHS &rhs, VectorX &x) const {
        backend::copy(rhs, x);
        solve(x);
    }

    /// Number of colors in use.
    size_t colors() const { return first.size() - 1; }

    size_t bytes() const {
        return backend::bytes(order) + backend::bytes(ptr) + backend::bytes(mid)
             + backend::bytes(col) + backend::bytes(val) + backend::bytes(dia);
    }

    private:
        typedef typename csr::col_type C;
        typedef typename csr::ptr_type P;
        typedef typename backend::detail::csr_view<value_type, C, P>::value V;

        // Colors start with order[first[c]].
        std::vector<ptrdiff_t> first;
        thrust::device_vector<C> order;

        // Rows of the matrix in that order, without the diagonal. The columns
        // from ptr[k] to mid[k] have lower colors, the rest have higher ones.
        thrust::device_vector<P> ptr, mid;
        thrust::device_vector<C> col;
        thrust::device_vector<scalar_type> val, dia;

        static const V* values(const thrust::device_vector<scalar_type> &x) {
            return reinterpret_cast<const V*>(backend::detail::raw_data(x));
        }

        static V* values(thrust::device_vector<scalar_type> &x) {
            return reinterpret_cast<V*>(backend::detail::raw_data(x));
        }

        void init(const csr &A) {
            using backend::detail::raw_data;
            using backend::detail::for_each_index;

            const size_t n = A.nrows;
            backend::detail::csr_view<value_type, C, P> a(A);

            thrust::device_vector<int> color = find_colors(A);

            order.resize(n);
            thrust::sequence(order.begin(), order.end());
            {
                thrust::device_vector<int> key(color);
                thrust::stable_sort_by_key(key.begin(), key.end(), order.begin());

                const int nc = n ? static_cast<int>(key.back()) + 1 : 0;
                std::vector<ptrdiff_t> f(nc + 1);
                thrust::device_vector<ptrdiff_t> d(nc + 1);
                thrust::lower_bound(key.begin(), key.end(),
                        thrust::counting_iterator<int>(0),
                        thrust::counting_iterator<int>(nc + 1),
                        d.begin());
                thrust::copy(d.begin(), d.end(), f.begin());
                first.swap(f);
            }

            thrust::device_vector<size_t> size(n + 1, 0);
            {
                detail::sweep_size_kernel<C, P> k = { a.ptr, a.col, raw_data(order), raw_data(size) };
                for_each_index(n, k);
            }
            const size_t nnz = backend::detail::sizes_to_pointers(size, ptr);

            mid.resize(n);
            col.resize(nnz);
            val.resize(nnz * block_size * block_size);
            dia.resize(n * block_size * block_size);
            {
                detail::sweep_fill_kernel<C, P, V> k = {
                    a.ptr, a.col, a.val, raw_data(order), raw_data(color),
                    raw_data(ptr), raw_data(mid), raw_data(col), values(val)
                };
                for_each_index(n, k);
            }

            thrust::device_vector<int> bad(1, 0);
            detail::dilu_pivot_kernel<C, P, V> k = {
                a.ptr, a.col, a.val, raw_data(order),
                raw_data(ptr), raw_data(mid), raw_data(col), values(val),
                values(dia), raw_data(bad)
            };
            for(size_t c = 0; c < colors(); ++c)
                thrust::for_each(thrust::device,
                        thrust::counting_iterator<ptrdiff_t>(first[c]),
                        thrust::counting_iterator<ptrdiff_t>(first[c+1]), k);
            precondition(bad[0] == 0, "No diagonal value in system matrix");
        }

        static thrust::device_vector<int> find_colors(const csr &A) {
            using backend::detail::raw_data;

            const size_t n = A.nrows;
            backend::detail::csr_view<value_type, C, P> a(A);

            // Both (i,j) and (j,i) should be taken into account.
            detail::one_sided_kernel<C, P> one_sided = { a.ptr, a.col };
            std::shared_ptr<csr> T;
            if (backend::detail::reduce_index(n, one_sided, size_t(0), thrust::plus<size_t>()))
                T = transpose(A);

            thrust::device_vector<int> c0(n, -1), c1(n);
            detail::color_kernel<C, P> k;
            k.ptr[0] = a.ptr;
            k.col[0] = a.col;
            k.ptr[1] = T ? raw_data(T->ptr) : 0;
            k.col[1] = T ? raw_data(T->col) : 0;
            k.patterns = T ? 2 : 1;
            k.base = 0;

            // The node with the highest priority always gets out of the game.
            detail::color_is waiting = {-1}, postponed = {-2};
            while(true) {
                while(thrust::count_if(c0.begin(), c0.end(), waiting)) {
                    k.src = raw_data(c0);
                    k.dst = raw_data(c1);
                    backend::detail::for_each_index(n, k);
                    c0.swap(c1);
                }
                if (!thrust::count_if(c0.begin(), c0.end(), postponed)) break;
                thrust::transform(c0.begin(), c0.end(), c0.begin(), detail::next_base());
                k.base += 64;
            }

            return c0;
        }

        template <bool upper, typename T>
        void sweep(size_t c, thrust::device_vector<T> &x) const {
            using backend::detail::raw_data;
            detail::dilu_sweep_kernel<upper, block_size, C, P, V, T> k = {
                raw_data(order),
                upper ? raw_data(mid) : raw_data(ptr),
                upper ? raw_data(ptr) + 1 : raw_data(mid),
                raw_data(col), values(val), values(dia), raw_data(x)
            };
            thrust::for_each(backend::detail::kernel_policy(),
                    thrust::counting_iterator<ptrdiff_t>(first[c]),
                    thrust::counting_iterator<ptrdiff_t>(first[c+1]), k);
        }

        template <typename T>
        void solve(thrust::device_vector<T> &x) const {
            for(size_t c = 0; c < colors(); ++c) sweep<false>(c, x);
            for(size_t c = colors(); c-- > 1; ) sweep<true>(c - 1, x);
        }
};

} // namespace relaxation

namespace backend {
namespace detail {

template <class Backend>
struct relaxation_has_device_setup< relaxation::multicolor_dilu<Backend> > : std::true_type {};

} // namespace detail
} // namespace backend
} // namespace amgcl

#endif
