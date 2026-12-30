#ifndef AMGCL_BACKEND_DEVICE_SETUP_HPP
#define AMGCL_BACKEND_DEVICE_SETUP_HPP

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
 * \file   amgcl/backend/device_setup.hpp
 * \brief  Construction of the AMG hierarchy on the device.
 *
 * Include after either amgcl/backend/cuda.hpp or amgcl/backend/hip.hpp.
 */

#include <memory>
#include <tuple>
#include <type_traits>

#include <amgcl/backend/builtin.hpp>
#include <amgcl/backend/detail/mixing.hpp>
#include <amgcl/backend/detail/setup.hpp>
#include <amgcl/backend/detail/thrust_ops.hpp>
#include <amgcl/backend/detail/thrust_setup.hpp>
#include <amgcl/coarsening/aggregation.hpp>
#include <amgcl/coarsening/smoothed_aggregation.hpp>
#include <amgcl/coarsening/pointwise_aggregates.hpp>
#include <amgcl/coarsening/tentative_prolongation.hpp>
#include <amgcl/relaxation/chebyshev.hpp>
#include <amgcl/relaxation/damped_jacobi.hpp>
#include <amgcl/relaxation/spai0.hpp>
#include <amgcl/util.hpp>

namespace amgcl {

namespace runtime {
namespace coarsening { template <class Backend> struct wrapper; }
namespace relaxation { template <class Backend> struct wrapper; }
} // namespace runtime

namespace backend {

template <class Backend> struct device_setup;

namespace detail {

// Matrix used for the setup by the CUDA or HIP backends.
template <class Backend>
struct device_matrix;

template <
    template <typename, class, typename, typename> class Backend,
    typename real, class DirectSolver, typename Col, typename Ptr
    >
struct device_matrix< Backend<real, DirectSolver, Col, Ptr> > {
    typedef device_csr<real, Col, Ptr> type;
};

// Do the matrices of the backend refer to the ones used for the setup?
template <class Backend>
struct solve_shares_csr : std::true_type {};

// Only the hierarchies are built on the device.
template <class Backend>
struct scalar_vectors< device_setup<Backend> > : scalar_vectors<Backend> {};

} // namespace detail

/// Adapter for the CUDA and HIP backends that builds the AMG hierarchy on the device.
/**
 * Should be used as the backend for amgcl::amg:
 * \code
 * typedef amgcl::backend::cuda<double> Backend;
 * typedef amgcl::make_solver<
 *     amgcl::amg<
 *         amgcl::backend::device_setup<Backend>,
 *         amgcl::coarsening::smoothed_aggregation,
 *         amgcl::relaxation::spai0
 *         >,
 *     amgcl::solver::cg<Backend>
 *     > Solver;
 * \endcode
 *
 * The components that are not implemented on the device are transparently
 * constructed in the host memory, at the cost of moving the matrices between
 * the host and the device.
 */
template <class Backend>
struct device_setup : public Backend {
    static std::string name() { return Backend::name() + " (device setup)"; }
};

template <class B1, class B2>
struct backends_compatible< device_setup<B1>, device_setup<B2> > : backends_compatible<B1, B2> {};

template <class B1, class B2>
struct backends_compatible< device_setup<B1>, B2 > : backends_compatible<B1, B2> {};

template <class B1, class B2>
struct backends_compatible< B1, device_setup<B2> > : backends_compatible<B1, B2> {};

template <class Backend>
struct approximate_matrix< device_setup<Backend> > : approximate_matrix<Backend> {};

template <class Backend>
struct setup_traits< device_setup<Backend> > {
    typedef typename detail::device_matrix<Backend>::type matrix;
    typedef Backend solve_backend;

    // The backend matrices usually refer to the matrices used during the setup.
    static const bool shares_matrices = detail::solve_shares_csr<Backend>::value;
};

namespace detail {

//---------------------------------------------------------------------------
// Transfer operators
//---------------------------------------------------------------------------

// Host version, used for anything that is not specialized below.
template <class Coarsening>
struct device_transfer {
    template <class Matrix>
    static std::tuple< std::shared_ptr<Matrix>, std::shared_ptr<Matrix> >
    get(Coarsening &C, const Matrix &A) {
        auto T = C.transfer_operators(*A.to_host());
        sort_rows(*std::get<0>(T));
        sort_rows(*std::get<1>(T));

        return std::make_tuple(
                std::make_shared<Matrix>(*std::get<0>(T)),
                std::make_shared<Matrix>(*std::get<1>(T))
                );
    }
};

// Splits the unknowns into aggregates and creates the tentative prolongation.
/* Pointwise aggregation (block_size > 1) and near nullspace vectors are only
 * supported by the host version. */
template <class Params, class Matrix>
std::shared_ptr<Matrix> device_tentative_prolongation(
        Params &prm, const Matrix &A, thrust::device_vector<char> &strong_connection)
{
    if (!prm.aggr.region && prm.aggr.block_size == 1 && prm.nullspace.cols == 0) {
        AMGCL_TIC("aggregates");
        device_aggregates aggr(A, prm.aggr.eps_strong, prm.aggr.symmetrize, prm.aggr.eps_signed);
        AMGCL_TOC("aggregates");

        strong_connection.swap(aggr.strong_connection);
        return aggr.tentative_prolongation<Matrix>();
    }

    typedef typename builtin<typename Matrix::value_type>::matrix host_matrix;

    AMGCL_TIC("aggregates");
    coarsening::pointwise_aggregates aggr(*A.to_host(), prm.aggr, prm.nullspace.cols);
    prm.aggr.region.reset();
    AMGCL_TOC("aggregates");

    strong_connection.assign(aggr.strong_connection.begin(), aggr.strong_connection.end());

    auto P = coarsening::tentative_prolongation<host_matrix>(
            A.nrows, aggr.count, aggr.id, prm.nullspace, prm.aggr.block_size);
    sort_rows(*P);

    return std::make_shared<Matrix>(*P);
}

template <class Backend>
struct device_transfer< coarsening::aggregation<Backend> > {
    template <class Matrix>
    static std::tuple< std::shared_ptr<Matrix>, std::shared_ptr<Matrix> >
    get(coarsening::aggregation<Backend> &C, const Matrix &A) {
        thrust::device_vector<char> strong_connection;
        auto P = device_tentative_prolongation(C.prm, A, strong_connection);
        return std::make_tuple(P, transpose(*P));
    }
};

template <class Backend>
struct device_transfer< coarsening::smoothed_aggregation<Backend> > {
    template <class Matrix>
    static std::tuple< std::shared_ptr<Matrix>, std::shared_ptr<Matrix> >
    get(coarsening::smoothed_aggregation<Backend> &C, const Matrix &A) {
        typedef typename Matrix::scalar_type scalar_type;

        auto &prm = C.prm;

        thrust::device_vector<char> strong_connection;
        auto P = device_tentative_prolongation(prm, A, strong_connection);
        prm.aggr.eps_strong *= 0.5;

        scalar_type omega = prm.relax;
        if (prm.estimate_spectral_radius) {
            omega *= static_cast<scalar_type>(4.0/3) / spectral_radius<true>(A, prm.power_iters);
        } else {
            omega *= static_cast<scalar_type>(2.0/3);
        }

        AMGCL_TIC("smoothing");
        P = product(*prolongation_smoother(A, strong_connection, omega, prm.distributed_lumping), *P);
        AMGCL_TOC("smoothing");

        return std::make_tuple(P, transpose(*P));
    }
};

// The wrapper calls setup_ops for the actual coarsening.
template <class Backend>
struct device_transfer< runtime::coarsening::wrapper<Backend> > {
    template <class Matrix>
    static std::tuple< std::shared_ptr<Matrix>, std::shared_ptr<Matrix> >
    get(runtime::coarsening::wrapper<Backend> &C, const Matrix &A) {
        return C.transfer_operators(A);
    }
};

//---------------------------------------------------------------------------
// Relaxation
//---------------------------------------------------------------------------

// Whether the relaxation may be constructed from a device matrix.
template <class Relaxation>
struct relaxation_has_device_setup : std::false_type {};

template <class Backend>
struct relaxation_has_device_setup< relaxation::spai0<Backend> > : std::true_type {};

template <class Backend>
struct relaxation_has_device_setup< relaxation::damped_jacobi<Backend> > : std::true_type {};

template <class Backend>
struct relaxation_has_device_setup< relaxation::chebyshev<Backend> > : std::true_type {};

// The wrapper calls setup_ops for the actual relaxation.
template <class Backend>
struct relaxation_has_device_setup< runtime::relaxation::wrapper<Backend> > : std::true_type {};

} // namespace detail

/// Setup operations for the matrices in the device memory.
template <typename real, typename Col, typename Ptr>
struct setup_ops< device_csr<real, Col, Ptr> > {
    typedef device_csr<real, Col, Ptr> matrix;

    template <class M>
    static std::shared_ptr<matrix> create_matrix(const M &A) {
        return std::make_shared<matrix>(typename builtin<real>::matrix(A));
    }

    static std::shared_ptr<matrix> create_matrix(const matrix &A) {
        return std::make_shared<matrix>(A);
    }

    // The matrix on the device may have different precision or index types.
    template <typename V, typename C, typename P>
    static std::shared_ptr<matrix> create_matrix(const device_csr<V, C, P> &A) {
        static_assert(device_csr<V, C, P>::block_size == matrix::block_size,
                "The matrices should have the same block size");
        return std::make_shared<matrix>(A.nrows, A.ncols, A.nnz,
                A.ptr.begin(), A.col.begin(), A.val.begin());
    }

    static std::shared_ptr<matrix> create_matrix(const typename builtin<real>::matrix &A) {
        return std::make_shared<matrix>(A);
    }

    /// Makes D equal to A, with sorted rows.
    /**
     * Only the values are copied when the pattern did not change since the last
     * call and D may be overwritten.
     */
    template <class M>
    static void refresh_matrix(std::shared_ptr<matrix> &D, const M &A, bool overwrite) {
        typename builtin<real>::matrix H(A);
        backend::sort_rows(H);

        if (overwrite && D && D->update(H)) return;

        D = std::make_shared<matrix>(H);
        D->pattern = detail::ordered_pattern(H);
    }

    template <typename V, typename C, typename P>
    static void refresh_matrix(std::shared_ptr<matrix> &D, const device_csr<V, C, P> &A, bool overwrite) {
        if (overwrite && D && copy_values(A, *D)) return;

        D = create_matrix(A);
        sort_rows(*D);
    }

    template <class Coarsening>
    static std::tuple< std::shared_ptr<matrix>, std::shared_ptr<matrix> >
    transfer_operators(Coarsening &C, const matrix &A) {
        return detail::device_transfer<Coarsening>::get(C, A);
    }

    template <class Relaxation, class Params, class BackendParams>
    static std::unique_ptr<Relaxation>
    create_relaxation(const matrix &A, const Params &prm, const BackendParams &bprm) {
        return create_relaxation<Relaxation>(A, prm, bprm,
                detail::relaxation_has_device_setup<Relaxation>());
    }

    template <class Backend>
    static std::shared_ptr<typename Backend::direct_solver>
    create_solver(std::shared_ptr<matrix> A, const typename Backend::params &bprm) {
        return make_coarse<Backend>(A,bprm,0);
    }

    // Direct solvers may provide a native factory for this matrix type.
    template<class B>
    static auto make_coarse(std::shared_ptr<matrix> A,const typename B::params &p,int)
        -> decltype(B::direct_solver::from_device(A,p)) {
        return B::direct_solver::from_device(A,p);
    }
    template<class B>
    static std::shared_ptr<typename B::direct_solver>
    make_coarse(std::shared_ptr<matrix> A,const typename B::params &p,long) {
        return B::create_solver(A->to_host(), p);
    }

    private:
        template <class Relaxation, class Params, class BackendParams>
        static std::unique_ptr<Relaxation>
        create_relaxation(const matrix &A, const Params &prm, const BackendParams &bprm, std::true_type) {
            return std::unique_ptr<Relaxation>(new Relaxation(A, prm, bprm));
        }

        template <class Relaxation, class Params, class BackendParams>
        static std::unique_ptr<Relaxation>
        create_relaxation(const matrix &A, const Params &prm, const BackendParams &bprm, std::false_type) {
            return std::unique_ptr<Relaxation>(new Relaxation(*A.to_host(), prm, bprm));
        }
};

} // namespace backend
} // namespace amgcl

#endif
