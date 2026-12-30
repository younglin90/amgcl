#ifndef TESTS_GPU_PROBLEM_HPP
#define TESTS_GPU_PROBLEM_HPP

// Common parts of the tests for the CUDA and HIP backends.

#if defined(SOLVER_BACKEND_CUDA)
#  include <amgcl/backend/cuda.hpp>
#  include <amgcl/relaxation/cusparse_ilu0.hpp>
#  define GPU_BACKEND amgcl::backend::cuda
#  define GPU_DIRECT  amgcl::solver::cuda_skyline_lu
#  if defined(AMGCL_TEST_CUDSS)
#    include <amgcl/solver/cudss.hpp>
#  endif
#elif defined(SOLVER_BACKEND_HIP)
#  include <amgcl/backend/hip.hpp>
#  include <amgcl/relaxation/rocsparse_ilu0.hpp>
#  define GPU_BACKEND amgcl::backend::hip
#  define GPU_DIRECT  amgcl::solver::hip_skyline_lu
#endif

#include <amgcl/value_type/static_matrix.hpp>
#include <amgcl/adapter/crs_tuple.hpp>
#include <amgcl/adapter/block_matrix.hpp>
#include <amgcl/make_solver.hpp>
#include <amgcl/amg.hpp>
#include <amgcl/coarsening/smoothed_aggregation.hpp>
#include <amgcl/relaxation/spai0.hpp>
#include <amgcl/relaxation/damped_jacobi.hpp>
#include <amgcl/relaxation/chebyshev.hpp>
#include <amgcl/relaxation/fsai.hpp>
#include <amgcl/relaxation/ilu0.hpp>
#include <amgcl/solver/cg.hpp>
#include <amgcl/solver/bicgstab.hpp>

#include "sample_problem.hpp"

namespace {

struct handle_holder {
#if defined(SOLVER_BACKEND_CUDA)
    cusparseHandle_t h;
    handle_holder()  { cusparseCreate(&h); }
    ~handle_holder() { cusparseDestroy(h); }
#else
    hipsparseHandle_t h;
    handle_holder()  { hipsparseCreate(&h); }
    ~handle_holder() { hipsparseDestroy(h); }
#endif
};

// Scalar system that couples B unknowns per grid point.
template <int B>
struct problem {
    std::vector<ptrdiff_t> ptr, col;
    std::vector<double> val, rhs;

    explicit problem(int m) {
        std::vector<ptrdiff_t> p, c;
        std::vector<double> v, f;
        size_t n = sample_problem(m, v, c, p, f);

        ptr.push_back(0);
        for(size_t i = 0; i < n; ++i) {
            for(int k = 0; k < B; ++k) {
                for(ptrdiff_t j = p[i]; j < p[i+1]; ++j) {
                    const bool dia = static_cast<size_t>(c[j]) == i;
                    for(int l = 0; l < B; ++l) {
                        col.push_back(c[j] * B + l);
                        // The coupling term is positive semidefinite.
                        val.push_back((k == l ? v[j] * (1 + 0.1 * k) : 0) + (dia && B > 1 ? 0.1 * v[j] : 0));
                    }
                }
                ptr.push_back(col.size());
                rhs.push_back(f[i] * (k + 1));
            }
        }
    }

    size_t size() const { return rhs.size(); }

    std::tuple<size_t, std::vector<ptrdiff_t>, std::vector<ptrdiff_t>, std::vector<double>>
    matrix() const { return std::make_tuple(size(), ptr, col, val); }

    // Relative residual computed on the host in double precision.
    double error(const std::vector<double> &x) const {
        double r = 0, b = 0;
        for(size_t i = 0; i < size(); ++i) {
            double s = rhs[i];
            for(ptrdiff_t j = ptr[i]; j < ptr[i+1]; ++j) s -= val[j] * x[col[j]];
            r += s * s;
            b += rhs[i] * rhs[i];
        }
        return std::sqrt(r / b);
    }
};

// Returns the number of iterations.
template <class Solver, class Vector, int B, class Matrix, class BackendParams>
size_t check(const problem<B> &p, const Matrix &A, const BackendParams &bprm,
        typename Solver::params prm = typename Solver::params())
{
    prm.solver.tol = 1e-8;
    prm.precond.coarse_enough = 100;

    Solver solve(A, prm, bprm);

    Vector f(p.rhs.begin(), p.rhs.end());
    Vector x(p.size(), 0);

    size_t iters;
    double error;
    std::tie(iters, error) = solve(f, x);

    std::vector<double> y(x.size());
    amgcl::backend::copy(x, y);

    BOOST_CHECK_SMALL(error, 1e-8);
    BOOST_CHECK_SMALL(p.error(y), 1e-6);

    return iters;
}

// Block-valued reference solution with the builtin backend.
template <class Solver, class Block, int B, class Matrix>
size_t check_host(const problem<B> &p, const Matrix &A) {
    typename Solver::params prm;
    prm.solver.tol = 1e-8;
    prm.precond.coarse_enough = 100;

    Solver solve(A, prm);

    std::vector<double> x(p.size(), 0.0);

    auto F = amgcl::backend::reinterpret_as_rhs<Block>(p.rhs);
    auto X = amgcl::backend::reinterpret_as_rhs<Block>(x);

    size_t iters;
    double error;
    std::tie(iters, error) = solve(F, X);

    BOOST_CHECK_SMALL(p.error(x), 1e-6);
    return iters;
}

template <class P, class S, template <class> class Relax>
using cg_solver = amgcl::make_solver<
    amgcl::amg<P, amgcl::coarsening::smoothed_aggregation, Relax>,
    amgcl::solver::cg<S>
    >;

typedef thrust::device_vector<double> dvec;

// Iteration counts should match the builtin backend with the same setup.
inline void close(size_t a, size_t b) {
    BOOST_TEST_MESSAGE("iterations: " << a << " / " << b);
    BOOST_CHECK_LE(a > b ? a - b : b - a, 1);
}

} // namespace

#endif
