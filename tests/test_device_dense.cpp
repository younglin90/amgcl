// Tests for the coarse level solver that stays on the device.
// Compiled as .cu or .hip file, see CMakeLists.txt.

#define BOOST_TEST_MODULE TestDeviceDense
#include <boost/test/unit_test.hpp>

#include <random>

#include "gpu_problem.hpp"
#include "gpu_counters.hpp"
#include <amgcl/backend/device_setup.hpp>
#include <amgcl/solver/device_dense.hpp>

namespace {

using namespace amgcl;

template <typename real>
double solution_error(const typename backend::builtin<real>::matrix &A) {
    typedef typename math::scalar_of<real>::type scalar;
    static const int B = math::static_rows<real>::value;

    solver::device_dense<real> solve(
            std::make_shared<typename backend::builtin<real>::matrix>(A), 0);

    const size_t n = A.nrows * B;
    std::vector<double> x(n), f(n, 0.0), y(n);
    for(size_t i = 0; i < n; ++i) x[i] = std::sin(1.0 + i);

    const scalar *v = reinterpret_cast<const scalar*>(A.val);
    for(size_t i = 0; i < A.nrows; ++i)
        for(ptrdiff_t j = A.ptr[i]; j < A.ptr[i+1]; ++j)
            for(int k = 0; k < B; ++k)
                for(int l = 0; l < B; ++l)
                    f[i * B + k] += double(v[(j * B + k) * B + l]) * x[A.col[j] * B + l];

    dvec gf(f.begin(), f.end()), gx(n);
    solve(gf, gx);
    backend::copy(gx, y);

    double err = 0;
    for(size_t i = 0; i < n; ++i) err = std::max(err, std::abs(x[i] - y[i]));
    return err;
}

template <class Solver>
size_t count(const char *name, const problem<1> &p, gpu_counters &c) {
    handle_holder h;
    typename Solver::params prm;
    prm.solver.tol = 1e-8;
    prm.precond.coarse_enough = 100;
    Solver solve(p.matrix(), prm, GPU_BACKEND<double>::params(h.h));

    dvec f(p.rhs.begin(), p.rhs.end()), x(p.size(), 0);
    solve(f, x);
    backend::clear(x);

    gpu_counters::reset();
    const size_t iters = std::get<0>(solve(f, x));
    c = gpu_counters::now();

    if (gpu_counters::enabled)
        BOOST_TEST_MESSAGE(name << ", " << iters << " iterations: " << c);
    return iters;
}

} // namespace

BOOST_AUTO_TEST_SUITE( test_device_dense )

BOOST_AUTO_TEST_CASE(direct)
{
    // Needs pivoting: the diagonal is zero, and the pattern is random.
    const size_t n = 200;
    std::mt19937 rng(7);
    std::uniform_real_distribution<double> rnd(-1, 1);
    std::vector<ptrdiff_t> ptr(1, 0), col;
    std::vector<double> val;
    for(size_t i = 0; i < n; ++i) {
        for(size_t j = 0; j < n; ++j) {
            if (i == j || (i + 3 * j) % 7 > 2) continue;
            col.push_back(j);
            val.push_back(rnd(rng));
        }
        ptr.push_back(col.size());
    }
    backend::builtin<double>::matrix A(n, n, ptr, col, val);
    BOOST_CHECK_SMALL(solution_error<double>(A), 1e-8);

    problem<1> p(6);
    BOOST_CHECK_SMALL(solution_error<double>(backend::builtin<double>::matrix(p.matrix())), 1e-12);
    BOOST_CHECK_SMALL(solution_error<float >(backend::builtin<float >::matrix(p.matrix())), 1e-4);

    typedef static_matrix<double, 3, 3> block;
    problem<3> q(4);
    auto S = q.matrix();
    BOOST_CHECK_SMALL(solution_error<block>(
                backend::builtin<block>::matrix(adapter::block_matrix<block>(S))), 1e-12);

    // Singular
    std::vector<double> zero(val.size(), 0.0);
    backend::builtin<double>::matrix Z(n, n, ptr, col, zero);
    BOOST_CHECK_THROW(solution_error<double>(Z), std::runtime_error);
}

BOOST_AUTO_TEST_CASE(solvers)
{
    typedef GPU_BACKEND<double> D;
    typedef GPU_BACKEND<double, solver::device_dense<double>> DD;
    typedef GPU_BACKEND<float,  solver::device_dense<float>>  FD;

    problem<1> p(16);

    gpu_counters host, dense;
    const size_t ref = count<cg_solver<D,  D,  relaxation::spai0>>("host",  p, host);
    const size_t n   = count<cg_solver<DD, DD, relaxation::spai0>>("dense", p, dense);
    close(ref, n);

    if (gpu_counters::enabled) {
        // The solution and the right-hand side are moved once per iteration.
        BOOST_CHECK_EQUAL(dense.uploads, 0);
        BOOST_CHECK_GE(host.uploads, static_cast<long>(ref));
        BOOST_CHECK_LE(dense.downloads + static_cast<long>(ref), host.downloads);
    }

    handle_holder h;
    auto A = p.matrix();
    close(ref, check<cg_solver<FD, D, relaxation::spai0>, dvec>(p, A, D::params(h.h)));
    check<cg_solver<FD, D, relaxation::ilu0>, dvec>(p, A, D::params(h.h));
    check<cg_solver<backend::device_setup<FD>, D, relaxation::spai0>, dvec>(p, A, D::params(h.h));

    typedef static_matrix<double, 3, 3> block;
    typedef GPU_BACKEND<block> B;
    typedef GPU_BACKEND<block, solver::device_dense<block>> BD;
    problem<3> q(10);
    auto S  = q.matrix();
    auto Ab = adapter::block_matrix<block>(S);
    close(  check<cg_solver<B,  B,  relaxation::spai0>, dvec>(q, Ab, B::params(h.h)),
            check<cg_solver<BD, BD, relaxation::spai0>, dvec>(q, Ab, BD::params(h.h)));
}

BOOST_AUTO_TEST_SUITE_END()
