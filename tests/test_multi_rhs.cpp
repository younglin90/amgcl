#define BOOST_TEST_MODULE TestMultiRhs
#include <boost/test/unit_test.hpp>

#include <cmath>
#include <limits>
#include <string>
#include <vector>

#include <amgcl/backend/builtin.hpp>
#include <amgcl/backend/builtin_multi.hpp>
#include <amgcl/adapter/crs_tuple.hpp>
#include <amgcl/amg.hpp>
#include <amgcl/make_solver.hpp>
#include <amgcl/coarsening/smoothed_aggregation.hpp>
#include <amgcl/relaxation/runtime.hpp>
#include <amgcl/relaxation/spai0.hpp>
#include <amgcl/solver/cg.hpp>
#include <amgcl/solver/bicgstab.hpp>
#include <amgcl/solver/multi_cg.hpp>
#include <amgcl/solver/multi_bicgstab.hpp>

#include "convection_diffusion.hpp"

namespace {

const int K = 4;

typedef amgcl::static_matrix<double, 1, K> row;

struct problem {
    ptrdiff_t n;
    std::vector<ptrdiff_t> ptr, col;
    std::vector<double> val;
    std::vector< std::vector<double> > f;

    problem(ptrdiff_t m, double peclet) {
        n = convection_diffusion(m, peclet, true, ptr, col, val);

        // Different magnitudes, and a zero right-hand side.
        for(int k = 0; k < K; ++k) {
            std::vector<double> v(n);
            for(ptrdiff_t i = 0; i < n; ++i)
                v[i] = k == 2 ? 0 : std::pow(10, 3 * k) * (1.5 + std::sin(0.01 * (k + 1) * i));
            f.push_back(v);
        }
    }

    std::tuple<ptrdiff_t, std::vector<ptrdiff_t>&, std::vector<ptrdiff_t>&, std::vector<double>&>
    matrix() { return std::make_tuple(n, std::ref(ptr), std::ref(col), std::ref(val)); }
};

amgcl::backend::numa_vector<row> join(const std::vector< std::vector<double> > &f) {
    amgcl::backend::numa_vector<row> F(f[0].size());
    for(size_t i = 0; i < F.size(); ++i)
        for(int k = 0; k < K; ++k) F[i](k) = f[k][i];
    return F;
}

double difference(const amgcl::backend::numa_vector<row> &X, int k, const std::vector<double> &x) {
    double s = 0, t = 0;
    for(size_t i = 0; i < x.size(); ++i) {
        s += std::pow(X[i](k) - x[i], 2);
        t += std::pow(x[i], 2);
    }
    return std::sqrt(s / (t ? t : 1));
}

template <class T> struct single { typedef amgcl::backend::builtin<T, int>          type; };
template <class T> struct multi  { typedef amgcl::backend::builtin_multi<T, K, int> type; };

template <class Backend>
struct preconditioner {
    typedef amgcl::amg<Backend,
            amgcl::coarsening::smoothed_aggregation,
            amgcl::runtime::relaxation::wrapper> type;
};

// The preconditioner does the same with each of the right-hand sides.
void test_preconditioner(const std::string &relax, int threads) {
    BOOST_TEST_MESSAGE("relaxation: " << relax << ", threads: " << threads);
#ifdef _OPENMP
    const int max_threads = omp_get_max_threads();
    omp_set_num_threads(threads);
#endif
    problem p(12, 3);

    boost::property_tree::ptree prm;
    prm.put("relax.type", relax);
    prm.put("coarse_enough", 50);

    typename preconditioner< single<double>::type >::type P1(p.matrix(), prm);
    typename preconditioner< multi<double>::type  >::type PK(p.matrix(), prm);

    amgcl::backend::numa_vector<row> F = join(p.f), X(p.n);
    PK.apply(F, X);

    for(int k = 0; k < K; ++k) {
        std::vector<double> x(p.n);
        P1.apply(p.f[k], x);
        BOOST_CHECK_SMALL(difference(X, k, x), 1e-12);
    }
#ifdef _OPENMP
    omp_set_num_threads(max_threads);
#endif
}

template <class Precision, template <class, class> class S1, template <class, class> class SK>
void test_solver(double peclet, double tol) {
    typedef amgcl::solver::detail::default_inner_product IP;

    typedef amgcl::make_solver<
        amgcl::amg<typename single<Precision>::type, amgcl::coarsening::smoothed_aggregation, amgcl::relaxation::spai0>,
        S1<single<double>::type, IP> > One;
    typedef amgcl::make_solver<
        amgcl::amg<typename multi<Precision>::type, amgcl::coarsening::smoothed_aggregation, amgcl::relaxation::spai0>,
        SK<multi<double>::type, IP> > Many;

    problem p(20, peclet);
    typename single<double>::type::matrix A(p.matrix());

    typename One::params  p1; p1.solver.tol = tol; p1.precond.coarse_enough = 100;
    typename Many::params pk; pk.solver.tol = tol; pk.precond.coarse_enough = 100;

    One  one(p.matrix(), p1);
    Many many(p.matrix(), pk);

    // Different initial approximations.
    std::vector< std::vector<double> > x0(K, std::vector<double>(p.n, 1.0));
    x0[0].assign(p.n, 0.0);

    amgcl::backend::numa_vector<row> F = join(p.f), X = join(x0);

    size_t iters, max_iters = 0;
    double error;
    std::tie(iters, error) = many(A, F, X);
    BOOST_CHECK_SMALL(error, tol);

    for(int k = 0; k < K; ++k) {
        std::vector<double> x = x0[k];
        size_t it; double e;
        std::tie(it, e) = one(A, p.f[k], x);
        max_iters = std::max(max_iters, it);

        // The iterates are the same up to the rounding errors.
        BOOST_CHECK_SMALL(difference(X, k, x), 10 * tol);
        BOOST_CHECK_LE(many.solver().errors()(k), tol);

        std::vector<double> y(p.n), r(p.n);
        for(ptrdiff_t i = 0; i < p.n; ++i) y[i] = X[i](k);
        amgcl::backend::residual(p.f[k], A, y, r);
        const double norm = std::sqrt(amgcl::backend::inner_product(p.f[k], p.f[k]));
        BOOST_CHECK_LE(std::sqrt(amgcl::backend::inner_product(r, r)), 1.1 * tol * norm);
    }

    BOOST_CHECK_LE(iters, max_iters + 1);
    BOOST_CHECK_GE(iters + 1, max_iters);
    BOOST_CHECK_GT(iters, 3);

    // Stops at maxiter.
    pk.solver.maxiter = 2;
    Many stop(p.matrix(), pk);
    amgcl::backend::clear(X);
    std::tie(iters, error) = stop(A, F, X);
    BOOST_CHECK_EQUAL(iters, 2);
    BOOST_CHECK_GT(error, tol);
}

// Does nothing.
struct identity {
    template <class V1, class V2>
    void apply(const V1 &x, V2 &&y) const { amgcl::backend::copy(x, y); }
};

} // namespace

BOOST_AUTO_TEST_SUITE( test_multi_rhs )

BOOST_AUTO_TEST_CASE(relaxation)
{
    for(int threads : {1, 4})
        for(const char *relax : {"spai0", "spai1", "damped_jacobi", "chebyshev",
                "gauss_seidel", "ilu0", "iluk", "ilup", "ilut", "ilu0_chow_patel"})
            test_preconditioner(relax, threads);
}

BOOST_AUTO_TEST_CASE(cg)
{
    test_solver<double, amgcl::solver::cg, amgcl::solver::multi_cg>(0, 1e-8);
    test_solver<float,  amgcl::solver::cg, amgcl::solver::multi_cg>(0, 1e-6);
}

BOOST_AUTO_TEST_CASE(bicgstab)
{
    test_solver<double, amgcl::solver::bicgstab, amgcl::solver::multi_bicgstab>(5, 1e-8);
    test_solver<float,  amgcl::solver::bicgstab, amgcl::solver::multi_bicgstab>(5, 1e-6);
}

BOOST_AUTO_TEST_CASE(bicgstab_breakdown)
{
    // For the skew-symmetric matrix (A r, r) = 0, and the method can not make the
    // first step. This should not affect the second system, where the solution is
    // found after a single iteration.
    typedef amgcl::backend::builtin_multi<double, 2> Backend;
    typedef amgcl::static_matrix<double, 1, 2> pair;

    ptrdiff_t n = 4;
    std::vector<ptrdiff_t> ptr = {0, 1, 2, 3, 4}, col = {1, 0, 2, 3};
    std::vector<double> val = {1, -1, 3, 3};
    Backend::matrix A(std::tie(n, ptr, col, val));

    std::vector<pair> f0(n, amgcl::math::zero<pair>());
    f0[0](0) = 1;
    f0[2](1) = 6; f0[3](1) = 3;
    amgcl::backend::numa_vector<pair> f(f0), x(n);

    amgcl::solver::multi_bicgstab<Backend> S(n);
    size_t iters; double error;
    std::tie(iters, error) = S(A, identity(), f, x);

    BOOST_CHECK_CLOSE(x[2](1), 2.0, 1e-8);
    BOOST_CHECK_CLOSE(x[3](1), 1.0, 1e-8);
    BOOST_CHECK_SMALL(S.errors()(1), 1e-8);

    // The first one is either solved, or is reported to be not.
    BOOST_CHECK_EQUAL(error, S.errors()(0));
    BOOST_CHECK(std::isfinite(error));
    const double r0 = f[0](0) - x[1](0), r1 = f[1](0) + x[0](0);
    BOOST_CHECK_SMALL(std::sqrt(r0 * r0 + r1 * r1 + 9 * x[2](0) * x[2](0) + 9 * x[3](0) * x[3](0)) - error, 1e-8);
}

BOOST_AUTO_TEST_CASE(nonfinite)
{
    // NaN in one of the systems does not spoil the others.
    problem p(8, 0);
    typedef multi<double>::type Backend;
    Backend::matrix A(p.matrix());

    p.f[1][5] = std::numeric_limits<double>::quiet_NaN();
    amgcl::backend::numa_vector<row> F = join(p.f), X(p.n);

    Backend::params bprm;
    amgcl::solver::multi_cg<Backend>::params prm;
    prm.maxiter = 1000;
    amgcl::solver::multi_cg<Backend> S(p.n, prm, bprm);

    size_t iters; double error;
    std::tie(iters, error) = S(A, identity(), F, X);
    BOOST_CHECK(error != error);
    for(int k : {0, 2, 3}) BOOST_CHECK_SMALL(S.errors()(k), 1e-8);
}

BOOST_AUTO_TEST_CASE(krylov_cycle)
{
    problem p(12, 0);
    typedef preconditioner< multi<double>::type >::type Precond;
    boost::property_tree::ptree prm;
    prm.put("coarse_enough", 20);
    prm.put("cycle.type", "krylov");

    Precond P(p.matrix(), prm);
    amgcl::backend::numa_vector<row> F = join(p.f), X(p.n);
    BOOST_CHECK_THROW(P.apply(F, X), std::logic_error);
}

BOOST_AUTO_TEST_SUITE_END()
