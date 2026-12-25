#define BOOST_TEST_MODULE TestComplexKrylov
#include <boost/test/unit_test.hpp>

#include <complex>
#include <tuple>
#include <vector>

#include <amgcl/backend/builtin.hpp>
#include <amgcl/value_type/complex.hpp>
#include <amgcl/adapter/crs_tuple.hpp>
#include <amgcl/make_solver.hpp>
#include <amgcl/preconditioner/dummy.hpp>
#include <amgcl/solver/runtime.hpp>

#include "sample_problem.hpp"

// Solves the sample problem with a nonsymmetric perturbation, multiplied by
// the given constant. The constant should not affect the convergence. There is
// no preconditioner, since that would cancel the constant out.
template <class V>
size_t iterations(const boost::property_tree::ptree &solver_prm, V scale) {
    typedef amgcl::backend::builtin<V> Backend;
    typedef amgcl::make_solver<
        amgcl::preconditioner::dummy<Backend>,
        amgcl::runtime::solver::wrapper<Backend>
        > Solver;

    std::vector<ptrdiff_t> ptr, col;
    std::vector<V> val, rhs;
    ptrdiff_t n = sample_problem(16, val, col, ptr, rhs);

    for(ptrdiff_t i = 0; i < n; ++i) {
        rhs[i] = 1.0;
        for(ptrdiff_t j = ptr[i]; j < ptr[i+1]; ++j) {
            if (col[j] == i + 1) val[j] *= 0.5;
            val[j] *= scale;
        }
    }

    boost::property_tree::ptree prm;
    prm.put_child("solver", solver_prm);
    prm.put("solver.maxiter", 500);

    Solver solve(std::tie(n, ptr, col, val), prm);

    std::vector<V> x(n, 0.0), r(n);
    size_t iters;
    double error;
    std::tie(iters, error) = solve(rhs, x);

    amgcl::backend::residual(rhs, solve.system_matrix(), x, r);
    double res = std::sqrt(std::abs(
                amgcl::backend::inner_product(r, r) / amgcl::backend::inner_product(rhs, rhs)));
    BOOST_CHECK_SMALL(res, 1e-6);

    return iters;
}

void compare(const boost::property_tree::ptree &prm) {
    size_t r = iterations<double>(prm, 1.0);
    size_t c = iterations<std::complex<double>>(prm, std::complex<double>(1.0, 1.0));

    BOOST_TEST_MESSAGE("real: " << r << ", complex: " << c);

    // Allow for the rounding errors.
    BOOST_CHECK_LE(c, r + r / 10 + 2);
}

BOOST_AUTO_TEST_SUITE( test_complex_krylov )

BOOST_AUTO_TEST_CASE(test_bicgstab)
{
    boost::property_tree::ptree prm;
    prm.put("type", "bicgstab");
    compare(prm);
}

BOOST_AUTO_TEST_CASE(test_bicgstabl)
{
    for(int L : {1, 2, 3, 4}) {
        for(bool convex : {true, false}) {
            boost::property_tree::ptree prm;
            prm.put("type", "bicgstabl");
            prm.put("L", L);
            prm.put("convex", convex);
            compare(prm);
        }
    }
}

BOOST_AUTO_TEST_CASE(test_idrs)
{
    for(bool smoothing : {false, true}) {
        boost::property_tree::ptree prm;
        prm.put("type", "idrs");
        prm.put("smoothing", smoothing);
        compare(prm);
    }
}

BOOST_AUTO_TEST_SUITE_END()
