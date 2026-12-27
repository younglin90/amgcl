#define BOOST_TEST_MODULE TestSolvers
#include <boost/test/unit_test.hpp>
#include <amgcl/backend/builtin_sell.hpp>
#include <amgcl/value_type/static_matrix.hpp>

#include "test_solver.hpp"

BOOST_AUTO_TEST_SUITE( test_solvers )

BOOST_AUTO_TEST_CASE(test_sell_backend)
{
    test_backend< amgcl::backend::builtin_sell<double> >();
    test_backend< amgcl::backend::builtin_sell<double, int, int> >();
    test_backend< amgcl::backend::builtin_sell<double, uint32_t, size_t> >();
}

BOOST_AUTO_TEST_CASE(test_nonscalar_sell_backend)
{
    test_backend< amgcl::backend::builtin_sell< amgcl::static_matrix<double, 2, 2> > >();
}

BOOST_AUTO_TEST_SUITE_END()
