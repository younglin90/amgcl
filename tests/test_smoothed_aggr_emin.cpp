#define BOOST_TEST_MODULE TestSmoothedAggrEmin
#include <boost/test/unit_test.hpp>

#include <algorithm>
#include <cmath>
#include <memory>
#include <tuple>
#include <vector>

#include <amgcl/amg.hpp>
#include <amgcl/make_solver.hpp>
#include <amgcl/backend/builtin.hpp>
#include <amgcl/adapter/crs_tuple.hpp>
#include <amgcl/coarsening/smoothed_aggr_emin.hpp>
#include <amgcl/relaxation/spai0.hpp>
#include <amgcl/solver/bicgstab.hpp>

#include "convection_diffusion.hpp"
#include "sample_problem.hpp"

namespace {

template <class T>
void test_problem(ptrdiff_t n,
        const std::vector<ptrdiff_t> &ptr,
        const std::vector<ptrdiff_t> &col,
        const std::vector<double>    &val0,
        double tol
        )
{
    typedef amgcl::backend::builtin<T> Backend;
    typedef typename Backend::matrix   matrix;
    typedef amgcl::coarsening::smoothed_aggr_emin<Backend> Coarsening;

    std::vector<T> val(val0.begin(), val0.end());

    // Smoothing should not remove any columns from the prolongation.
    auto A = std::make_shared<matrix>(std::tie(n, ptr, col, val));
    Coarsening C;
    for(int level = 0; level < 4 && A->nrows > 50; ++level) {
        std::shared_ptr<matrix> P, R;
        std::tie(P, R) = C.transfer_operators(*A);

        size_t bad = 0;
        std::vector<double> width(P->ncols, 0.0);
        for(size_t j = 0; j < P->nnz; ++j) {
            if (!std::isfinite(P->val[j])) ++bad;
            width[P->col[j]] = std::max<double>(width[P->col[j]], std::abs(P->val[j]));
        }
        for(double w : width) if (w < 1e-4) ++bad;
        for(size_t j = 0; j < R->nnz; ++j)
            if (!std::isfinite(R->val[j])) ++bad;
        BOOST_REQUIRE_EQUAL(bad, 0);

        A = C.coarse_operator(*A, *P, *R);
        amgcl::backend::sort_rows(*A);
    }

    typedef amgcl::make_solver<
        amgcl::amg<Backend, amgcl::coarsening::smoothed_aggr_emin, amgcl::relaxation::spai0>,
        amgcl::solver::bicgstab<Backend>
        > Solver;

    typename Solver::params prm;
    prm.precond.coarse_enough = 50;
    prm.solver.tol = static_cast<T>(tol);

    Solver solve(std::tie(n, ptr, col, val), prm);

    std::vector<T> f(n, T(1)), x(n, T(0));
    size_t iters;
    double error;
    std::tie(iters, error) = solve(f, x);

    BOOST_CHECK_SMALL(error, 1.01 * tol);
    BOOST_CHECK_LT(iters, 40);
}

} // namespace

BOOST_AUTO_TEST_SUITE( test_smoothed_aggr_emin )

// A point may have strong connections to its neighbors, while none of the
// neighbors is strongly connected to the point.
BOOST_AUTO_TEST_CASE(nonsymmetric)
{
    for(bool recirculating : {false, true}) {
        for(double peclet : {0.3, 1.0}) {
            std::vector<ptrdiff_t> ptr, col;
            std::vector<double>    val;
            ptrdiff_t n = convection_diffusion(16, peclet, recirculating, ptr, col, val);

            test_problem<double>(n, ptr, col, val, 1e-8);
            test_problem<float >(n, ptr, col, val, 1e-4);
        }
    }
}

// The tentative prolongation is an eigenvector of the filtered matrix for the
// aggregates that are not connected to the rest of the problem.
BOOST_AUTO_TEST_CASE(disconnected_aggregates)
{
    std::vector<ptrdiff_t> ptr, col;
    std::vector<double>    val, rhs;
    ptrdiff_t n = sample_problem(12, val, col, ptr, rhs);

    for(int i = 0; i < 20; ++i, n += 2) {
        for(int k = 0; k < 2; ++k) {
            col.push_back(n);
            col.push_back(n + 1);
            val.push_back(k == 0 ? 2 : -1);
            val.push_back(k == 0 ? -1 : 2);
            ptr.push_back(col.size());
        }
    }

    test_problem<double>(n, ptr, col, val, 1e-8);
}

BOOST_AUTO_TEST_SUITE_END()
