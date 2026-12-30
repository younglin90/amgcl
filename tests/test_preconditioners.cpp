#define BOOST_TEST_MODULE TestPreconditioners
#include <boost/test/unit_test.hpp>

#include <tuple>
#include <vector>

#include <amgcl/backend/builtin.hpp>
#include <amgcl/adapter/crs_tuple.hpp>
#include <amgcl/make_solver.hpp>
#include <amgcl/amg.hpp>
#include <amgcl/coarsening/smoothed_aggregation.hpp>
#include <amgcl/relaxation/as_preconditioner.hpp>
#include <amgcl/relaxation/damped_jacobi.hpp>
#include <amgcl/relaxation/spai0.hpp>
#include <amgcl/preconditioner/cpr_drs.hpp>
#include <amgcl/preconditioner/schur_pressure_correction.hpp>
#include <amgcl/solver/bicgstab.hpp>
#include <amgcl/solver/fgmres.hpp>
#include <amgcl/solver/preonly.hpp>

#include "sample_problem.hpp"

typedef amgcl::backend::builtin<double> Backend;

BOOST_AUTO_TEST_SUITE( test_preconditioners )

BOOST_AUTO_TEST_CASE(test_cpr_drs_partial_update)
{
    typedef amgcl::make_solver<
        amgcl::preconditioner::cpr_drs<
            amgcl::amg<Backend, amgcl::coarsening::smoothed_aggregation, amgcl::relaxation::spai0>,
            amgcl::relaxation::as_preconditioner<Backend, amgcl::relaxation::damped_jacobi>
            >,
        amgcl::solver::bicgstab<Backend>
        > Solver;

    // Two weakly coupled copies of the sample problem.
    std::vector<ptrdiff_t> ptr, col, bptr(1, 0), bcol;
    std::vector<double> val, rhs, bval;
    ptrdiff_t n = sample_problem(8, val, col, ptr, rhs);

    for(ptrdiff_t i = 0; i < n; ++i) {
        for(int k = 0; k < 2; ++k) {
            for(ptrdiff_t j = ptr[i]; j < ptr[i+1]; ++j) {
                for(int l = 0; l < 2; ++l) {
                    if (k != l && col[j] != i) continue;
                    bcol.push_back(2 * col[j] + l);
                    bval.push_back(k == l ? val[j] : 0.1);
                }
            }
            bptr.push_back(bcol.size());
        }
    }

    ptrdiff_t bn = 2 * n;
    auto A = std::tie(bn, bptr, bcol, bval);

    Solver::params prm;
    prm.precond.block_size = 2;
    Solver solve(A, prm);

    std::vector<double> f(bn, 1.0), x(bn, 0.0);
    size_t iters = std::get<0>(solve(f, x));

    // Nothing should change after the update with the same matrix.
    solve.precond().partial_update(A);

    std::fill(x.begin(), x.end(), 0.0);
    BOOST_CHECK_EQUAL(std::get<0>(solve(f, x)), iters);
}

BOOST_AUTO_TEST_CASE(test_schur_missing_diagonal)
{
    typedef amgcl::make_solver<
        amgcl::relaxation::as_preconditioner<Backend, amgcl::relaxation::damped_jacobi>,
        amgcl::solver::preonly<Backend>
        > Inner;

    typedef amgcl::make_solver<
        amgcl::preconditioner::schur_pressure_correction<Inner, Inner>,
        amgcl::solver::fgmres<Backend>
        > Solver;

    // [ D  B^T ]
    // [ B   0  ], where the zeros in the pressure block may be stored or not.
    const ptrdiff_t np = 32, nu = 2 * np, n = nu + np;
    size_t iters[2];

    for(int stored = 0; stored < 2; ++stored) {
        std::vector<ptrdiff_t> ptr(1, 0), col;
        std::vector<double> val;

        for(ptrdiff_t i = 0; i < nu; ++i) {
            col.push_back(i);          val.push_back(i % 7 ? 4 + i % 3 : 100);
            col.push_back(nu + i / 2); val.push_back(i % 2 ? 1 : 2);
            ptr.push_back(col.size());
        }
        for(ptrdiff_t i = 0; i < np; ++i) {
            col.push_back(2 * i);     val.push_back(2);
            col.push_back(2 * i + 1); val.push_back(1);
            if (stored) {
                col.push_back(nu + i);
                val.push_back(0);
            }
            ptr.push_back(col.size());
        }

        Solver::params prm;
        prm.precond.pmask.resize(n, 0);
        std::fill(prm.precond.pmask.begin() + nu, prm.precond.pmask.end(), 1);

        ptrdiff_t rows = n;
        Solver solve(std::tie(rows, ptr, col, val), prm);

        std::vector<double> f(n), x(n, 0.0);
        for(ptrdiff_t i = 0; i < n; ++i) f[i] = 1 + i % 5;

        double error;
        std::tie(iters[stored], error) = solve(f, x);
        BOOST_CHECK_SMALL(error, 1e-8);
    }

    BOOST_TEST_MESSAGE("not stored: " << iters[0] << ", stored: " << iters[1]);
    BOOST_CHECK_EQUAL(iters[0], iters[1]);
}

BOOST_AUTO_TEST_SUITE_END()
