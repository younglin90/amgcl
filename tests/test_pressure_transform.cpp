#define BOOST_TEST_MODULE TestPressureTransform
#include <boost/test/unit_test.hpp>

// AMG for a saddle point system after the change of the unknowns, and the
// coarsening that does not mix the unknowns of different kinds.
#include <algorithm>
#include <cmath>
#include <numeric>
#include <random>
#include <stdexcept>
#include <tuple>
#include <vector>

#include <boost/property_tree/ptree.hpp>

#include <amgcl/adapter/crs_tuple.hpp>
#include <amgcl/amg.hpp>
#include <amgcl/backend/builtin.hpp>
#include <amgcl/coarsening/aggregation.hpp>
#include <amgcl/coarsening/ruge_stuben.hpp>
#include <amgcl/coarsening/smoothed_aggregation.hpp>
#include <amgcl/coarsening/unknown_based.hpp>
#include <amgcl/make_solver.hpp>
#include <amgcl/preconditioner/pressure_transform.hpp>
#include <amgcl/relaxation/as_preconditioner.hpp>
#include <amgcl/relaxation/ilu0.hpp>
#include <amgcl/relaxation/runtime.hpp>
#include <amgcl/relaxation/spai0.hpp>
#include <amgcl/solver/fgmres.hpp>
#include <amgcl/solver/runtime.hpp>

#include "stokes_problem.hpp"

namespace {

typedef amgcl::backend::builtin<double> Backend;
typedef Backend::matrix Matrix;

template <class B>
using unknown_sa = amgcl::coarsening::unknown_based<amgcl::coarsening::smoothed_aggregation>::type<B>;

typedef amgcl::amg<Backend, unknown_sa, amgcl::relaxation::ilu0> AMG;
typedef amgcl::preconditioner::pressure_transform<AMG> Precond;
typedef amgcl::make_solver<Precond, amgcl::solver::fgmres<Backend>> Solver;

// Kinds of the unknowns in the Stokes problem on m x m grid: two velocity
// components and the pressure.
std::vector<int> kinds(int m) {
    const int nx = m * m, nu = nx + m * (m - 1);
    std::vector<int> k(nu + m * m);
    for(int i = 0; i < static_cast<int>(k.size()); ++i) k[i] = i < nx ? 0 : i < nu ? 1 : 2;
    return k;
}

void setup(Precond::params &prm, const std::vector<int> &kind) {
    prm.precond.coarsening.kind = kind;
    prm.pmask.resize(kind.size());
    for(size_t i = 0; i < kind.size(); ++i) prm.pmask[i] = kind[i] == 2;
}

Solver::params params(const std::vector<int> &kind) {
    Solver::params prm;
    setup(prm.precond, kind);
    prm.precond.precond.coarse_enough = 100;
    prm.solver.tol = 1e-8;
    prm.solver.maxiter = 100;
    return prm;
}

template <class S>
size_t check(const S &solve, const problem<double> &p) {
    std::vector<double> x(p.n, 0.0);
    size_t iters;
    double error;
    std::tie(iters, error) = solve(p.rhs, x);
    BOOST_CHECK_LT(p.residual(x), 1e-7);
    return iters;
}

problem<double> permute(const problem<double> &p, const std::vector<int> &perm) {
    // Row i of the result is the row perm[i] of p.
    std::vector<int> inv(p.n);
    for(size_t i = 0; i < p.n; ++i) inv[perm[i]] = i;

    problem<double> q;
    q.n = p.n;
    q.nu = 0;
    q.ptr.push_back(0);
    for(size_t i = 0; i < p.n; ++i) {
        std::vector<std::pair<ptrdiff_t, double>> row;
        for(ptrdiff_t j = p.ptr[perm[i]]; j < p.ptr[perm[i]+1]; ++j)
            row.emplace_back(inv[p.col[j]], p.val[j]);
        std::sort(row.begin(), row.end());
        for(const auto &e : row) { q.col.push_back(e.first); q.val.push_back(e.second); }
        q.ptr.push_back(q.col.size());
        q.rhs.push_back(p.rhs[perm[i]]);
    }
    return q;
}

} // namespace

BOOST_AUTO_TEST_SUITE( test_pressure_transform )

// With an exact solver for the transformed matrix this is an exact solver
// for the original one.
BOOST_AUTO_TEST_CASE(exact)
{
    for(double stab : {0.0, 0.1}) {
        const auto p = stokes(8, stab, 3.0);
        auto prm = params(kinds(8));
        prm.precond.precond.coarse_enough = 1000;

        Precond P(p.matrix(), prm.precond);
        std::vector<double> x(p.n);
        P.apply(p.rhs, x);
        BOOST_CHECK_LT(p.residual(x), 1e-10);
    }
}

// The number of iterations does not depend on the grid.
BOOST_AUTO_TEST_CASE(grid_independence)
{
    for(double mass : {0.0, 100.0}) {
        size_t iters[2];
        int k = 0;
        for(int m : {24, 72}) {
            const auto p = stokes(m, 0, mass);
            iters[k++] = check(Solver(p.matrix(), params(kinds(m))), p);
        }
        BOOST_TEST_MESSAGE("mass " << mass << ": " << iters[0] << " " << iters[1]);
        BOOST_CHECK_LE(iters[1], 30);
        BOOST_CHECK_LE(iters[1], iters[0] + 8);
    }
}

// Neither the sign of the continuity equation nor the order of the unknowns matters.
BOOST_AUTO_TEST_CASE(sign_and_order)
{
    const int m = 32;
    const auto kind = kinds(m);
    auto p = stokes(m, 0.1);
    const size_t n1 = check(Solver(p.matrix(), params(kind)), p);

    std::vector<int> perm(p.n), pkind(p.n);
    std::iota(perm.begin(), perm.end(), 0);
    std::shuffle(perm.begin(), perm.end(), std::mt19937(1));
    const auto q = permute(p, perm);
    for(size_t i = 0; i < p.n; ++i) pkind[i] = kind[perm[i]];
    BOOST_CHECK_LE(check(Solver(q.matrix(), params(pkind)), q), n1 + 15);

    for(size_t i = p.nu; i < p.n; ++i) {
        p.rhs[i] = -p.rhs[i];
        for(ptrdiff_t j = p.ptr[i]; j < p.ptr[i+1]; ++j) p.val[j] = -p.val[j];
    }
    const size_t n2 = check(Solver(p.matrix(), params(kind)), p);
    BOOST_CHECK_LE(std::max(n1, n2) - std::min(n1, n2), 2);
}

BOOST_AUTO_TEST_CASE(rebuild)
{
    const int m = 24;
    const auto p = stokes(m, 0, 1.0), q = stokes(m, 0, 50.0);

    auto prm = params(kinds(m));
    prm.precond.precond.allow_rebuild = true;
    Solver solve(p.matrix(), prm);
    check(solve, p);

    BOOST_CHECK(solve.precond().try_rebuild(q.matrix()));
    const size_t rebuilt = check(solve, q);
    const size_t fresh   = check(Solver(q.matrix(), prm), q);
    BOOST_CHECK_LE(rebuilt, fresh + 5);

    // Another pattern of the same size.
    auto r = q;
    r.col[r.ptr[r.n-1]] = 0;
    BOOST_CHECK(!solve.precond().try_rebuild(r.matrix()));
    BOOST_CHECK_THROW(solve.precond().rebuild(r.matrix()), std::runtime_error);
    BOOST_CHECK_EQUAL(check(solve, q), rebuilt);

    // An exact solver stays exact.
    prm.precond.precond.coarse_enough = 5000;
    Precond E(p.matrix(), prm.precond);
    E.rebuild(q.matrix());
    std::vector<double> x(q.n);
    E.apply(q.rhs, x);
    BOOST_CHECK_LT(q.residual(x), 1e-9);
}

BOOST_AUTO_TEST_CASE(runtime_parameters)
{
    typedef amgcl::preconditioner::pressure_transform<
        amgcl::amg<Backend, unknown_sa, amgcl::runtime::relaxation::wrapper>
        > RP;
    typedef amgcl::make_solver<RP, amgcl::runtime::solver::wrapper<Backend>> RS;

    const int m = 24;
    const auto p = stokes(m);
    auto kind = kinds(m);
    const int nx = m * m, nu = p.nu;

    boost::property_tree::ptree prm;
    prm.put("solver.type", "fgmres");
    prm.put("solver.tol", 1e-8);
    prm.put("precond.pmask_size", p.n);
    prm.put("precond.pmask_pattern", ">" + std::to_string(nu));
    prm.put("precond.precond.relax.type", "ilu0");
    prm.put("precond.precond.coarse_enough", 100);
    prm.put("precond.precond.coarsening.kind_size", p.n);
    prm.put("precond.precond.coarsening.kind_pattern", "<" + std::to_string(nx) + "," + std::to_string(nu));

    const RS s1(p.matrix(), prm);
    BOOST_CHECK(s1.precond().prm.precond.coarsening.kind == kind);
    const size_t n1 = check(s1, p);

    std::vector<char> pmask(p.n);
    for(size_t i = 0; i < p.n; ++i) pmask[i] = kind[i] == 2;
    BOOST_CHECK(s1.precond().prm.pmask == pmask);

    prm.get_child("precond").erase("pmask_pattern");
    prm.get_child("precond.precond.coarsening").erase("kind_pattern");
    prm.put("precond.pmask", static_cast<void*>(pmask.data()));
    prm.put("precond.precond.coarsening.kind", static_cast<void*>(kind.data()));
    BOOST_CHECK_EQUAL(check(RS(p.matrix(), prm), p), n1);

    // Interleaved unknowns
    boost::property_tree::ptree c;
    c.put("kind_size", 7);
    c.put("kind_pattern", "%3");
    c.put("aggr.eps_strong", 0.1);
    const unknown_sa<Backend>::params cp(c);
    BOOST_CHECK(cp.kind == std::vector<int>({0, 1, 2, 0, 1, 2, 0}));
    BOOST_CHECK_CLOSE(cp.aggr.eps_strong, 0.1f, 1e-3);

    boost::property_tree::ptree t;
    t.put("pmask_size", 7);
    t.put("pmask_pattern", "%1:3");
    BOOST_CHECK(RP::params(t).pmask == std::vector<char>({0, 1, 0, 0, 1, 0, 0}));
    t.put("pmask_pattern", "<2");
    BOOST_CHECK(RP::params(t).pmask == std::vector<char>({1, 1, 0, 0, 0, 0, 0}));
}

BOOST_AUTO_TEST_CASE(wrong_input)
{
    auto p = stokes(8);
    auto prm = params(kinds(8));

    auto q = prm;
    q.precond.pmask.pop_back();
    BOOST_CHECK_THROW(Precond(p.matrix(), q.precond), std::runtime_error);

    q = prm;
    q.precond.precond.coarse_enough = 10;
    q.precond.precond.coarsening.kind.pop_back();
    BOOST_CHECK_THROW(Precond(p.matrix(), q.precond), std::runtime_error);

    for(ptrdiff_t j = p.ptr[3]; j < p.ptr[4]; ++j) if (p.col[j] == 3) p.val[j] = 0;
    BOOST_CHECK_THROW(Precond(p.matrix(), prm.precond), std::runtime_error);
}

template <template <class> class Coarsening>
void check_kinds() {
    typedef typename amgcl::coarsening::unknown_based<Coarsening>::template type<Backend> C;

    const int m = 32;
    auto p = stokes(m, 0.1);
    const auto kind = kinds(m);
    // Positive diagonal for the classical coarsening.
    for(ptrdiff_t j = p.ptr[p.nu]; j < p.ptr[p.n]; ++j) p.val[j] = -p.val[j];
    Matrix A(p.matrix());

    typename C::params prm;
    prm.kind = kind;
    C c(prm);

    // Two levels
    auto A1 = std::make_shared<Matrix>(A);
    std::vector<int> fine = kind;
    for(int level = 0; level < 2; ++level) {
        auto T = c.transfer_operators(*A1);
        auto &P = *std::get<0>(T);
        BOOST_CHECK_LT(P.ncols, P.nrows);
        BOOST_REQUIRE_EQUAL(c.kind.size(), P.ncols);

        ptrdiff_t mixed = 0;
        for(size_t i = 0; i < P.nrows; ++i)
            for(ptrdiff_t j = P.ptr[i]; j < P.ptr[i+1]; ++j)
                if (c.kind[P.col[j]] != fine[i]) ++mixed;
        BOOST_CHECK_EQUAL(mixed, 0);
        for(int k = 0; k < 3; ++k) BOOST_CHECK(std::count(c.kind.begin(), c.kind.end(), k) > 0);

        A1 = c.coarse_operator(*A1, P, *std::get<1>(T));
        fine = c.kind;
    }

    // Same as the base coarsening for a single kind, given or not.
    typename Coarsening<Backend>::params bprm;
    Coarsening<Backend> base(bprm);
    const auto S = stokes(m, 0.1, 1);
    const Matrix B(S.matrix());
    auto P0 = std::get<0>(base.transfer_operators(B));
    for(int k = 0; k < 2; ++k) {
        typename C::params q;
        if (k) q.kind.assign(S.n, 5);
        C cc(q);
        auto P1 = std::get<0>(cc.transfer_operators(B));
        BOOST_REQUIRE_EQUAL(P1->nnz, P0->nnz);
        BOOST_CHECK(std::equal(P0->col, P0->col + P0->nnz, P1->col));
        BOOST_CHECK(std::equal(P0->val, P0->val + P0->nnz, P1->val));
    }
}

BOOST_AUTO_TEST_CASE(kinds_are_not_mixed)
{
    check_kinds<amgcl::coarsening::smoothed_aggregation>();
    check_kinds<amgcl::coarsening::aggregation>();
    check_kinds<amgcl::coarsening::ruge_stuben>();
}

BOOST_AUTO_TEST_SUITE_END()
