#define BOOST_TEST_MODULE TestCoupledRebuild
#include <boost/test/unit_test.hpp>

// Rebuild of the composite preconditioners (CPR and Schur pressure
// correction) with the new values of the system matrix.
#include <algorithm>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include <boost/property_tree/ptree.hpp>

#include <amgcl/adapter/block_matrix.hpp>
#include <amgcl/adapter/crs_tuple.hpp>
#include <amgcl/amg.hpp>
#include <amgcl/backend/builtin.hpp>
#include <amgcl/coarsening/aggregation.hpp>
#include <amgcl/coarsening/smoothed_aggregation.hpp>
#include <amgcl/make_block_solver.hpp>
#include <amgcl/make_solver.hpp>
#include <amgcl/preconditioner/cpr.hpp>
#include <amgcl/preconditioner/cpr_drs.hpp>
#include <amgcl/preconditioner/runtime.hpp>
#include <amgcl/preconditioner/schur_pressure_correction.hpp>
#include <amgcl/profiler.hpp>
#include <amgcl/relaxation/as_preconditioner.hpp>
#include <amgcl/relaxation/ilu0.hpp>
#include <amgcl/relaxation/spai0.hpp>
#include <amgcl/solver/bicgstab.hpp>
#include <amgcl/solver/preonly.hpp>
#include <amgcl/value_type/static_matrix.hpp>

#include "reservoir_problem.hpp"
#include "stokes_problem.hpp"

namespace amgcl { profiler<> prof; }

namespace {

typedef amgcl::static_matrix<double, 3, 3> Block;
typedef amgcl::backend::builtin<double>    Scalar;
typedef amgcl::backend::builtin<Block>     Blocks;

template <class B>
using ilu0 = amgcl::relaxation::as_preconditioner<B, amgcl::relaxation::ilu0>;

typedef amgcl::amg<Scalar, amgcl::coarsening::aggregation, amgcl::relaxation::spai0>          plain_amg;
typedef amgcl::amg<Scalar, amgcl::coarsening::smoothed_aggregation, amgcl::relaxation::spai0> smoothed_amg;

template <class P>
using once = amgcl::make_solver<P, amgcl::solver::preonly<Scalar>>;

// The aggregates do not depend on the values of the matrix, so the rebuilt
// hierarchy is the same as the new one.
void setup(plain_amg::params &prm) {
    prm.coarsening.aggr.eps_strong = 0;
    prm.coarse_enough = 20;
    prm.allow_rebuild = true;
}
void setup(smoothed_amg::params &prm) { prm.coarse_enough = 20; prm.allow_rebuild = true; }
template <class P> void setup(P&) {}

// Result of a single application of the preconditioner.
template <class Precond>
std::vector<double> apply(const Precond &P, size_t n) {
    typedef typename Precond::backend_type::value_type value_type;
    typedef typename amgcl::math::rhs_of<value_type>::type rhs_type;
    const size_t m = n / amgcl::math::static_rows<value_type>::value;

    std::vector<double> f(n), x(n, 0.0);
    for(size_t i = 0; i < n; ++i) f[i] = 1 + std::sin(3.0 * i);

    amgcl::backend::numa_vector<rhs_type> F(m), X(m);
    std::copy_n(reinterpret_cast<const rhs_type*>(f.data()), m, F.data());
    P.apply(F, X);
    std::copy_n(X.data(), m, reinterpret_cast<rhs_type*>(x.data()));
    return x;
}

double difference(const std::vector<double> &a, const std::vector<double> &b) {
    double d = 0, s = 0;
    for(size_t i = 0; i < a.size(); ++i) {
        d += (a[i] - b[i]) * (a[i] - b[i]);
        s += b[i] * b[i];
    }
    return std::sqrt(d / s);
}

template <class Matrix> const Matrix& as(const Matrix &A, Scalar) { return A; }
template <class Matrix>
auto as(const Matrix &A, Blocks) -> decltype(amgcl::adapter::block_matrix<Block>(A)) {
    return amgcl::adapter::block_matrix<Block>(A);
}

// Removes a couple of nonzeros.
strip drop(const strip &A) {
    ptrdiff_t n;
    std::vector<ptrdiff_t> ptr, col, p(1, 0), c;
    std::vector<double> val, v;
    std::tie(n, ptr, col, val) = A;
    for(ptrdiff_t i = 0; i < n; ++i) {
        for(ptrdiff_t j = ptr[i]; j < ptr[i+1]; ++j) {
            // The block is only gone when all of its values are.
            if (i / 3 == 7 && col[j] / 3 == 8) continue;
            c.push_back(col[j]);
            v.push_back(val[j]);
        }
        p.push_back(c.size());
    }
    return std::make_tuple(n, p, c, v);
}

// Precond::rebuild() is the same as a new setup when the setup of the nested
// preconditioners does not depend on their history.
template <class Precond, class M1, class M2, class M3>
void check_rebuild(const typename Precond::params &prm, const M1 &A, const M2 &B, const M3 &C, size_t n, bool exact) {
    Precond P(A, prm), Q(B, prm);
    const std::vector<double> a = apply(P, n), b = apply(Q, n);
    BOOST_REQUIRE(difference(a, b) > 1e-3);

    P.rebuild(A);
    BOOST_CHECK_SMALL(difference(apply(P, n), a), 1e-12);

    // A copy should not notice the change.
    Precond S(P);
    P.rebuild(B);
    BOOST_CHECK_SMALL(difference(apply(S, n), a), 1e-12);
    if (exact) BOOST_CHECK_SMALL(difference(apply(P, n), b), 1e-12);

    // Repeated rebuild
    const std::vector<double> c = apply(P, n);
    P.rebuild(A);
    P.rebuild(B);
    if (exact) BOOST_CHECK_SMALL(difference(apply(P, n), b), 1e-12);
    P.rebuild(A);
    if (exact) BOOST_CHECK_SMALL(difference(apply(P, n), a), 1e-12);

    // The change of the pattern is reported, and the preconditioner is still
    // the same.
    const std::vector<double> before = apply(P, n);
    BOOST_CHECK_THROW(P.rebuild(C), std::runtime_error);
    BOOST_CHECK(apply(P, n) == before);
}

template <class Precond, class B>
void test_cpr(bool wells, bool exact, bool pressure_residual = false) {
    const ptrdiff_t m = 16;
    std::vector<ptrdiff_t> part = {0, m * m}, dom;
    crs_problem p1 = reservoir(m, part, wells, dom), p2 = reservoir(m, part, wells, dom, 0.7);
    const strip A1 = p1.part(0, p1.rows()), A2 = p2.part(0, p2.rows()), A3 = drop(A1);

    typename Precond::params prm;
    prm.block_size = 3;
    if (wells) prm.active_rows = 3 * m * m;
    setup(prm.pprecond);
    prm.pressure_residual = pressure_residual;
    check_rebuild<Precond>(prm, as(A1, B()), as(A2, B()), as(A3, B()), p1.rows(), exact);
}

// The residual of the pressure equations is the same as the product of the
// transfer operator with the full residual.
template <class Precond, class B>
void test_pressure_residual(bool wells) {
    const ptrdiff_t m = 16;
    std::vector<ptrdiff_t> part = {0, m * m}, dom;
    crs_problem p1 = reservoir(m, part, wells, dom), p2 = reservoir(m, part, wells, dom, 0.7);
    const strip A1 = p1.part(0, p1.rows()), A2 = p2.part(0, p2.rows());
    const size_t n = p1.rows();

    typename Precond::params prm;
    prm.block_size = 3;
    if (wells) prm.active_rows = 3 * m * m;
    setup(prm.pprecond);
    Precond P(as(A1, B()), prm);
    prm.pressure_residual = true;
    Precond Q(as(A1, B()), prm);
    BOOST_CHECK_SMALL(difference(apply(Q, n), apply(P, n)), 1e-12);

    for(bool transfer : {false, true}) {
        P.partial_update(as(A2, B()), transfer);
        Q.partial_update(as(A2, B()), transfer);
        BOOST_CHECK_SMALL(difference(apply(Q, n), apply(P, n)), 1e-12);
    }
}

template <class Schur>
void test_schur(typename Schur::params prm, bool exact) {
    const auto p1 = stokes(16, 0.05, 1.0), p2 = stokes(16, 0.2, 200.0);
    auto p3 = p1;
    p3.ptr.back() -= 1; p3.col.pop_back(); p3.val.pop_back();

    prm.pmask.assign(p1.n, 0);
    std::fill(prm.pmask.begin() + p1.nu, prm.pmask.end(), 1);
    check_rebuild<Schur>(prm, p1.matrix(), p2.matrix(), p3.matrix(), p1.n, exact);
}

} // namespace

BOOST_AUTO_TEST_SUITE( test_coupled_rebuild )

BOOST_AUTO_TEST_CASE( cpr_preconditioners )
{
    using namespace amgcl::preconditioner;
    for(bool wells : {false, true}) {
        test_cpr< cpr<ilu0<Scalar>, ilu0<Scalar>>, Scalar >(wells, true);
        test_cpr< cpr<plain_amg,    ilu0<Scalar>>, Scalar >(wells, true);
        test_cpr< cpr<smoothed_amg, ilu0<Scalar>>, Scalar >(wells, false);
        test_cpr< cpr_drs<ilu0<Scalar>, ilu0<Scalar>>, Scalar >(wells, true);
        test_cpr< cpr_drs<plain_amg,    ilu0<Scalar>>, Scalar >(wells, true);
    }
    test_cpr< cpr<ilu0<Scalar>, ilu0<Blocks>>, Blocks >(false, true);
    test_cpr< cpr<plain_amg,    ilu0<Blocks>>, Blocks >(false, true);
    test_cpr< cpr_drs<ilu0<Scalar>, ilu0<Blocks>>, Blocks >(false, true);
    test_cpr< cpr_drs<plain_amg,    ilu0<Blocks>>, Blocks >(false, true);
}

BOOST_AUTO_TEST_CASE( cpr_pressure_residual )
{
    using namespace amgcl::preconditioner;
    for(bool wells : {false, true}) {
        test_pressure_residual< cpr<plain_amg, ilu0<Scalar>>, Scalar >(wells);
        test_pressure_residual< cpr_drs<plain_amg, ilu0<Scalar>>, Scalar >(wells);
        test_cpr< cpr<plain_amg, ilu0<Scalar>>, Scalar >(wells, true, true);
        test_cpr< cpr_drs<plain_amg, ilu0<Scalar>>, Scalar >(wells, true, true);
    }
    test_pressure_residual< cpr<plain_amg, ilu0<Blocks>>, Blocks >(false);
    test_pressure_residual< cpr_drs<plain_amg, ilu0<Blocks>>, Blocks >(false);
    test_cpr< cpr<plain_amg, ilu0<Blocks>>, Blocks >(false, true, true);
    test_cpr< cpr_drs<plain_amg, ilu0<Blocks>>, Blocks >(false, true, true);
}

BOOST_AUTO_TEST_CASE( cpr_updates_the_pressure_system )
{
    // partial_update() leaves the pressure preconditioner as it was, rebuild()
    // does not.
    typedef amgcl::preconditioner::cpr<plain_amg, ilu0<Scalar>> CPR;
    const ptrdiff_t m = 16;
    std::vector<ptrdiff_t> part = {0, m * m}, dom;
    crs_problem p1 = reservoir(m, part, false, dom), p2 = reservoir(m, part, false, dom, 0.7);
    const strip A1 = p1.part(0, p1.rows()), A2 = p2.part(0, p2.rows());

    CPR::params prm;
    prm.block_size = 3;
    setup(prm.pprecond);
    CPR P(A1, prm), Q(A2, prm);
    const std::vector<double> before = apply(P.pprecond(), m * m), fresh = apply(Q.pprecond(), m * m);

    P.partial_update(A2);
    BOOST_CHECK(apply(P.pprecond(), m * m) == before);
    BOOST_CHECK(difference(apply(P, 3 * m * m), apply(Q, 3 * m * m)) > 1e-3);

    P.rebuild(A2);
    BOOST_CHECK_SMALL(difference(apply(P.pprecond(), m * m), fresh), 1e-12);
    BOOST_CHECK_SMALL(difference(apply(P, 3 * m * m), apply(Q, 3 * m * m)), 1e-12);

    // Without allow_rebuild there is nothing to reuse, so this is a new setup.
    prm.pprecond.allow_rebuild = false;
    CPR R(A1, prm);
    R.rebuild(A2);
    BOOST_CHECK_SMALL(difference(apply(R, 3 * m * m), apply(Q, 3 * m * m)), 1e-12);
}

BOOST_AUTO_TEST_CASE( schur_pressure_correction )
{
    using amgcl::preconditioner::schur_pressure_correction;

    typedef schur_pressure_correction<once<ilu0<Scalar>>, once<ilu0<Scalar>>> Simple;
    for(int type = 1; type <= 3; ++type)
        for(int adjust_p = 0; adjust_p <= 2; ++adjust_p)
            for(int opt = 0; opt < 4; ++opt) {
                Simple::params prm;
                prm.type = type;
                prm.adjust_p = adjust_p;
                prm.approx_schur = opt & 1;
                prm.simplec_dia  = opt & 2;
                test_schur<Simple>(prm, true);
            }

    {
        typedef schur_pressure_correction<once<plain_amg>, once<plain_amg>> Schur;
        Schur::params prm;
        setup(prm.usolver.precond);
        setup(prm.psolver.precond);
        test_schur<Schur>(prm, true);
    }

    {
        typedef schur_pressure_correction<once<smoothed_amg>, once<ilu0<Scalar>>> Schur;
        Schur::params prm;
        setup(prm.usolver.precond);
        test_schur<Schur>(prm, false);
    }

    {
        // Block-valued solver for the velocity
        typedef amgcl::static_matrix<double, 2, 2> Block2;
        typedef amgcl::backend::builtin<Block2>    Blocks2;
        typedef amgcl::make_block_solver<
            amgcl::amg<Blocks2, amgcl::coarsening::aggregation, amgcl::relaxation::spai0>,
            amgcl::solver::preonly<Blocks2>
            > USolver;
        typedef schur_pressure_correction<USolver, once<ilu0<Scalar>>> Schur;
        Schur::params prm;
        prm.usolver.precond.coarsening.aggr.eps_strong = 0;
        prm.usolver.precond.coarse_enough = 20;
        prm.usolver.precond.allow_rebuild = true;
        test_schur<Schur>(prm, true);
    }
}

BOOST_AUTO_TEST_CASE( runtime_preconditioners )
{
    // Each class of the runtime preconditioner as the pressure solver.
    typedef amgcl::preconditioner::cpr<
        amgcl::runtime::preconditioner<Scalar>,
        amgcl::runtime::preconditioner<Scalar>
        > CPR;

    const ptrdiff_t m = 16;
    std::vector<ptrdiff_t> part = {0, m * m}, dom;
    crs_problem p1 = reservoir(m, part, false, dom), p2 = reservoir(m, part, false, dom, 0.7);
    const strip A1 = p1.part(0, p1.rows()), A2 = p2.part(0, p2.rows()), A3 = drop(A1);

    for(std::string c : {"amg", "amg-no-rebuild", "relaxation", "dummy", "nested"}) {
        boost::property_tree::ptree prm;
        prm.put("block_size", 3);
        prm.put("sprecond.class", "relaxation");
        prm.put("sprecond.type", "ilu0");

        const std::string amg = c == "nested" ? "pprecond.precond." : "pprecond.";
        if (c == "relaxation") {
            prm.put("pprecond.class", "relaxation");
            prm.put("pprecond.type", "spai0");
        } else if (c == "dummy") {
            prm.put("pprecond.class", "dummy");
        } else {
            if (c == "nested") {
                prm.put("pprecond.class", "nested");
                prm.put("pprecond.solver.type", "preonly");
            }
            prm.put(amg + "class", "amg");
            prm.put(amg + "coarsening.type", "aggregation");
            prm.put(amg + "coarsening.aggr.eps_strong", 0.0);
            prm.put(amg + "coarse_enough", 20);
            prm.put(amg + "allow_rebuild", c != "amg-no-rebuild");
        }

        BOOST_TEST_MESSAGE(c);
        check_rebuild<CPR>(prm, A1, A2, A3, p1.rows(), true);
    }
}

BOOST_AUTO_TEST_CASE( solution_with_rebuild )
{
    typedef amgcl::make_solver<
        amgcl::preconditioner::cpr<smoothed_amg, ilu0<Scalar>>,
        amgcl::solver::bicgstab<Scalar>
        > Solver;

    const ptrdiff_t m = 32;
    std::vector<ptrdiff_t> part = {0, m * m}, dom;
    crs_problem p1 = reservoir(m, part, false, dom);

    Solver::params prm;
    prm.precond.block_size = 3;
    setup(prm.precond.pprecond);
    Solver S(p1.part(0, p1.rows()), prm);

    for(double change : {0.2, 0.4, 0.8, 1.6}) {
        crs_problem p2 = reservoir(m, part, false, dom, change);
        const strip A = p2.part(0, p2.rows());
        S.precond().rebuild(A);

        std::vector<double> f(p2.rows(), 1.0), x(p2.rows(), 0.0), y(p2.rows(), 0.0), r(p2.rows());
        size_t i1, i2;
        double e1, e2;
        std::tie(i1, e1) = S(f, x);

        Solver T(A, prm);
        std::tie(i2, e2) = T(f, y);

        amgcl::backend::crs<double> K(A);
        amgcl::backend::residual(f, K, x, r);
        BOOST_CHECK_SMALL(std::sqrt(amgcl::backend::inner_product(r, r) / f.size()), 1e-7);
        BOOST_CHECK_LE(i1, i2 + 2);
    }
}

BOOST_AUTO_TEST_SUITE_END()
