#define BOOST_TEST_MODULE TestCPTR
#include <boost/test/unit_test.hpp>

// Two stage preconditioner with the pressure and the temperature in the
// reduced system.
#include <algorithm>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <tuple>
#include <vector>

#include <boost/property_tree/ptree.hpp>

#include <amgcl/adapter/block_matrix.hpp>
#include <amgcl/adapter/crs_tuple.hpp>
#include <amgcl/amg.hpp>
#include <amgcl/backend/builtin.hpp>
#include <amgcl/coarsening/runtime.hpp>
#include <amgcl/coarsening/smoothed_aggregation.hpp>
#include <amgcl/make_solver.hpp>
#include <amgcl/preconditioner/cpr_drs.hpp>
#include <amgcl/preconditioner/cptr.hpp>
#include <amgcl/relaxation/as_preconditioner.hpp>
#include <amgcl/relaxation/ilu0.hpp>
#include <amgcl/relaxation/runtime.hpp>
#include <amgcl/relaxation/spai0.hpp>
#include <amgcl/solver/bicgstab.hpp>
#include <amgcl/value_type/static_matrix.hpp>

namespace {

typedef amgcl::static_matrix<double, 2, 2> B2;
typedef amgcl::static_matrix<double, 3, 3> B3;
typedef amgcl::static_matrix<double, 3, 1> R3;

typedef amgcl::backend::builtin<double> S1;
typedef amgcl::backend::builtin<B2>     S2;
typedef amgcl::backend::builtin<B3>     S3;

template <class B>
using sa_ilu0 = amgcl::amg<B, amgcl::coarsening::smoothed_aggregation, amgcl::relaxation::ilu0>;

template <class B>
using ilu0 = amgcl::relaxation::as_preconditioner<B, amgcl::relaxation::ilu0>;

typedef std::tuple<ptrdiff_t, std::vector<ptrdiff_t>, std::vector<ptrdiff_t>, std::vector<double>> Tuple;

// Pressure, temperature and saturation on m x m grid. The first two
// have diffusion (the second one with the given coefficient), the saturation
// is advected, and everything is coupled. The extra rows are coupled to the pressure.
Tuple thermal(int m, double conductivity, int extra = 0, double scale = 1) {
    const ptrdiff_t n = 3 * m * m + extra;
    std::vector<ptrdiff_t> ptr(1, 0), col;
    std::vector<double> val;
    auto add = [&](ptrdiff_t c, double v) { col.push_back(c); val.push_back(v); };

    for(int j = 0; j < m; ++j) {
        for(int i = 0; i < m; ++i) {
            const ptrdiff_t c = j * m + i;
            const ptrdiff_t nbr[] = {j ? c - m : -1, i ? c - 1 : -1, i + 1 < m ? c + 1 : -1, j + 1 < m ? c + m : -1};
            // Upwind weights of a flow from the corner.
            const double up[] = {1.0, 0.6, 0.0, 0.0};
            const double s = 0.5 + 0.4 * std::sin(0.3 * i) * std::cos(0.2 * j);

            for(int r = 0; r < 3; ++r) {
                double dia[3] = {0, 0, 0};
                // Coefficients of the derivatives with respect to p, T, s
                auto row = [&](int k, double v[3]) {
                    v[0] = v[1] = v[2] = 0;
                    if (r == 0) { v[0] = 1;       v[1] = 0.1 * up[k];                v[2] = 0.3 * up[k]; }
                    if (r == 1) { v[0] = 0.5;     v[1] = conductivity + 0.5 * up[k]; v[2] = 0.2 * up[k]; }
                    if (r == 2) { v[0] = 0.6 * s; v[1] = 0.05 * up[k];               v[2] = scale * up[k]; }
                };
                for(int k = 0; k < 4; ++k) {
                    double v[3];
                    row(k, v);
                    for(int q = 0; q < 3; ++q) dia[q] += v[q];
                }
                dia[r] += r == 0 ? 1e-3 : r == 1 ? 1e-2 : 0.3;

                for(int k = 0; k < 2; ++k)
                    if (nbr[k] >= 0) { double v[3]; row(k, v); for(int q = 0; q < 3; ++q) add(3 * nbr[k] + q, -v[q]); }
                for(int q = 0; q < 3; ++q) add(3 * c + q, dia[q]);
                for(int k = 2; k < 4; ++k)
                    if (nbr[k] >= 0) { double v[3]; row(k, v); for(int q = 0; q < 3; ++q) add(3 * nbr[k] + q, -v[q]); }
                if (r == 0 && c < extra) add(3 * m * m + c, -0.1);
                ptr.push_back(col.size());
            }
        }
    }
    for(int e = 0; e < extra; ++e) {
        add(3 * e, -0.1);
        add(3 * m * m + e, 1);
        ptr.push_back(col.size());
    }
    return Tuple(n, ptr, col, val);
}

std::vector<double> dense(const Tuple &A) {
    const ptrdiff_t n = std::get<0>(A);
    std::vector<double> D(n * n, 0.0);
    for(ptrdiff_t i = 0; i < n; ++i)
        for(ptrdiff_t j = std::get<1>(A)[i]; j < std::get<1>(A)[i+1]; ++j)
            D[i * n + std::get<2>(A)[j]] += std::get<3>(A)[j];
    return D;
}

double residual(const Tuple &A, const std::vector<double> &f, const std::vector<double> &x) {
    double r2 = 0, f2 = 0;
    for(size_t i = 0; i < f.size(); ++i) {
        double r = f[i];
        for(ptrdiff_t j = std::get<1>(A)[i]; j < std::get<1>(A)[i+1]; ++j)
            r -= std::get<3>(A)[j] * x[std::get<2>(A)[j]];
        r2 += r * r;
        f2 += f[i] * f[i];
    }
    return std::sqrt(r2 / f2);
}

std::vector<double> rhs(const Tuple &A) {
    std::vector<double> f(std::get<0>(A));
    for(size_t i = 0; i < f.size(); ++i) f[i] = std::sin(0.1 * i);
    return f;
}

template <class Solver>
size_t check(const Solver &S, const Tuple &A) {
    const auto f = rhs(A);
    std::vector<double> x(f.size(), 0.0);
    const size_t iters = std::get<0>(S(f, x));
    BOOST_CHECK_LT(residual(A, f, x), 1e-6);
    return iters;
}

template <class Solver>
size_t check_blocks(const Solver &S, const Tuple &A) {
    const auto f = rhs(A);
    std::vector<double> x(f.size(), 0.0);
    const size_t m = f.size() / 3;
    auto F = reinterpret_cast<const R3*>(f.data());
    auto X = reinterpret_cast<R3*>(x.data());
    auto xr = amgcl::make_iterator_range(X, X + m);
    const size_t iters = std::get<0>(S(amgcl::make_iterator_range(F, F + m), xr));
    BOOST_CHECK_LT(residual(A, f, x), 1e-6);
    return iters;
}

double at(const double &v, int, int) { return v; }
template <class T, int N, int M>
double at(const amgcl::static_matrix<T, N, M> &v, int i, int j) { return v(i, j); }

// Compares the reduced matrix with A_ee - D_es D_ss^-1 A_se.
template <int m, class P>
void check_reduced(const P &p, const Tuple &A, int extra) {
    const ptrdiff_t n = std::get<0>(A), nc = (n - extra) / 3;
    const int s = 3 - m;
    const auto D = dense(A);
    const auto &E = p.eprecond().system_matrix();
    BOOST_REQUIRE_EQUAL(amgcl::backend::rows(E), nc);

    double err = 0;
    for(ptrdiff_t c = 0; c < nc; ++c) {
        std::vector<double> w(m * s);
        for(int i = 0; i < m; ++i) {
            auto d = [&](int a, int b) { return D[(3 * c + a) * n + 3 * c + b]; };
            if (s == 1) {
                w[i] = d(i, 2) / d(2, 2);
            } else {
                const double det = d(1,1) * d(2,2) - d(1,2) * d(2,1);
                w[0] = (d(0,1) * d(2,2) - d(0,2) * d(2,1)) / det;
                w[1] = (d(0,2) * d(1,1) - d(0,1) * d(1,2)) / det;
            }
        }
        std::vector<double> row(nc * m * m, 0.0);
        for(ptrdiff_t j = E.ptr[c]; j < E.ptr[c+1]; ++j)
            for(int a = 0; a < m; ++a)
                for(int b = 0; b < m; ++b) row[(E.col[j] * m + a) * m + b] += at(E.val[j], a, b);
        for(ptrdiff_t cc = 0; cc < nc; ++cc)
            for(int a = 0; a < m; ++a)
                for(int b = 0; b < m; ++b) {
                    double v = D[(3 * c + a) * n + 3 * cc + b];
                    for(int k = 0; k < s; ++k) v -= w[a * s + k] * D[(3 * c + m + k) * n + 3 * cc + b];
                    err = std::max(err, std::abs(v - row[(cc * m + a) * m + b]));
                }
    }
    BOOST_CHECK_SMALL(err, 1e-12);
}

} // namespace

BOOST_AUTO_TEST_SUITE( test_cptr )

BOOST_AUTO_TEST_CASE(reduced_system)
{
    typedef amgcl::preconditioner::cptr<sa_ilu0<S2>, ilu0<S3>> P23;
    typedef amgcl::preconditioner::cptr<sa_ilu0<S2>, ilu0<S1>> P21;
    typedef amgcl::preconditioner::cptr<sa_ilu0<S1>, ilu0<S3>> P13;
    typedef amgcl::preconditioner::cptr<sa_ilu0<S1>, ilu0<S1>> P11;

    const auto A = thermal(9, 2.0);
    const auto B = amgcl::adapter::block_matrix<B3>(A);

    check_reduced<2>(P23(B), A, 0);
    check_reduced<1>(P13(B), A, 0);
    check_reduced<2>(P21(A), A, 0);

    P11::params p1;
    p1.block_size = 3;
    check_reduced<1>(P11(A, p1), A, 0);

    const auto C = thermal(9, 2.0, 4);
    P21::params p2;
    p2.active_rows = 3 * 81;
    check_reduced<2>(P21(C, p2), C, 4);
}

// The iterations do not depend on the grid and on the conductivity.
BOOST_AUTO_TEST_CASE(convergence)
{
    typedef amgcl::solver::bicgstab<S3> K;
    typedef amgcl::make_solver<amgcl::preconditioner::cptr<sa_ilu0<S2>, ilu0<S3>>, K> CPTR;
    typedef amgcl::make_solver<amgcl::preconditioner::cpr_drs<sa_ilu0<S1>, ilu0<S3>>, K> CPR;

    for(int m : {32, 96}) {
        for(double k : {1.0, 100.0}) {
            const auto A = thermal(m, k);
            const auto B = amgcl::adapter::block_matrix<B3>(A);
            const size_t n1 = check_blocks(CPTR(B), A);
            const size_t n2 = check_blocks(CPR(B), A);
            BOOST_TEST_MESSAGE("grid " << m << ", conductivity " << k << ": " << n1 << ", CPR " << n2);
            BOOST_CHECK_LE(n1, 12);
            if (m == 96) BOOST_CHECK_LT(2 * n1, n2);
        }
    }
}

BOOST_AUTO_TEST_CASE(scalar_matrix_and_extra_rows)
{
    typedef amgcl::make_solver<
        amgcl::preconditioner::cptr<sa_ilu0<S2>, ilu0<S1>>, amgcl::solver::bicgstab<S1>
        > Solver;

    const auto A = thermal(48, 10.0);
    BOOST_CHECK_LE(check(Solver(A), A), 12);

    const auto C = thermal(48, 10.0, 5);
    Solver::params prm;
    prm.precond.active_rows = 3 * 48 * 48;
    BOOST_CHECK_LE(check(Solver(C, prm), C), 12);

    // All of the unknowns are elliptic
    Solver::params all;
    all.precond.block_size = 2;
    std::vector<ptrdiff_t> ptr, col;
    std::vector<double> val;
    ptr.push_back(0);
    const int n = 200;
    for(int i = 0; i < n; ++i) {
        if (i > 1) { col.push_back(i - 2); val.push_back(-1); }
        if (i % 2) { col.push_back(i - 1); val.push_back(-0.3); }
        col.push_back(i); val.push_back(2.5);
        if (i % 2 == 0) { col.push_back(i + 1); val.push_back(0.2); }
        if (i + 2 < n) { col.push_back(i + 2); val.push_back(-1); }
        ptr.push_back(col.size());
    }
    const Tuple T(n, ptr, col, val);
    BOOST_CHECK_LE(check(Solver(T, all), T), 10);
}

BOOST_AUTO_TEST_CASE(rebuild)
{
    typedef amgcl::make_solver<
        amgcl::preconditioner::cptr<sa_ilu0<S2>, ilu0<S3>>, amgcl::solver::bicgstab<S3>
        > Solver;

    const auto A = thermal(32, 5.0), B = thermal(32, 20.0, 0, 3.0);

    for(bool reuse : {false, true}) {
        Solver::params prm;
        prm.precond.eprecond.allow_rebuild = reuse;
        Solver S(amgcl::adapter::block_matrix<B3>(A), prm);
        check_blocks(S, A);

        S.precond().rebuild(amgcl::adapter::block_matrix<B3>(B));
        check_reduced<2>(S.precond(), B, 0);
        const size_t n1 = check_blocks(S, B);
        const size_t n2 = check_blocks(Solver(amgcl::adapter::block_matrix<B3>(B), prm), B);
        if (reuse) BOOST_CHECK_LE(n1, n2 + 3);
        else       BOOST_CHECK_EQUAL(n1, n2);
    }

    Solver S(amgcl::adapter::block_matrix<B3>(A));
    const auto C = thermal(31, 5.0);
    BOOST_CHECK(!S.precond().try_rebuild(amgcl::adapter::block_matrix<B3>(C)));
    BOOST_CHECK_THROW(S.precond().rebuild(amgcl::adapter::block_matrix<B3>(C)), std::runtime_error);
    check_blocks(S, A);
}

BOOST_AUTO_TEST_CASE(parameters)
{
    typedef amgcl::preconditioner::cptr<
        amgcl::amg<S2, amgcl::runtime::coarsening::wrapper, amgcl::runtime::relaxation::wrapper>,
        amgcl::relaxation::as_preconditioner<S1, amgcl::runtime::relaxation::wrapper>
        > P;
    typedef amgcl::make_solver<P, amgcl::solver::bicgstab<S1>> Solver;

    const auto A = thermal(32, 0.1);
    boost::property_tree::ptree prm;
    prm.put("precond.block_size", 3);
    prm.put("precond.eprecond.coarsening.type", "aggregation");
    prm.put("precond.eprecond.relax.type", "ilu0");
    prm.put("precond.sprecond.type", "ilu0");
    BOOST_CHECK_LE(check(Solver(A, prm), A), 20);

    P::params p;
    p.block_size = 1;
    BOOST_CHECK_THROW(P(A, p), std::runtime_error);
    p.block_size = 3;
    p.active_rows = 4;
    BOOST_CHECK_THROW(P(A, p), std::runtime_error);

    // The saturation is not in its equation.
    auto Z = A;
    for(size_t i = 2; i < std::get<1>(Z).size() - 1; i += 3)
        for(ptrdiff_t j = std::get<1>(Z)[i]; j < std::get<1>(Z)[i+1]; ++j)
            if (std::get<2>(Z)[j] == static_cast<ptrdiff_t>(i)) std::get<3>(Z)[j] = 0;
    p.active_rows = 0;
    BOOST_CHECK_THROW(P(Z, p), std::runtime_error);
}

BOOST_AUTO_TEST_SUITE_END()
