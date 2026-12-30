#define BOOST_TEST_MODULE TestCycle
#include <boost/test/unit_test.hpp>

#include <algorithm>
#include <cmath>
#include <complex>
#include <functional>
#include <initializer_list>
#include <map>
#include <random>
#include <sstream>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <amgcl/backend/builtin.hpp>
#include <amgcl/value_type/complex.hpp>
#include <amgcl/value_type/static_matrix.hpp>
#include <amgcl/adapter/crs_tuple.hpp>
#include <amgcl/amg.hpp>
#include <amgcl/make_solver.hpp>
#include <amgcl/coarsening/runtime.hpp>
#include <amgcl/coarsening/smoothed_aggregation.hpp>
#include <amgcl/relaxation/spai0.hpp>
#include <amgcl/solver/cg.hpp>
#include <amgcl/relaxation/runtime.hpp>
#include <amgcl/solver/runtime.hpp>
#include <amgcl/profiler.hpp>

#include "convection_diffusion.hpp"

namespace amgcl { profiler<> prof; }

namespace {

// Conversion of the entries of a scalar matrix.
template <class T> struct entry {
    static T get(double v) { return static_cast<T>(v); }
};

template <class T> struct entry< std::complex<T> > {
    static std::complex<T> get(double v) { return std::complex<T>(v, v > 0 ? 0.1 * v : 0); }
};

template <class T> struct entry< amgcl::static_matrix<T, 2, 2> > {
    static amgcl::static_matrix<T, 2, 2> get(double v) {
        amgcl::static_matrix<T, 2, 2> a;
        a(0, 0) = v; a(1, 1) = 2 * v;
        a(0, 1) = a(1, 0) = 0.1 * v;
        return a;
    }
};

template <class V>
struct problem {
    typedef typename amgcl::math::rhs_of<V>::type rhs_type;

    ptrdiff_t n;
    std::vector<ptrdiff_t> ptr, col;
    std::vector<V> val;
    std::vector<rhs_type> rhs;

    problem(ptrdiff_t m, double peclet) {
        std::vector<double> v;
        n = convection_diffusion(m, peclet, true, ptr, col, v);
        for(double a : v) val.push_back(entry<V>::get(a));
        rhs.assign(n, amgcl::math::constant<rhs_type>(1));
    }

    std::tuple<ptrdiff_t&, std::vector<ptrdiff_t>&, std::vector<ptrdiff_t>&, std::vector<V>&>
    matrix() { return std::tie(n, ptr, col, val); }
};

typedef amgcl::backend::builtin<double> Backend;

template <class B>
struct types {
    typedef amgcl::amg<
        B,
        amgcl::runtime::coarsening::wrapper,
        amgcl::runtime::relaxation::wrapper
        > amg;
};

typedef types<Backend>::amg AMG;

std::vector<double> amg_apply(const AMG &P, const std::vector<double> &f) {
    Backend::vector r(f), x(f.size());
    P.apply(r, x);
    return std::vector<double>(x.data(), x.data() + f.size());
}

double difference(const std::vector<double> &x, const std::vector<double> &y) {
    double d = 0, n = 0;
    for(size_t i = 0; i < x.size(); ++i) {
        d = std::max(d, std::abs(x[i] - y[i]));
        n = std::max(n, std::abs(x[i]));
    }
    return d / n;
}

template <class T>
std::complex<double> dot(const std::vector<T> &x, const std::vector<T> &y) {
    std::complex<double> s = 0;
    for(size_t i = 0; i < x.size(); ++i)
        s += std::complex<double>(amgcl::math::inner_product(x[i], y[i]));
    return s;
}

double random_value(std::mt19937 &rng, double) {
    return std::uniform_real_distribution<double>(-1, 1)(rng);
}

std::complex<double> random_value(std::mt19937 &rng, std::complex<double>) {
    double re = random_value(rng, 0.0), im = random_value(rng, 0.0);
    return std::complex<double>(re, im);
}

// The residual should be orthogonal to the search directions (or to the products
// of the matrix and the directions).
template <class T>
void test_projection(bool galerkin, double tol) {
    typedef amgcl::backend::builtin<T> B;
    typedef typename B::vector vector;

    std::mt19937 rng(42);
    const ptrdiff_t n = 50;

    amgcl::backend::crs<T> A;
    A.set_size(n, n);
    for(ptrdiff_t i = 0; i <= n; ++i) A.ptr[i] = i * n;
    A.set_nonzeros(n * n);
    for(ptrdiff_t i = 0; i < n; ++i)
        for(ptrdiff_t j = 0; j < n; ++j) {
            A.col[i * n + j] = j;
            A.val[i * n + j] = random_value(rng, T()) + (i == j ? T(20) : T(0));
        }

    std::vector<T> f(n), c[2];
    for(auto &v : f) v = random_value(rng, T());
    for(auto &k : c) {
        k.resize(n);
        // The first direction is good enough to reach the tolerance of 0.9.
        for(ptrdiff_t i = 0; i < n; ++i) k[i] = f[i] + random_value(rng, T());
    }

    amgcl::cycle_params prm;
    prm.galerkin = galerkin;
    prm.tol      = tol;

    amgcl::detail::cycle_workspace<vector> work;
    work.template init<B>(n, typename B::params());

    int calls = 0;
    vector r(f), x(n);
    amgcl::detail::krylov_correction(prm, A, r, x, work,
            amgcl::solver::detail::default_inner_product(),
            [&](const vector&, vector &u, unsigned step) {
                BOOST_CHECK_EQUAL(step, calls);
                for(ptrdiff_t i = 0; i < n; ++i) u[i] = c[step][i];
                ++calls;
            });

    BOOST_CHECK_EQUAL(calls, tol > 0.5 ? 1 : 2);

    auto residual = [&](const std::vector<T> &b, const T *y) {
        std::vector<T> s(b);
        for(ptrdiff_t i = 0; i < n; ++i)
            for(ptrdiff_t j = 0; j < n; ++j) s[i] -= A.val[i * n + j] * y[j];
        return s;
    };

    std::vector<T> s = residual(f, x.data()), zero(n);
    BOOST_CHECK(std::abs(dot(s, s)) < std::abs(dot(f, f)));

    for(int k = 0; k < calls; ++k) {
        std::vector<T> t = galerkin ? c[k] : residual(zero, c[k].data());
        BOOST_CHECK_SMALL(std::abs(dot(s, t)) / std::sqrt(std::abs(dot(f, f) * dot(t, t))), 1e-12);
    }
}

} // namespace

BOOST_AUTO_TEST_SUITE( test_cycle )

BOOST_AUTO_TEST_CASE(projection)
{
    for(bool galerkin : {false, true}) {
        for(double tol : {0.0, 0.9}) {
            test_projection<double>(galerkin, tol);
            test_projection< std::complex<double> >(galerkin, tol);
        }
    }
}

BOOST_AUTO_TEST_CASE(shapes)
{
    problem<double> p(20, 10);

    double error;
    auto run = [&](const char *type, int kappa) {
        boost::property_tree::ptree prm;
        prm.put("coarsening.type", "quality_aggregation");
        prm.put("relax.type", "gauss_seidel");
        prm.put("relax.serial", true);
        prm.put("coarse_enough", 50);
        if (*type) prm.put("cycle.type", type);
        if (kappa >= 0) prm.put("cycle.kappa", kappa);
        AMG P(p.matrix(), prm);

        // Convergence of the stationary iterations
        std::vector<double> x(p.n, 0.0), r(p.rhs);
        for(int iter = 0; iter < 10; ++iter) {
            const std::vector<double> d = amg_apply(P, r);
            for(ptrdiff_t i = 0; i < p.n; ++i) x[i] += d[i];

            error = 0;
            for(ptrdiff_t i = 0; i < p.n; ++i) {
                r[i] = p.rhs[i];
                for(ptrdiff_t j = p.ptr[i]; j < p.ptr[i+1]; ++j) r[i] -= p.val[j] * x[p.col[j]];
                error += r[i] * r[i];
            }
        }

        return amg_apply(P, p.rhs);
    };

    const std::vector<double> V = run("", -1);
    const double error_v = error;

    // The default cycle ignores the parameters.
    BOOST_CHECK_EQUAL(difference(V, run("standard", 5)), 0);

    // There is nothing to repeat with kappa = 1.
    BOOST_CHECK_EQUAL(difference(V, run("kappa",  1)), 0);
    BOOST_CHECK_EQUAL(difference(V, run("krylov", 1)), 0);

    // The W-cycle is reached when kappa is equal to the number of levels.
    const std::vector<double> W = run("kappa", 100);
    const double error_w = error;
    BOOST_CHECK(difference(V, W) > 1e-6);
    BOOST_CHECK(difference(W, run("kappa", 2)) > 1e-10);
    BOOST_CHECK_EQUAL(difference(W, run("kappa", 10)), 0);

    // The coarse problems are solved more accurately.
    run("krylov", 0);
    BOOST_CHECK(error_w < 0.5 * error_v);
    BOOST_CHECK(error   < 0.5 * error_v);
}

BOOST_AUTO_TEST_CASE(two_levels)
{
    // The second solve on the coarsest level continues the first one, so with the
    // relaxation used instead of the direct solver that is the same as more
    // sweeps of the relaxation.
    problem<double> p(12, 10);

    typedef amgcl::coarsening::quality_aggregation<Backend> Coarsening;
    typedef amgcl::relaxation::gauss_seidel<Backend> Relax;

    AMG::params prm;
    prm.coarsening.put("type", "quality_aggregation");
    prm.relax.put("type", "gauss_seidel");
    prm.relax.put("serial", true);
    prm.max_levels = 2;
    prm.coarse_enough = 50;
    prm.cycle.type = amgcl::cycle_kind::kappa;
    prm.cycle.kappa = 2;

    const std::vector<double> x = amg_apply(AMG(p.matrix(), prm), p.rhs);

    Backend::matrix A(p.matrix());
    Coarsening C;
    std::shared_ptr<Backend::matrix> P, R;
    std::tie(P, R) = C.transfer_operators(A);
    auto Ac = C.coarse_operator(A, *P, *R);
    amgcl::backend::sort_rows(*Ac);

    const size_t n = A.nrows, m = Ac->nrows;
    Relax::params rprm;
    rprm.serial = true;
    Relax S(A, rprm, Backend::params()), Sc(*Ac, rprm, Backend::params());

    Backend::vector f(p.rhs), y(n), t(n), fc(m), yc(m), tc(m);
    amgcl::backend::clear(y);
    amgcl::backend::clear(yc);
    S.apply_pre(A, f, y, t);
    amgcl::backend::residual(f, A, y, t);
    amgcl::backend::spmv(1, *R, t, 0, fc);
    for(int i = 0; i < 2; ++i) {
        Sc.apply_pre (*Ac, fc, yc, tc);
        Sc.apply_post(*Ac, fc, yc, tc);
    }
    amgcl::backend::spmv(1, *P, yc, 1, y);
    S.apply_post(A, f, y, t);

    BOOST_CHECK_SMALL(difference(x, std::vector<double>(y.data(), y.data() + n)), 1e-13);
}

template <class V, class S>
void test_solver(const std::string &type, const std::string &solver, double peclet, double tol) {
    typedef amgcl::backend::builtin<V> SBackend;
    typedef amgcl::backend::builtin<S> PBackend;
    typedef typename SBackend::vector vector;

    size_t iters[2];
    for(int k = 0; k < 2; ++k) {
        problem<V> p(k ? 32 : 16, peclet);

        boost::property_tree::ptree prm;
        prm.put("precond.coarsening.type", "quality_aggregation");
        prm.put("precond.relax.type", "ilu0");
        prm.put("precond.cycle.type", type);
        prm.put("precond.coarse_enough", 200);
        prm.put("solver.type", solver);
        prm.put("solver.tol", tol);

        amgcl::make_solver<
            typename types<PBackend>::amg,
            amgcl::runtime::solver::wrapper<SBackend>
            > solve(p.matrix(), prm);

        vector f(p.rhs), x(p.n), r(p.n);
        amgcl::backend::clear(x);

        // The precision of the matrix in the preconditioner may be lower.
        typename SBackend::matrix A(p.matrix());

        double error;
        std::tie(iters[k], error) = solve(A, f, x);

        amgcl::backend::residual(f, A, x, r);
        double true_error = std::sqrt(std::abs(
                    amgcl::backend::inner_product(r, r) / amgcl::backend::inner_product(f, f)));

        BOOST_CHECK_LE(error, tol);
        BOOST_CHECK_LE(true_error, 2 * tol);
        BOOST_TEST_MESSAGE(type << " " << solver << " Pe " << peclet << ": " << iters[k]);
    }

    BOOST_CHECK_LE(iters[1], 25);
    if (type == "krylov" && (solver == "fgmres" || solver == "sketched_gmres"))
        BOOST_CHECK_LE(iters[1], iters[0] + 5);
}

BOOST_AUTO_TEST_CASE(solvers)
{
    typedef std::complex<double> C;
    typedef amgcl::static_matrix<double, 2, 2> M;
    typedef amgcl::static_matrix<float,  2, 2> Mf;

    for(double peclet : {0.0, 10.0, 1e4}) {
        test_solver<double, double>("krylov", "fgmres", peclet, 1e-8);
        test_solver<double, double>("kappa",  "gmres",  peclet, 1e-8);

        // The solvers that are documented as safe.
        for(auto s : {"bicgstab", "idrs", "sketched_gmres"})
            test_solver<double, double>("krylov", s, peclet, 1e-8);
    }

    test_solver<double, float>("krylov", "fgmres", 10, 1e-8);
    test_solver<C, C>("krylov", "fgmres", 10, 1e-8);
    test_solver<M, M>("krylov", "fgmres", 10, 1e-8);
    test_solver<M, Mf>("krylov", "fgmres", 10, 1e-8);
}

BOOST_AUTO_TEST_CASE(slow_coarsening)
{
    // The number of nonzeros on each level is about half of the previous one, so
    // the unlimited W-cycle would be as expensive on each of the levels.
    problem<double> p(24, 10);

    AMG::params prm;
    prm.coarsening.put("type", "quality_aggregation");
    prm.coarsening.put("aggr.npass", 1);
    prm.relax.put("type", "ilu0");
    prm.coarse_enough = 50;
    prm.cycle.type = amgcl::cycle_kind::krylov;

    prm.cycle.kappa = 0;
    AMG limited(p.matrix(), prm);

    prm.cycle.kappa = 100;
    AMG full(p.matrix(), prm);

    // The vectors are not allocated on the levels with a single solve.
    BOOST_CHECK(limited.bytes() < full.bytes());
    BOOST_CHECK(difference(amg_apply(limited, p.rhs), amg_apply(full, p.rhs)) > 1e-10);
}

BOOST_AUTO_TEST_CASE(rebuild)
{
    problem<double> p(16, 10), q(16, 20);

    for(auto type : {"kappa", "krylov"}) {
        boost::property_tree::ptree prm;
        prm.put("coarsening.type", "smoothed_aggregation");
        prm.put("relax.type", "spai0");
        prm.put("coarse_enough", 50);
        prm.put("allow_rebuild", true);
        prm.put("cycle.type", type);

        AMG a(p.matrix(), prm), b(p.matrix(), prm);
        const std::vector<double> x = amg_apply(b, p.rhs);

        a.rebuild(q.matrix());
        BOOST_CHECK(difference(x, amg_apply(a, p.rhs)) > 1e-6);

        a.rebuild(p.matrix());
        BOOST_CHECK_SMALL(difference(x, amg_apply(a, p.rhs)), 1e-12);
    }
}

// SPAI-0 that remembers the number of its applications for each matrix size.
static std::map<size_t, std::pair<int, int>, std::greater<size_t>> sweeps;

template <class B>
struct counting : public amgcl::relaxation::spai0<B> {
    typedef amgcl::relaxation::spai0<B> Base;
    using Base::Base;

    template <class A, class F, class X, class T>
    void apply_pre(const A &a, const F &f, X &x, T &t) const {
        ++sweeps[amgcl::backend::rows(a)].first;
        Base::apply_pre(a, f, x, t);
    }
    template <class A, class F, class X, class T>
    void apply_pre_zero(const A &a, const F &f, X &x, T &t) const {
        ++sweeps[amgcl::backend::rows(a)].first;
        Base::apply_pre_zero(a, f, x, t);
    }
    template <class A, class F, class X, class T>
    void apply_post(const A &a, const F &f, X &x, T &t) const {
        ++sweeps[amgcl::backend::rows(a)].second;
        Base::apply_post(a, f, x, t);
    }
};

BOOST_AUTO_TEST_CASE(sweeps_per_level)
{
    typedef amgcl::backend::builtin<double> Backend;
    typedef amgcl::make_solver<
        amgcl::amg<Backend, amgcl::coarsening::smoothed_aggregation, counting>,
        amgcl::solver::cg<Backend>
        > Solver;

    problem<double> p(24, 0);

    auto run = [&](amgcl::level_sweeps npre, amgcl::level_sweeps npost, bool direct) {
        Solver::params prm;
        prm.precond.npre  = npre;
        prm.precond.npost = npost;
        prm.precond.coarse_enough = 10;
        prm.precond.direct_coarse = direct;
        prm.precond.allow_rebuild = true;

        Solver S(p.matrix(), prm);
        std::vector<double> x(p.n);

        size_t iters[2];
        for(size_t &it : iters) {
            sweeps.clear();
            S.precond().apply(p.rhs, x);

            BOOST_REQUIRE_GE(sweeps.size(), 2);
            size_t level = 0;
            for(auto &s : sweeps) {
                BOOST_CHECK_EQUAL(s.second.first,  npre[level]);
                BOOST_CHECK_EQUAL(s.second.second, npost[level]);
                ++level;
            }

            std::fill(x.begin(), x.end(), 0.0);
            double error;
            std::tie(it, error) = S(p.rhs, x);
            BOOST_CHECK_SMALL(error, 1e-8);

            S.precond().rebuild(p.matrix());
        }
        BOOST_CHECK_EQUAL(iters[0], iters[1]);
        return iters[0];
    };

    const size_t v11 = run(1, 1, true);
    const size_t v12 = run({1, 2}, {1, 2}, true);
    BOOST_TEST_MESSAGE("iterations: " << v11 << " / " << v12);
    BOOST_CHECK_LT(v12, v11);

    run({2, 1, 3}, {2, 1, 3}, false);
}

BOOST_AUTO_TEST_CASE(parameters)
{
    using namespace amgcl::cycle_kind;

    for(type t : {standard, kappa, krylov}) {
        std::stringstream s;
        s << t;
        type u;
        s >> u;
        BOOST_CHECK(t == u);
    }

    {
        std::stringstream s("w");
        type t;
        BOOST_CHECK_THROW(s >> t, std::invalid_argument);
    }

    amgcl::cycle_params a;
    BOOST_CHECK(a.type == standard);
    a.type = krylov; a.kappa = 3; a.tol = 0.5; a.galerkin = false;

    boost::property_tree::ptree p;
    a.get(p, "cycle.");
    amgcl::cycle_params b(p.get_child("cycle"));
    BOOST_CHECK(b.type == krylov && b.kappa == 3 && b.tol == 0.5 && !b.galerkin);

    // Number of sweeps per level.
    auto parse = [](const std::string &str) {
        boost::property_tree::ptree q;
        q.put("npre", str);
        return q.get<amgcl::level_sweeps>("npre");
    };
    const std::initializer_list<unsigned> list = {1, 0, 3};
    const amgcl::level_sweeps one, two = 2, many(list);
    BOOST_CHECK(one[0] == 1 && one[7] == 1);
    BOOST_CHECK(two[0] == 2 && two[7] == 2);
    BOOST_CHECK(many[0] == 1 && many[1] == 0 && many[2] == 3 && many[7] == 3);
    BOOST_CHECK(parse("2") == two);
    BOOST_CHECK(parse("1,0,3") == many);
    BOOST_CHECK(parse("1, 0, 3") == many);
    BOOST_CHECK(many != two);
    for(const char *str : {"", ",", "1,", "-1", "1,-2", "1 2", "a", "1,b"})
        BOOST_CHECK_THROW(parse(str), boost::property_tree::ptree_bad_data);
    const std::initializer_list<unsigned> none = {};
    BOOST_CHECK_THROW(amgcl::level_sweeps empty(none), std::runtime_error);

    AMG::params sprm;
    sprm.npre = {1, 2};
    boost::property_tree::ptree sp;
    sprm.get(sp);
    BOOST_CHECK_EQUAL(sp.get<std::string>("npre"), "1,2");
    BOOST_CHECK_EQUAL(sp.get<std::string>("npost"), "1");

    // It is not clear what the combination would mean.
    problem<double> q(10, 0);
    AMG::params prm;
    prm.ncycle = 2;
    prm.cycle.type = kappa;
    BOOST_CHECK_THROW(AMG(q.matrix(), prm), std::runtime_error);
}

BOOST_AUTO_TEST_SUITE_END()
