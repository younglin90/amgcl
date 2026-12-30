#define BOOST_TEST_MODULE TestSketchedGMRES
#include <boost/test/unit_test.hpp>

#include <cmath>
#include <complex>
#include <random>
#include <tuple>
#include <vector>

#include <amgcl/backend/builtin.hpp>
#include <amgcl/backend/builtin_sell.hpp>
#include <amgcl/value_type/complex.hpp>
#include <amgcl/value_type/static_matrix.hpp>
#include <amgcl/adapter/crs_tuple.hpp>
#include <amgcl/make_solver.hpp>
#include <amgcl/amg.hpp>
#include <amgcl/coarsening/smoothed_aggregation.hpp>
#include <amgcl/preconditioner/dummy.hpp>
#include <amgcl/relaxation/as_preconditioner.hpp>
#include <amgcl/relaxation/ilu0.hpp>
#include <amgcl/relaxation/spai0.hpp>
#include <amgcl/solver/fgmres.hpp>
#include <amgcl/solver/sketched_gmres.hpp>

namespace sl = amgcl::solver;

template <class V> struct entry {
    static V get(double v) { return V(v); }
};

template <> struct entry< std::complex<double> > {
    static std::complex<double> get(double v) { return std::complex<double>(v, v > 0 ? 0.5 : 0.1); }
};

template <class T, int B> struct entry< amgcl::static_matrix<T, B, B> > {
    static amgcl::static_matrix<T, B, B> get(double v) {
        amgcl::static_matrix<T, B, B> m;
        for(int i = 0; i < B; ++i)
            for(int j = 0; j < B; ++j)
                m(i,j) = static_cast<T>(i == j ? v : 0.05 * v * (1 + i - j));
        return m;
    }
};

// Upwind convection-diffusion on a square.
template <class V>
struct problem {
    ptrdiff_t n;
    std::vector<ptrdiff_t> ptr, col;
    std::vector<V> val;

    problem(ptrdiff_t m, double conv) : n(m * m), ptr(1, 0) {
        for(ptrdiff_t k = 0; k < n; ++k) {
            const ptrdiff_t i = k % m, j = k / m;
            auto add = [&](ptrdiff_t c, double v) { col.push_back(c); val.push_back(entry<V>::get(v)); };
            if (j > 0)     add(k - m, -1 - conv);
            if (i > 0)     add(k - 1, -1 - conv);
            add(k, 4 + 2 * conv);
            if (i + 1 < m) add(k + 1, -1);
            if (j + 1 < m) add(k + m, -1);
            ptr.push_back(col.size());
        }
    }

    std::tuple<ptrdiff_t, const std::vector<ptrdiff_t>&, const std::vector<ptrdiff_t>&, const std::vector<V>&>
    matrix() const { return std::tie(n, ptr, col, val); }
};

template <class S, class Vector>
std::tuple<size_t, double, double> solve(const S &s, const Vector &f, Vector &x) {
    typedef typename S::backend_type Backend;
    size_t iters; double error;
    amgcl::backend::clear(x);
    std::tie(iters, error) = s(f, x);

    typename Backend::vector r(amgcl::backend::rows(s.system_matrix()));
    amgcl::backend::residual(f, s.system_matrix(), x, r);
    return std::make_tuple(iters, error, std::sqrt(std::abs(
                    amgcl::backend::inner_product(r, r) / amgcl::backend::inner_product(f, f))));
}

template <class Backend, template <class> class Relax>
void compare(ptrdiff_t m, double conv, double tol, unsigned M, unsigned s_step = 1, size_t maxiter = 500) {
    typedef amgcl::relaxation::as_preconditioner<Backend, Relax> Precond;
    typedef amgcl::make_solver<Precond, sl::fgmres<Backend> >         F;
    typedef amgcl::make_solver<Precond, sl::sketched_gmres<Backend> > S;

    problem<typename Backend::value_type> p(m, conv);

    typename F::params fp; fp.solver.M = M; fp.solver.tol = tol; fp.solver.maxiter = maxiter;
    typename S::params sp; sp.solver.M = M; sp.solver.tol = tol; sp.solver.maxiter = maxiter;
    sp.solver.s_step = s_step;

    F f(p.matrix(), fp);
    S s(p.matrix(), sp);

    typedef typename Backend::vector vector;
    vector b(p.n), x(p.n);
    for(ptrdiff_t i = 0; i < p.n; ++i)
        b[i] = amgcl::math::constant<typename amgcl::math::rhs_of<typename Backend::value_type>::type>(1 + i % 7);

    size_t i0, i1; double e0, e1, t0, t1;
    std::tie(i0, e0, t0) = solve(f, b, x);
    std::tie(i1, e1, t1) = solve(s, b, x);

    BOOST_TEST_MESSAGE("fgmres " << i0 << " " << t0 << ", sketched " << i1 << " " << e1 << " " << t1);

    BOOST_CHECK_LE(e1, tol);
    BOOST_CHECK_LE(t1, 1.01 * tol + 1e-14);
    BOOST_CHECK_LE(i1, i0 + i0 / 5 + 5 * s_step);
}

BOOST_AUTO_TEST_SUITE(sketched_gmres)

BOOST_AUTO_TEST_CASE(same_convergence_as_fgmres)
{
    using amgcl::relaxation::ilu0;
    using amgcl::relaxation::spai0;

    typedef amgcl::backend::builtin<double> D;
    typedef amgcl::backend::builtin<float>  F;
    typedef amgcl::backend::builtin< std::complex<double> > C;
    typedef amgcl::backend::builtin< amgcl::static_matrix<double, 3, 3> > B;
    typedef amgcl::backend::builtin_sell<double> S;

    for(double conv : {0.0, 0.5, 100.0}) {
        compare<D, ilu0>(40, conv, 1e-8, 50);
        compare<S, spai0>(40, conv, 1e-8, 100);
        compare<C, ilu0>(40, conv, 1e-8, 50);
        compare<B, ilu0>(30, conv, 1e-8, 50);
    }
    compare<F, ilu0>(40, 0.5, 1e-4, 50);

    // Restarts.
    compare<D, spai0>(30, 0.5, 1e-8, 20);
    compare<B, spai0>(30, 0.5, 1e-8, 20);

    // Several iterations per reduction.
    for(double conv : {0.0, 0.5, 100.0}) {
        compare<D, ilu0>(40, conv, 1e-8, 50, 5);
        compare<S, spai0>(40, conv, 1e-8, 100, 5);
        compare<C, ilu0>(40, conv, 1e-8, 50, 5);
        compare<B, ilu0>(30, conv, 1e-8, 50, 5);
    }
    compare<D, spai0>(30, 0.5, 1e-8, 20, 7);

    // The tolerance is close to the precision of the numbers.
    compare<D, ilu0>(40, 0.5, 1e-13, 50);
}

BOOST_AUTO_TEST_CASE(special_right_hand_sides)
{
    typedef amgcl::backend::builtin<double> Backend;
    typedef amgcl::make_solver<
        amgcl::amg<Backend, amgcl::coarsening::smoothed_aggregation, amgcl::relaxation::spai0>,
        sl::sketched_gmres<Backend>
        > Solver;

    problem<double> p(50, 0.5);
    Solver S(p.matrix());

    std::vector<double> f(p.n, 0.0), x(p.n, 1.0);
    size_t iters; double error;

    // Trivial solution.
    std::tie(iters, error) = S(f, x);
    BOOST_CHECK_EQUAL(iters, 0);
    for(double v : x) BOOST_CHECK_EQUAL(v, 0);

    // Point sources: only a few elements of the vectors matter at first.
    double t;
    for(int k = 1; k < 5; ++k) {
        for(int j = 0; j < k; ++j) f[(p.n / 2 + 37 * j) % p.n] = j % 2 ? -1 : 1;
        std::tie(iters, error, t) = solve(S, f, x);
        BOOST_CHECK_LE(error, 1e-8);
        BOOST_CHECK_LE(t, 1.01e-8);
        BOOST_CHECK_LE(iters, 30);
    }

    // The solution is already there.
    std::tie(iters, error) = S(f, x);
    BOOST_CHECK_EQUAL(iters, 0);
}

BOOST_AUTO_TEST_CASE(exact_preconditioner)
{
    // The Krylov space stops growing after the first step.
    typedef amgcl::backend::builtin<double> Backend;
    const ptrdiff_t n = 1000;

    std::vector<ptrdiff_t> ptr(n + 1), col(n);
    std::vector<double> val(n, 1.0);
    for(ptrdiff_t i = 0; i < n; ++i) { ptr[i+1] = i + 1; col[i] = i; }

    amgcl::make_solver< amgcl::preconditioner::dummy<Backend>, sl::sketched_gmres<Backend> >
        S(std::tie(n, ptr, col, val));

    std::vector<double> f(n), x(n);
    for(ptrdiff_t i = 0; i < n; ++i) f[i] = i % 5 - 2.0;

    size_t iters; double error, t;
    std::tie(iters, error, t) = solve(S, f, x);
    BOOST_CHECK_LE(iters, 2);
    BOOST_CHECK_LE(t, 1e-8);
}

BOOST_AUTO_TEST_CASE(singular_operator)
{
    // Nothing to be done with the zero matrix, the solver has to stop.
    typedef amgcl::backend::builtin<double> Backend;
    typedef sl::sketched_gmres<Backend> Solver;

    const ptrdiff_t n = 100;
    std::vector<ptrdiff_t> ptr(n + 1), col(n);
    std::vector<double> val(n, 0.0);
    for(ptrdiff_t i = 0; i < n; ++i) { ptr[i+1] = i + 1; col[i] = i; }

    amgcl::make_solver< amgcl::preconditioner::dummy<Backend>, Solver > S(std::tie(n, ptr, col, val));

    std::vector<double> f(n, 1.0), x(n, 0.0);
    size_t iters; double error;
    std::tie(iters, error) = S(f, x);
    BOOST_CHECK_CLOSE(error, 1.0, 1e-8);
}

BOOST_AUTO_TEST_CASE(parameters)
{
    typedef amgcl::backend::builtin<double> Backend;
    typedef sl::sketched_gmres<Backend> Solver;

    Solver::params prm;
    prm.M = 0;
    BOOST_CHECK_THROW(Solver(100, prm), std::runtime_error);

    prm.M = 20; prm.sketch = 20;
    BOOST_CHECK_THROW(Solver(100, prm), std::runtime_error);

    // The basis is allocated when it is needed.
    prm.sketch = 0;
    BOOST_CHECK_LE(Solver(1000, prm).bytes(), 5 * 1000 * sizeof(double) + 10000);

    boost::property_tree::ptree p;
    p.put("M", 10); p.put("k", 3); p.put("sketch", 64); p.put("s_step", 5);
    Solver::params q(p);
    BOOST_CHECK_EQUAL(q.M, 10); BOOST_CHECK_EQUAL(q.k, 3); BOOST_CHECK_EQUAL(q.sketch, 64);
    BOOST_CHECK_EQUAL(q.s_step, 5);
}

BOOST_AUTO_TEST_SUITE_END()
