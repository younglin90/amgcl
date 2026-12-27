#define BOOST_TEST_MODULE TestInitialGuess
#include <boost/test/unit_test.hpp>

#include <cmath>
#include <complex>
#include <limits>
#include <memory>
#include <tuple>
#include <vector>

#include <amgcl/backend/builtin.hpp>
#include <amgcl/value_type/complex.hpp>
#include <amgcl/value_type/static_matrix.hpp>
#include <amgcl/adapter/crs_tuple.hpp>
#include <amgcl/make_solver.hpp>
#include <amgcl/amg.hpp>
#include <amgcl/coarsening/smoothed_aggregation.hpp>
#include <amgcl/relaxation/spai0.hpp>
#include <amgcl/solver/bicgstab.hpp>
#include <amgcl/solver/cg.hpp>
#include <amgcl/initial_guess.hpp>

#include "convection_diffusion.hpp"

typedef std::complex<double> cplx;
typedef amgcl::static_matrix<double, 2, 2> block;

// The library does not know how to compute several of these at once, so that the
// implementation for the generic backends is used.
struct custom_inner_product {
    template <class V1, class V2>
    typename amgcl::math::inner_product_impl<
        typename amgcl::backend::value_type<V1>::type
        >::return_type
    operator()(const V1 &x, const V2 &y) const {
        return amgcl::backend::inner_product(x, y);
    }

    int rank() const { return 0; }
};

// Couples the components of the unknowns, keeps the symmetry of the matrix.
template <class T> struct make {
    static T entry(double v, ptrdiff_t) { return static_cast<T>(v); }
    static T vector(double v, double) { return static_cast<T>(v); }
};

template <class T> struct make< std::complex<T> > {
    static std::complex<T> entry(double v, ptrdiff_t shift) {
        // The absolute value should stay the same.
        return shift ? std::complex<T>(0.8 * v, (shift > 0 ? 0.6 : -0.6) * v) : std::complex<T>(v);
    }
    static std::complex<T> vector(double v, double w) { return std::complex<T>(v, w); }
};

template <> struct make<block> {
    static block entry(double v, ptrdiff_t) {
        block b = v * amgcl::math::identity<block>();
        b(0,1) = b(1,0) = 0.2 * v;
        return b;
    }
};

template <class T> struct make< amgcl::static_matrix<T, 2, 1> > {
    static amgcl::static_matrix<T, 2, 1> vector(double v, double w) {
        amgcl::static_matrix<T, 2, 1> x;
        x(0) = v; x(1) = w;
        return x;
    }
};

// Convection-diffusion problem with some reaction. The matrix is Hermitian
// positive definite with peclet = 0.
template <class V>
std::shared_ptr< typename amgcl::backend::builtin<V>::matrix >
matrix(ptrdiff_t n, double peclet, double reaction, double sign = 1) {
    std::vector<ptrdiff_t> ptr, col;
    std::vector<double> val;
    ptrdiff_t m = convection_diffusion(n, peclet, true, ptr, col, val);

    std::vector<V> v(val.size());
    for(ptrdiff_t i = 0; i < m; ++i)
        for(ptrdiff_t j = ptr[i]; j < ptr[i+1]; ++j)
            v[j] = make<V>::entry(sign * (val[j] + (col[j] == i ? reaction : 0)), col[j] - i);

    return std::make_shared<typename amgcl::backend::builtin<V>::matrix>(std::tie(m, ptr, col, v));
}

// Smooth functions of the time and the position.
template <class V>
std::vector<typename amgcl::math::rhs_of<V>::type> function(ptrdiff_t n, double t) {
    typedef typename amgcl::math::rhs_of<V>::type rhs_type;

    std::vector<rhs_type> f(n * n * n);
    for(ptrdiff_t k = 0, idx = 0; k < n; ++k)
        for(ptrdiff_t j = 0; j < n; ++j)
            for(ptrdiff_t i = 0; i < n; ++i, ++idx) {
                double x = (i + 1.0) / (n + 1), y = (j + 1.0) / (n + 1), z = (k + 1.0) / (n + 1);
                f[idx] = make<rhs_type>::vector(
                        std::exp(-10 * (std::pow(x - 0.5 - 0.3 * std::sin(t), 2) + std::pow(y - 0.4, 2))) + z,
                        std::cos(3 * x + t) * y - 0.2 * z * t);
            }
    return f;
}

template <class Vec>
double norm(const Vec &x) {
    return std::sqrt(std::abs(amgcl::backend::inner_product(x, x)));
}

template <class Matrix, class Vec>
Vec residual(const Matrix &A, const Vec &f, const Vec &x) {
    Vec r(f.size());
    amgcl::backend::residual(f, A, x, r);
    return r;
}

// The guess should satisfy the optimality conditions: the residual is
// orthogonal to A x_i (or x_i in the symmetric case) for each of the known x_i.
template <class V, class InnerProduct>
void optimality(bool symmetric, bool constant, double tol, double sign = 1) {
    typedef amgcl::initial_guess<amgcl::backend::builtin<V>, InnerProduct> Guess;
    typedef std::vector<typename amgcl::math::rhs_of<V>::type> Vec;

    const ptrdiff_t n = 12;
    const unsigned  M = 4;

    typedef typename amgcl::math::scalar_of<V>::type S;
    const S one = 1, zero = 0;

    typename Guess::params prm;
    prm.M = M;
    prm.symmetric = symmetric;
    prm.constant_matrix = constant;

    Guess guess(n * n * n, prm);
    std::vector<Vec> hist;

    for(int s = 0; s < 8; ++s) {
        const double t = 0.3 * s;

        // The matrix that is mostly constant changes once.
        const double c = constant ? (s < 6 ? 0 : 1) : t;
        if (constant && s == 6) guess.matrix_changed();

        auto A = matrix<V>(n, symmetric ? 0 : 2 + c, 0.1 * (1 + c), sign);
        Vec  f = function<V>(n, t);
        Vec  x = function<V>(n, -1), x0 = x;

        unsigned m = guess(*A, f, x);
        BOOST_CHECK_EQUAL(m, std::min<unsigned>(s, M));
        BOOST_CHECK_EQUAL(m, guess.size());

        if (s == 0) {
            BOOST_CHECK(norm(residual(*A, f, x)) == norm(residual(*A, f, x0)));
        } else {
            Vec r = residual(*A, f, x);
            if (!symmetric) {
                BOOST_CHECK_LE(norm(r), (1 + tol) * norm(f));
                BOOST_CHECK_LE(norm(r), (1 + tol) * norm(residual(*A, f, hist.back())));
            }

            for(unsigned i = 0; i < m; ++i) {
                Vec w = hist[hist.size() - 1 - i];
                if (!symmetric) {
                    Vec Aw(w.size());
                    amgcl::backend::spmv(one, *A, w, zero, Aw);
                    w.swap(Aw);
                }
                BOOST_CHECK_SMALL(
                        std::abs(amgcl::backend::inner_product(r, w)) / (norm(f) * norm(w)), tol);
            }

            // Does not depend on the previous calls.
            Vec y(x.size());
            guess(*A, f, y);
            amgcl::backend::axpby(-one, x, one, y);
            BOOST_CHECK_SMALL(norm(y) / norm(x), tol);
        }

        // The solutions do not have to be exact here.
        hist.push_back(function<V>(n, 2 * t + 1));
        guess.update(hist.back());
    }
}

BOOST_AUTO_TEST_SUITE( test_initial_guess )

BOOST_AUTO_TEST_CASE(optimal_combination)
{
    typedef amgcl::solver::detail::default_inner_product default_ip;

    for(bool sym : {false, true}) {
        for(bool con : {false, true}) {
            BOOST_TEST_MESSAGE("symmetric: " << sym << ", constant: " << con);

            optimality<double, default_ip          >(sym, con, 1e-9);
            optimality<double, custom_inner_product>(sym, con, 1e-9);
            optimality<cplx,   default_ip          >(sym, con, 1e-9);
            optimality<cplx,   custom_inner_product>(sym, con, 1e-9);
            optimality<block,  default_ip          >(sym, con, 1e-9);
            optimality<block,  custom_inner_product>(sym, con, 1e-9);
            optimality<float,  default_ip          >(sym, con, 1e-3);
            optimality<float,  custom_inner_product>(sym, con, 1e-3);
        }
    }

    // Negative definite matrix
    optimality<double, default_ip>(true, true, 1e-9, -1);
}

BOOST_AUTO_TEST_CASE(exact_solution)
{
    // The solution is a combination of the previous ones, and the matrix is
    // in the single precision.
    const ptrdiff_t n = 12, N = n * n * n;
    auto A = matrix<float>(n, 5, 0);

    amgcl::initial_guess< amgcl::backend::builtin<double> > guess(N);

    std::vector<double> x(N, 0.0), f(N);
    for(int s = 0; s < 3; ++s) {
        std::vector<double> y = function<double>(n, s);
        guess.update(y);
        amgcl::backend::axpby(s - 0.7, y, 1, x);
    }

    amgcl::backend::spmv(1, *A, x, 0, f);

    std::vector<double> y(N);
    BOOST_CHECK_EQUAL(guess(*A, f, y), 3);
    amgcl::backend::axpby(-1, x, 1, y);
    BOOST_CHECK_SMALL(norm(y) / norm(x), 1e-9);
}

BOOST_AUTO_TEST_CASE(dependent_solutions)
{
    const ptrdiff_t n = 12, N = n * n * n;
    const double nan = std::numeric_limits<double>::quiet_NaN();

    for(bool sym : {false, true}) {
        for(bool con : {false, true}) {
            auto A = matrix<double>(n, sym ? 0 : 5, 0);

            amgcl::initial_guess< amgcl::backend::builtin<double> >::params prm;
            prm.M = 6;
            prm.symmetric = sym;
            prm.constant_matrix = con;
            amgcl::initial_guess< amgcl::backend::builtin<double> > guess(N, prm);

            const std::vector<double> a = function<double>(n, 0), b = function<double>(n, 1);
            std::vector<double> f(N), x(N), y(N);

            auto check = [&](unsigned used) {
                // f = A (2 a - 3 b)
                for(ptrdiff_t i = 0; i < N; ++i) y[i] = 2 * a[i] - 3 * b[i];
                amgcl::backend::spmv(1, *A, y, 0, f);
                BOOST_CHECK_EQUAL(guess(*A, f, x), used);
                amgcl::backend::axpby(-1, x, 1, y);
                BOOST_CHECK_SMALL(norm(y) / norm(x), 1e-9);
            };

            // Repeated and linearly dependent solutions, zero solution
            guess.update(a);
            guess.update(a);
            guess.update(b);
            check(2);
            guess.update(std::vector<double>(N, 0.0));
            check(2);
            for(ptrdiff_t i = 0; i < N; ++i) y[i] = a[i] + b[i];
            guess.update(y);
            check(2);

            // Failed solution
            guess.update(std::vector<double>(N, nan));
            x = a;
            BOOST_CHECK_EQUAL(guess(*A, f, x), 0);
            BOOST_CHECK(x == a);
            BOOST_CHECK_EQUAL(guess.size(), 0);

            // Failed solution followed by the successful ones
            guess.update(a);
            guess.update(std::vector<double>(N, nan));
            guess.update(a);
            guess.update(b);
            check(2);

            // Only zero is known.
            guess.reset();
            BOOST_CHECK_EQUAL(guess.size(), 0);
            guess.update(std::vector<double>(N, 0.0));
            BOOST_CHECK_EQUAL(guess(*A, f, x), 1);
            BOOST_CHECK_EQUAL(norm(x), 0);
        }
    }

    // Single solution is scaled.
    amgcl::initial_guess< amgcl::backend::builtin<double> >::params prm;
    prm.M = 1;
    amgcl::initial_guess< amgcl::backend::builtin<double> > guess(N, prm);

    auto A = matrix<double>(n, 5, 0);
    std::vector<double> a = function<double>(n, 0), f(N), x(N);
    amgcl::backend::spmv(3, *A, a, 0, f);
    guess.update(function<double>(n, 1));
    guess.update(a);
    BOOST_CHECK_EQUAL(guess(*A, f, x), 1);
    amgcl::backend::axpby(-3, a, 1, x);
    BOOST_CHECK_SMALL(norm(x) / norm(a), 1e-12);

    prm.M = 0;
    BOOST_CHECK_THROW((amgcl::initial_guess< amgcl::backend::builtin<double> >(N, prm)), std::runtime_error);
}

BOOST_AUTO_TEST_CASE(indefinite_matrix)
{
    // The matrix is not definite in spite of what the class is told. The
    // result is not optimal then, but should make sense.
    const ptrdiff_t n = 12, N = n * n * n;
    auto A = matrix<double>(n, 0, -1);

    amgcl::initial_guess< amgcl::backend::builtin<double> >::params prm;
    prm.symmetric = true;
    amgcl::initial_guess< amgcl::backend::builtin<double> > guess(N, prm);

    std::vector<double> x(N);
    for(int s = 0; s < 10; ++s) {
        guess(*A, function<double>(n, s), x);
        BOOST_CHECK(std::isfinite(norm(x)));
        guess.update(function<double>(n, s + 0.5));
    }
}

BOOST_AUTO_TEST_CASE(singular_matrix)
{
    // Constants are in the null-space of the matrix. The product of those with
    // the matrix is just the rounding errors, and should not be used.
    const ptrdiff_t n = 12, N = n * n * n;

    for(bool sym : {false, true}) {
        auto A = matrix<double>(n, sym ? 0 : 2, 0);
        for(ptrdiff_t i = 0; i < N; ++i) {
            double s = 0;
            ptrdiff_t d = 0;
            for(ptrdiff_t j = A->ptr[i]; j < A->ptr[i+1]; ++j) {
                if (A->col[j] == i) d = j; else s += A->val[j];
            }
            A->val[d] = -s;
        }

        amgcl::initial_guess< amgcl::backend::builtin<double> >::params prm;
        prm.symmetric = sym;
        amgcl::initial_guess< amgcl::backend::builtin<double> > guess(N, prm);

        std::vector<double> last(N, 0.7), x(N), y(N), f(N);
        for(int s = 0; s < 6; ++s) {
            guess.update(last);

            y = function<double>(n, 0.2 * s);
            amgcl::backend::spmv(1, *A, y, 0, f);

            guess(*A, f, x);
            BOOST_CHECK_SMALL(norm(x) / norm(y), 100.0);
            if (!sym) BOOST_CHECK_LE(norm(residual(*A, f, x)), (1 + 1e-9) * norm(residual(*A, f, last)));

            // The first solutions only differ by a constant.
            if (s > 2) last = y;
            for(double &v : last) v += 0.31 * s;
        }
    }
}

// Total number of iterations over an unsteady problem.
template <class Solver>
size_t unsteady(bool symmetric, bool use_guess) {
    typedef amgcl::backend::builtin<double> Backend;

    const ptrdiff_t n = 20, N = n * n * n;
    typename amgcl::initial_guess<Backend>::params gprm;
    gprm.symmetric = symmetric;
    gprm.constant_matrix = symmetric;
    amgcl::initial_guess<Backend> guess(N, gprm);

    size_t total = 0;
    std::vector<double> x(N, 0.0);
    for(int s = 0; s < 15; ++s) {
        auto A = matrix<double>(n, symmetric ? 0 : 2 + std::sin(0.1 * s), 0.01);
        const std::vector<double> f = function<double>(n, 0.05 * s);

        typename Solver::params prm;
        prm.solver.tol = 1e-8;
        Solver solve(*A, prm);

        size_t iters;
        double error;

        if (use_guess) guess(*A, f, x);
        std::tie(iters, error) = solve(*A, f, x);
        if (use_guess) guess.update(x);

        BOOST_CHECK_SMALL(norm(residual(*A, f, x)) / norm(f), 1.1e-8);
        total += iters;
    }

    return total;
}

BOOST_AUTO_TEST_CASE(unsteady_problem)
{
    typedef amgcl::backend::builtin<double> Backend;
    typedef amgcl::amg<Backend, amgcl::coarsening::smoothed_aggregation, amgcl::relaxation::spai0> AMG;

    {
        typedef amgcl::make_solver<AMG, amgcl::solver::cg<Backend>> Solver;
        size_t i0 = unsteady<Solver>(true, false), i1 = unsteady<Solver>(true, true);
        BOOST_TEST_MESSAGE("symmetric: " << i0 << " -> " << i1);
        BOOST_CHECK_LE(i1, 0.7 * i0);
    }

    {
        typedef amgcl::make_solver<AMG, amgcl::solver::bicgstab<Backend>> Solver;
        size_t i0 = unsteady<Solver>(false, false), i1 = unsteady<Solver>(false, true);
        BOOST_TEST_MESSAGE("nonsymmetric: " << i0 << " -> " << i1);
        BOOST_CHECK_LE(i1, 0.7 * i0);
    }
}

BOOST_AUTO_TEST_CASE(affine_projection)
{
    typedef amgcl::initial_guess<amgcl::backend::builtin<double> > Guess;
    const std::vector<ptrdiff_t> ptr{0,1,3,4}, col{0,0,1,2};
    const std::vector<double> val{1,1,2,3};
    const amgcl::backend::crs<double> A(3,3,ptr,col,val);
    const std::vector<double> a{2,0,0}, b{2,1,0}, c{2,1,1}, f{9,8,-6};
    for (bool cache : {false,true}) {
        Guess::params p;
        p.affine = true;
        p.constant_matrix = cache;
        p.M = 3;
        Guess guess(3,p);
        std::vector<double> x(3);
        guess.update(a);
        BOOST_CHECK_EQUAL(guess(A,f,x),1);
        BOOST_CHECK(x == a);
        guess.update(b);
        BOOST_CHECK_EQUAL(guess(A,f,x),2);
        BOOST_CHECK_CLOSE(x[1],3.0,1e-9);
        // The first equation cannot be satisfied without changing x[0].
        for (const auto &v : {c,a,b,c}) {
            guess.update(v);
            BOOST_CHECK_EQUAL(guess(A,f,x),3);
            BOOST_CHECK_EQUAL(x[0],2.0);
            BOOST_CHECK_CLOSE(x[1],3.0,1e-9);
            BOOST_CHECK_CLOSE(x[2],-2.0,1e-9);
        }
        guess.update(c);
        guess.update(c);
        BOOST_CHECK_EQUAL(guess(A,f,x),1);
        BOOST_CHECK(x == c);
    }
}

BOOST_AUTO_TEST_CASE(repeated_negative_definite)
{
    typedef amgcl::initial_guess<amgcl::backend::builtin<double> > Guess;
    const std::vector<ptrdiff_t> ptr{0,1,2}, col{0,1};
    const std::vector<double> val{-1,-2};
    const amgcl::backend::crs<double> A(2,2,ptr,col,val);
    Guess::params p;
    p.symmetric = p.affine = true;
    Guess guess(2,p);
    std::vector<double> x(2), f{-3,-8};
    guess.update(std::vector<double>{3,1});
    guess.update(std::vector<double>{3,2});
    guess.update(std::vector<double>{3,2});
    BOOST_CHECK_EQUAL(guess(A,f,x), 2);
    BOOST_CHECK_EQUAL(x[0], 3.0);
    BOOST_CHECK_CLOSE(x[1], 4.0, 1e-9);
}

BOOST_AUTO_TEST_CASE(history_bounds)
{
    typedef amgcl::initial_guess<amgcl::backend::builtin<double> > Guess;
    Guess::params p;
    p.M = 0;
    BOOST_CHECK_THROW(Guess(3,p), std::runtime_error);
    p.M = 65536;
    BOOST_CHECK_THROW(Guess(3,p), std::runtime_error);
    p.M = 2;
    p.eps = -1;
    BOOST_CHECK_THROW(Guess(3,p), std::runtime_error);
}

BOOST_AUTO_TEST_CASE(runtime_parameters)
{
    typedef amgcl::initial_guess< amgcl::backend::builtin<double> > Guess;

    boost::property_tree::ptree p;
    p.put("M", 3);
    p.put("affine", true);
    p.put("symmetric", true);
    p.put("constant_matrix", true);

    Guess::params prm(p);
    BOOST_CHECK_EQUAL(prm.M, 3);
    BOOST_CHECK(prm.affine);
    BOOST_CHECK(prm.symmetric);
    BOOST_CHECK(prm.constant_matrix);

    boost::property_tree::ptree q;
    prm.get(q, "guess.");
    BOOST_CHECK_EQUAL(q.get<int>("guess.M"), 3);
    BOOST_CHECK(q.get<bool>("guess.affine"));
    BOOST_CHECK_CLOSE(q.get<double>("guess.eps"), prm.eps, 1e-3);
}

BOOST_AUTO_TEST_SUITE_END()
