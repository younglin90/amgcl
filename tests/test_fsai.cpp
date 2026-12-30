// Factorized sparse approximate inverse relaxation.
#define BOOST_TEST_MODULE TestFSAI
#include <boost/test/unit_test.hpp>

#include <algorithm>
#include <cmath>
#include <complex>
#include <map>
#include <memory>
#include <random>
#include <tuple>
#include <vector>

#include <boost/property_tree/ptree.hpp>

#include <amgcl/backend/builtin.hpp>
#include <amgcl/backend/builtin_sell.hpp>
#include <amgcl/value_type/complex.hpp>
#include <amgcl/value_type/static_matrix.hpp>
#include <amgcl/adapter/crs_tuple.hpp>
#include <amgcl/make_solver.hpp>
#include <amgcl/amg.hpp>
#include <amgcl/coarsening/smoothed_aggregation.hpp>
#include <amgcl/relaxation/as_preconditioner.hpp>
#include <amgcl/relaxation/fsai.hpp>
#include <amgcl/relaxation/runtime.hpp>
#include <amgcl/solver/bicgstab.hpp>
#include <amgcl/solver/cg.hpp>

#include "convection_diffusion.hpp"

namespace {

// Gives access to the factors.
template <class Backend>
struct factors : public amgcl::relaxation::fsai<Backend> {
    typedef amgcl::relaxation::fsai<Backend> Base;
    typedef typename Base::params params;

    template <class Matrix>
    factors(const Matrix &A, const params &prm) : Base(A, prm, typename Backend::params()) {}

    const typename Backend::matrix& lower() const { return *this->L; }
    const typename Backend::matrix& upper() const { return *this->U; }
};

typedef amgcl::backend::builtin<double> Backend;

template <class T> struct random_value {
    template <class G> static T get(G &g) { return std::uniform_real_distribution<double>(-1, 1)(g); }
};
template <class T> struct random_value< std::complex<T> > {
    template <class G> static std::complex<T> get(G &g) {
        const double re = random_value<double>::get(g), im = random_value<double>::get(g);
        return std::complex<T>(re, im);
    }
};
template <class T, int N, int M> struct random_value< amgcl::static_matrix<T, N, M> > {
    template <class G> static amgcl::static_matrix<T, N, M> get(G &g) {
        amgcl::static_matrix<T, N, M> a;
        for(int i = 0; i < N * M; ++i) a(i) = random_value<double>::get(g);
        return a;
    }
};

// The method is exact when the pattern of the factors is full.
template <class T>
void full_pattern() {
    typedef amgcl::backend::builtin<T> B;
    typedef typename amgcl::math::rhs_of<T>::type rhs_type;

    std::mt19937 rng(42);
    ptrdiff_t n = 9;
    std::vector<ptrdiff_t> ptr(1, 0), col;
    std::vector<T> val;
    for(ptrdiff_t i = 0; i < n; ++i) {
        // The order of the columns does not matter.
        for(ptrdiff_t j = n; j-- > 0; ) {
            T v = random_value<T>::get(rng);
            if (i == j) v += 10.0 * amgcl::math::identity<T>();
            col.push_back(j);
            val.push_back(v);
        }
        ptr.push_back(col.size());
    }

    amgcl::backend::crs<T> A(std::tie(n, ptr, col, val));
    typename factors<B>::params prm;
    prm.damping = 1;
    factors<B> S(A, prm);

    amgcl::backend::numa_vector<rhs_type> x(n), y(n), z(n), t(n);
    for(ptrdiff_t i = 0; i < n; ++i) x[i] = random_value<rhs_type>::get(rng);
    amgcl::backend::spmv(1.0, A, x, 0.0, y);

    auto check = [&]() {
        for(ptrdiff_t i = 0; i < n; ++i)
            BOOST_CHECK_SMALL(amgcl::math::norm(rhs_type(x[i] - z[i])), 1e-12);
    };
    S.apply(A, y, z);                                            check();
    amgcl::backend::clear(z);      S.apply_pre(A, y, z, t);      check();
    amgcl::backend::copy(y, z);    S.apply_post(A, y, z, t);     check();
    amgcl::backend::copy(y, z);    S.apply_pre_zero(A, y, z, t); check();
}

typedef std::vector< std::map<ptrdiff_t, double> > dense;

template <class Matrix>
dense rows_of(const Matrix &A) {
    dense D(A.nrows);
    for(size_t i = 0; i < A.nrows; ++i)
        for(ptrdiff_t j = A.ptr[i]; j < A.ptr[i+1]; ++j)
            D[i][A.col[j]] = A.val[j];
    return D;
}

template <class Solver, class Matrix>
size_t solve(const Matrix &A, typename Solver::params prm) {
    typedef typename Solver::backend_type B;
    typedef typename amgcl::math::rhs_of<typename B::value_type>::type rhs_type;
    const ptrdiff_t n = std::get<0>(A);

    Solver S(A, prm);
    BOOST_CHECK(amgcl::backend::bytes(S.precond()) > 0);

    amgcl::backend::numa_vector<rhs_type> f(n), x(n);
    for(ptrdiff_t i = 0; i < n; ++i) {
        f[i] = amgcl::math::constant<rhs_type>(1);
        x[i] = amgcl::math::zero<rhs_type>();
    }

    amgcl::backend::crs<typename B::value_type> M(A);
    size_t iters; double error;
    std::tie(iters, error) = S(*B::copy_matrix(std::make_shared<amgcl::backend::crs<typename B::value_type>>(M), typename B::params()), f, x);
    BOOST_CHECK_SMALL(error, 1e-8);
    return iters;
}

} // namespace

BOOST_AUTO_TEST_SUITE( test_fsai )

BOOST_AUTO_TEST_CASE(exact_inverse)
{
    full_pattern<double>();
    full_pattern< std::complex<double> >();
    full_pattern< amgcl::static_matrix<double, 2, 2> >();
    full_pattern< amgcl::static_matrix<double, 3, 3> >();
}

// L A is equal to the unit matrix on the pattern of L, and the elements of A U
// outside of the diagonal are equal to zero on the pattern of U.
BOOST_AUTO_TEST_CASE(definition)
{
    for(double peclet : {0.0, 10.0}) {
        std::vector<ptrdiff_t> ptr, col;
        std::vector<double> val;
        ptrdiff_t n = convection_diffusion(8, peclet, true, ptr, col, val);
        auto A = std::make_shared< amgcl::backend::crs<double> >(std::tie(n, ptr, col, val));

        // The square of the matrix has longer rows.
        auto A2 = amgcl::backend::product(*A, *A);
        amgcl::backend::sort_rows(*A2);

        for(auto M : {A, A2}) {
            const dense Ma = rows_of(*M), Mt = rows_of(*amgcl::backend::transpose(*M));

            for(unsigned max_row : {0u, 2u, 10u, 100u}) {
                factors<Backend>::params prm;
                prm.max_row = max_row;
                factors<Backend> S(*M, prm);
                const dense L = rows_of(S.lower()), Ut = rows_of(*amgcl::backend::transpose(S.upper()));

                for(ptrdiff_t i = 0; i < n; ++i) {
                    const size_t w = std::distance(Ma[i].begin(), Ma[i].lower_bound(i));
                    BOOST_REQUIRE_EQUAL(L[i].size(), 1 + std::min<size_t>(w, max_row));
                    BOOST_REQUIRE_EQUAL(L[i].rbegin()->first, i);
                    BOOST_REQUIRE_EQUAL(Ut[i].size(), L[i].size());
                    BOOST_REQUIRE_CLOSE(Ut[i].at(i), 1, 1e-10);

                    for(auto &c : L[i]) {
                        BOOST_REQUIRE(Ut[i].count(c.first));
                        double la = 0, au = 0;
                        for(auto &l : L[i])  { auto a = Mt[c.first].find(l.first); if (a != Mt[c.first].end()) la += l.second * a->second; }
                        for(auto &u : Ut[i]) { auto a = Ma[c.first].find(u.first); if (a != Ma[c.first].end()) au += u.second * a->second; }
                        BOOST_REQUIRE_SMALL(la - (c.first == i), 1e-12);
                        if (c.first != i) BOOST_REQUIRE_SMALL(au, 1e-12);
                        // The product is symmetric for a symmetric matrix.
                        if (peclet == 0)
                            BOOST_REQUIRE_SMALL(c.second - Ut[i].at(c.first) * L[i].at(i), 1e-12);
                    }
                }
            }
        }
    }
}

BOOST_AUTO_TEST_CASE(singular_blocks)
{
    // Zeros on the diagonal, and a singular leading block.
    ptrdiff_t n = 4;
    std::vector<ptrdiff_t> ptr = {0, 2, 4, 7, 9};
    std::vector<ptrdiff_t> col = {0, 1,  0, 1,  0, 1, 2,  2, 3};
    std::vector<double>    val = {1, 1,  1, 1,  1, 2, 4,  5, 0};
    amgcl::backend::crs<double> A(std::tie(n, ptr, col, val));
    factors<Backend> S(A, factors<Backend>::params());
    amgcl::backend::numa_vector<double> x(n), y(n);
    for(ptrdiff_t i = 0; i < n; ++i) x[i] = 1;
    S.apply(A, x, y);
    for(ptrdiff_t i = 0; i < n; ++i) BOOST_CHECK(std::isfinite(y[i]));
}

template <class P, class Solver>
using amg_solver = amgcl::make_solver<
    amgcl::amg<P, amgcl::coarsening::smoothed_aggregation, amgcl::relaxation::fsai>, Solver
    >;

BOOST_AUTO_TEST_CASE(solvers)
{
    using namespace amgcl::backend;
    typedef builtin_sell<double> Sell;

    std::vector<ptrdiff_t> ptr, col;
    std::vector<double> val;
    ptrdiff_t n = convection_diffusion(24, 0, true, ptr, col, val);
    auto A = std::tie(n, ptr, col, val);
    {
        typedef amg_solver<Backend, amgcl::solver::cg<Backend>> S;
        S::params prm;
        const size_t ref = solve<S>(A, prm);
        prm.precond.relax.damping = 1;
        const size_t one = solve<S>(A, prm);
        BOOST_TEST_MESSAGE("Poisson: " << ref << " " << one);
        BOOST_CHECK_LE(ref, 11);
        BOOST_CHECK_LE(one, 11);

        typedef amg_solver<builtin<float>, amgcl::solver::cg<Backend>> F;
        BOOST_CHECK_LE(solve<F>(A, F::params()), ref + 1);
        typedef amg_solver<builtin_sell_bf16<float>, amgcl::solver::cg<Sell>> H;
        BOOST_CHECK_LE(solve<H>(A, H::params()), ref + 2);

        // As a standalone preconditioner.
        typedef amgcl::make_solver<
            amgcl::relaxation::as_preconditioner<Backend, amgcl::relaxation::fsai>,
            amgcl::solver::cg<Backend>
            > P;
        BOOST_CHECK_LE(solve<P>(A, P::params()), 50);
    }

    for(double peclet : {10.0, 1e4}) {
        n = convection_diffusion(24, peclet, true, ptr, col, val);
        typedef amg_solver<Backend, amgcl::solver::bicgstab<Backend>> S;
        const size_t iters = solve<S>(A, S::params());
        BOOST_TEST_MESSAGE("Pe " << peclet << ": " << iters);
        BOOST_CHECK_LE(iters, peclet > 100 ? 20 : 11);
    }

    {
        typedef amgcl::static_matrix<double, 2, 2> block;
        typedef builtin<block> B;
        n = convection_diffusion(16, 10, true, ptr, col, val);
        std::vector<block> bval(val.size());
        for(size_t i = 0; i < val.size(); ++i) {
            bval[i](0,0) = val[i]; bval[i](1,1) = 2 * val[i];
            bval[i](0,1) = 0.3 * val[i]; bval[i](1,0) = -0.1 * val[i];
        }
        typedef amg_solver<B, amgcl::solver::bicgstab<B>> S;
        BOOST_CHECK_LE(solve<S>(std::tie(n, ptr, col, bval), S::params()), 11);
    }
}

BOOST_AUTO_TEST_CASE(runtime_interface)
{
    std::vector<ptrdiff_t> ptr, col;
    std::vector<double> val;
    ptrdiff_t n = convection_diffusion(16, 10, true, ptr, col, val);
    amgcl::backend::crs<double> A(std::tie(n, ptr, col, val));

    boost::property_tree::ptree prm;
    prm.put("type", "fsai");
    prm.put("max_row", 2);
    prm.put("damping", 0.9);

    amgcl::runtime::relaxation::wrapper<Backend> R(A, prm);
    amgcl::relaxation::fsai<Backend>::params sprm;
    sprm.max_row = 2;
    sprm.damping = 0.9;
    amgcl::relaxation::fsai<Backend> S(A, sprm, Backend::params());

    amgcl::backend::numa_vector<double> f(n), x(n), y(n);
    for(ptrdiff_t i = 0; i < n; ++i) f[i] = i % 7;
    R.apply(A, f, x);
    S.apply(A, f, y);
    for(ptrdiff_t i = 0; i < n; ++i) BOOST_REQUIRE_EQUAL(x[i], y[i]);
    BOOST_CHECK_EQUAL(R.bytes(), S.bytes());

    boost::property_tree::ptree q;
    sprm.get(q, "");
    BOOST_CHECK_EQUAL(q.get<unsigned>("max_row"), 2);
}

BOOST_AUTO_TEST_SUITE_END()
