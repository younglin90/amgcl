#define BOOST_TEST_MODULE TestSymmetrizedStrength
#include <boost/test/unit_test.hpp>

#include <cmath>
#include <complex>
#include <random>
#include <tuple>
#include <vector>

#ifdef _OPENMP
#  include <omp.h>
#endif

#include <amgcl/amg.hpp>
#include <amgcl/make_solver.hpp>
#include <amgcl/backend/builtin.hpp>
#include <amgcl/value_type/complex.hpp>
#include <amgcl/value_type/static_matrix.hpp>
#include <amgcl/adapter/crs_tuple.hpp>
#include <amgcl/coarsening/pointwise_aggregates.hpp>
#include <amgcl/coarsening/aggregation.hpp>
#include <amgcl/coarsening/smoothed_aggregation.hpp>
#include <amgcl/coarsening/smoothed_aggr_emin.hpp>
#include <amgcl/relaxation/ilu0.hpp>
#include <amgcl/relaxation/spai0.hpp>
#include <amgcl/solver/bicgstab.hpp>

#include "convection_diffusion.hpp"

using amgcl::backend::crs;
using amgcl::coarsening::plain_aggregates;
using amgcl::coarsening::pointwise_aggregates;

struct threads {
#ifdef _OPENMP
    int previous;
    explicit threads(int n) : previous(omp_get_max_threads()) { omp_set_num_threads(n); }
    ~threads() { omp_set_num_threads(previous); }
#else
    explicit threads(int) {}
#endif
};

struct problem {
    ptrdiff_t n;
    std::vector<ptrdiff_t> ptr, col;
    std::vector<double>    val;

    problem(ptrdiff_t m, double peclet, bool recirculating = true) {
        n = convection_diffusion(m, peclet, recirculating, ptr, col, val);
    }

    // Weak connections in the direction of the last axis.
    problem& stretch(ptrdiff_t m, double s) {
        for(ptrdiff_t i = 0; i < n; ++i) {
            double dia = 0;
            for(ptrdiff_t j = ptr[i]; j < ptr[i+1]; ++j) {
                if (std::abs(col[j] - i) == m * m) {
                    dia += (1 - s) * val[j];
                    val[j] *= s;
                }
            }
            for(ptrdiff_t j = ptr[i]; j < ptr[i+1]; ++j)
                if (col[j] == i) val[j] += dia;
        }
        return *this;
    }

    // Does not store the elements that are smaller than eps.
    problem& drop(double eps) {
        std::vector<ptrdiff_t> p(1, 0), c;
        std::vector<double> v;
        for(ptrdiff_t i = 0; i < n; ++i) {
            for(ptrdiff_t j = ptr[i]; j < ptr[i+1]; ++j) {
                if (std::abs(val[j]) < eps) continue;
                c.push_back(col[j]);
                v.push_back(val[j]);
            }
            p.push_back(c.size());
        }
        ptr.swap(p);
        col.swap(c);
        val.swap(v);
        return *this;
    }

    // Matrix with the same nonzeros and the values f(i, j, a_ij).
    template <class V, class F>
    crs<V> get(F f) const {
        std::vector<V> v(val.size());
        for(ptrdiff_t i = 0; i < n; ++i)
            for(ptrdiff_t j = ptr[i]; j < ptr[i+1]; ++j)
                v[j] = f(i, col[j], val[j]);
        return crs<V>(n, n, ptr, col, v);
    }

    crs<double> get() const {
        return get<double>([](ptrdiff_t, ptrdiff_t, double v) { return v; });
    }
};

plain_aggregates::params aggr_params(bool symmetrize, bool parallel = false, bool mis2 = false) {
    plain_aggregates::params prm;
    prm.symmetrize = symmetrize;
    prm.parallel   = parallel;
    prm.mis2       = mis2;
    return prm;
}

// The outcome should not depend on the option.
template <class V>
void check_same(const crs<V> &A) {
    for(bool parallel : {false, true}) {
        for(bool mis2 : {false, true}) {
            plain_aggregates a(A, aggr_params(false, parallel, mis2));
            plain_aggregates b(A, aggr_params(true,  parallel, mis2));

            BOOST_CHECK_EQUAL(a.count, b.count);
            BOOST_CHECK(a.id == b.id);
            BOOST_CHECK(a.strong_connection == b.strong_connection);
        }
    }
}

BOOST_AUTO_TEST_SUITE( test_symmetrized_strength )

BOOST_AUTO_TEST_CASE(test_symmetric)
{
    check_same(problem(20, 0).get());
    check_same(problem(20, 0).stretch(20, 0.01).get());

    // The diagonal is not constant, the values are not exactly representable,
    // and some of the connections are close to the threshold.
    const problem p(20, 0);
    std::vector<double> d(p.n);
    std::mt19937 rng(42);
    for(auto &x : d) x = std::uniform_real_distribution<double>(0.1, 1.0)(rng);

    check_same(p.get<double>([&](ptrdiff_t i, ptrdiff_t j, double v) {
                return i == j ? v : v * (d[i] * d[j]); }));
    check_same(p.get<float>([&](ptrdiff_t i, ptrdiff_t j, double v) {
                return static_cast<float>(i == j ? v : v * (d[i] * d[j])); }));

    // Hermitian matrix.
    typedef std::complex<double> cmplx;
    check_same(p.get<cmplx>([&](ptrdiff_t i, ptrdiff_t j, double v) {
                return i == j ? cmplx(v) : v * (d[i] * d[j]) * std::polar(1.0, d[i] - d[j]); }));

    // Symmetric matrix with nonsymmetric blocks.
    typedef amgcl::static_matrix<double, 2, 2> block;
    check_same(p.get<block>([&](ptrdiff_t i, ptrdiff_t j, double v) {
                block b = v * amgcl::math::identity<block>();
                if (i != j) {
                    const double x = d[std::min(i, j)], y = d[std::max(i, j)];
                    b(0,0) *= x;
                    b(1,1) *= y;
                    b(0,1) = x - 0.5;
                    b(1,0) = 0.3 * y;
                    if (i > j) std::swap(b(0,1), b(1,0));
                }
                return b;
            }));
}

BOOST_AUTO_TEST_CASE(test_definition)
{
    std::vector<problem> problems;
    problems.push_back(problem(12, 1));
    problems.push_back(problem(12, 10));
    problems.push_back(problem(12, 1e4));
    problems.push_back(problem(12, 10).stretch(12, 0.05));
    // Not symmetric structurally.
    problems.push_back(problem(12, 1e4, false).drop(1e-2));

    const float eps = plain_aggregates::params().eps_strong;

    for(const problem &p : problems) {
        const bool full = p.val.size() == problem(12, 1).val.size();

        std::vector< std::vector<double> > D(p.n, std::vector<double>(p.n, 0));
        for(ptrdiff_t i = 0; i < p.n; ++i)
            for(ptrdiff_t j = p.ptr[i]; j < p.ptr[i+1]; ++j)
                D[i][p.col[j]] = p.val[j];

        const crs<double> A = p.get();
        const plain_aggregates a(A, aggr_params(true));

        size_t wrong = 0, extra = 0;
        const plain_aggregates b(A, aggr_params(false));

        for(ptrdiff_t i = 0; i < p.n; ++i) {
            for(ptrdiff_t j = p.ptr[i]; j < p.ptr[i+1]; ++j) {
                const ptrdiff_t c = p.col[j];
                const double s = (std::abs(D[i][c]) + std::abs(D[c][i])) / 2;
                const bool strong = c != i && s > eps * std::sqrt(D[i][i] * D[c][c]);
                if (strong != static_cast<bool>(a.strong_connection[j])) ++wrong;
                if (a.strong_connection[j] && !b.strong_connection[j]) ++extra;
                if (!full) continue;

                // The strong connections are symmetric.
                for(ptrdiff_t k = p.ptr[c]; k < p.ptr[c+1]; ++k)
                    if (p.col[k] == i && a.strong_connection[k] != a.strong_connection[j]) ++wrong;
            }
        }

        BOOST_CHECK_EQUAL(wrong, 0);
        if (full && &p != &problems.front()) BOOST_CHECK_GT(extra, 0);
    }
}

BOOST_AUTO_TEST_CASE(test_number_of_threads)
{
    const crs<double> A = problem(36, 100).get();

    for(bool parallel : {false, true}) {
        for(bool mis2 : {false, true}) {
            auto get = [&](int nt) {
                threads scope(nt);
                return plain_aggregates(A, aggr_params(true, parallel, mis2));
            };

            const plain_aggregates a = get(2);
            for(int nt : {3, 4, 16}) {
                const plain_aggregates b = get(nt);
                BOOST_CHECK_EQUAL(a.count, b.count);
                BOOST_CHECK(a.id == b.id);
                BOOST_CHECK(a.strong_connection == b.strong_connection);
            }
            BOOST_CHECK(a.strong_connection == get(1).strong_connection);
        }
    }
}

BOOST_AUTO_TEST_CASE(test_blocks)
{
    typedef amgcl::static_matrix<double, 2, 2> block;

    const problem p(16, 100);
    const crs<double> A = p.get();
    const plain_aggregates s(A, aggr_params(true));

    // The unknowns of a node are not connected to each other.
    std::vector<ptrdiff_t> ptr(1, 0), col;
    std::vector<double> val;
    for(ptrdiff_t i = 0; i < p.n; ++i) {
        for(int k = 0; k < 2; ++k) {
            for(ptrdiff_t j = p.ptr[i]; j < p.ptr[i+1]; ++j) {
                col.push_back(2 * p.col[j] + k);
                val.push_back(p.val[j]);
            }
            ptr.push_back(col.size());
        }
    }
    const crs<double> P(2 * p.n, 2 * p.n, ptr, col, val);

    pointwise_aggregates::params prm;
    prm.symmetrize = true;
    prm.block_size = 2;
    const pointwise_aggregates a(P, prm, 1);

    BOOST_CHECK_EQUAL(a.count, 2 * s.count);
    size_t wrong = 0;
    for(ptrdiff_t i = 0; i < 2 * p.n; ++i)
        if (a.id[i] != 2 * s.id[i / 2] + i % 2) ++wrong;
    BOOST_CHECK_EQUAL(wrong, 0);

    // Block and complex values.
    const plain_aggregates b(p.get<block>([](ptrdiff_t, ptrdiff_t, double v) {
                return block(v * amgcl::math::identity<block>()); }), aggr_params(true));
    BOOST_CHECK(b.id == s.id);
    BOOST_CHECK(b.strong_connection == s.strong_connection);

    const std::complex<double> phase(0.6, 0.8);
    const plain_aggregates c(p.get< std::complex<double> >([=](ptrdiff_t, ptrdiff_t, double v) {
                return v * phase; }), aggr_params(true));
    BOOST_CHECK(c.id == s.id);
    BOOST_CHECK(c.strong_connection == s.strong_connection);
}

template <template <class> class Coarsening, template <class> class Relaxation>
size_t iterations(const problem &p, bool symmetrize, bool mis2 = false) {
    typedef amgcl::backend::builtin<double> Backend;
    typedef amgcl::make_solver<
        amgcl::amg<Backend, Coarsening, Relaxation>,
        amgcl::solver::bicgstab<Backend>
        > Solver;

    typename Solver::params prm;
    prm.solver.maxiter = 200;
    prm.precond.coarse_enough = 500;
    prm.precond.coarsening.aggr.symmetrize = symmetrize;
    prm.precond.coarsening.aggr.mis2       = mis2;

    Solver solve(std::tie(p.n, p.ptr, p.col, p.val), prm);

    std::vector<double> f(p.n, 1.0), x(p.n, 0.0);
    size_t iters;
    double error;
    std::tie(iters, error) = solve(f, x);
    BOOST_CHECK_SMALL(error, 1e-8);
    return iters;
}

BOOST_AUTO_TEST_CASE(test_convergence)
{
    using namespace amgcl::coarsening;
    using namespace amgcl::relaxation;

    for(double peclet : {10.0, 100.0, 1e4}) {
        const problem p(40, peclet);

        const size_t n = iterations<smoothed_aggregation, ilu0>(p, false);
        const size_t s = iterations<smoothed_aggregation, ilu0>(p, true);
        const size_t m = iterations<smoothed_aggregation, ilu0>(p, true, true);
        BOOST_CHECK_LE(3 * s, 2 * n);
        BOOST_CHECK_LE(3 * m, 2 * n + 3);

        // This does not converge at high Peclet numbers without the option.
        const size_t w = iterations<smoothed_aggregation, spai0>(p, true);
        BOOST_CHECK_LE(w, 100);

        BOOST_TEST_MESSAGE("Pe = " << peclet << ": " << n << " / " << s << " / " << m << " / " << w);
    }

    {
        const problem p(40, 10);
        const size_t n = iterations<aggregation, ilu0>(p, false);
        const size_t s = iterations<aggregation, ilu0>(p, true);
        BOOST_CHECK_LE(s, n + 5);
    }

    {
        // Neither does this one.
        const problem p(40, 10);
        const size_t s = iterations<smoothed_aggr_emin, ilu0>(p, true);
        BOOST_CHECK_LE(s, 12);
    }

    {
        const problem p(40, 0);
        const size_t n = iterations<smoothed_aggregation, spai0>(p, false);
        const size_t s = iterations<smoothed_aggregation, spai0>(p, true);
        BOOST_CHECK_EQUAL(s, n);
    }
}

#ifndef AMGCL_NO_BOOST
BOOST_AUTO_TEST_CASE(test_parameters)
{
    boost::property_tree::ptree p;
    BOOST_CHECK(!plain_aggregates::params().symmetrize);
    BOOST_CHECK(!pointwise_aggregates::params(p).symmetrize);

    p.put("symmetrize", true);
    BOOST_CHECK(plain_aggregates::params(p).symmetrize);

    boost::property_tree::ptree q;
    pointwise_aggregates::params(p).get(q, "");
    BOOST_CHECK(q.get<bool>("symmetrize"));
}
#endif

BOOST_AUTO_TEST_SUITE_END()
