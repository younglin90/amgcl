#define BOOST_TEST_MODULE TestSymmetrizedStrength
#include <boost/test/unit_test.hpp>

#include <algorithm>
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
#include <amgcl/relaxation/gauss_seidel.hpp>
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

typedef amgcl::backend::builtin<double> Backend;

template <template <class> class Coarsening, template <class> class Relaxation>
size_t iterations(const problem &p, bool symmetrize, bool mis2 = false, float eps_signed = 0) {
    typedef amgcl::make_solver<
        amgcl::amg<Backend, Coarsening, Relaxation>,
        amgcl::solver::bicgstab<Backend>
        > Solver;

    typename Solver::params prm;
    prm.solver.maxiter = 200;
    prm.precond.coarse_enough = 500;
    prm.precond.coarsening.aggr.symmetrize = symmetrize;
    prm.precond.coarsening.aggr.mis2       = mis2;
    prm.precond.coarsening.aggr.eps_signed = eps_signed;

    Solver solve(std::tie(p.n, p.ptr, p.col, p.val), prm);

    std::vector<double> f(p.n, 1.0), x(p.n, 0.0);
    size_t iters;
    double error;
    std::tie(iters, error) = solve(f, x);
    BOOST_CHECK_SMALL(error, 1e-8);
    return iters;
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
                // The value from the row is used when a_ji is not stored.
                const double s = D[c][i] != 0
                    ? (std::abs(D[i][c]) + std::abs(D[c][i])) / 2 : std::abs(D[i][c]);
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

BOOST_AUTO_TEST_CASE(test_missing_elements)
{
    // The connections of the finest level are only stored in one direction.
    // There is nothing to symmetrize, and nothing should get weaker.
    for(double peclet : {100.0, 1e4}) {
        problem p(16, peclet, false);
        const double dia = *std::max_element(p.val.begin(), p.val.end());
        p.drop(0.05 * dia);
        check_same(p.get());
    }

    // These converge without the symmetrization.
    {
        const problem p = problem(32, 1e4, false).drop(1e-2);
        const size_t n = iterations<amgcl::coarsening::smoothed_aggregation, amgcl::relaxation::spai0>(p, false);
        const size_t s = iterations<amgcl::coarsening::smoothed_aggregation, amgcl::relaxation::spai0>(p, true);
        BOOST_CHECK_LE(s, n + 3);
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

// Trilinear elements for the Laplace operator on a grid that is s times finer in
// the direction of the last axis. Some of the off-diagonal elements are positive.
problem stretched_elements(ptrdiff_t m, double s) {
    problem p(m, 0);
    p.ptr.assign(1, 0);
    p.col.clear();
    p.val.clear();

    const double h[] = {1, 1, 1 / s};
    auto K = [&](int d, ptrdiff_t k) { return (k ? -1.0 : 2.0) / h[d]; };
    auto M = [&](int d, ptrdiff_t k) { return (k ? 1.0 : 4.0) * h[d] / 6; };

    for(ptrdiff_t k = 0; k < m; ++k)
    for(ptrdiff_t j = 0; j < m; ++j)
    for(ptrdiff_t i = 0; i < m; ++i) {
        for(ptrdiff_t c = std::max<ptrdiff_t>(k - 1, 0); c <= std::min(k + 1, m - 1); ++c)
        for(ptrdiff_t b = std::max<ptrdiff_t>(j - 1, 0); b <= std::min(j + 1, m - 1); ++b)
        for(ptrdiff_t a = std::max<ptrdiff_t>(i - 1, 0); a <= std::min(i + 1, m - 1); ++a) {
            const ptrdiff_t x = a - i, y = b - j, z = c - k;
            p.col.push_back((c * m + b) * m + a);
            p.val.push_back(K(0,x) * M(1,y) * M(2,z) + M(0,x) * K(1,y) * M(2,z) + M(0,x) * M(1,y) * K(2,z));
        }
        p.ptr.push_back(p.col.size());
    }
    return p;
}

BOOST_AUTO_TEST_CASE(test_signed_definition)
{
    const float eps = 0.32f;

    std::vector<problem> problems;
    problems.push_back(problem(12, 0));
    problems.push_back(problem(12, 10));
    problems.push_back(problem(12, 1e4, false).drop(1e-2));
    problems.push_back(stretched_elements(10, 1));
    problems.push_back(stretched_elements(10, 5));

    for(const problem &p : problems) {
        std::vector< std::vector<double> > D(p.n, std::vector<double>(p.n, 0));
        std::vector<double> m(p.n, 0);
        for(ptrdiff_t i = 0; i < p.n; ++i) {
            for(ptrdiff_t j = p.ptr[i]; j < p.ptr[i+1]; ++j) {
                D[i][p.col[j]] = p.val[j];
                if (p.col[j] != i) m[i] = std::max(m[i], -p.val[j]);
            }
        }

        auto strong = [&](ptrdiff_t i, ptrdiff_t j) { return D[i][j] < 0 && -D[i][j] >= eps * m[i]; };

        plain_aggregates::params prm;
        prm.eps_signed = eps;

        for(int nt : {1, 4}) {
            threads scope(nt);
            const plain_aggregates a(p.get(), prm);

            size_t wrong = 0;
            for(ptrdiff_t i = 0; i < p.n; ++i) {
                bool any = false;
                for(ptrdiff_t j = p.ptr[i]; j < p.ptr[i+1]; ++j) {
                    const ptrdiff_t c = p.col[j];
                    const bool s = c != i && (strong(i, c) || strong(c, i));
                    if (s != static_cast<bool>(a.strong_connection[j])) ++wrong;
                    any = any || s;
                }
                if (any != (a.id[i] >= 0)) ++wrong;
            }
            BOOST_CHECK_EQUAL(wrong, 0);

            // The sign of the diagonal does not matter, neither does the value type.
            const plain_aggregates b(p.get<double>([](ptrdiff_t, ptrdiff_t, double v) { return -v; }), prm);
            BOOST_CHECK(a.strong_connection == b.strong_connection);
            BOOST_CHECK(a.id == b.id);

            typedef std::complex<double> cmplx;
            const plain_aggregates c(p.get<cmplx>([](ptrdiff_t, ptrdiff_t, double v) { return cmplx(v, 0.1); }), prm);
            BOOST_CHECK(a.strong_connection == c.strong_connection);

            typedef amgcl::static_matrix<double, 2, 2> block;
            const plain_aggregates d(p.get<block>([](ptrdiff_t, ptrdiff_t, double v) {
                        block x = v * amgcl::math::identity<block>();
                        x(0,1) = 1;
                        return x;
                    }), prm);
            BOOST_CHECK(a.strong_connection == d.strong_connection);

            // Pointwise matrix. There is a coupling between the unknowns.
            std::vector<ptrdiff_t> ptr(1, 0), col;
            std::vector<double> val;
            for(ptrdiff_t i = 0; i < p.n; ++i) {
                for(int k = 0; k < 2; ++k) {
                    for(ptrdiff_t j = p.ptr[i]; j < p.ptr[i+1]; ++j) {
                        for(int l = 0; l < 2; ++l) {
                            if (l != k && p.col[j] != i) continue;
                            col.push_back(2 * p.col[j] + l);
                            val.push_back((l == k ? 1 : 0.1) * p.val[j]);
                        }
                    }
                    ptr.push_back(col.size());
                }
            }

            pointwise_aggregates::params pprm;
            pprm.eps_signed = eps;
            pprm.block_size = 2;
            const pointwise_aggregates e(crs<double>(2 * p.n, 2 * p.n, ptr, col, val), pprm, 1);

            wrong = 0;
            for(ptrdiff_t i = 0; i < 2 * p.n; ++i)
                if (a.id[i / 2] >= 0 && e.id[i] != 2 * a.id[i / 2] + i % 2) ++wrong;
            BOOST_CHECK_EQUAL(e.count, 2 * a.count);
            BOOST_CHECK_EQUAL(wrong, 0);
        }
    }
}

BOOST_AUTO_TEST_CASE(test_distributed_lumping)
{
    typedef amgcl::static_matrix<double, 2, 2> block;
    using amgcl::coarsening::detail::distributed_lumping;

    {
        // The usual lumping would give -1 on the diagonal.
        distributed_lumping<double> l;
        l.keep_diagonal(4);
        l.keep(-3);
        l.keep(1);
        l.drop(-2);
        l.drop(-3);
        BOOST_CHECK(l.required());
        BOOST_CHECK_CLOSE(l(4),   4 - 2.5,  1e-10);
        BOOST_CHECK_CLOSE(l(-3), -3 - 1.875, 1e-10);
        BOOST_CHECK_CLOSE(l(1),   1 - 0.625, 1e-10);

        l.drop(5);
        BOOST_CHECK(!l.required());
    }

    {
        distributed_lumping<double> l;
        l.keep_diagonal(-4);
        l.keep(3);
        l.drop(2);
        BOOST_CHECK(l.required());
        l.drop(-2);
        BOOST_CHECK(!l.required());
    }

    {
        const block d = 4.0 * amgcl::math::identity<block>(), o = -1.0 * amgcl::math::identity<block>();
        distributed_lumping<block> l;
        l.keep_diagonal(d);
        l.keep(o);
        l.drop(o);
        BOOST_CHECK(l.required());
        const block s = l(d) + l(o);
        BOOST_CHECK_CLOSE(s(0,0), 2.0, 1e-10);
        BOOST_CHECK_CLOSE(l(d)(1,1), 4 - 0.8, 1e-10);
        BOOST_CHECK_EQUAL(s(0,1), 0.0);
    }

    // The rows of the prolongation are made with the filtered matrix. When all
    // unknowns are aggregated, their sums are 1 - omega (row sum) / (diagonal).
    typedef amgcl::coarsening::smoothed_aggregation< amgcl::backend::builtin<double> > SA;
    const problem p = problem(12, 1e4).stretch(12, 0.05);
    const crs<double> A = p.get();
    const float eps = 0.3f;

    size_t changed = 0;
    for(bool distribute : {false, true}) {
        SA::params prm;
        prm.aggr.eps_strong = eps;
        prm.aggr.symmetrize = true;
        prm.distributed_lumping = distribute;
        const pointwise_aggregates a(A, prm.aggr, 1);
        SA C(prm);
        auto P = std::get<0>(C.transfer_operators(A));

        size_t wrong = 0;
        for(ptrdiff_t i = 0; i < p.n; ++i) {
            double dia = 0, dropped = 0, total = 0, sum = 0;
            bool skip = false;
            for(ptrdiff_t j = p.ptr[i]; j < p.ptr[i+1]; ++j) {
                sum += p.val[j];
                if (p.col[j] == i) { dia = p.val[j]; total += std::abs(p.val[j]); }
                else if (a.strong_connection[j]) { total += std::abs(p.val[j]); }
                else dropped += p.val[j];
                if ((a.strong_connection[j] || p.col[j] == i) && a.id[p.col[j]] < 0) skip = true;
            }
            if (skip) continue;

            const double d = distribute && dropped < 0 ? dia * (1 + dropped / total) : dia + dropped;
            double s = 0;
            for(auto r = P->row_begin(i); r; ++r) s += r.value();
            // Aggregates are not affected by the lumping.
            if (std::abs(s - (1 - 2.0 / 3 * sum / d)) > 1e-5) ++wrong;
            if (distribute && dropped < 0) ++changed;
        }
        BOOST_CHECK_EQUAL(wrong, 0);
    }
    BOOST_CHECK_GT(changed, 100);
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

    {
        // Finite elements on a stretched grid.
        const problem p = stretched_elements(32, 30);
        const size_t n = iterations<smoothed_aggregation, gauss_seidel>(p, false);
        const size_t s = iterations<smoothed_aggregation, gauss_seidel>(p, false, false, 0.32f);
        const size_t m = iterations<smoothed_aggregation, gauss_seidel>(p, false, true,  0.32f);
        BOOST_TEST_MESSAGE("stretched grid: " << n << " / " << s << " / " << m);
        BOOST_CHECK_LE(2 * s, n);
        BOOST_CHECK_LE(2 * m, n);
    }

    {
        const problem p(40, 100);
        const size_t s = iterations<smoothed_aggregation, ilu0>(p, false, false, 0.32f);
        BOOST_CHECK_LE(s, 10);
    }
}

#ifndef AMGCL_NO_BOOST
BOOST_AUTO_TEST_CASE(test_parameters)
{
    boost::property_tree::ptree p;
    BOOST_CHECK(plain_aggregates::params().symmetrize);
    BOOST_CHECK(pointwise_aggregates::params(p).symmetrize);

    p.put("symmetrize", false);
    BOOST_CHECK(!plain_aggregates::params(p).symmetrize);
    BOOST_CHECK_EQUAL(plain_aggregates::params(p).eps_signed, 0.0f);

    p.put("eps_signed", 0.5);
    BOOST_CHECK_EQUAL(plain_aggregates::params(p).eps_signed, 0.5f);

    typedef amgcl::coarsening::smoothed_aggregation<Backend> SA;
    BOOST_CHECK(!SA::params().distributed_lumping);
    boost::property_tree::ptree a;
    a.put("distributed_lumping", true);
    a.put("aggr.eps_signed", 0.5);
    BOOST_CHECK(SA::params(a).distributed_lumping);
    BOOST_CHECK_EQUAL(SA::params(a).aggr.eps_signed, 0.5f);

    boost::property_tree::ptree q;
    pointwise_aggregates::params(p).get(q, "");
    BOOST_CHECK(!q.get<bool>("symmetrize"));
    BOOST_CHECK_EQUAL(q.get<float>("eps_signed"), 0.5f);
}
#endif

BOOST_AUTO_TEST_SUITE_END()
