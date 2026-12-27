#define BOOST_TEST_MODULE TestParallelAggregates
#include <boost/test/unit_test.hpp>

#include <algorithm>
#include <numeric>
#include <random>
#include <tuple>
#include <vector>

#ifdef _OPENMP
#  include <omp.h>
#endif

#include <amgcl/amg.hpp>
#include <amgcl/make_solver.hpp>
#include <amgcl/backend/builtin.hpp>
#include <amgcl/value_type/static_matrix.hpp>
#include <amgcl/adapter/crs_tuple.hpp>
#include <amgcl/coarsening/pointwise_aggregates.hpp>
#include <amgcl/coarsening/aggregation.hpp>
#include <amgcl/coarsening/smoothed_aggregation.hpp>
#include <amgcl/coarsening/smoothed_aggr_emin.hpp>
#include <amgcl/relaxation/ilu0.hpp>
#include <amgcl/solver/bicgstab.hpp>

#include "convection_diffusion.hpp"

typedef amgcl::backend::builtin<double> Backend;
typedef amgcl::backend::crs<double>     matrix;
typedef amgcl::coarsening::pointwise_aggregates aggregates;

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

    // Decouples every k-th unknown (Dirichlet conditions).
    problem& decouple(ptrdiff_t k) {
        for(ptrdiff_t i = 0; i < n; i += k)
            for(ptrdiff_t j = ptr[i]; j < ptr[i+1]; ++j)
                if (col[j] != i) val[j] = 0;
        return *this;
    }

    // Puts the unknowns into a random order.
    problem& shuffle() {
        std::vector<ptrdiff_t> order(n), number(n), p(1, 0), c;
        std::vector<double> v;

        std::iota(order.begin(), order.end(), 0);
        std::shuffle(order.begin(), order.end(), std::mt19937(42));
        for(ptrdiff_t i = 0; i < n; ++i) number[order[i]] = i;

        for(ptrdiff_t i : order) {
            for(ptrdiff_t j = ptr[i]; j < ptr[i+1]; ++j) {
                c.push_back(number[col[j]]);
                v.push_back(val[j]);
            }
            p.push_back(c.size());
        }

        ptr.swap(p);
        col.swap(c);
        val.swap(v);
        return *this;
    }

    // Several independent copies of the problem, one unknown of each per node.
    problem copies(int m) const {
        problem q(*this);
        q.n = m * n;
        q.ptr.assign(1, 0);
        q.col.clear();
        q.val.clear();
        for(ptrdiff_t i = 0; i < n; ++i) {
            for(int k = 0; k < m; ++k) {
                for(ptrdiff_t j = ptr[i]; j < ptr[i+1]; ++j) {
                    q.col.push_back(m * col[j] + k);
                    q.val.push_back(val[j]);
                }
                q.ptr.push_back(q.col.size());
            }
        }
        return q;
    }

    matrix get() const {
        matrix A(std::tie(n, ptr, col, val));
        amgcl::backend::sort_rows(A);
        return A;
    }
};

aggregates get_aggregates(const matrix &A, int nt, bool parallel, unsigned block_size = 1, bool symmetrize = true) {
    threads scope(nt);
    aggregates::params prm;
    prm.symmetrize = symmetrize;
    prm.parallel   = parallel;
    prm.block_size = block_size;
    return aggregates(A, prm, 1);
}

aggregates get_mis2(const matrix &A, int nt, bool parallel = false, unsigned block_size = 1, bool symmetrize = true) {
    threads scope(nt);
    aggregates::params prm;
    prm.symmetrize = symmetrize;
    prm.mis2       = true;
    prm.parallel   = parallel;
    prm.block_size = block_size;
    return aggregates(A, prm, 1);
}

// Everything but the removed variables belongs to some aggregate, there are no
// empty aggregates, and the variables of an aggregate are close to each other.
void check_aggregates(const matrix &A, const aggregates &a) {
    std::vector<size_t> size(a.count, 0);
    std::vector<char>   connected(A.nrows, 0);
    size_t wrong = 0;

    for(size_t i = 0; i < A.nrows; ++i)
        for(ptrdiff_t j = A.ptr[i]; j < A.ptr[i+1]; ++j)
            if (a.strong_connection[j]) connected[i] = 1;

    for(size_t i = 0; i < A.nrows; ++i) {
        if ((a.id[i] >= 0) != static_cast<bool>(connected[i])) ++wrong;
        if (a.id[i] >= static_cast<ptrdiff_t>(a.count)) ++wrong;
        else if (a.id[i] >= 0) ++size[a.id[i]];
    }

    BOOST_CHECK_EQUAL(wrong, 0);
    BOOST_REQUIRE_GT(a.count, 0);
    BOOST_CHECK_GT(*std::min_element(size.begin(), size.end()), 0);
}

// Each of the aggregates has a core. All strong neighbors of the core are in the
// same aggregate, and the rest of the variables there are two steps away. This
// only holds when the strong connections between the aggregated variables are
// symmetric.
void check_cores(const matrix &A, const aggregates &a) {
    std::vector<char> done(a.count, 0);

    auto neighbors = [&](ptrdiff_t i) {
        std::vector<ptrdiff_t> c;
        for(ptrdiff_t j = A.ptr[i]; j < A.ptr[i+1]; ++j)
            if (a.strong_connection[j] && a.id[A.col[j]] >= 0) c.push_back(A.col[j]);
        return c;
    };

    std::vector<size_t> size(a.count, 0);
    for(ptrdiff_t id : a.id) if (id >= 0) ++size[id];

    for(size_t i = 0; i < A.nrows; ++i) {
        const ptrdiff_t id = a.id[i];
        if (id < 0 || done[id]) continue;

        bool core = true;
        std::vector<ptrdiff_t> members(1, i);
        for(ptrdiff_t c : neighbors(i)) {
            if (a.id[c] != id) core = false;
            members.push_back(c);
            for(ptrdiff_t cc : neighbors(c))
                if (a.id[cc] == id) members.push_back(cc);
        }
        std::sort(members.begin(), members.end());
        members.erase(std::unique(members.begin(), members.end()), members.end());

        if (core && members.size() == size[id]) done[id] = 1;
    }

    BOOST_CHECK_EQUAL(std::count(done.begin(), done.end(), 1), a.count);
}

template <template <class> class Coarsening>
size_t iterations(const problem &p, int nt, bool parallel, bool mis2 = false, bool symmetrize = true) {
    threads scope(nt);

    typedef amgcl::make_solver<
        amgcl::amg<Backend, Coarsening, amgcl::relaxation::ilu0>,
        amgcl::solver::bicgstab<Backend>
        > Solver;

    typename Solver::params prm;
    prm.precond.coarsening.aggr.parallel   = parallel;
    prm.precond.coarsening.aggr.mis2       = mis2;
    prm.precond.coarsening.aggr.symmetrize = symmetrize;

    Solver solve(std::tie(p.n, p.ptr, p.col, p.val), prm);

    std::vector<double> f(p.n, 1.0), x(p.n, 0.0);
    size_t iters;
    double error;
    std::tie(iters, error) = solve(f, x);
    BOOST_CHECK_SMALL(error, 1e-8);
    return iters;
}

BOOST_AUTO_TEST_SUITE( test_parallel_aggregates )

BOOST_AUTO_TEST_CASE(test_number_of_threads)
{
    std::vector<problem> problems;
    problems.push_back(problem(40, 0));
    problems.push_back(problem(41, 0).decouple(11));
    problems.push_back(problem(40, 10));
    problems.push_back(problem(40, 1e4, false));

    for(const problem &p : problems)
    for(bool symmetrize : {true, false}) {
        const matrix A = p.get();

        auto get_aggregates = [symmetrize](const matrix &A, int nt, bool parallel) {
            return ::get_aggregates(A, nt, parallel, 1, symmetrize);
        };

        const aggregates serial = get_aggregates(A, 1, false);
        check_aggregates(A, serial);

        // The option does not matter with a single thread, and the number of
        // threads does not matter for the serial version.
        BOOST_CHECK(serial.id == get_aggregates(A, 1, true ).id);
        BOOST_CHECK(serial.id == get_aggregates(A, 4, false).id);

        const aggregates parallel = get_aggregates(A, 2, true);
        check_aggregates(A, parallel);

#ifdef _OPENMP
        // Make sure that this is not the serial version.
        BOOST_CHECK(serial.id != parallel.id);
#endif
        BOOST_CHECK(serial.strong_connection == parallel.strong_connection);
        BOOST_CHECK_LT(parallel.count, 1.1 * serial.count);
        BOOST_CHECK_LT(serial.count, 1.1 * parallel.count);

        for(int nt : {2, 3, 4, 7, 16}) {
            const aggregates a = get_aggregates(A, nt, true);
            BOOST_CHECK_EQUAL(a.count, parallel.count);
            BOOST_CHECK(a.id == parallel.id);
        }
    }
}

BOOST_AUTO_TEST_CASE(test_no_locality)
{
    // There is nothing to gain from the blocks when the connected variables are
    // numbered far from each other.
    const matrix A = problem(40, 0).shuffle().get();
    BOOST_CHECK(get_aggregates(A, 4, true).id == get_aggregates(A, 1, false).id);
}

BOOST_AUTO_TEST_CASE(test_block_size)
{
    const problem p(36, 0);
    const problem q = p.copies(2);

    const aggregates s = get_aggregates(p.get(), 4, true);
    const aggregates b = get_aggregates(q.get(), 4, true, 2);

    size_t wrong = 0;
    for(ptrdiff_t i = 0; i < q.n; ++i)
        if (b.id[i] != 2 * s.id[i / 2] + i % 2) ++wrong;

    BOOST_CHECK_EQUAL(b.count, 2 * s.count);
    BOOST_CHECK_EQUAL(wrong, 0);
}

BOOST_AUTO_TEST_CASE(test_convergence)
{
    for(double peclet : {0.0, 1.0, 100.0}) {
        const problem p(40, peclet);

        BOOST_CHECK_LE(
                iterations<amgcl::coarsening::smoothed_aggregation>(p, 4, true),
                iterations<amgcl::coarsening::smoothed_aggregation>(p, 4, false) + 3);
        BOOST_CHECK_LE(
                iterations<amgcl::coarsening::aggregation>(p, 4, true),
                iterations<amgcl::coarsening::aggregation>(p, 4, false) + 5);

        BOOST_CHECK_LE(
                iterations<amgcl::coarsening::smoothed_aggr_emin>(p, 4, true),
                iterations<amgcl::coarsening::smoothed_aggr_emin>(p, 4, false) + 3);
    }
}

BOOST_AUTO_TEST_CASE(test_mis2)
{
    for(int symmetric : {1, 0}) {
        std::vector<problem> problems;
        if (symmetric) {
            problems.push_back(problem(24, 0));
            problems.push_back(problem(25, 0).decouple(11));
            problems.push_back(problem(24, 0).shuffle());
        } else {
            problems.push_back(problem(24, 10));
            problems.push_back(problem(24, 1e4, false));
            problems.push_back(problem(24, 1e4).decouple(7).shuffle());
        }

        for(const problem &p : problems)
        for(bool symmetrize : {true, false}) {
            const matrix A = p.get();

            auto get_mis2 = [symmetrize](const matrix &A, int nt, bool parallel = false) {
                return ::get_mis2(A, nt, parallel, 1, symmetrize);
            };

            const aggregates greedy = get_aggregates(A, 1, false, 1, symmetrize);
            const aggregates a = get_mis2(A, 1);

            check_aggregates(A, a);
            if (symmetric) check_cores(A, a);

            BOOST_CHECK(a.strong_connection == greedy.strong_connection);
            BOOST_CHECK(a.id != greedy.id);

            // Neither the number of threads, nor the other option matters.
            for(int nt : {1, 2, 3, 4, 7, 16}) {
                for(bool parallel : {false, true}) {
                    const aggregates b = get_mis2(A, nt, parallel);
                    BOOST_CHECK_EQUAL(a.count, b.count);
                    BOOST_CHECK(a.id == b.id);
                }
            }
        }
    }
}

BOOST_AUTO_TEST_CASE(test_mis2_blocks)
{
    typedef amgcl::static_matrix<double, 2, 2> block;

    const problem p = problem(20, 10).decouple(13);
    const problem q = p.copies(2);

    const matrix A = p.get();
    const aggregates s = get_mis2(A, 4);

    // Pointwise aggregates.
    const aggregates b = get_mis2(q.get(), 4, false, 2);

    size_t wrong = 0;
    for(ptrdiff_t i = 0; i < q.n; ++i) {
        const ptrdiff_t id = s.id[i / 2];
        if (id < 0 ? b.id[i] >= 0 : b.id[i] != 2 * id + i % 2) ++wrong;
    }

    BOOST_CHECK_EQUAL(b.count, 2 * s.count);
    BOOST_CHECK_EQUAL(wrong, 0);

    // Block values.
    std::vector<block> v(A.nnz);
    for(size_t j = 0; j < A.nnz; ++j) v[j] = A.val[j] * amgcl::math::identity<block>();
    amgcl::backend::crs<block> B(A.nrows, A.ncols,
            amgcl::make_iterator_range(A.ptr, A.ptr + A.nrows + 1),
            amgcl::make_iterator_range(A.col, A.col + A.nnz), v);

    amgcl::coarsening::plain_aggregates::params prm;
    prm.mis2 = true;
    amgcl::coarsening::plain_aggregates c(B, prm);

    BOOST_CHECK_EQUAL(c.count, s.count);
    BOOST_CHECK(c.id == s.id);
}

BOOST_AUTO_TEST_CASE(test_mis2_small)
{
    // Tridiagonal matrices with the given subdiagonal and superdiagonal.
    auto chain = [](ptrdiff_t n, double lower, double upper) {
        std::vector<ptrdiff_t> ptr(1, 0), col;
        std::vector<double> val;
        for(ptrdiff_t i = 0; i < n; ++i) {
            if (i > 0)     { col.push_back(i - 1); val.push_back(lower); }
                             col.push_back(i);     val.push_back(2);
            if (i + 1 < n) { col.push_back(i + 1); val.push_back(upper); }
            ptr.push_back(col.size());
        }
        return matrix(n, n, ptr, col, val);
    };

    for(int nt : {1, 4}) {
        // There is nothing to aggregate here.
        for(ptrdiff_t n : {0, 1})
            BOOST_CHECK_THROW(get_mis2(chain(n, -1, -1), nt), amgcl::error::empty_level);
        BOOST_CHECK_THROW(get_mis2(chain(9, 0, 0), nt), amgcl::error::empty_level);

        for(ptrdiff_t n : {2, 3, 4, 5, 6, 50}) {
            const matrix A = chain(n, -1, -1);
            const aggregates a = get_mis2(A, nt);
            check_aggregates(A, a);
            check_cores(A, a);

            // The cores are three to five steps away from each other.
            BOOST_CHECK_GE(5 * a.count, n);
            BOOST_CHECK_LE(3 * a.count, n + 2);
        }

        // One-sided connections. The first or the last variable has none, and
        // is not aggregated. The strength of connection is not symmetrized here.
        for(ptrdiff_t n : {2, 3, 50}) {
            const matrix L = chain(n, -1, 0);
            const aggregates l = get_mis2(L, nt, false, 1, false);
            check_aggregates(L, l);
            BOOST_CHECK_LT(l.id.front(), 0);

            const matrix U = chain(n, 0, -1);
            const aggregates u = get_mis2(U, nt, false, 1, false);
            check_aggregates(U, u);
            BOOST_CHECK_LT(u.id.back(), 0);
        }
    }
}

BOOST_AUTO_TEST_CASE(test_mis2_convergence)
{
    using namespace amgcl::coarsening;

    // Better for convection when the strength of connection is not symmetrized,
    // slightly worse otherwise.
    for(double peclet : {10.0, 1e4}) {
        const problem p(40, peclet);
        BOOST_CHECK_LT(
                iterations<smoothed_aggregation>(p, 4, false, true,  false),
                iterations<smoothed_aggregation>(p, 4, false, false, false));
        BOOST_CHECK_LE(
                iterations<smoothed_aggregation>(p, 4, false, true),
                iterations<smoothed_aggregation>(p, 4, false) + 3);
    }

    const problem p(40, 0);
    BOOST_CHECK_LE(
            iterations<smoothed_aggregation>(p, 4, false, true),
            iterations<smoothed_aggregation>(p, 4, false) + 3);
    BOOST_CHECK_LE(
            iterations<smoothed_aggr_emin>(p, 4, false, true),
            iterations<smoothed_aggr_emin>(p, 4, false) + 5);
    BOOST_CHECK_LE(
            iterations<aggregation>(p, 4, false, true),
            iterations<aggregation>(p, 4, false) + 10);
}

#ifndef AMGCL_NO_BOOST
BOOST_AUTO_TEST_CASE(test_parameters)
{
    boost::property_tree::ptree p;
    BOOST_CHECK(!aggregates::params(p).parallel);
    BOOST_CHECK(!aggregates::params(p).mis2);
    BOOST_CHECK(!aggregates::params().mis2);

    p.put("parallel", true);
    BOOST_CHECK(aggregates::params(p).parallel);
    BOOST_CHECK(!aggregates::params(p).mis2);

    p.put("mis2", true);
    BOOST_CHECK(aggregates::params(p).mis2);

    boost::property_tree::ptree q;
    aggregates::params(p).get(q, "");
    BOOST_CHECK(q.get<bool>("parallel"));
    BOOST_CHECK(q.get<bool>("mis2"));
}
#endif

BOOST_AUTO_TEST_SUITE_END()
