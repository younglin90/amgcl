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

    matrix get() const {
        matrix A(std::tie(n, ptr, col, val));
        amgcl::backend::sort_rows(A);
        return A;
    }
};

aggregates get_aggregates(const matrix &A, int nt, bool parallel, unsigned block_size = 1) {
    threads scope(nt);
    aggregates::params prm;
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

template <template <class> class Coarsening>
size_t iterations(const problem &p, int nt, bool parallel) {
    threads scope(nt);

    typedef amgcl::make_solver<
        amgcl::amg<Backend, Coarsening, amgcl::relaxation::ilu0>,
        amgcl::solver::bicgstab<Backend>
        > Solver;

    typename Solver::params prm;
    prm.precond.coarsening.aggr.parallel = parallel;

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

    for(const problem &p : problems) {
        const matrix A = p.get();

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
    // Two decoupled copies of the problem.
    const problem p(36, 0);
    problem q(p);
    q.n = 2 * p.n;
    q.ptr.assign(1, 0);
    q.col.clear();
    q.val.clear();
    for(ptrdiff_t i = 0; i < p.n; ++i) {
        for(int k = 0; k < 2; ++k) {
            for(ptrdiff_t j = p.ptr[i]; j < p.ptr[i+1]; ++j) {
                q.col.push_back(2 * p.col[j] + k);
                q.val.push_back(p.val[j]);
            }
            q.ptr.push_back(q.col.size());
        }
    }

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

        // This one does not converge at high Peclet numbers in either case.
        if (peclet > 1) continue;
        BOOST_CHECK_LE(
                iterations<amgcl::coarsening::smoothed_aggr_emin>(p, 4, true),
                iterations<amgcl::coarsening::smoothed_aggr_emin>(p, 4, false) + 3);
    }
}

#ifndef AMGCL_NO_BOOST
BOOST_AUTO_TEST_CASE(test_parameters)
{
    boost::property_tree::ptree p;
    BOOST_CHECK(!aggregates::params(p).parallel);

    p.put("parallel", true);
    BOOST_CHECK(aggregates::params(p).parallel);

    boost::property_tree::ptree q;
    aggregates::params(p).get(q, "");
    BOOST_CHECK(q.get<bool>("parallel"));
}
#endif

BOOST_AUTO_TEST_SUITE_END()
