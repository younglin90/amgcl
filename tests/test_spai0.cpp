#define BOOST_TEST_MODULE TestSpai0
#include <boost/test/unit_test.hpp>

#include <cmath>
#include <random>
#include <tuple>
#include <vector>

#include <boost/property_tree/ptree.hpp>

#include <amgcl/adapter/block_matrix.hpp>
#include <amgcl/adapter/crs_tuple.hpp>
#include <amgcl/amg.hpp>
#include <amgcl/backend/builtin.hpp>
#include <amgcl/coarsening/smoothed_aggregation.hpp>
#include <amgcl/make_solver.hpp>
#include <amgcl/profiler.hpp>
#include <amgcl/relaxation/runtime.hpp>
#include <amgcl/relaxation/spai0.hpp>
#include <amgcl/solver/cg.hpp>
#include <amgcl/value_type/static_matrix.hpp>

namespace amgcl { profiler<> prof; }

typedef amgcl::backend::builtin<double> Backend;
typedef amgcl::static_matrix<double, 2, 2> block;

struct problem {
    ptrdiff_t n;
    std::vector<ptrdiff_t> ptr, col;
    std::vector<double> val, rhs;

    std::tuple<
        const ptrdiff_t&,
        const std::vector<ptrdiff_t>&,
        const std::vector<ptrdiff_t>&,
        const std::vector<double>&
        >
    get() const { return std::tie(n, ptr, col, val); }
};

// Diffusion with trilinear finite elements on m^3 nodes with flat cells: the
// size of a cell in the third direction is h times that in the first two.
static problem flat_hexahedra(ptrdiff_t m, double h) {
    // The stiffness and mass matrices in one direction, inner nodes only.
    const double K[] = {-1, 2, -1}, M[] = {1.0 / 6, 4.0 / 6, 1.0 / 6};

    problem p;
    p.n = m * m * m;
    p.ptr.push_back(0);

    for(ptrdiff_t k = 0; k < m; ++k)
        for(ptrdiff_t j = 0; j < m; ++j)
            for(ptrdiff_t i = 0; i < m; ++i) {
                for(int c = 0; c < 3; ++c)
                    for(int b = 0; b < 3; ++b)
                        for(int a = 0; a < 3; ++a) {
                            ptrdiff_t x = i + a - 1, y = j + b - 1, z = k + c - 1;
                            if (x < 0 || y < 0 || z < 0 || x >= m || y >= m || z >= m) continue;
                            p.col.push_back(x + m * (y + m * z));
                            p.val.push_back(
                                    h * (K[a] * M[b] + M[a] * K[b]) * M[c] +
                                    M[a] * M[b] * K[c] / h);
                        }
                p.ptr.push_back(p.col.size());
            }

    p.rhs.assign(p.n, 1.0);
    return p;
}

// The product of the diagonal with the l1 norm of the row is limited, and the
// rows within the limit are the same as without it.
template <class value_type, class Matrix>
void check_limit(const Matrix &matrix, double limit) {
    amgcl::backend::crs<value_type> A(matrix);
    auto m0 = amgcl::relaxation::spai0_diagonal(A);
    auto m1 = amgcl::relaxation::spai0_diagonal(A, limit);

    size_t changed = 0;
    for(size_t i = 0; i < amgcl::backend::rows(A); ++i) {
        double sum = 0;
        for(auto a = amgcl::backend::row_begin(A, i); a; ++a) sum += amgcl::math::norm(a.value());

        const double a0 = amgcl::math::norm((*m0)[i]), a1 = amgcl::math::norm((*m1)[i]);
        if (a0 * sum <= limit * (1 - 1e-12)) {
            BOOST_CHECK_EQUAL(a0, a1);
        } else {
            ++changed;
            BOOST_CHECK_CLOSE(a1 * sum, limit, 1e-8);
            // Only the length of the block is changed.
            const value_type d = (a1 / a0) * (*m0)[i] - (*m1)[i];
            BOOST_CHECK_SMALL(amgcl::math::norm(d), 1e-12 * a1);
        }
    }

    BOOST_CHECK(changed > 0);
    BOOST_CHECK(changed < amgcl::backend::rows(A));
}

BOOST_AUTO_TEST_SUITE( test_spai0 )

BOOST_AUTO_TEST_CASE(limited_rows)
{
    const ptrdiff_t n = 200;
    std::mt19937 rng(1);
    std::uniform_real_distribution<double> value(-1, 1), diagonal(1, 20);
    std::uniform_int_distribution<ptrdiff_t> column(0, n - 1);

    problem p;
    p.n = n;
    p.ptr.push_back(0);
    for(ptrdiff_t i = 0; i < n; ++i) {
        std::vector<double> row(n, 0.0);
        for(int k = 0; k < 8; ++k) row[column(rng)] = value(rng);
        row[i] = diagonal(rng);
        for(ptrdiff_t j = 0; j < n; ++j) {
            if (row[j] == 0) continue;
            p.col.push_back(j);
            p.val.push_back(row[j]);
        }
        p.ptr.push_back(p.col.size());
    }

    check_limit<double>(p.get(), 1.2);
    check_limit<block>(amgcl::adapter::block_matrix<block>(p.get()), 2.0);
}

// The limit is enabled for the scalar values, and disabled for the blocks.
BOOST_AUTO_TEST_CASE(default_limit)
{
    typedef amgcl::relaxation::spai0< amgcl::backend::builtin<double> > D;
    typedef amgcl::relaxation::spai0< amgcl::backend::builtin<float>  > F;
    typedef amgcl::relaxation::spai0< amgcl::backend::builtin<block>  > B;

    BOOST_CHECK_CLOSE(D::params().l1_limit, 1.9,  1e-12);
    BOOST_CHECK_CLOSE(F::params().l1_limit, 1.9f, 1e-4f);
    BOOST_CHECK_EQUAL(B::params().l1_limit, 0);

    boost::property_tree::ptree p;
    BOOST_CHECK_CLOSE(D::params(p).l1_limit, 1.9, 1e-12);
    BOOST_CHECK_EQUAL(B::params(p).l1_limit, 0);

    p.put("l1_limit", 0);
    BOOST_CHECK_EQUAL(D::params(p).l1_limit, 0);
}

BOOST_AUTO_TEST_CASE(flat_finite_elements)
{
    typedef amgcl::make_solver<
        amgcl::amg<
            Backend,
            amgcl::coarsening::smoothed_aggregation,
            amgcl::runtime::relaxation::wrapper
            >,
        amgcl::solver::cg<Backend>
        > Solver;

    problem p = flat_hexahedra(24, 0.05);

    // Uses the default value of the limit when the argument is negative.
    auto run = [&](double limit) {
        boost::property_tree::ptree prm;
        prm.put("precond.relax.type", "spai0");
        if (limit >= 0) prm.put("precond.relax.l1_limit", limit);
        prm.put("precond.coarsening.aggr.eps_signed", 0.32);
        prm.put("solver.maxiter", 100);
        Solver solve(p.get(), prm);

        std::vector<double> x(p.n, 0.0), r(p.n);
        size_t iters = std::get<0>(solve(p.rhs, x));
        amgcl::backend::residual(p.rhs, solve.system_matrix(), x, r);
        double error = std::sqrt(amgcl::backend::inner_product(r, r) / p.n);
        BOOST_TEST_MESSAGE("l1_limit = " << limit << ": " << iters << " iterations, error " << error);
        return std::make_pair(iters, error);
    };

    auto off = run(0), on = run(1.9), def = run(-1);

    BOOST_CHECK(!(off.second < 1e-6));
    BOOST_CHECK(on.first < 40);
    BOOST_CHECK_SMALL(on.second, 1e-7);
    BOOST_CHECK_EQUAL(def.first, on.first);
    BOOST_CHECK_SMALL(def.second, 1e-7);
}

BOOST_AUTO_TEST_SUITE_END()
