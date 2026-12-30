#define BOOST_TEST_MODULE TestRebuild
#include <boost/test/unit_test.hpp>

#include <limits>
#include <random>
#include <vector>
#include <tuple>

#include <amgcl/backend/builtin.hpp>
#include <amgcl/backend/builtin_sell.hpp>
#include <amgcl/detail/spgemm.hpp>
#include <amgcl/detail/spgemm_replay.hpp>
#include <amgcl/value_type/static_matrix.hpp>
#include <amgcl/adapter/crs_tuple.hpp>
#include <amgcl/amg.hpp>
#include <amgcl/coarsening/runtime.hpp>
#include <amgcl/relaxation/runtime.hpp>
#include <amgcl/profiler.hpp>

#include "sample_problem.hpp"

namespace amgcl { profiler<> prof; }

namespace {

template <class Backend>
struct problem {
    typedef typename Backend::value_type value_type;
    typedef typename amgcl::math::rhs_of<value_type>::type rhs_type;

    int n;
    std::vector<ptrdiff_t>  ptr, col;
    std::vector<value_type> val;
    std::vector<rhs_type>   rhs;

    problem(int m, double anisotropy) {
        n = sample_problem(m, val, col, ptr, rhs, anisotropy);
    }

    std::tuple<int&, std::vector<ptrdiff_t>&, std::vector<ptrdiff_t>&, std::vector<value_type>&>
    matrix() { return std::tie(n, ptr, col, val); }
};

template <class Backend>
struct hierarchy {
    typedef amgcl::amg<
        Backend,
        amgcl::runtime::coarsening::wrapper,
        amgcl::runtime::relaxation::wrapper
        > type;
};

template <class AMG, class Problem>
void check_equal(const AMG &a, const AMG &b, const Problem &p) {
    typedef typename AMG::backend_type Backend;
    typename Backend::vector f(p.rhs), x(p.n), y(p.n);

    a.apply(f, x);
    b.apply(f, y);

    double norm = 0, diff = 0;
    for(int i = 0; i < p.n; ++i) {
        norm = std::max<double>(norm, amgcl::math::norm(x[i]));
        diff = std::max<double>(diff, amgcl::math::norm(x[i] - y[i]));
    }

    BOOST_REQUIRE(norm > 0);
    const double eps = std::numeric_limits<typename amgcl::math::scalar_of<typename Backend::value_type>::type>::epsilon();
    BOOST_CHECK_SMALL(diff / norm, 1e4 * eps);
}

template <class Backend>
void test_rebuild(const char *coarsening, const char *relaxation) {
    typedef typename hierarchy<Backend>::type AMG;

    boost::property_tree::ptree prm;
    prm.put("coarsening.type", coarsening);
    prm.put("relax.type", relaxation);
    prm.put("coarse_enough", 100);
    prm.put("allow_rebuild", true);

    problem<Backend> p1(16, 1.0), p2(16, 0.9), p3(16, 1.1);

    // The first rebuild computes the full product, the following ones only
    // update the values. The results should be the same.
    AMG a(p1.matrix(), prm), b(p1.matrix(), prm);

    a.rebuild(p2.matrix());
    a.rebuild(p3.matrix());
    a.rebuild(p2.matrix());

    b.rebuild(p2.matrix());

    check_equal(a, b, p1);

    // Changed sparsity pattern of the system matrix has to be noticed, both
    // when nonzeros disappear and when they come back.
    problem<Backend> p4(p2);
    {
        size_t head = 0;
        for(int i = 0, j = 0; i < p4.n; ++i) {
            for(int e = p4.ptr[i+1]; j < e; ++j) {
                if (i % 7 == 0 && p4.col[j] == i + 1) continue;
                p4.col[head] = p4.col[j];
                p4.val[head] = p4.val[j];
                ++head;
            }
            p4.ptr[i+1] = head;
        }
        p4.col.resize(head);
        p4.val.resize(head);
    }

    AMG c(p1.matrix(), prm);
    c.rebuild(p4.matrix());
    a.rebuild(p4.matrix());
    check_equal(a, c, p1);

    a.rebuild(p2.matrix());
    check_equal(a, b, p1);

    // Go through all the ways to compute the coarse matrix with this pattern:
    // a full product, a numeric one, and one with the known positions.
    a.rebuild(p4.matrix());
    a.rebuild(p4.matrix());
    a.rebuild(p4.matrix());
    check_equal(a, c, p1);

    a.rebuild(p2.matrix());
    a.rebuild(p3.matrix());
    a.rebuild(p2.matrix());
    check_equal(a, b, p1);

    // The order of the nonzeros in the rows is not important.
    problem<Backend> p5(p2);
    for(int i = 0; i < p5.n; ++i) {
        std::reverse(p5.col.begin() + p5.ptr[i], p5.col.begin() + p5.ptr[i+1]);
        std::reverse(p5.val.begin() + p5.ptr[i], p5.val.begin() + p5.ptr[i+1]);
    }
    a.rebuild(p3.matrix());
    a.rebuild(p5.matrix());
    check_equal(a, b, p1);

    // The matrix that is used elsewhere should not change.
    {
        auto A = a.system_matrix_ptr();
        typename Backend::vector f(p1.rhs), x(p1.n), y(p1.n);
        amgcl::backend::spmv(1, *A, f, 0, x);
        a.rebuild(p3.matrix());
        BOOST_CHECK(a.system_matrix_ptr() != A);
        amgcl::backend::spmv(1, *A, f, 0, y);
        double diff = 0;
        for(int i = 0; i < p1.n; ++i) diff += amgcl::math::norm(x[i] - y[i]);
        BOOST_CHECK_EQUAL(diff, 0);
        a.rebuild(p2.matrix());
    }

    // A copy should not be affected when the original is rebuilt.
    AMG d(a);
    a.rebuild(p3.matrix());
    check_equal(d, b, p1);
}

} // namespace

BOOST_AUTO_TEST_SUITE( test_rebuild_suite )

BOOST_AUTO_TEST_CASE(scalar)
{
    typedef amgcl::backend::builtin<double> Backend;

    for(auto c : {"aggregation", "smoothed_aggregation", "smoothed_aggr_emin", "ruge_stuben", "lair", "quality_aggregation"})
        for(auto r : {"spai0", "ilu0"})
            test_rebuild<Backend>(c, r);
}

BOOST_AUTO_TEST_CASE(int32)
{
    typedef amgcl::backend::builtin<double, int, int> Backend;
    test_rebuild<Backend>("smoothed_aggregation", "spai0");
}

BOOST_AUTO_TEST_CASE(block)
{
    typedef amgcl::backend::builtin< amgcl::static_matrix<double, 2, 2> > Backend;

    for(auto c : {"aggregation", "smoothed_aggregation"})
        test_rebuild<Backend>(c, "ilu0");
}

BOOST_AUTO_TEST_CASE(sell)
{
    for(auto c : {"smoothed_aggregation", "ruge_stuben", "lair"})
        test_rebuild< amgcl::backend::builtin_sell<double> >(c, "spai0");

    test_rebuild< amgcl::backend::builtin_sell<float> >("smoothed_aggregation", "ilu0");
    test_rebuild< amgcl::backend::builtin_sell_bf16<float> >("smoothed_aggregation", "spai0");
    test_rebuild< amgcl::backend::builtin_sell< amgcl::static_matrix<double, 2, 2> > >("smoothed_aggregation", "ilu0");
}

// The values should be the same as those from spgemm_numeric(), to the last bit.
BOOST_AUTO_TEST_CASE(replay)
{
    namespace backend = amgcl::backend;
    typedef backend::crs<float> matrix;

    std::mt19937 rng(1);
    auto random_matrix = [&](int n, int m, int width) {
        std::vector<ptrdiff_t> ptr(1, 0), col;
        std::vector<float> val;
        for(int i = 0; i < n; ++i) {
            // There are empty rows as well.
            for(int j = rng() % m, w = rng() % (width + 1); w && j < m; j += 1 + rng() % (2 * m / width), --w) {
                col.push_back(j);
                val.push_back(static_cast<float>(rng() % 1000) / 999 - 0.5f);
            }
            ptr.push_back(col.size());
        }
        return std::make_shared<matrix>(n, m, ptr, col, val);
    };

    // The second product has rows with more than 256 nonzeros.
    for(int width : {4, 60}) {
        auto A = random_matrix(3000, 2000, width);
        auto B = random_matrix(2000, 1500, width);
        auto C = backend::product(*A, *B);

        ptrdiff_t widest = 0;
        for(size_t i = 0; i < C->nrows; ++i) widest = std::max(widest, C->ptr[i+1] - C->ptr[i]);
        BOOST_CHECK_EQUAL(widest > 256, width == 60);

        backend::spgemm_replay p;
        BOOST_CHECK(!p);
        BOOST_CHECK(!p.replay(*A, *B, *C));

        matrix D(*C), E(*C);
        BOOST_CHECK(!p.record(*A, *B, D, 100));
        BOOST_CHECK(!p);
        BOOST_REQUIRE(p.record(*A, *B, D, 1 << 30));
        BOOST_CHECK(p);
        BOOST_CHECK(p.bytes() > 0);

        for(int k = 0; k < 3; ++k) {
            BOOST_REQUIRE(backend::spgemm_numeric(*A, *B, E));
            BOOST_CHECK(std::equal(E.val, E.val + E.nnz, D.val));

            for(size_t j = 0; j < A->nnz; ++j) A->val[j] = 1.1f * A->val[j] + 0.01f;
            for(size_t j = 0; j < B->nnz; ++j) B->val[j] = 0.9f * B->val[j] - 0.01f;
            BOOST_REQUIRE(p.replay(*A, *B, D));
        }

        // Changes of the patterns that keep the number of nonzeros.
        {
            const ptrdiff_t c = A->col[A->nnz / 2];
            A->col[A->nnz / 2] = c ? c - 1 : 1;
            BOOST_CHECK(!p.replay(*A, *B, D));
            A->col[A->nnz / 2] = c;
        }
        {
            const ptrdiff_t c = B->col[B->nnz / 2];
            B->col[B->nnz / 2] = c ? c - 1 : 1;
            BOOST_CHECK(!p.replay(*A, *B, D));
            B->col[B->nnz / 2] = c;
        }
        BOOST_CHECK(p.replay(*A, *B, D));

        // C does not have the pattern of the product.
        matrix F(*C);
        F.col[F.nnz / 2] = F.col[F.nnz / 2] ? 0 : 1;
        BOOST_CHECK(!p.record(*A, *A, F, 1 << 30));
        BOOST_CHECK(!p.record(*A, *B, F, 1 << 30));
        BOOST_CHECK(!p);
    }
}

BOOST_AUTO_TEST_CASE(update_matrix)
{
    namespace backend = amgcl::backend;
    typedef backend::builtin_sell<double> Backend;

    problem<Backend> p1(16, 1.0), p2(16, 0.9), p3(12, 1.0);

    auto check = [](const Backend::matrix &A, problem<Backend> &p) {
        BOOST_REQUIRE_EQUAL(backend::rows(A), p.n);
        for(int i = 0; i < p.n; ++i) {
            ptrdiff_t j = p.ptr[i];
            for(auto a = backend::row_begin(A, i); a; ++a, ++j) {
                BOOST_REQUIRE_EQUAL(a.col(), p.col[j]);
                BOOST_REQUIRE_EQUAL(a.value(), p.val[j]);
            }
            BOOST_REQUIRE_EQUAL(j, p.ptr[i+1]);
        }
    };

    std::shared_ptr<Backend::matrix> A;
    backend::update_matrix<Backend>(A, p1.matrix());
    check(*A, p1);

    // In place.
    const Backend::matrix *a = A.get();
    backend::update_matrix<Backend>(A, p2.matrix());
    BOOST_CHECK_EQUAL(A.get(), a);
    check(*A, p2);

    // Someone else has a pointer.
    auto B = A;
    backend::update_matrix<Backend>(A, p1.matrix());
    BOOST_CHECK(A != B);
    check(*A, p1);
    check(*B, p2);

    // Another matrix, also as a pointer.
    backend::update_matrix<Backend>(A, p3.matrix());
    check(*A, p3);
    backend::update_matrix<Backend>(A, std::make_shared< backend::crs<double> >(p1.matrix()));
    check(*A, p1);
}

BOOST_AUTO_TEST_SUITE_END()
