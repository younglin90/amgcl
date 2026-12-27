#define BOOST_TEST_MODULE TestRebuild
#include <boost/test/unit_test.hpp>

#include <vector>
#include <tuple>

#include <amgcl/backend/builtin.hpp>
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
    BOOST_CHECK_SMALL(diff / norm, 1e-12);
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

BOOST_AUTO_TEST_SUITE_END()
