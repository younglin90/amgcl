#define BOOST_TEST_MODULE TestNumaVector
#include <boost/test/unit_test.hpp>

#include <memory>
#include <type_traits>
#include <utility>
#include <vector>

#include <amgcl/backend/builtin.hpp>
#include <amgcl/value_type/static_matrix.hpp>
#include <amgcl/profiler.hpp>

namespace amgcl { profiler<> prof; }

typedef amgcl::backend::numa_vector<double> vector;

// Containers copy the elements when those may throw during a move.
static_assert(std::is_nothrow_move_constructible<vector>::value, "");
static_assert(std::is_nothrow_move_assignable<vector>::value, "");

static vector sequence(size_t n, double start) {
    vector v(n, false);
    for(size_t i = 0; i < n; ++i) v[i] = start + i;
    return v;
}

static bool equal(const vector &v, size_t n, double start) {
    if (v.size() != n) return false;
    for(size_t i = 0; i < n; ++i) if (v[i] != start + i) return false;
    return true;
}

BOOST_AUTO_TEST_SUITE( test_numa_vector )

BOOST_AUTO_TEST_CASE(copy_construction)
{
    auto a = std::make_shared<vector>(sequence(1000, 1));
    vector b(*a);
    const vector c = *a;

    BOOST_REQUIRE(b.data() != a->data());
    BOOST_REQUIRE(c.data() != a->data());

    // The copies are independent, and outlive the original.
    (*a)[0] = 42;
    a.reset();
    BOOST_CHECK(equal(b, 1000, 1));
    BOOST_CHECK(equal(c, 1000, 1));
}

BOOST_AUTO_TEST_CASE(copy_assignment)
{
    const vector a = sequence(1000, 1);

    vector same = sequence(1000, 5), other = sequence(10, 5), empty;
    const double *p = same.data();

    same = a;
    other = a;
    empty = a;

    BOOST_REQUIRE(same.data() != a.data());
    BOOST_REQUIRE(other.data() != a.data());
    BOOST_REQUIRE(empty.data() != a.data());

    // No need to allocate here.
    BOOST_CHECK(same.data() == p);

    BOOST_CHECK(equal(same,  1000, 1));
    BOOST_CHECK(equal(other, 1000, 1));
    BOOST_CHECK(equal(empty, 1000, 1));

    const vector &alias = same;
    same = alias;
    BOOST_CHECK(equal(same, 1000, 1));

    same = vector();
    BOOST_CHECK_EQUAL(same.size(), 0);
}

BOOST_AUTO_TEST_CASE(move)
{
    vector a = sequence(1000, 1);
    const double *p = a.data();

    vector b(std::move(a));
    BOOST_REQUIRE(b.data() == p);
    BOOST_CHECK(equal(b, 1000, 1));
    BOOST_CHECK_EQUAL(a.size(), 0);

    vector c = sequence(10, 5);
    c = std::move(b);
    BOOST_REQUIRE(c.data() == p);
    BOOST_CHECK(equal(c, 1000, 1));
    BOOST_CHECK_EQUAL(b.size(), 0);

    // May be used again.
    a = c;
    b.resize(5);
    BOOST_CHECK(equal(a, 1000, 1));
    BOOST_CHECK_EQUAL(b.size(), 5);
}

BOOST_AUTO_TEST_CASE(empty)
{
    vector a, b(a), c(0);
    b = c;
    c = std::move(a);
    BOOST_CHECK_EQUAL(b.size(), 0);
    BOOST_CHECK_EQUAL(c.size(), 0);
}

BOOST_AUTO_TEST_CASE(in_containers)
{
    std::vector<vector> v;
    for(int i = 0; i < 20; ++i) v.push_back(sequence(10, i));

    std::vector<vector> w(v);
    v.erase(v.begin());
    for(int i = 0; i < 19; ++i) BOOST_CHECK(equal(v[i], 10, i + 1));
    for(int i = 0; i < 20; ++i) BOOST_CHECK(equal(w[i], 10, i));
}

BOOST_AUTO_TEST_CASE(block_values)
{
    typedef amgcl::static_matrix<double, 2, 2> block;
    amgcl::backend::numa_vector<block> a(3), b(1);
    a[2](1, 0) = 7;
    b = a;
    amgcl::backend::numa_vector<block> c(b);
    BOOST_CHECK_EQUAL(b[2](1, 0), 7);
    BOOST_CHECK_EQUAL(c[2](1, 0), 7);
}

BOOST_AUTO_TEST_SUITE_END()
