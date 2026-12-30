#define BOOST_TEST_MODULE TestSplitUnknowns
#include <boost/test/unit_test.hpp>

// Both ways to split the vectors of a coupled system into the flow and the
// pressure unknowns should do the same.
#include <cmath>
#include <complex>
#include <vector>

#include <amgcl/backend/builtin.hpp>
#include <amgcl/detail/split_unknowns.hpp>
#include <amgcl/util.hpp>
#include <amgcl/value_type/complex.hpp>
#include <amgcl/value_type/static_matrix.hpp>

template <class Splitter, class T>
void check(const std::vector<char> &pmask) {
    typedef typename Splitter::vector     vector;
    typedef typename Splitter::value_type value_type;

    const size_t n = pmask.size();
    size_t np = 0;
    for(char p : pmask) if (p) ++np;

    const Splitter S(pmask, n, typename Splitter::backend_params());

    std::vector<T> x(n);
    for(size_t i = 0; i < n; ++i) x[i] = static_cast<T>(std::sin(1.0 + i));

    vector u(n - np), p(np);
    S.split(x, u, p);

    for(size_t i = 0, iu = 0, ip = 0; i < n; ++i)
        BOOST_CHECK_EQUAL(pmask[i] ? p[ip++] : u[iu++], static_cast<value_type>(x[i]));

    for(int alpha : {1, -1}) {
        std::vector<T> y(n, static_cast<T>(42));
        S.merge(u, alpha, p, y);
        for(size_t i = 0; i < n; ++i)
            BOOST_CHECK_EQUAL(y[i], static_cast<T>(static_cast<value_type>(x[i]) * static_cast<value_type>(pmask[i] ? alpha : 1)));
    }

    BOOST_CHECK_GT(S.bytes(), 0);
}

template <class V, class T>
void check_all() {
    typedef amgcl::backend::builtin<V> Backend;

    std::vector<char> blocks(500, 0), cells(500, 0), mixed(500, 0);
    for(size_t i = 0; i < 500; ++i) {
        blocks[i] = i >= 400;
        cells[i]  = i % 4 == 0;
        mixed[i]  = std::sin(12.0 * i) > 0;
    }

    for(const auto &m : {blocks, cells, mixed, std::vector<char>(500, 0), std::vector<char>(500, 1)}) {
        check<amgcl::detail::split_with_matrices<Backend>, T>(m);
        check<amgcl::detail::split_with_indices<Backend>, T>(m);
    }
}

BOOST_AUTO_TEST_SUITE( test_split_unknowns )

BOOST_AUTO_TEST_CASE(values)
{
    check_all<double, double>();
    check_all<float, double>();
    check_all<std::complex<double>, std::complex<double>>();
}

// The complete vector may consist of blocks.
BOOST_AUTO_TEST_CASE(block_vector)
{
    typedef amgcl::backend::builtin<double> Backend;
    typedef amgcl::static_matrix<double, 3, 1> rhs_type;

    std::vector<char> pmask(300, 0);
    for(size_t i = 0; i < 300; i += 3) pmask[i] = 1;

    std::vector<rhs_type> x(100), y(100);
    for(int i = 0; i < 100; ++i)
        for(int k = 0; k < 3; ++k) x[i](k) = 3 * i + k;

    const amgcl::detail::split_unknowns<Backend>::type S(pmask, 300, Backend::params());
    Backend::vector u(200), p(100);
    S.split(x, u, p);
    for(int i = 0; i < 100; ++i) {
        BOOST_CHECK_EQUAL(p[i], 3 * i);
        BOOST_CHECK_EQUAL(u[2 * i], 3 * i + 1);
        BOOST_CHECK_EQUAL(u[2 * i + 1], 3 * i + 2);
    }

    S.merge(u, 1.0, p, y);
    for(int i = 0; i < 100; ++i)
        for(int k = 0; k < 3; ++k) BOOST_CHECK_EQUAL(y[i](k), x[i](k));
}

BOOST_AUTO_TEST_SUITE_END()
