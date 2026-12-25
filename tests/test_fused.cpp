#define BOOST_TEST_MODULE TestFused
#include <boost/test/unit_test.hpp>

#include <algorithm>
#include <cmath>
#include <complex>
#include <limits>
#include <random>
#include <string>
#include <tuple>
#include <vector>

#include <boost/property_tree/ptree.hpp>

#include <amgcl/backend/builtin.hpp>
#include <amgcl/backend/fused.hpp>
#include <amgcl/value_type/complex.hpp>
#include <amgcl/value_type/static_matrix.hpp>
#include <amgcl/adapter/crs_tuple.hpp>
#include <amgcl/amg.hpp>
#include <amgcl/coarsening/smoothed_aggregation.hpp>
#include <amgcl/relaxation/runtime.hpp>
#include <amgcl/solver/detail/inner_products.hpp>
#include <amgcl/profiler.hpp>

#include "sample_problem.hpp"

namespace amgcl { profiler<> prof; }

namespace {

typedef amgcl::static_matrix<double, 2, 2> mat2;
typedef amgcl::static_matrix<double, 2, 1> vec2;

std::mt19937 rng(42);

double rnd() { return std::uniform_real_distribution<double>(-1, 1)(rng); }

void fill(float &v)                { v = static_cast<float>(rnd()); }
void fill(double &v)               { v = rnd(); }
void fill(std::complex<double> &v) { v = std::complex<double>(rnd(), rnd()); }

template <int N, int M>
void fill(amgcl::static_matrix<double, N, M> &v) {
    for(int i = 0; i < N * M; ++i) v(i) = rnd();
}

template <class T> double magnitude(const T &a) { return std::abs(a); }

template <int N, int M>
double magnitude(const amgcl::static_matrix<double, N, M> &a) {
    double m = 0;
    for(int i = 0; i < N * M; ++i) {
        // Keeps NaNs
        if (!(std::abs(a(i)) <= m)) m = std::abs(a(i));
    }
    return m;
}

// The results are identical unless the compiler contracts multiplications and
// additions into FMA instructions. It may do so in one version of a loop and
// not in the other, which changes the rounding.
const double eps = 1e-12;

template <class T>
std::vector<T> random_vector(size_t n) {
    std::vector<T> x(n);
    for(auto &v : x) fill(v);
    return x;
}

template <class Vec>
void check_equal(const Vec &a, const Vec &b) {
    BOOST_REQUIRE_EQUAL(a.size(), b.size());

    double scale = 0;
    for(size_t i = 0; i < a.size(); ++i) scale = std::max(scale, magnitude(a[i]));

    size_t different = 0;
    for(size_t i = 0; i < a.size(); ++i)
        if (!(magnitude(a[i] - b[i]) <= eps * scale)) ++different;
    BOOST_CHECK_EQUAL(different, 0u);
}

// scale is the magnitude of the summed terms.
template <class T>
void check_product(const T &a, const T &b, double scale) {
    BOOST_CHECK_SMALL(magnitude(a - b), eps * scale);
}

template <class Matrix, class Vector>
void test_fuse(size_t n) {
    namespace backend = amgcl::backend;
    namespace fused   = amgcl::backend::fused;

    typedef typename amgcl::math::inner_product_impl<Vector>::return_type coef;

    // Tridiagonal matrix
    std::vector<ptrdiff_t> ptr(1, 0), col;
    std::vector<Matrix>    val;
    for(size_t i = 0; i < n; ++i) {
        for(size_t j = i ? i - 1 : 0; j < std::min(n, i + 2); ++j) {
            Matrix v; fill(v);
            col.push_back(j);
            val.push_back(v);
        }
        ptr.push_back(col.size());
    }
    backend::crs<Matrix> A(n, n, ptr, col, val);

    backend::numa_vector<Matrix> D(random_vector<Matrix>(n));
    backend::numa_vector<Vector> b(random_vector<Vector>(n));
    backend::numa_vector<Vector> x(random_vector<Vector>(n));
    backend::numa_vector<Vector> y(random_vector<Vector>(n)), y1(y.data(), y.data() + n);
    backend::numa_vector<Vector> z(random_vector<Vector>(n)), z1(z.data(), z.data() + n);
    backend::numa_vector<Vector> w(random_vector<Vector>(n)), w1(w.data(), w.data() + n);

    coef d[3], d1[3];

    backend::spmv(2.0, A, x, 0.5, y);
    backend::axpby(0.3, y, -0.7, z);
    backend::axpbypcz(0.1, z, 0.2, x, 0.3, w);
    backend::vmul(0.5, D, w, 1.0, z);
    d[0] = backend::inner_product(y, z);
    d[1] = backend::inner_product(z, z);
    d[2] = backend::inner_product(w, x);

    backend::fuse(
            fused::spmv(2.0, A, x, 0.5, y1),
            fused::axpby(0.3, y1, -0.7, z1),
            fused::axpbypcz(0.1, z1, 0.2, x, 0.3, w1),
            fused::vmul(0.5, D, w1, 1.0, z1),
            fused::dot(d1[0], y1, z1),
            fused::dot(d1[1], z1, z1),
            fused::dot(d1[2], w1, x));

    check_equal(y, y1);
    check_equal(z, z1);
    check_equal(w, w1);
    for(int i = 0; i < 3; ++i) check_product(d[i], d1[i], n);

    backend::residual(b, A, x, y);
    backend::axpby(0.3, y, 0.0, z);
    backend::axpbypcz(0.1, z, 0.2, x, 0.0, w);
    d[0] = backend::inner_product(y, w);

    backend::fuse(
            fused::residual(b, A, x, y1),
            fused::axpby(0.3, y1, 0.0, z1),
            fused::axpbypcz(0.1, z1, 0.2, x, 0.0, w1),
            fused::dot(d1[0], y1, w1));

    check_equal(y, y1);
    check_equal(z, z1);
    check_equal(w, w1);
    check_product(d[0], d1[0], n);
}

// User-defined inner product
struct scaled_product {
    int &calls;

    template <class V1, class V2>
    double operator()(const V1 &x, const V2 &y) const {
        ++calls;
        return 2 * amgcl::backend::inner_product(x, y);
    }
};

// Behaves as the distributed inner product over two identical processes.
struct batched_product {
    int &sums;

    template <class V1, class V2>
    double operator()(const V1 &x, const V2 &y) const {
        return 2 * amgcl::backend::inner_product(x, y);
    }

    template <class T>
    void sum(T *v, int n) const {
        ++sums;
        for(int i = 0; i < n; ++i) v[i] *= 2;
    }
};

typedef amgcl::backend::builtin<double> Backend;

struct problem {
    std::vector<ptrdiff_t> ptr, col;
    std::vector<double>    val, rhs;
    ptrdiff_t n;

    problem() { n = sample_problem(16, val, col, ptr, rhs); }
};

void ruin(amgcl::backend::numa_vector<double> &x) {
    for(size_t i = 0; i < x.size(); ++i) x[i] = std::numeric_limits<double>::quiet_NaN();
}

} // namespace

BOOST_AUTO_TEST_SUITE( test_fused )

BOOST_AUTO_TEST_CASE(same_as_separate_operations)
{
    for(size_t n : {1, 15, 511, 512, 513, 2049, 10007}) {
        test_fuse<double, double>(n);
        test_fuse<std::complex<double>, std::complex<double>>(n);
        test_fuse<mat2, vec2>(n);
    }
}

BOOST_AUTO_TEST_CASE(single_precision_products)
{
    for(size_t n : {1, 17, 5000}) {
        amgcl::backend::numa_vector<float> x(random_vector<float>(n));
        amgcl::backend::numa_vector<float> y(random_vector<float>(n));

        float xy, xx;
        amgcl::backend::fuse(
                amgcl::backend::fused::dot(xy, x, y),
                amgcl::backend::fused::dot(xx, x, x));

        BOOST_CHECK_SMALL(static_cast<double>(xy - amgcl::backend::inner_product(x, y)), 1e-6 * n);
        BOOST_CHECK_SMALL(static_cast<double>(xx - amgcl::backend::inner_product(x, x)), 1e-6 * n);
    }
}

BOOST_AUTO_TEST_CASE(inner_product_functors)
{
    namespace backend = amgcl::backend;
    namespace fused   = amgcl::backend::fused;

    const size_t n = 3000;
    backend::numa_vector<double> x(random_vector<double>(n));
    backend::numa_vector<double> y(random_vector<double>(n)), z(y.data(), y.data() + n);

    amgcl::backend::axpby(0.5, x, 1.0, z);
    const double yy = 2 * amgcl::backend::inner_product(z, z);
    const double xy = 2 * amgcl::backend::inner_product(x, z);

    int calls = 0;
    double d[2];

    backend::numa_vector<double> y1(y.data(), y.data() + n);
    amgcl::solver::detail::fuse<double>(scaled_product{calls},
            fused::axpby(0.5, x, 1.0, y1),
            fused::dot(d[0], y1, y1),
            fused::dot(d[1], x, y1));

    check_equal(z, y1);
    check_product(d[0], yy, n);
    check_product(d[1], xy, n);
    BOOST_CHECK_EQUAL(calls, 2);

    calls = 0;
    amgcl::backend::copy(y, y1);
    amgcl::solver::detail::fuse<double>(batched_product{calls},
            fused::axpby(0.5, x, 1.0, y1),
            fused::dot(d[0], y1, y1),
            fused::dot(d[1], x, y1));

    check_equal(z, y1);
    check_product(d[0], yy, n);
    check_product(d[1], xy, n);
    BOOST_CHECK_EQUAL(calls, 1);
}

// Pre-relaxation should ignore the input when the initial guess is zero.
BOOST_AUTO_TEST_CASE(relaxation_with_zero_guess)
{
    typedef amgcl::runtime::relaxation::wrapper<Backend> Relaxation;

    problem p;
    amgcl::backend::crs<double> A(std::tie(p.n, p.ptr, p.col, p.val));
    amgcl::backend::numa_vector<double> f(p.rhs), x(p.n), y(p.n), t(p.n);

    for(std::string type : {
            "gauss_seidel", "ilu0", "iluk", "ilup", "ilut", "damped_jacobi",
            "spai0", "spai1", "chebyshev"})
    {
        for(bool scale : {false, true}) {
            if (scale && type != "chebyshev") continue;

            BOOST_TEST_MESSAGE(type);

            boost::property_tree::ptree prm;
            prm.put("type", type);
            if (scale) prm.put("scale", true);

            Relaxation R(A, prm);

            amgcl::backend::clear(x);
            R.apply_pre(A, f, x, t);

            ruin(y);
            ruin(t);
            amgcl::relaxation::detail::apply_pre_zero(R, A, f, y, t);

            check_equal(x, y);
        }
    }
}

BOOST_AUTO_TEST_CASE(cycle_with_zero_guess)
{
    typedef amgcl::amg<
        Backend,
        amgcl::coarsening::smoothed_aggregation,
        amgcl::runtime::relaxation::wrapper
        > AMG;

    problem p;
    auto A = std::tie(p.n, p.ptr, p.col, p.val);
    amgcl::backend::numa_vector<double> f(p.rhs), x(p.n), y(p.n);

    // npre, npost, ncycle, pre_cycles, direct_coarse
    const int options[][5] = {
        {1, 1, 1, 1, 1},
        {0, 2, 1, 1, 1},
        {2, 1, 1, 1, 1},
        {1, 1, 2, 1, 1},
        {1, 1, 1, 2, 1},
        {1, 1, 1, 1, 0},
        {0, 1, 2, 2, 0}
    };

    for(const auto &o : options) {
        AMG::params prm;
        prm.npre          = o[0];
        prm.npost         = o[1];
        prm.ncycle        = o[2];
        prm.pre_cycles    = o[3];
        prm.direct_coarse = o[4];
        prm.coarse_enough = 100;

        AMG P(A, prm);

        amgcl::backend::clear(x);
        for(int i = 0; i < o[3]; ++i) P.cycle(f, x);

        ruin(y);
        P.apply(f, y);

        check_equal(x, y);
    }
}

BOOST_AUTO_TEST_SUITE_END()
