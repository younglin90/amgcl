#define BOOST_TEST_MODULE TestSkylineLU
#include <boost/test/unit_test.hpp>

#include <amgcl/adapter/zero_copy.hpp>
#include <amgcl/solver/skyline_lu.hpp>
#include <amgcl/backend/builtin.hpp>
#include <amgcl/adapter/crs_tuple.hpp>
#include <amgcl/value_type/static_matrix.hpp>
#include <amgcl/value_type/complex.hpp>
#include <amgcl/profiler.hpp>
#include "sample_problem.hpp"

namespace amgcl {
    profiler<> prof;
}

namespace {

template <class T> struct random_value {
    static T get(double d, double r) { return static_cast<T>(d + r); }
};

template <> struct random_value< std::complex<double> > {
    static std::complex<double> get(double d, double r) { return std::complex<double>(d, r); }
};

template <int B> struct random_value< amgcl::static_matrix<double, B, B> > {
    typedef amgcl::static_matrix<double, B, B> T;
    static T get(double d, double r) {
        T v;
        for(int i = 0; i < B; ++i)
            for(int j = 0; j < B; ++j)
                v(i, j) = (i == j ? d : 0) + r * (1 + i) / (B + j);
        return v;
    }
};

// Nonsymmetric matrix on an nx * ny grid with some of the connections missing,
// so that the skyline is irregular.
template <class T>
void check_skyline(int nx, int ny, double tol) {
    typedef typename amgcl::math::rhs_of<T>::type R;

    const ptrdiff_t n = nx * ny;
    std::vector<ptrdiff_t> ptr(1, 0), col;
    std::vector<T> val;

    unsigned seed = 1;
    auto rnd = [&]() {
        seed = seed * 1103515245u + 12345u;
        return ((seed >> 16) & 1023) / 1024.0;
    };

    for(ptrdiff_t k = 0; k < n; ++k) {
        const int i = k % nx, j = k / nx;
        auto add = [&](bool inside, ptrdiff_t c, double v) {
            const double r = rnd();
            if (!inside || (c != k && r < 0.3)) return;
            col.push_back(c);
            val.push_back(random_value<T>::get(v, 0.4 * (r - 0.5)));
        };
        add(j > 0,      k - nx, -1);
        add(i > 0,      k - 1,  -1);
        add(true,       k,       6);
        add(i + 1 < nx, k + 1,  -1);
        add(j + 1 < ny, k + nx, -1);
        ptr.push_back(col.size());
    }

    amgcl::backend::crs<T> A(std::tie(n, ptr, col, val));
    amgcl::solver::skyline_lu<T> solve(A);

    std::vector<R> f(n, amgcl::math::constant<R>(1)), x(n), r(n);
    solve(f, x);
    amgcl::backend::residual(f, A, x, r);

    double norm = 0;
    for(const R &v : r) norm = std::max<double>(norm, amgcl::math::norm(v));
    BOOST_CHECK_SMALL(norm, tol);
}

} // namespace

BOOST_AUTO_TEST_SUITE( test_skyline_lu )

BOOST_AUTO_TEST_CASE(skyline_lu)
{
    std::vector<ptrdiff_t> ptr;
    std::vector<ptrdiff_t> col;
    std::vector<double>    val;
    std::vector<double>    rhs;

    size_t n = sample_problem(16, val, col, ptr, rhs);

    auto A = amgcl::adapter::zero_copy(n, ptr.data(), col.data(), val.data());

    amgcl::solver::skyline_lu<double> solve(*A);

    std::vector<double> x(n);
    std::vector<double> r(n);

    solve(rhs, x);

    amgcl::backend::residual(rhs, *A, x, r);

    BOOST_CHECK_SMALL(sqrt(amgcl::backend::inner_product(r, r)), 1e-8);
}

// The factorization is blocked, so check the sizes around the block size.
BOOST_AUTO_TEST_CASE(skyline_lu_sizes)
{
    for(int n : {1, 2, 3, 5, 31, 32, 33, 63, 64, 65, 97})
        check_skyline<double>(n, 1, 1e-12);

    for(int n : {2, 7, 33, 70})
        check_skyline<double>(n, n + 3, 1e-12);
}

BOOST_AUTO_TEST_CASE(skyline_lu_value_types)
{
    check_skyline<float>(25, 30, 1e-4);
    check_skyline< std::complex<double> >(25, 30, 1e-12);
    check_skyline< amgcl::static_matrix<double, 2, 2> >(17, 19, 1e-12);
    check_skyline< amgcl::static_matrix<double, 3, 3> >(17, 19, 1e-12);
}

BOOST_AUTO_TEST_SUITE_END()

