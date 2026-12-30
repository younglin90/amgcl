#define BOOST_TEST_MODULE TestStepSchedule
#include <boost/test/unit_test.hpp>

#include <algorithm>
#include <complex>
#include <cstddef>
#include <memory>
#include <random>
#include <tuple>
#include <vector>

#ifdef _OPENMP
#  include <omp.h>
#endif

#include <amgcl/backend/builtin.hpp>
#include <amgcl/adapter/crs_tuple.hpp>
#include <amgcl/relaxation/ilu0.hpp>
#include <amgcl/relaxation/iluk.hpp>
#include <amgcl/relaxation/detail/step_schedule.hpp>
#include <amgcl/value_type/complex.hpp>
#include <amgcl/value_type/static_matrix.hpp>

namespace detail = amgcl::relaxation::detail;

namespace {

struct threads {
#ifdef _OPENMP
    int previous;
    explicit threads(int n) : previous(omp_get_max_threads()) { omp_set_num_threads(n); }
    ~threads() { omp_set_num_threads(previous); }
#else
    explicit threads(int) {}
#endif
};

typedef amgcl::static_matrix<double, 2, 2> block;

template <class T> struct make_value {
    static T get(double v) { return static_cast<T>(v); }
};

template <class T> struct make_value< std::complex<T> > {
    static std::complex<T> get(double v) { return std::complex<T>(v, 0.5 * v); }
};

template <> struct make_value<block> {
    static block get(double v) {
        block b;
        for(int i = 0; i < 4; ++i) b(i) = v / (i + 1);
        return b;
    }
};

// Each row depends on several of the previous ones, at most band rows away.
// The upper triangle is the mirror image of the lower one.
template <class V>
std::shared_ptr< amgcl::backend::crs<V> >
triangle(ptrdiff_t n, ptrdiff_t band, int width, bool lower) {
    std::mt19937 rng(n + band + width);
    std::vector< std::vector<ptrdiff_t> > rows(n);
    for(ptrdiff_t k = 0; k < n; ++k) {
        std::vector<ptrdiff_t> &r = rows[lower ? k : n - 1 - k];
        for(int j = 0; j < width; ++j) {
            const ptrdiff_t c = k - 1 - static_cast<ptrdiff_t>(rng() % band);
            if (c >= 0) r.push_back(lower ? c : n - 1 - c);
        }
        std::sort(r.begin(), r.end());
        r.erase(std::unique(r.begin(), r.end()), r.end());
    }

    std::vector<ptrdiff_t> ptr(1, 0), col;
    std::vector<V> val;
    for(const auto &r : rows) {
        for(ptrdiff_t c : r) {
            col.push_back(c);
            val.push_back(make_value<V>::get(1e-3 * (rng() % 100) - 0.05));
        }
        ptr.push_back(col.size());
    }
    return std::make_shared< amgcl::backend::crs<V> >(n, n, ptr, col, val);
}

struct pattern { ptrdiff_t n, band; int width; };

const pattern patterns[] = {
    {   0,     1,  0},
    {   1,     1,  1},
    {5000,     1,  0}, // no dependencies
    {2000,     1,  1}, // a single chain
    {5000,    20,  3},
    {5000,  1000,  4},
    {5000,  5000, 12},
    { 300,   300, 90}
};

const int thread_counts[] = {1, 2, 3, 4, 7};

template <class Index>
void test_schedule(bool lower) {
    for(const pattern &p : patterns) {
        auto A = triangle<double>(p.n, p.band, p.width, lower);

        for(int nt : thread_counts) {
            const detail::step_schedule<Index> steps(*A, lower, nt);

            BOOST_REQUIRE_EQUAL(steps.tasks(), nt);

            // Each of the rows should be there once, and only depend on the
            // previous steps or on the preceding rows of the same task.
            std::vector<ptrdiff_t> step(p.n, -1), task(p.n, -1);
            ptrdiff_t rows = 0, wrong = 0;
            for(ptrdiff_t s = 0; s < steps.size(); ++s) {
                for(int t = 0; t < nt; ++t) {
                    for(ptrdiff_t k = steps.begin(s, t); k < steps.end(s, t); ++k, ++rows) {
                        const ptrdiff_t i = steps[k];
                        if (step[i] >= 0) ++wrong;
                        for(ptrdiff_t j = A->ptr[i]; j < A->ptr[i+1]; ++j) {
                            const ptrdiff_t c = A->col[j];
                            if (step[c] < 0 || (step[c] == s && task[c] != t)) ++wrong;
                        }
                        step[i] = s;
                        task[i] = t;
                    }
                }
            }
            BOOST_CHECK_EQUAL(rows, p.n);
            BOOST_CHECK_EQUAL(wrong, 0);
        }
    }
}

template <class V, class Index, bool lower>
void test_solver() {
    typedef typename amgcl::math::rhs_of<V>::type rhs;

    for(const pattern &p : patterns) {
        auto A = triangle<V>(p.n, p.band, p.width, lower);

        amgcl::backend::numa_vector<V>   D(p.n);
        amgcl::backend::numa_vector<rhs> f(p.n), x(p.n);
        for(ptrdiff_t i = 0; i < p.n; ++i) {
            D[i] = make_value<V>::get(1.0 / (1 + i % 5));
            f[i] = x[i] = amgcl::math::constant<rhs>(1 + 0.1 * (i % 11));
        }

        for(ptrdiff_t k = 0; k < p.n; ++k) {
            const ptrdiff_t i = lower ? k : p.n - 1 - k;
            rhs s = amgcl::math::zero<rhs>();
            for(ptrdiff_t j = A->ptr[i]; j < A->ptr[i+1]; ++j) s += A->val[j] * x[A->col[j]];
            if (lower) x[i] -= s; else x[i] = D[i] * (x[i] - s);
        }

        for(int nt : thread_counts) {
            threads setup(nt);
            const detail::step_schedule<Index> steps(*A, lower, nt);
            const detail::step_solver<V, Index, lower> S(steps, *A, D);

            // The size of the team may change after the setup.
            for(int mt : {nt, 2, 5}) {
                threads solution(mt);
                amgcl::backend::numa_vector<rhs> y(p.n);
                amgcl::backend::copy(f, y);
                S.solve(y);

                double diff = 0;
                for(ptrdiff_t i = 0; i < p.n; ++i)
                    diff = std::max<double>(diff, amgcl::math::norm(x[i] - y[i]));
                BOOST_CHECK_SMALL(diff, 1e-12);
            }
        }
    }
}

// The option should not change the relaxation.
template <template <class> class Relaxation>
void test_relaxation() {
    typedef amgcl::backend::builtin<double> Backend;
    typedef Relaxation<Backend> relax;

    // Symmetric pattern without blocks of rows
    const ptrdiff_t n = 20000;
    auto L = triangle<double>(n, 3000, 9, true);
    auto U = amgcl::backend::transpose(*L);

    std::vector<ptrdiff_t> ptr(1, 0), col;
    std::vector<double>    val;
    for(ptrdiff_t i = 0; i < n; ++i) {
        for(ptrdiff_t j = L->ptr[i]; j < L->ptr[i+1]; ++j) { col.push_back(L->col[j]); val.push_back(L->val[j]); }
        col.push_back(i); val.push_back(3);
        for(ptrdiff_t j = U->ptr[i]; j < U->ptr[i+1]; ++j) { col.push_back(U->col[j]); val.push_back(U->val[j]); }
        ptr.push_back(col.size());
    }
    Backend::matrix A(std::tie(n, ptr, col, val));

    for(int nt : {1, 2, 4}) {
        threads scope(nt);

        typename relax::params p, q;
        q.solve.balanced = true;

        relax a(A, p, Backend::params()), b(A, q, Backend::params());

        Backend::vector f(n), x(n), y(n), t(n);
        for(ptrdiff_t i = 0; i < n; ++i) f[i] = 1 + i % 3;

        a.apply_pre(A, f, x, t);
        b.apply_pre(A, f, y, t);

        double diff = 0;
        for(ptrdiff_t i = 0; i < n; ++i) diff = std::max(diff, std::abs(x[i] - y[i]));
        BOOST_CHECK_SMALL(diff, 1e-13);
        BOOST_CHECK(b.bytes() > 0);
    }
}

} // namespace

BOOST_AUTO_TEST_SUITE( test_step_schedule )

BOOST_AUTO_TEST_CASE(schedule)
{
    test_schedule<int>(true);
    test_schedule<int>(false);
    test_schedule<ptrdiff_t>(true);
}

BOOST_AUTO_TEST_CASE(solver)
{
    test_solver<double, int, true >();
    test_solver<double, int, false>();
    test_solver<std::complex<double>, int, false>();
    test_solver<block, ptrdiff_t, true >();
    test_solver<block, int, false>();
}

BOOST_AUTO_TEST_CASE(relaxation)
{
    test_relaxation<amgcl::relaxation::ilu0>();
    test_relaxation<amgcl::relaxation::iluk>();
}

BOOST_AUTO_TEST_SUITE_END()
