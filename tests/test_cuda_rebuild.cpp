// ILU(0) that reuses the results of the analysis when the hierarchy is rebuilt.
// Compiled as .cu file, see CMakeLists.txt.

#define BOOST_TEST_MODULE TestCudaRebuild
#include <boost/test/unit_test.hpp>

#include "gpu_problem.hpp"
#include "gpu_counters.hpp"

#include <amgcl/backend/device_setup.hpp>
#include <amgcl/relaxation/runtime.hpp>

namespace {

using namespace amgcl;

// The values are different on each step.
problem<1> system(int step) {
    problem<1> p(16);
    for(size_t i = 0; i < p.size(); ++i)
        for(ptrdiff_t j = p.ptr[i]; j < p.ptr[i+1]; ++j) {
            const ptrdiff_t c = p.col[j] - static_cast<ptrdiff_t>(i);
            // Keeps the sum of the row close to zero
            if (c == 0)  p.val[j] *= 1 + step / 6.0 + 0.001 * step * (i % 3);
            if (c == -1) p.val[j] *= 1 + step;
        }
    return p;
}

template <class S>
void configure(S &prm, bool reuse, int damping_iters) {
    prm.reuse_analysis = reuse;
    prm.damping_iters  = damping_iters;
}

void configure(boost::property_tree::ptree &prm, bool reuse, int damping_iters) {
    prm.put("type", "ilu0");
    prm.put("reuse_analysis", reuse);
    prm.put("damping_iters", damping_iters);
}

template <class Solver>
void run(int damping_iters = 0) {
    handle_holder h;
    const GPU_BACKEND<double>::params bprm(h.h);

    typename Solver::params prm;
    prm.solver.tol = 1e-8;
    prm.precond.coarse_enough = 100;
    prm.precond.allow_rebuild = true;

    const problem<1> p0 = system(0);

    configure(prm.precond.relax, false, damping_iters);
    Solver plain(p0.matrix(), prm, bprm);

    configure(prm.precond.relax, true, damping_iters);
    Solver reuse(p0.matrix(), prm, bprm);

    for(int step = 1; step < 4; ++step) {
        const problem<1> p = system(step);
        auto A = p.matrix();

        gpu_counters::reset();
        plain.precond().rebuild(A, bprm);
        const long before = gpu_counters::now().analyses;

        gpu_counters::reset();
        reuse.precond().rebuild(A, bprm);
        const long after = gpu_counters::now().analyses;

        if (gpu_counters::enabled) {
            BOOST_TEST_MESSAGE("analyses per rebuild: " << before << " / " << after);
            BOOST_CHECK_GT(before, 0);
#if CUDART_VERSION >= 12010
            BOOST_CHECK_EQUAL(after, 0);
#endif
        }

        // The factors are the same, so are the iterations.
        dvec f(p.rhs.begin(), p.rhs.end()), x(p.size(), 0), y(p.size(), 0);
        auto G = GPU_BACKEND<double>::copy_matrix(
                std::make_shared<backend::builtin<double>::matrix>(A), bprm);
        const size_t n = std::get<0>(plain(*G, f, x));
        const size_t m = std::get<0>(reuse(*G, f, y));
        BOOST_TEST_MESSAGE("iterations: " << n << " / " << m);
        BOOST_CHECK_EQUAL(n, m);

        std::vector<double> u(p.size()), v(p.size());
        backend::copy(x, u);
        backend::copy(y, v);
        BOOST_CHECK_SMALL(p.error(v), 1e-7);

        double diff = 0, norm = 0;
        for(size_t i = 0; i < u.size(); ++i) {
            diff = std::max(diff, std::abs(u[i] - v[i]));
            norm = std::max(norm, std::abs(u[i]));
        }
        BOOST_CHECK_SMALL(diff / norm, 1e-10);
    }
}

template <class P, template <class> class Relax>
using bicgstab_solver = make_solver<
    amg<P, coarsening::smoothed_aggregation, Relax>,
    solver::bicgstab<GPU_BACKEND<double>>
    >;

} // namespace

BOOST_AUTO_TEST_SUITE( test_cuda_rebuild )

BOOST_AUTO_TEST_CASE(same_pattern)
{
    typedef GPU_BACKEND<double> D;
    typedef GPU_BACKEND<float>  F;

    run<bicgstab_solver<D, relaxation::ilu0>>();
    run<bicgstab_solver<D, relaxation::ilu0>>(10);
    run<bicgstab_solver<F, relaxation::ilu0>>();
    run<bicgstab_solver<backend::device_setup<D>, relaxation::ilu0>>();
    run<bicgstab_solver<D, runtime::relaxation::wrapper>>();
}

BOOST_AUTO_TEST_CASE(another_pattern)
{
    typedef GPU_BACKEND<double> D;
    typedef relaxation::ilu0<D> ilu0;

    handle_holder h;
    const D::params bprm(h.h);

    problem<1> p(8), q(8), r(9);

    // Move one of the nonzeros
    for(ptrdiff_t j = q.ptr[100]; j < q.ptr[101]; ++j)
        if (j + 1 == q.ptr[101]) q.col[j] += 1;

    backend::builtin<double>::matrix P(p.matrix()), Q(q.matrix()), R(r.matrix());
    backend::sort_rows(P);
    backend::sort_rows(Q);
    backend::sort_rows(R);

    ilu0::params prm;
    ilu0 plain(P, prm, bprm);
    BOOST_CHECK(!plain.update(P, bprm));

    prm.reuse_analysis = true;
    ilu0 reuse(P, prm, bprm);
#if CUDART_VERSION >= 12010
    BOOST_CHECK(reuse.update(P, bprm));
#endif
    BOOST_CHECK(!reuse.update(Q, bprm));
    BOOST_CHECK(!reuse.update(R, bprm));
}

BOOST_AUTO_TEST_SUITE_END()
