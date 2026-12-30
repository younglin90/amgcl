// Asynchronous kernels, cached scratch space, and batched projections.
// Compiled as .cu or .hip file with and without AMGCL_GPU_ASYNC_OPS.

#define BOOST_TEST_MODULE TestGPUAsync
#include <boost/test/unit_test.hpp>

#include "gpu_problem.hpp"
#include "gpu_counters.hpp"

#include <amgcl/solver/gmres.hpp>

namespace {

using namespace amgcl;


template <class S>
auto enable_cgs2(S &prm, int) -> decltype(prm.cgs2, void()) { prm.cgs2 = true; }
template <class S>
void enable_cgs2(S&, long) {}

template <class B> using cg       = solver::cg<B>;
template <class B> using bicgstab = solver::bicgstab<B>;
template <class B> using gmres    = solver::gmres<B>;

template <template <class> class Solver>
void run(const char *name, const problem<1> &p) {
    typedef GPU_BACKEND<double> G;
    typedef backend::builtin<double> H;
    typedef make_solver<amg<G, coarsening::smoothed_aggregation, relaxation::spai0>, Solver<G>> GS;
    typedef make_solver<amg<H, coarsening::smoothed_aggregation, relaxation::spai0>, Solver<H>> HS;

    auto A = p.matrix();
    const size_t n = p.size();

    handle_holder h;
    typename GS::params gprm;
    typename HS::params hprm;
    gprm.solver.tol = hprm.solver.tol = 1e-8;
    gprm.precond.coarse_enough = hprm.precond.coarse_enough = 100;
    enable_cgs2(gprm.solver, 0);
    enable_cgs2(hprm.solver, 0);

    GS gs(A, gprm, G::params(h.h));
    HS hs(A, hprm);

    std::vector<double> y(n, 0.0);
    const size_t ref = std::get<0>(hs(p.rhs, y));

    dvec f(p.rhs.begin(), p.rhs.end());

    // The first solution fills the pool and sets up the vendor routines.
    for(int step = 0; step < 2; ++step) {
        dvec x(n, 0);

        gpu_counters::reset();
        const size_t iters = std::get<0>(gs(f, x));
        const gpu_counters c = gpu_counters::now();

        backend::copy(x, y);
        close(iters, ref);
        BOOST_CHECK_SMALL(p.error(y), 1e-7);

        if (!step || !gpu_counters::enabled) continue;

        BOOST_TEST_MESSAGE(name << ", " << iters << " iterations: " << c);

#ifdef AMGCL_GPU_ASYNC_ENABLED
        // The host only waits for the transfers. Thrust may do that twice, for
        // the kernel that prepares the result and for the copy of the result.
        BOOST_CHECK_EQUAL(c.allocs, 0);
        BOOST_CHECK_LE(c.syncs, 2 * c.downloads + c.uploads);
#endif
    }
}

} // namespace

BOOST_AUTO_TEST_SUITE( test_gpu_async )

BOOST_AUTO_TEST_CASE(solvers)
{
    problem<1> p(16);
    run<cg>("cg", p);
    run<bicgstab>("bicgstab", p);
    run<gmres>("gmres", p);
}

// More vectors than fit into a single kernel, and all of the special cases.
BOOST_AUTO_TEST_CASE(combinations)
{
    const size_t n = 1000;

    for(size_t m : {1, 2, 7, 8, 9, 20}) {
        std::vector<std::shared_ptr<dvec>> gv(m);
        std::vector<std::shared_ptr<std::vector<double>>> hv(m);
        std::vector<double> c(m);

        for(size_t k = 0; k < m; ++k) {
            hv[k] = std::make_shared<std::vector<double>>(n);
            for(size_t i = 0; i < n; ++i) (*hv[k])[i] = std::sin(0.1 * i + k);
            gv[k] = std::make_shared<dvec>(hv[k]->begin(), hv[k]->end());
            c[k] = 1.0 / (k + 1);
        }

        for(double alpha : {0.0, 1.0, -0.5}) {
            std::vector<double> hy(n, 1.0), y(n);
            dvec gy(n, alpha == 0 ? std::numeric_limits<double>::quiet_NaN() : 1.0);

            backend::lin_comb(m, c, hv, alpha, hy);
            backend::lin_comb(m, c, gv, alpha, gy);
            backend::copy(gy, y);

            double err = 0;
            for(size_t i = 0; i < n; ++i) err = std::max(err, std::abs(y[i] - hy[i]));
            BOOST_CHECK_SMALL(err, 1e-13);

            for(bool norm : {false, true}) {
                std::vector<double> hc(m + 1, 42), gc(m + 1, 42);
                backend::project(hy, m, hv, hc.data(), norm);
                backend::project(gy, m, gv, gc.data(), norm);
                for(size_t k = 0; k <= m; ++k) BOOST_CHECK_SMALL(hc[k] - gc[k], 1e-10);
            }
        }
    }
}

BOOST_AUTO_TEST_SUITE_END()
