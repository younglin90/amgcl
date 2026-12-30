// Tests for the CUDA and HIP backends.
// Compiled as .cu or .hip file, see CMakeLists.txt.

#define BOOST_TEST_MODULE TestSolverGPU
#include <boost/test/unit_test.hpp>

#include "gpu_problem.hpp"
#include <amgcl/adaptive_solver.hpp>
#include <amgcl/initial_guess.hpp>

BOOST_AUTO_TEST_SUITE( test_solver_gpu )

BOOST_AUTO_TEST_CASE(scalar)
{
    using namespace amgcl;
    handle_holder h;
    problem<1> p(20);
    auto A = p.matrix();

    typedef GPU_BACKEND<double> G;
    typedef backend::builtin<double> H;

    size_t ref = check<cg_solver<H, H, relaxation::spai0>, std::vector<double>>(p, A, H::params());

    close(ref, check<cg_solver<G, G, relaxation::spai0>, dvec>(p, A, G::params(h.h)));
    check<cg_solver<G, G, relaxation::damped_jacobi>, dvec>(p, A, G::params(h.h));
    check<cg_solver<G, G, relaxation::chebyshev>, dvec>(p, A, G::params(h.h));

    close(  check<cg_solver<H, H, relaxation::fsai>, std::vector<double>>(p, A, H::params()),
            check<cg_solver<G, G, relaxation::fsai>, dvec>(p, A, G::params(h.h)));

    // Optimal coefficients with the l1 scaling.
    typedef cg_solver<H, H, relaxation::chebyshev> SH;
    typedef cg_solver<G, G, relaxation::chebyshev> SG;
    for(int kind : {1, 4}) {
        SH::params hp;
        SG::params gp;
        hp.precond.relax.degree  = gp.precond.relax.degree  = 2;
        hp.precond.relax.kind    = gp.precond.relax.kind    = kind;
        hp.precond.relax.optimal = gp.precond.relax.optimal = true;
        hp.precond.relax.l1      = gp.precond.relax.l1      = true;
        close(  check<SH, std::vector<double>>(p, A, H::params(), hp),
                check<SG, dvec>(p, A, G::params(h.h), gp));
    }
}

BOOST_AUTO_TEST_CASE(mixed_precision)
{
    using namespace amgcl;
    handle_holder h;
    problem<1> p(20);
    auto A = p.matrix();

    typedef GPU_BACKEND<double> D;
    typedef GPU_BACKEND<float>  F;
    typedef backend::builtin<double> H;

    size_t ref = check<cg_solver<H, H, relaxation::spai0>, std::vector<double>>(p, A, H::params());
    close(ref, check<cg_solver<F, D, relaxation::spai0>, dvec>(p, A, D::params(h.h)));
    check<cg_solver<F, D, relaxation::chebyshev>, dvec>(p, A, D::params(h.h));
}

BOOST_AUTO_TEST_CASE(vendor_ilu0)
{
    using namespace amgcl;
    handle_holder h;
    problem<1> p(20);
    auto A = p.matrix();

    typedef GPU_BACKEND<double> D;
    typedef GPU_BACKEND<float>  F;

    check<cg_solver<D, D, relaxation::ilu0>, dvec>(p, A, D::params(h.h));
    check<cg_solver<F, D, relaxation::ilu0>, dvec>(p, A, D::params(h.h));
}

BOOST_AUTO_TEST_CASE(large_indices)
{
    using namespace amgcl;
    handle_holder h;
    problem<1> p(20);
    auto A = p.matrix();

    typedef GPU_BACKEND<double, GPU_DIRECT<double>, ptrdiff_t> A64;
    typedef GPU_BACKEND<double, GPU_DIRECT<double>, int, ptrdiff_t> P64;
    typedef GPU_BACKEND<float,  GPU_DIRECT<float>,  int, ptrdiff_t> F64;

    size_t ref = check<cg_solver<A64, A64, relaxation::spai0>, dvec>(p, A, A64::params(h.h));
    close(ref, check<cg_solver<F64, P64, relaxation::spai0>, dvec>(p, A, P64::params(h.h)));
}

BOOST_AUTO_TEST_CASE(block_values)
{
    using namespace amgcl;
    handle_holder h;
    problem<3> p(12);

    typedef static_matrix<double, 3, 3> dblock;
    typedef static_matrix<float,  3, 3> fblock;

    auto S  = p.matrix();
    auto A  = adapter::block_matrix<dblock>(S);

    typedef GPU_BACKEND<dblock> D;
    typedef GPU_BACKEND<fblock> F;
    typedef backend::builtin<dblock> H;
    typedef backend::builtin<fblock> HF;

    close(  check_host<cg_solver<H, H, relaxation::spai0>, dblock>(p, A),
            check<cg_solver<D, D, relaxation::spai0>, dvec>(p, A, D::params(h.h)));
    close(  check_host<cg_solver<HF, H, relaxation::spai0>, dblock>(p, A),
            check<cg_solver<F, D, relaxation::spai0>, dvec>(p, A, D::params(h.h)));
    check<cg_solver<D, D, relaxation::damped_jacobi>, dvec>(p, A, D::params(h.h));

    // Uses the generic (Jacobi iterations) version of the triangular solves.
    check<cg_solver<D, D, relaxation::ilu0>, dvec>(p, A, D::params(h.h));
}

// The guess should be the same as with the builtin backend.
template <class G, class P, class H, int B, class GMatrix, class HMatrix>
void check_guess(const problem<B> &p, const GMatrix &A, const HMatrix &Ah, const typename G::params &bprm) {
    const size_t n = p.size();

    // Matrices in the format of the backends
    auto ga = P::copy_matrix(std::make_shared<
            typename amgcl::backend::builtin<typename P::value_type>::matrix>(A), bprm);
    typename H::matrix ha(Ah);

    auto f = [n](double t) {
        std::vector<double> v(n);
        for(size_t i = 0; i < n; ++i) v[i] = std::sin(t + 0.01 * i) + 0.3 * t * std::cos(0.001 * i);
        return v;
    };

    for(bool symmetric : {false, true}) {
        for(bool constant : {false, true}) {
            typename amgcl::initial_guess<G>::params gprm;
            typename amgcl::initial_guess<H>::params hprm;
            gprm.M = hprm.M = 3;
            gprm.symmetric = hprm.symmetric = symmetric;
            gprm.constant_matrix = hprm.constant_matrix = constant;

            amgcl::initial_guess<G> gg(n / B, gprm, bprm);
            amgcl::initial_guess<H> hg(n, hprm);

            for(int s = 0; s < 5; ++s) {
                std::vector<double> hf = f(s), hx(n, 0.0), y(n);
                dvec gf(hf.begin(), hf.end()), gx(n, 0);

                BOOST_CHECK_EQUAL(gg(*ga, gf, gx), hg(ha, hf, hx));

                amgcl::backend::copy(gx, y);
                double err = 0, nrm = 1e-30;
                for(size_t i = 0; i < n; ++i) {
                    err = std::max(err, std::abs(y[i] - hx[i]));
                    nrm = std::max(nrm, std::abs(hx[i]));
                }
                BOOST_CHECK_SMALL(err / nrm, 1e-5);

                hf = f(1.7 * s + 0.5);
                gf = dvec(hf.begin(), hf.end());
                gg.update(gf);
                hg.update(hf);
            }
        }
    }
}

BOOST_AUTO_TEST_CASE(initial_guess)
{
    using namespace amgcl;
    handle_holder h;

    typedef GPU_BACKEND<double> D;
    typedef GPU_BACKEND<float>  F;
    typedef backend::builtin<double> H;

    problem<1> p(20);
    auto A = p.matrix();
    check_guess<D, D, H>(p, A, A, D::params(h.h));
    check_guess<D, F, H>(p, A, A, D::params(h.h));

    typedef static_matrix<double, 3, 3> dblock;
    typedef GPU_BACKEND<dblock> BD;

    problem<3> q(12);
    auto S = q.matrix();
    check_guess<BD, BD, H>(q, adapter::block_matrix<dblock>(S), S, BD::params(h.h));
}

BOOST_AUTO_TEST_CASE(gather_scatter)
{
    using namespace amgcl;
    typedef static_matrix<double, 2, 2> block;
    typedef static_matrix<double, 2, 1> rhs;
    typedef GPU_BACKEND<block> G;

    std::vector<double> v = {0, 1, 2, 3, 4, 5};
    dvec x(v.begin(), v.end());
    std::vector<ptrdiff_t> I = {2, 0};

    G::params prm;
    G::gather gather(3, I, prm);

    std::vector<rhs> y(2);
    gather(x, y);
    BOOST_CHECK_EQUAL(y[0](0), 4);
    BOOST_CHECK_EQUAL(y[0](1), 5);
    BOOST_CHECK_EQUAL(y[1](0), 0);
    BOOST_CHECK_EQUAL(y[1](1), 1);

    auto t = G::create_vector(2, prm);
    gather(x, *t);

    auto z = G::create_vector(3, prm);
    backend::clear(*z);
    G::scatter scatter(3, I, prm);
    scatter(*t, *z);

    std::vector<double> w(6);
    backend::copy(*z, w);
    std::vector<double> expected = {0, 1, 0, 0, 4, 5};
    BOOST_CHECK_EQUAL_COLLECTIONS(w.begin(), w.end(), expected.begin(), expected.end());
}

#if defined(AMGCL_TEST_CUDSS)
BOOST_AUTO_TEST_CASE(cudss)
{
    using namespace amgcl;
    handle_holder h;

    typedef GPU_BACKEND<double> R;
    typedef GPU_BACKEND<double, solver::cudss<double>> D;
    typedef GPU_BACKEND<float,  solver::cudss<float>>  F;

    problem<1> p(20);
    auto A = p.matrix();

    size_t ref = check<cg_solver<R, R, relaxation::spai0>, dvec>(p, A, R::params(h.h));
    close(ref, check<cg_solver<D, D, relaxation::spai0>, dvec>(p, A, D::params(h.h)));
    close(ref, check<cg_solver<F, D, relaxation::spai0>, dvec>(p, A, D::params(h.h)));
    check<cg_solver<D, D, relaxation::ilu0>, dvec>(p, A, D::params(h.h));

    typedef static_matrix<double, 3, 3> block;
    typedef GPU_BACKEND<block> RB;
    typedef GPU_BACKEND<block, solver::cudss<block>> DB;

    problem<3> pb(12);
    auto S  = pb.matrix();
    auto Ab = adapter::block_matrix<block>(S);

    ref = check<cg_solver<RB, RB, relaxation::spai0>, dvec>(pb, Ab, RB::params(h.h));
    close(ref, check<cg_solver<DB, DB, relaxation::spai0>, dvec>(pb, Ab, DB::params(h.h)));
}
#endif

BOOST_AUTO_TEST_CASE(adaptive_solver)
{
    // The same decisions, and about the same number of iterations as on the CPU.
    using namespace amgcl;
    handle_holder h;

    typedef GPU_BACKEND<double> D;
    typedef GPU_BACKEND<float>  F;
    typedef backend::builtin<double> H;

    typedef amgcl::adaptive_solver<cg_solver<H, H, relaxation::spai0>> HS;
    typedef amgcl::adaptive_solver<cg_solver<D, D, relaxation::spai0>> DS;
    typedef amgcl::adaptive_solver<cg_solver<F, D, relaxation::spai0>> FS;

    problem<1> p(20);
    const auto A = p.matrix();
    const size_t n = backend::rows(A);

    HS::params hprm; DS::params dprm; FS::params fprm;
    hprm.setup_cost   = dprm.setup_cost   = fprm.setup_cost   = 4;
    hprm.rebuild_cost = dprm.rebuild_cost = fprm.rebuild_cost = 1;
    hprm.schedule.max_reuse = dprm.schedule.max_reuse = fprm.schedule.max_reuse = 2;
    hprm.solver.precond.allow_rebuild = true;
    dprm.solver.precond.allow_rebuild = true;
    fprm.solver.precond.allow_rebuild = true;

    HS hs(hprm);
    DS ds(dprm, D::params(h.h));
    FS fs(fprm, D::params(h.h));

    for(int step = 0; step < 6; ++step) {
        backend::crs<double> K(A);
        for(size_t i = 0; i < n; ++i)
            for(auto j = K.ptr[i]; j < K.ptr[i+1]; ++j)
                if (static_cast<size_t>(K.col[j]) == i) K.val[j] *= 1 + 0.01 * step * (i % 5);

        std::vector<double> f(n, 1.0), x(n, 0.0);
        const size_t ref = std::get<0>(hs(K, f, x));

        dvec gf(f.begin(), f.end()), gx(n, 0);
        close(ref, std::get<0>(ds(K, gf, gx)));
        BOOST_CHECK_EQUAL(ds.last().action, hs.last().action);

        dvec y(n, 0);
        close(ref, std::get<0>(fs(K, gf, y)));
        BOOST_CHECK_EQUAL(fs.last().action, hs.last().action);

        std::vector<double> r(n);
        backend::copy(gx, x);
        backend::residual(f, K, x, r);
        BOOST_CHECK_SMALL(std::sqrt(backend::inner_product(r, r) / n), 1e-6);
    }
}

BOOST_AUTO_TEST_SUITE_END()
