// Tests for the CUDA and HIP backends.
// Compiled as .cu or .hip file, see CMakeLists.txt.

#define BOOST_TEST_MODULE TestSolverGPU
#include <boost/test/unit_test.hpp>

#include "gpu_problem.hpp"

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

BOOST_AUTO_TEST_SUITE_END()
