#define BOOST_TEST_MODULE TestCompact
#include <boost/test/unit_test.hpp>
#include <amgcl/backend/builtin.hpp>
#include <amgcl/adapter/crs_tuple.hpp>
#include <amgcl/amg.hpp>
#include <amgcl/coarsening/smoothed_aggregation.hpp>
#include <amgcl/relaxation/ilu0.hpp>
#include <amgcl/solver/bicgstab.hpp>
#include <amgcl/make_solver.hpp>
#include <cstdint>

BOOST_AUTO_TEST_CASE(compact_level_teams) {
    typedef amgcl::backend::builtin<double,int32_t,ptrdiff_t> B;
    typedef amgcl::amg<B,amgcl::coarsening::smoothed_aggregation,amgcl::relaxation::ilu0> PC;
    typedef amgcl::make_solver<PC,amgcl::solver::bicgstab<B>> Solver;
    const ptrdiff_t n = 4096;
    std::vector<ptrdiff_t> ptr(1,0), col;
    std::vector<double> val, b(n,1), x(n), r(n);
    for (ptrdiff_t i=0;i<n;++i) {
        if (i) { col.push_back(i-1); val.push_back(-1); }
        col.push_back(i); val.push_back(2.01);
        if (i+1<n) { col.push_back(i+1); val.push_back(-1); }
        ptr.push_back(col.size());
    }
    auto A = std::tie(n,ptr,col,val);
    for (unsigned grain : {0u,1024u,8192u}) {
#ifdef _OPENMP
        const int team = omp_get_max_threads();
#endif
        Solver::params p;
        p.precond.coarse_enough = 32;
        p.precond.rows_per_thread = grain;
        p.precond.relax.damping_iters = 6;
        std::fill(x.begin(),x.end(),0);
        Solver solve(A,p);
        solve(b,x);
#ifdef _OPENMP
        BOOST_CHECK_EQUAL(omp_get_max_threads(),team);
#endif
        amgcl::backend::residual(b,A,x,r);
        BOOST_CHECK_LE(std::sqrt(amgcl::backend::inner_product(r,r)/n),1e-8);
    }
}
