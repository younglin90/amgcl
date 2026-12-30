#include <algorithm>
#include <cmath>
#include <iostream>
#include <vector>

#include <amgcl/backend/builtin_multi.hpp>
#include <amgcl/adapter/crs_tuple.hpp>
#include <amgcl/mpi/amg.hpp>
#include <amgcl/mpi/coarsening/smoothed_aggregation.hpp>
#include <amgcl/mpi/make_solver.hpp>
#include <amgcl/mpi/relaxation/ilu0.hpp>
#include <amgcl/mpi/relaxation/spai0.hpp>
#include <amgcl/mpi/solver/bicgstab.hpp>
#include <amgcl/mpi/solver/cg.hpp>
#include <amgcl/mpi/solver/multi_bicgstab.hpp>
#include <amgcl/mpi/solver/multi_cg.hpp>

#include "convection_diffusion.hpp"

// Solves several systems at once, and one after another. The hierarchies are the
// same, so the results should be the same as well.

const int K = 4;

int errors = 0;
int reductions = 0;

int MPI_Allreduce(const void *s, void *r, int n, MPI_Datatype t, MPI_Op op, MPI_Comm c) {
    ++reductions;
    return PMPI_Allreduce(s, r, n, t, op, c);
}

#define CHECK(cond) \
    if (!(cond)) { \
        ++errors; \
        std::cerr << __FILE__ << ":" << __LINE__ << ": " #cond << std::endl; \
    }

template <
    template <class> class Relaxation,
    template <class, class> class S1,
    template <class, class> class SK
    >
void test(amgcl::mpi::communicator world, double peclet, bool inverse) {
    typedef amgcl::backend::builtin<double>          Single;
    typedef amgcl::backend::builtin_multi<double, K> Multi;
    typedef amgcl::static_matrix<double, 1, K>       row;
    typedef amgcl::mpi::inner_product                IP;

    typedef amgcl::mpi::make_solver<
        amgcl::mpi::amg<Single, amgcl::mpi::coarsening::smoothed_aggregation<Single>, Relaxation<Single> >,
        S1<Single, IP> > One;
    typedef amgcl::mpi::make_solver<
        amgcl::mpi::amg<Multi, amgcl::mpi::coarsening::smoothed_aggregation<Multi>, Relaxation<Multi> >,
        SK<Multi, IP> > Many;

    std::vector<ptrdiff_t> ptr, col;
    std::vector<double> val;
    const ptrdiff_t N = convection_diffusion(16, peclet, true, ptr, col, val);
    const ptrdiff_t beg = N * world.rank / world.size, end = N * (world.rank + 1) / world.size;
    const ptrdiff_t n = end - beg;

    std::vector<ptrdiff_t> p(ptr.begin() + beg, ptr.begin() + end + 1);
    std::vector<ptrdiff_t> c(col.begin() + ptr[beg], col.begin() + ptr[end]);
    std::vector<double>    v(val.begin() + ptr[beg], val.begin() + ptr[end]);
    const ptrdiff_t shift = p[0];
    for(auto &i : p) i -= shift;

    auto A = std::tie(n, p, c, v);

    typename One::params p1;
    typename Many::params pk;
    p1.precond.coarse_enough = pk.precond.coarse_enough = 100;
    p1.precond.direct.inverse = pk.precond.direct.inverse = inverse;

    One  one(world, A, p1);
    Many many(world, A, pk);

    amgcl::backend::numa_vector<row> F(n), X(n);
    for(ptrdiff_t i = 0; i < n; ++i)
        for(int k = 0; k < K; ++k)
            F[i](k) = std::pow(10, k) * (1.5 + std::sin(0.01 * (k + 1) * (i + beg)));

    size_t iters, max_iters = 0;
    double error;

    reductions = 0;
    std::tie(iters, error) = many(F, X);
    const int nk = reductions;

    CHECK(error <= 1e-8);
    CHECK(iters > 3);
    // Does not depend on the number of the right-hand sides.
    CHECK(nk <= 4 * static_cast<int>(iters) + 2);

    for(int k = 0; k < K; ++k) {
        std::vector<double> f(n), x(n);
        for(ptrdiff_t i = 0; i < n; ++i) f[i] = F[i](k);

        size_t it; double e;
        std::tie(it, e) = one(f, x);
        max_iters = std::max(max_iters, it);

        double d[2] = {0, 0};
        for(ptrdiff_t i = 0; i < n; ++i) {
            d[0] += std::pow(x[i] - X[i](k), 2);
            d[1] += std::pow(x[i], 2);
        }
        PMPI_Allreduce(MPI_IN_PLACE, d, 2, MPI_DOUBLE, MPI_SUM, world);
        CHECK(std::sqrt(d[0] / d[1]) < 1e-7);
    }

    CHECK(iters <= max_iters + 1);
}

int main(int argc, char *argv[]) {
    amgcl::mpi::init mpi(&argc, &argv);
    amgcl::mpi::communicator world(MPI_COMM_WORLD);

    using namespace amgcl::mpi;
    for(bool inverse : {false, true}) {
        test<relaxation::spai0, solver::cg,       solver::multi_cg      >(world, 0, inverse);
        test<relaxation::spai0, solver::bicgstab, solver::multi_bicgstab>(world, 5, inverse);
        test<relaxation::ilu0,  solver::bicgstab, solver::multi_bicgstab>(world, 5, inverse);
    }

    int glob = 0;
    PMPI_Allreduce(&errors, &glob, 1, MPI_INT, MPI_SUM, world);
    if (world.rank == 0) std::cout << (glob ? "FAILED" : "OK") << std::endl;
    return glob ? 1 : 0;
}
