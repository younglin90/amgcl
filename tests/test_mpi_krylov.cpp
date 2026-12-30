// Solvers with reduced number of global reductions should reproduce the
// convergence of the default ones.
#include <cmath>
#include <complex>
#include <iostream>
#include <string>
#include <vector>

#include <boost/property_tree/ptree.hpp>

#include <amgcl/backend/builtin.hpp>
#include <amgcl/value_type/complex.hpp>
#include <amgcl/adapter/crs_tuple.hpp>
#include <amgcl/mpi/util.hpp>
#include <amgcl/mpi/distributed_matrix.hpp>
#include <amgcl/mpi/make_solver.hpp>
#include <amgcl/mpi/amg.hpp>
#include <amgcl/mpi/coarsening/smoothed_aggregation.hpp>
#include <amgcl/mpi/relaxation/spai0.hpp>
#include <amgcl/mpi/solver/runtime.hpp>

static int errors = 0;

#define CHECK(cond) do { if (!(cond)) { ++errors; \
    std::cerr << __FILE__ << ":" << __LINE__ << ": failed: " #cond << std::endl; } } while(0)

// Counts calls to MPI_Allreduce with the MPI profiling interface.
static int reductions = 0;
extern "C" int MPI_Allreduce(const void *s, void *r, int n, MPI_Datatype t, MPI_Op op, MPI_Comm c) {
    ++reductions;
    return PMPI_Allreduce(s, r, n, t, op, c);
}

// Real part of the matrix entries is the same for any value type.
template <class T> struct entry {
    static T get(double v, double) { return static_cast<T>(v); }
};

template <class T> struct entry< std::complex<T> > {
    static std::complex<T> get(double re, double im) { return std::complex<T>(re, im); }
};

template <class T>
void test(amgcl::mpi::communicator world, double tol) {
    typedef amgcl::backend::builtin<T> Backend;
    typedef amgcl::mpi::make_solver<
        amgcl::mpi::amg<
            Backend,
            amgcl::mpi::coarsening::smoothed_aggregation<Backend>,
            amgcl::mpi::relaxation::spai0<Backend>
            >,
        amgcl::runtime::mpi::solver::wrapper<Backend>
        > Solver;

    // 2D convection-diffusion problem, distributed by rows.
    const ptrdiff_t n = 48, N = n * n;
    const ptrdiff_t beg = N * world.rank / world.size, end = N * (world.rank + 1) / world.size;

    int r0, r1;
    std::string side;
    int sketch_step = 0;

    auto run = [&](const std::string &type, const std::string &opt, double conv, int &nred, bool enable = true) {
        std::vector<ptrdiff_t> ptr(1, 0), col;
        std::vector<T> val;
        for(ptrdiff_t k = beg; k < end; ++k) {
            ptrdiff_t i = k % n, j = k / n;
            if (j > 0)     { col.push_back(k - n); val.push_back(entry<T>::get(-1 - conv, 0)); }
            if (i > 0)     { col.push_back(k - 1); val.push_back(entry<T>::get(-1 - conv, 0)); }
            col.push_back(k); val.push_back(entry<T>::get(4 + 2 * conv, conv));
            if (i + 1 < n) { col.push_back(k + 1); val.push_back(entry<T>::get(-1, 0)); }
            if (j + 1 < n) { col.push_back(k + n); val.push_back(entry<T>::get(-1, 0)); }
            ptr.push_back(col.size());
        }

        boost::property_tree::ptree prm;
        prm.put("solver.type", type);
        prm.put("solver.tol", tol);
        prm.put("precond.coarse_enough", 100);
        if (!opt.empty()) prm.put("solver." + opt, enable);

        if (type == "bicgstab") prm.put("solver.pside", side);
        if (sketch_step) prm.put("solver.s_step", sketch_step);

        ptrdiff_t m = end - beg;
        Solver solve(world, std::tie(m, ptr, col, val), prm);

        std::vector<T> f(m, T(1)), x(m, T(0)), r(m);

        size_t iters;
        double error;
        reductions = 0;
        std::tie(iters, error) = solve(f, x);
        nred = reductions;

        amgcl::mpi::inner_product dot(world);
        amgcl::backend::residual(f, solve.system_matrix(), x, r);
        double true_error = std::sqrt(std::abs(dot(r, r)) / std::abs(dot(f, f)));

        if (world.rank == 0)
            std::cout << type << " " << opt << (enable ? "" : "=false") << ": " << iters << " iterations, "
                      << nred << " reductions, error " << true_error << std::endl;

        CHECK(error <= tol);
        CHECK(true_error < 10 * tol);
        return static_cast<int>(iters);
    };


    // The number of reductions is limited by default in the distributed solvers.
    {
        int i0 = run("cg", "single_reduction", 0, r0, false);
        int i1 = run("cg", "", 0, r1);
        CHECK(std::abs(i0 - i1) <= 1);
        CHECK(r1 <= i1 + 5);
        CHECK(r0 >= 3 * i0);
    }

    {
        // Conjugates the search directions explicitly, and stops by the
        // estimate of the error. Both need the original version of the method.
        int i0 = run("cg", "", 0, r0);
        int i1 = run("cg", "flexible", 0, r1);
        CHECK(std::abs(i0 - i1) <= 1);
        CHECK(r1 <= 3 * i1 + 4);
        i1 = run("cg", "energy_norm", 0, r1);
        CHECK(std::abs(i0 - i1) <= 4);
        CHECK(r1 <= 3 * i1 + 4);
    }

    {
        // Computes the true residual in the end.
        side = "right";
        int i0 = run("bicgstab", "", 0.5, r0);
        int i1 = run("bicgstab", "verify", 0.5, r1);
        CHECK(i0 <= i1);
        if (i0 == i1) CHECK(r1 == r0 + 2);
    }

    for(std::string s : {"gmres", "fgmres", "lgmres"}) {
        int i0 = run(s, "cgs2", 0.5, r0, false);
        int i1 = run(s, "", 0.5, r1);
        CHECK(std::abs(i0 - i1) <= 1);
        CHECK(r1 <= 2 * i1 + 6);
        CHECK(r1 < r0);
    }

    {
        // A single reduction per iteration. The estimate of the residual has a
        // margin, and each restart needs another reduction.
        int i0 = run("fgmres", "", 0.5, r0);
        int i1 = run("sketched_gmres", "", 0.5, r1);
        CHECK(i1 <= i0 + 4);
        CHECK(r1 <= i1 + 5);

        // Five iterations per reduction, shorter blocks close to the end.
        sketch_step = 5;
        int i2 = run("sketched_gmres", "", 0.5, r1);
        sketch_step = 0;
        CHECK(i2 <= i0 + 10);
        CHECK(r1 <= i2 / 5 + 12);
    }

    for(std::string s : {"left", "right"}) {
        side = s;
        int i0 = run("bicgstab", "fewer_reductions", 0.5, r0, false);
        int i1 = run("bicgstab", "", 0.5, r1);
        CHECK(std::abs(i0 - i1) <= 1);
        CHECK(r0 <= 4 * i0 + 4);
        CHECK(r1 <= 2 * i1 + 6);
    }

    {
        int i1 = run("minres", "", 0, r1);
        CHECK(r1 <= 2 * i1 + 8);
    }

    {
        // Five reductions per two iterations. The unfinished cycle may add two.
        int i0 = run("bicgstabl", "", 0.5, r0);
        CHECK(2 * r0 <= 5 * i0 + 2 * 6);
    }

    {
        // s = 4: eleven reductions per five iterations. Random shadow space is
        // orthogonalized in the constructor.
        int i0 = run("idrs", "", 0.5, r0);
        CHECK(5 * r0 <= 11 * i0 + 5 * 6);
        // Smoothing adds two more per iteration.
        i0 = run("idrs", "smoothing", 0.5, r0);
        CHECK(5 * r0 <= 21 * i0 + 5 * 7);
    }

}

int main(int argc, char *argv[]) {
    amgcl::mpi::init mpi(&argc, &argv);
    amgcl::mpi::communicator world(MPI_COMM_WORLD);

    test<double>(world, 1e-9);
    test<double>(world, 1e-12);
    test<float>(world, 1e-4);
    test< std::complex<double> >(world, 1e-9);

    int glob = world.reduce(MPI_SUM, errors);
    if (world.rank == 0) std::cout << (glob ? "FAILED" : "OK") << std::endl;
    return glob ? 1 : 0;
}
