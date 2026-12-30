// The distributed Schur pressure correction should reproduce the serial one,
// and its block-diagonal variant should work with MINRES.
#include <cmath>
#include <iostream>
#include <memory>
#include <tuple>
#include <vector>

#include <amgcl/adapter/crs_tuple.hpp>
#include <amgcl/backend/builtin.hpp>
#include <amgcl/make_solver.hpp>
#include <amgcl/mpi/amg.hpp>
#include <amgcl/mpi/coarsening/smoothed_aggregation.hpp>
#include <amgcl/mpi/make_solver.hpp>
#include <amgcl/mpi/relaxation/as_preconditioner.hpp>
#include <amgcl/mpi/relaxation/ilu0.hpp>
#include <amgcl/mpi/relaxation/spai0.hpp>
#include <amgcl/mpi/schur_pressure_correction.hpp>
#include <amgcl/mpi/solver/bicgstab.hpp>
#include <amgcl/mpi/solver/minres.hpp>
#include <amgcl/mpi/solver/preonly.hpp>
#include <amgcl/mpi/util.hpp>
#include <amgcl/preconditioner/schur_pressure_correction.hpp>
#include <amgcl/profiler.hpp>
#include <amgcl/relaxation/as_preconditioner.hpp>
#include <amgcl/relaxation/spai0.hpp>
#include <amgcl/solver/preonly.hpp>

#include "stokes_problem.hpp"

namespace amgcl { profiler<> prof; }

typedef amgcl::backend::builtin<double> Backend;

static int errors = 0;

#define CHECK(cond) do { if (!(cond)) { ++errors; \
    std::cerr << __FILE__ << ":" << __LINE__ << ": failed: " #cond << std::endl; } } while(0)

// The local part of the problem. Velocity and pressure are both split evenly
// between the processes, so that each of them has some of both.
struct local_problem {
    std::vector<ptrdiff_t> unknowns; // global numbers in the serial problem
    std::vector<ptrdiff_t> ptr, col;
    std::vector<double>    val, rhs;
    std::vector<char>      pmask;

    local_problem(const problem<double> &p, const amgcl::mpi::communicator &world) {
        std::vector<ptrdiff_t> renum(p.n);
        ptrdiff_t next = 0;

        for(int r = 0; r < world.size; ++r) {
            auto take = [&](ptrdiff_t beg, ptrdiff_t n) {
                for(ptrdiff_t i = beg + n * r / world.size; i < beg + n * (r + 1) / world.size; ++i) {
                    renum[i] = next++;
                    if (r == world.rank) unknowns.push_back(i);
                }
            };
            take(0, p.nu);
            take(p.nu, p.n - p.nu);
        }

        ptr.push_back(0);
        for(ptrdiff_t i : unknowns) {
            for(ptrdiff_t j = p.ptr[i]; j < p.ptr[i+1]; ++j) {
                col.push_back(renum[p.col[j]]);
                val.push_back(p.val[j]);
            }
            ptr.push_back(col.size());
            rhs.push_back(p.rhs[i]);
            pmask.push_back(i >= static_cast<ptrdiff_t>(p.nu));
        }
    }

    std::tuple<ptrdiff_t, std::vector<ptrdiff_t>, std::vector<ptrdiff_t>, std::vector<double>>
    matrix() const {
        return std::make_tuple(static_cast<ptrdiff_t>(unknowns.size()), ptr, col, val);
    }

    // Collect the global vector in the original numbering.
    std::vector<double> gather(const std::vector<double> &x, size_t n, MPI_Comm comm) const {
        std::vector<double> loc(n, 0.0), glob(n);
        for(size_t i = 0; i < unknowns.size(); ++i) loc[unknowns[i]] = x[i];
        MPI_Allreduce(loc.data(), glob.data(), n, MPI_DOUBLE, MPI_SUM, comm);
        return glob;
    }
};

double difference(const std::vector<double> &a, const std::vector<double> &b) {
    double d = 0, s = 0;
    for(size_t i = 0; i < a.size(); ++i) {
        d += (a[i] - b[i]) * (a[i] - b[i]);
        s += b[i] * b[i];
    }
    return std::sqrt(d / s);
}

// Compare a single application of the preconditioner and the matrix-free Schur
// complement with the serial version. SPAI(0) does not depend on partitioning.
void compare_with_serial(
        const amgcl::mpi::communicator &world, const problem<double> &p,
        int type, int adjust_p, bool approx_schur, bool simplec_dia)
{
    typedef amgcl::make_solver<
        amgcl::relaxation::as_preconditioner<Backend, amgcl::relaxation::spai0>,
        amgcl::solver::preonly<Backend>
        > SerialNested;
    typedef amgcl::preconditioner::schur_pressure_correction<SerialNested, SerialNested> Serial;

    typedef amgcl::mpi::make_solver<
        amgcl::mpi::relaxation::as_preconditioner<amgcl::mpi::relaxation::spai0<Backend>>,
        amgcl::mpi::solver::preonly<Backend>
        > MpiNested;
    typedef amgcl::mpi::schur_pressure_correction<MpiNested, MpiNested> Mpi;

    Serial::params sprm;
    sprm.type = type;
    sprm.adjust_p = adjust_p;
    sprm.approx_schur = approx_schur;
    sprm.simplec_dia = simplec_dia;
    sprm.pmask.assign(p.n, 0);
    for(size_t i = p.nu; i < p.n; ++i) sprm.pmask[i] = 1;
    Serial serial(p.matrix(), sprm);

    local_problem loc(p, world);
    Mpi::params mprm;
    mprm.type = type;
    mprm.adjust_p = adjust_p;
    mprm.approx_schur = approx_schur;
    mprm.simplec_dia = simplec_dia;
    mprm.pmask = loc.pmask;
    Mpi mpi(world, loc.matrix(), mprm);

    std::vector<double> f(p.n), x(p.n);
    for(size_t i = 0; i < p.n; ++i) f[i] = std::sin(1.0 + 3 * i);

    std::vector<double> floc, xloc(loc.unknowns.size());
    for(ptrdiff_t i : loc.unknowns) floc.push_back(f[i]);

    serial.apply(f, x);
    mpi.apply(floc, xloc);
    CHECK(difference(loc.gather(xloc, p.n, world), x) < 1e-12);

    // y = 2 S x - y
    std::vector<double> sx(f.begin() + p.nu, f.end()), sy(sx.size(), 1.0);
    std::vector<double> mx, my;
    for(ptrdiff_t i : loc.unknowns) if (i >= static_cast<ptrdiff_t>(p.nu)) mx.push_back(f[i]);
    my.assign(mx.size(), 1.0);

    serial.spmv(2.0, sx, -1.0, sy);
    mpi.spmv(2.0, mx, -1.0, my);

    std::vector<double> full(loc.unknowns.size(), 0.0);
    for(size_t i = 0, j = 0; i < full.size(); ++i) if (loc.pmask[i]) full[i] = my[j++];
    full = loc.gather(full, p.n, world);
    CHECK(difference(std::vector<double>(full.begin() + p.nu, full.end()), sy) < 1e-12);
}

template <class PPrecond>
void solve_stokes(
        const amgcl::mpi::communicator &world, const problem<double> &p,
        int adjust_p, size_t max_iters)
{
    typedef amgcl::mpi::make_solver<
        amgcl::mpi::schur_pressure_correction<
            amgcl::mpi::make_solver<
                amgcl::mpi::amg<
                    Backend,
                    amgcl::mpi::coarsening::smoothed_aggregation<Backend>,
                    amgcl::mpi::relaxation::spai0<Backend>
                    >,
                amgcl::mpi::solver::preonly<Backend>
                >,
            amgcl::mpi::make_solver<PPrecond, amgcl::mpi::solver::preonly<Backend>>
            >,
        amgcl::mpi::solver::minres<Backend>
        > Solver;

    local_problem loc(p, world);

    typename Solver::params prm;
    prm.precond.type = 3;
    prm.precond.adjust_p = adjust_p;
    prm.precond.pmask = loc.pmask;
    prm.solver.maxiter = 1000;

    Solver solve(world, loc.matrix(), prm);

    size_t iters;
    double error;
    std::vector<double> x(loc.unknowns.size(), 0.0);
    std::tie(iters, error) = solve(loc.rhs, x);

    if (world.rank == 0)
        std::cout << "adjust_p = " << adjust_p << ": " << iters << " " << error << std::endl;

    CHECK(iters <= max_iters);
    CHECK(p.residual(loc.gather(x, p.n, world)) < 1.01e-8);
}

// The parameters advised for the flows with a time step in SOLVER_GUIDE.md, with
// the single precision preconditioner. The solver gets the original matrix.
void advised_parameters(const amgcl::mpi::communicator &world) {
    typedef amgcl::backend::builtin<float> Single;
    typedef amgcl::mpi::make_solver<
        amgcl::mpi::schur_pressure_correction<
            amgcl::mpi::make_solver<
                amgcl::mpi::relaxation::as_preconditioner<amgcl::mpi::relaxation::ilu0<Single>>,
                amgcl::mpi::solver::preonly<Single>
                >,
            amgcl::mpi::make_solver<
                amgcl::mpi::amg<
                    Single,
                    amgcl::mpi::coarsening::smoothed_aggregation<Single>,
                    amgcl::mpi::relaxation::spai0<Single>
                    >,
                amgcl::mpi::solver::preonly<Single>
                >
            >,
        amgcl::mpi::solver::bicgstab<Backend>
        > Solver;

    const auto p = stokes(64, 0, 1e4);
    local_problem loc(p, world);

    Solver::params prm;
    prm.precond.pmask = loc.pmask;
    prm.precond.type = 2;
    prm.precond.adjust_p = 2;
    prm.precond.approx_schur = true;
    prm.precond.simplec_dia = false;
    prm.solver.tol = 1e-10;

    auto A = std::make_shared<amgcl::mpi::distributed_matrix<Backend>>(
            world, loc.matrix(), loc.unknowns.size());
    A->move_to_backend();

    Solver solve(world, loc.matrix(), prm);
    size_t iters;
    double error;
    std::vector<double> x(loc.unknowns.size(), 0.0);
    std::tie(iters, error) = solve(*A, loc.rhs, x);
    if (world.rank == 0) std::cout << "advised: " << iters << " " << error << std::endl;

    CHECK(iters <= 40);
    CHECK(p.residual(loc.gather(x, p.n, world)) < 1e-9);
}

int main(int argc, char *argv[]) {
    amgcl::mpi::init mpi(&argc, &argv);
    amgcl::mpi::communicator world(MPI_COMM_WORLD);

    // There is nothing stored in the pressure block of the first problem.
    // The second one is stabilized.
    problem<double> p[] = {stokes(16), stokes(16, 0.05)};

    for(const auto &a : p)
        for(int type = 1; type <= 3; ++type)
            for(int adjust_p = 1; adjust_p <= 2; ++adjust_p)
                for(int opt = 0; opt < 4; ++opt)
                    compare_with_serial(world, a, type, adjust_p, opt & 1, opt & 2);
    for(int type = 1; type <= 3; ++type)
        compare_with_serial(world, p[1], type, 0, false, true);

    typedef amgcl::mpi::relaxation::as_preconditioner<amgcl::mpi::relaxation::spai0<Backend>> spai0;
    typedef amgcl::mpi::amg<
        Backend,
        amgcl::mpi::coarsening::smoothed_aggregation<Backend>,
        amgcl::mpi::relaxation::spai0<Backend>
        > amg;

    // Steady state
    solve_stokes<spai0>(world, stokes(64), 1, 120);
    // Small time step
    solve_stokes<amg>(world, stokes(64, 0, 1e4), 2, 150);

    advised_parameters(world);

    return world.reduce(MPI_SUM, errors) != 0;
}
