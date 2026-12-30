// The distributed preconditioner for the coupled system after the change of the
// unknowns should reproduce the serial one, and the distributed coarsening
// should not mix the unknowns of different kinds.
#include <algorithm>
#include <cmath>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include <boost/property_tree/ptree.hpp>

#include <amgcl/adapter/crs_tuple.hpp>
#include <amgcl/amg.hpp>
#include <amgcl/backend/builtin.hpp>
#include <amgcl/coarsening/smoothed_aggregation.hpp>
#include <amgcl/coarsening/unknown_based.hpp>
#include <amgcl/make_solver.hpp>
#include <amgcl/mpi/amg.hpp>
#include <amgcl/mpi/coarsening/aggregation.hpp>
#include <amgcl/mpi/coarsening/ruge_stuben.hpp>
#include <amgcl/mpi/coarsening/smoothed_aggregation.hpp>
#include <amgcl/mpi/coarsening/unknown_based.hpp>
#include <amgcl/mpi/make_solver.hpp>
#include <amgcl/mpi/pressure_transform.hpp>
#include <amgcl/mpi/relaxation/as_preconditioner.hpp>
#include <amgcl/mpi/relaxation/ilu0.hpp>
#include <amgcl/mpi/relaxation/runtime.hpp>
#include <amgcl/mpi/relaxation/spai0.hpp>
#include <amgcl/mpi/solver/fgmres.hpp>
#include <amgcl/mpi/util.hpp>
#include <amgcl/preconditioner/pressure_transform.hpp>
#include <amgcl/profiler.hpp>
#include <amgcl/relaxation/as_preconditioner.hpp>
#include <amgcl/relaxation/ilu0.hpp>
#include <amgcl/relaxation/spai0.hpp>
#include <amgcl/solver/fgmres.hpp>

#include "stokes_problem.hpp"

namespace amgcl { profiler<> prof; }

namespace mpi = amgcl::mpi;

typedef amgcl::backend::builtin<double> Backend;

template <template <class> class C>
using unknown_based = typename mpi::coarsening::unknown_based<C>::template type<Backend>;

typedef unknown_based<mpi::coarsening::smoothed_aggregation> unknown_sa;

static int failed = 0;

static void check(const mpi::communicator &comm, bool ok, const std::string &what) {
    if (!comm.reduce(MPI_MIN, static_cast<int>(ok))) {
        ++failed;
        if (comm.rank == 0) std::cout << "FAILED: " << what << std::endl;
    }
}

template <class F>
void check_throw(const mpi::communicator &comm, const std::string &what, F &&f) {
    bool thrown = false;
    try { f(); } catch(const std::runtime_error&) { thrown = true; }
    check(comm, thrown, what);
}

// Two velocity components and the pressure in the Stokes problem on m x m grid.
std::vector<int> kinds(int m) {
    const int nx = m * m, nu = nx + m * (m - 1);
    std::vector<int> k(nu + m * m);
    for(int i = 0; i < static_cast<int>(k.size()); ++i) k[i] = i < nx ? 0 : i < nu ? 1 : 2;
    return k;
}

// Each kind of the unknowns is split between the processes. The first process
// has no pressure when lopsided is set.
struct local_problem {
    typedef std::tuple<ptrdiff_t, std::vector<ptrdiff_t>, std::vector<ptrdiff_t>, std::vector<double>> strip;

    std::vector<ptrdiff_t> unknowns; // numbers in the serial problem
    std::vector<double>    rhs;
    std::vector<int>       kind;
    std::vector<char>      pmask;
    strip                  A;

    local_problem(const problem<double> &p, int m, const mpi::communicator &comm, bool lopsided = false) {
        const ptrdiff_t bound[] = {0, m * m, static_cast<ptrdiff_t>(p.nu), static_cast<ptrdiff_t>(p.n)};
        std::vector<ptrdiff_t> renum(p.n), ptr(1, 0), col;
        std::vector<double> val;
        const std::vector<int> all = kinds(m);

        ptrdiff_t next = 0;
        for(int r = 0; r < comm.size; ++r) {
            for(int k = 0; k < 3; ++k) {
                const ptrdiff_t n = bound[k+1] - bound[k];
                ptrdiff_t beg = n * r / comm.size, end = n * (r + 1) / comm.size;
                if (lopsided && k == 2 && comm.size > 1) {
                    beg = r ? n * (r - 1) / (comm.size - 1) : 0;
                    end = n * r / (comm.size - 1);
                }
                for(ptrdiff_t i = bound[k] + beg; i < bound[k] + end; ++i) {
                    renum[i] = next++;
                    if (r == comm.rank) unknowns.push_back(i);
                }
            }
        }

        for(ptrdiff_t i : unknowns) {
            for(ptrdiff_t j = p.ptr[i]; j < p.ptr[i+1]; ++j) {
                col.push_back(renum[p.col[j]]);
                val.push_back(p.val[j]);
            }
            ptr.push_back(col.size());
            rhs.push_back(p.rhs[i]);
            kind.push_back(all[i]);
            pmask.push_back(all[i] == 2);
        }
        A = std::make_tuple(static_cast<ptrdiff_t>(unknowns.size()), ptr, col, val);
    }

    // Collects the global vector in the original numbering.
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

template <class Params>
void set_unknowns(Params &prm, const local_problem &loc) {
    prm.pmask = loc.pmask;
    prm.precond.coarsening.kind = loc.kind;
}

// SPAI(0) does not depend on the partitioning, so a single application of the
// preconditioner should be the same.
void same_as_serial(const mpi::communicator &comm) {
    typedef amgcl::preconditioner::pressure_transform<
        amgcl::relaxation::as_preconditioner<Backend, amgcl::relaxation::spai0>
        > Serial;
    typedef mpi::pressure_transform<
        mpi::relaxation::as_preconditioner<mpi::relaxation::spai0<Backend>>
        > Mpi;

    const int m = 16;
    for(double stab : {0.0, 0.1}) for(bool lopsided : {false, true}) {
        const auto p = stokes(m, stab, 3.0);
        const local_problem loc(p, m, comm, lopsided);

        Serial::params sprm;
        for(int k : kinds(m)) sprm.pmask.push_back(k == 2);
        Serial S(p.matrix(), sprm);

        Mpi::params mprm;
        mprm.pmask = loc.pmask;
        Mpi M(comm, loc.A, mprm);

        std::vector<double> x(p.n), y(loc.rhs.size());
        S.apply(p.rhs, x);
        M.apply(loc.rhs, y);
        check(comm, difference(loc.gather(y, p.n, comm), x) < 1e-12, "same as serial");

        // The same after a rebuild
        const auto q = stokes(m, stab, 50.0);
        const local_problem next(q, m, comm, lopsided);
        S.rebuild(q.matrix());
        M.rebuild(next.A);
        S.apply(p.rhs, x);
        M.apply(loc.rhs, y);
        check(comm, difference(loc.gather(y, p.n, comm), x) < 1e-12, "same as serial after rebuild");
    }
}

typedef mpi::amg<Backend, unknown_sa, mpi::relaxation::ilu0<Backend>> AMG;
typedef mpi::pressure_transform<AMG> Precond;
typedef mpi::make_solver<Precond, mpi::solver::fgmres<Backend>> Solver;

template <class S>
size_t solve(const mpi::communicator &comm, const S &s, const problem<double> &p, const local_problem &loc, const std::string &what) {
    std::vector<double> x(loc.rhs.size(), 0.0);
    const size_t iters = std::get<0>(s(loc.rhs, x));
    check(comm, p.residual(loc.gather(x, p.n, comm)) < 1e-7, what + ": residual");
    return iters;
}

Solver::params params(const local_problem &loc) {
    Solver::params prm;
    set_unknowns(prm.precond, loc);
    prm.precond.precond.coarse_enough = 60;
    prm.solver.tol = 1e-8;
    prm.solver.maxiter = 200;
    return prm;
}

void convergence(const mpi::communicator &comm) {
    typedef amgcl::make_solver<
        amgcl::preconditioner::pressure_transform<
            amgcl::amg<
                Backend,
                amgcl::coarsening::unknown_based<amgcl::coarsening::smoothed_aggregation>::type,
                amgcl::relaxation::ilu0
                >
            >,
        amgcl::solver::fgmres<Backend>
        > Serial;

    const int m = 48;
    for(double mass : {0.0, 100.0}) {
        const auto p = stokes(m, 0, mass);

        Serial::params sprm;
        sprm.precond.precond.coarsening.kind = kinds(m);
        for(int k : kinds(m)) sprm.precond.pmask.push_back(k == 2);
        sprm.precond.precond.coarse_enough = 60;
        sprm.solver.tol = 1e-8;
        std::vector<double> x(p.n, 0.0);
        const size_t n1 = std::get<0>(Serial(p.matrix(), sprm)(p.rhs, x));

        const local_problem loc(p, m, comm);
        // The coarse levels move to the first of the processes in the second case.
        // In the first one the local ILU(0) works with tiny domains, and only
        // the convergence is checked.
        for(ptrdiff_t rows : {0, 100000}) {
            auto prm = params(loc);
            prm.precond.precond.repart.min_per_proc = rows;
            const std::string name = "mass " + std::to_string(mass) + ", repartition " + std::to_string(rows);
            const size_t n = solve(comm, Solver(comm, loc.A, prm), p, loc, name);
            if (comm.rank == 0) std::cout << name << ": " << n << " iterations, serial " << n1 << std::endl;
            if (comm.size == 1 || rows)
                check(comm, n <= n1 + 4, name + ": iterations");
        }
    }
}

void rebuild(const mpi::communicator &comm) {
    const int m = 24;
    const auto p = stokes(m, 0, 1.0), q = stokes(m, 0, 50.0);
    const local_problem A(p, m, comm), B(q, m, comm);

    auto prm = params(A);
    prm.precond.precond.allow_rebuild = true;
    Solver S(comm, A.A, prm);
    solve(comm, S, p, A, "rebuild, first");

    check(comm, S.precond().try_rebuild(B.A), "try_rebuild");
    const size_t n1 = solve(comm, S, q, B, "rebuild, second");
    const size_t n2 = solve(comm, Solver(comm, B.A, prm), q, B, "rebuild, new");
    check(comm, n1 <= n2 + 5, "rebuild: iterations");

    // The pattern changes in the last of the processes.
    auto C = B;
    if (comm.rank + 1 == comm.size) std::get<2>(C.A)[std::get<1>(C.A)[std::get<0>(C.A) - 1]] = 0;
    check(comm, !S.precond().try_rebuild(C.A), "try_rebuild with another pattern");
    check_throw(comm, "rebuild with another pattern", [&]() { S.precond().rebuild(C.A); });
    check(comm, solve(comm, S, q, B, "rebuild, intact") == n1, "intact after the error");
}

// With an exact solver for the transformed matrix this is an exact solver
// for the original one.
void exact(const mpi::communicator &comm) {
    const int m = 8;
    const auto p = stokes(m, 0.1, 3.0);
    const local_problem loc(p, m, comm);
    auto prm = params(loc);
    prm.precond.precond.coarse_enough = 1000;
    Precond P(comm, loc.A, prm.precond);
    std::vector<double> x(loc.rhs.size());
    P.apply(loc.rhs, x);
    check(comm, p.residual(loc.gather(x, p.n, comm)) < 1e-10, "exact solution");
}

void runtime_parameters(const mpi::communicator &comm) {
    typedef mpi::pressure_transform<
        mpi::amg<Backend, unknown_sa, amgcl::runtime::mpi::relaxation::wrapper<Backend>>
        > RP;
    typedef mpi::make_solver<RP, mpi::solver::fgmres<Backend>> RS;

    const int m = 24;
    const auto p = stokes(m);
    local_problem loc(p, m, comm);
    const size_t n = loc.rhs.size();
    const ptrdiff_t n0 = std::count(loc.kind.begin(), loc.kind.end(), 0);
    const ptrdiff_t nu = n - std::count(loc.kind.begin(), loc.kind.end(), 2);

    boost::property_tree::ptree prm;
    prm.put("solver.tol", 1e-8);
    prm.put("precond.pmask_size", n);
    prm.put("precond.pmask_pattern", ">" + std::to_string(nu));
    prm.put("precond.precond.relax.type", "ilu0");
    prm.put("precond.precond.coarse_enough", 60);
    prm.put("precond.precond.coarsening.kind_size", n);
    prm.put("precond.precond.coarsening.kind_pattern", "<" + std::to_string(n0) + "," + std::to_string(nu));

    const RS S(comm, loc.A, prm);
    check(comm, S.precond().prm.pmask == loc.pmask, "pmask_pattern");
    check(comm, S.precond().prm.precond.coarsening.kind == loc.kind, "kind_pattern");
    const size_t n1 = solve(comm, S, p, loc, "runtime parameters");
    const size_t n2 = solve(comm, Solver(comm, loc.A, params(loc)), p, loc, "static parameters");
    check(comm, n1 == n2, "same with the runtime and the static parameters");
}

void wrong_input(const mpi::communicator &comm) {
    const int m = 8;
    const auto p = stokes(m);
    const local_problem loc(p, m, comm);
    const bool last = comm.rank + 1 == comm.size;

    auto prm = params(loc);
    if (last) prm.precond.pmask.pop_back();
    check_throw(comm, "wrong size of pmask", [&]() { Precond(comm, loc.A, prm.precond); });

    prm = params(loc);
    prm.precond.precond.coarse_enough = 10;
    if (last) prm.precond.precond.coarsening.kind.pop_back();
    check_throw(comm, "wrong number of kinds", [&]() { Precond(comm, loc.A, prm.precond); });

    auto q = p;
    for(ptrdiff_t j = q.ptr[3]; j < q.ptr[4]; ++j) if (q.col[j] == 3) q.val[j] = 0;
    const local_problem bad(q, m, comm);
    check_throw(comm, "zero on the diagonal", [&]() { Precond(comm, bad.A, params(bad).precond); });
}

// A row of the prolongation, and each of its columns in all of the processes,
// belong to a single kind on two levels.
template <template <class> class Coarsening>
void kinds_are_not_mixed(const mpi::communicator &comm, const std::string &name) {
    typedef mpi::distributed_matrix<Backend> matrix;
    typedef unknown_based<Coarsening> C;

    const int m = 32;
    auto p = stokes(m, 0.1);
    // Positive diagonal for the classical coarsening.
    for(ptrdiff_t j = p.ptr[p.nu]; j < p.ptr[p.n]; ++j) p.val[j] = -p.val[j];
    const local_problem loc(p, m, comm);

    typename C::params prm;
    prm.kind = loc.kind;
    C c(prm);

    auto A = std::make_shared<matrix>(comm, loc.A, loc.rhs.size());
    std::vector<int> fine = loc.kind;
    for(int level = 0; level < 2; ++level) {
        auto T = c.transfer_operators(*A);
        auto &P = *std::get<0>(T);
        check(comm, P.glob_cols() < P.glob_rows(), name + ": coarse size");
        check(comm, static_cast<ptrdiff_t>(c.kind.size()) == P.loc_cols(), name + ": number of coarse kinds");

        const auto &S = P.cpat();
        std::vector<int> send(S.send.count()), ghost(S.recv.count());
        for(size_t i = 0; i < send.size(); ++i) send[i] = c.kind[S.send.col[i]];
        S.exchange(send.data(), ghost.data());

        ptrdiff_t mixed = 0;
        for(ptrdiff_t i = 0; i < P.loc_rows(); ++i) {
            for(ptrdiff_t j = P.local()->ptr[i]; j < P.local()->ptr[i+1]; ++j)
                if (c.kind[P.local()->col[j]] != fine[i]) ++mixed;
            for(ptrdiff_t j = P.remote()->ptr[i]; j < P.remote()->ptr[i+1]; ++j)
                if (ghost[S.local_index(P.remote()->col[j])] != fine[i]) ++mixed;
        }
        check(comm, mixed == 0, name + ": mixed kinds");
        for(int k = 0; k < 3; ++k)
            check(comm, comm.reduce(MPI_SUM, static_cast<ptrdiff_t>(std::count(c.kind.begin(), c.kind.end(), k))) > 0, name + ": kind is lost");

        A = c.coarse_operator(*A, P, *std::get<1>(T));
        amgcl::backend::sort_rows(*A->local());
        amgcl::backend::sort_rows(*A->remote());
        fine = c.kind;
    }

    // The kinds follow the rows: reverse the order of the processes.
    const std::vector<int> before = c.kind;
    const ptrdiff_t n = before.size();
    const std::vector<ptrdiff_t> dom = comm.exclusive_sum(n);
    const ptrdiff_t total = dom.back();
    std::vector<ptrdiff_t> perm(n);
    for(ptrdiff_t i = 0; i < n; ++i) perm[i] = total - 1 - (dom[comm.rank] + i);
    // Domain sizes are reversed as well.
    ptrdiff_t cb = 0;
    for(int r = 0; r < comm.rank; ++r) cb += dom[comm.size - r] - dom[comm.size - r - 1];
    const ptrdiff_t ce = cb + dom[comm.size - comm.rank] - dom[comm.size - comm.rank - 1];
    auto I = mpi::partition::graph_perm_matrix<Backend>(comm, cb, ce, perm);
    move_rows(c, *I);

    std::vector<int> all(total, 0), loc_all(total, 0);
    for(ptrdiff_t i = 0; i < n; ++i) loc_all[perm[i]] = before[i];
    MPI_Allreduce(loc_all.data(), all.data(), total, MPI_INT, MPI_SUM, comm);
    check(comm, std::equal(c.kind.begin(), c.kind.end(), all.begin() + cb) &&
            static_cast<ptrdiff_t>(c.kind.size()) == ce - cb, name + ": moved kinds");
}

int main(int argc, char *argv[]) {
    mpi::init init(&argc, &argv);
    mpi::communicator comm(MPI_COMM_WORLD);

    same_as_serial(comm);
    exact(comm);
    convergence(comm);
    rebuild(comm);
    runtime_parameters(comm);
    wrong_input(comm);
    kinds_are_not_mixed<mpi::coarsening::smoothed_aggregation>(comm, "smoothed aggregation");
    kinds_are_not_mixed<mpi::coarsening::aggregation>(comm, "aggregation");
    kinds_are_not_mixed<mpi::coarsening::ruge_stuben>(comm, "ruge_stuben");

    if (comm.rank == 0) std::cout << (failed ? "FAILED" : "OK") << std::endl;
    return failed;
}
