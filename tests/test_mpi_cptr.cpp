// The distributed CPTR preconditioner should reproduce the serial one.
#include <algorithm>
#include <cmath>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include <boost/property_tree/ptree.hpp>

#include <amgcl/adapter/block_matrix.hpp>
#include <amgcl/adapter/crs_tuple.hpp>
#include <amgcl/amg.hpp>
#include <amgcl/backend/builtin.hpp>
#include <amgcl/coarsening/smoothed_aggregation.hpp>
#include <amgcl/make_solver.hpp>
#include <amgcl/mpi/amg.hpp>
#include <amgcl/mpi/coarsening/smoothed_aggregation.hpp>
#include <amgcl/mpi/cptr.hpp>
#include <amgcl/mpi/make_solver.hpp>
#include <amgcl/mpi/preconditioner.hpp>
#include <amgcl/mpi/relaxation/as_preconditioner.hpp>
#include <amgcl/mpi/relaxation/ilu0.hpp>
#include <amgcl/mpi/relaxation/spai0.hpp>
#include <amgcl/mpi/solver/bicgstab.hpp>
#include <amgcl/mpi/util.hpp>
#include <amgcl/preconditioner/cptr.hpp>
#include <amgcl/profiler.hpp>
#include <amgcl/relaxation/as_preconditioner.hpp>
#include <amgcl/relaxation/ilu0.hpp>
#include <amgcl/relaxation/spai0.hpp>
#include <amgcl/solver/bicgstab.hpp>
#include <amgcl/value_type/static_matrix.hpp>

#include "thermal_problem.hpp"

namespace amgcl { profiler<> prof; }

namespace mpi = amgcl::mpi;

typedef amgcl::static_matrix<double, 3, 3> Block;
typedef amgcl::backend::builtin<double> S1;
typedef amgcl::backend::builtin<amgcl::static_matrix<double, 2, 2>> S2;
typedef amgcl::backend::builtin<Block>  S3;

template <class B>
using serial_spai0 = amgcl::relaxation::as_preconditioner<B, amgcl::relaxation::spai0>;
template <class B>
using serial_ilu0  = amgcl::relaxation::as_preconditioner<B, amgcl::relaxation::ilu0>;
template <class B>
using serial_amg   = amgcl::amg<B, amgcl::coarsening::smoothed_aggregation, amgcl::relaxation::ilu0>;

template <class B>
using mpi_spai0 = mpi::relaxation::as_preconditioner<mpi::relaxation::spai0<B>>;
template <class B>
using mpi_ilu0  = mpi::relaxation::as_preconditioner<mpi::relaxation::ilu0<B>>;
template <class B>
using mpi_amg   = mpi::amg<B, mpi::coarsening::smoothed_aggregation<B>, mpi::relaxation::ilu0<B>>;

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

// The cells are split unevenly between the processes, followed by an even part
// of the extra rows.
struct local_problem {
    std::vector<ptrdiff_t> unknowns; // numbers in the serial problem
    Tuple  A;
    size_t active;

    local_problem(const Tuple &P, ptrdiff_t cells, const mpi::communicator &comm) {
        const ptrdiff_t n = std::get<0>(P), extra = n - 3 * cells, p = comm.size;
        std::vector<ptrdiff_t> renum(n), ptr(1, 0), col;
        std::vector<double> val;

        ptrdiff_t next = 0;
        active = 0;
        for(int r = 0; r < p; ++r) {
            auto take = [&](ptrdiff_t beg, ptrdiff_t end) {
                for(ptrdiff_t i = beg; i < end; ++i) {
                    renum[i] = next++;
                    if (r == comm.rank) unknowns.push_back(i);
                }
            };
            take(3 * (cells * r * (r + 1) / (p * (p + 1))), 3 * (cells * (r + 1) * (r + 2) / (p * (p + 1))));
            if (r == comm.rank) active = unknowns.size();
            take(3 * cells + extra * r / p, 3 * cells + extra * (r + 1) / p);
        }

        for(ptrdiff_t i : unknowns) {
            for(ptrdiff_t j = std::get<1>(P)[i]; j < std::get<1>(P)[i+1]; ++j) {
                col.push_back(renum[std::get<2>(P)[j]]);
                val.push_back(std::get<3>(P)[j]);
            }
            ptr.push_back(col.size());
        }
        A = Tuple(unknowns.size(), ptr, col, val);
    }

    std::vector<double> part(const std::vector<double> &f) const {
        std::vector<double> x;
        for(ptrdiff_t i : unknowns) x.push_back(f[i]);
        return x;
    }

    std::vector<double> gather(const std::vector<double> &x, size_t n, MPI_Comm comm) const {
        std::vector<double> loc(n, 0.0), glob(n);
        for(size_t i = 0; i < unknowns.size(); ++i) loc[unknowns[i]] = x[i];
        MPI_Allreduce(loc.data(), glob.data(), n, MPI_DOUBLE, MPI_SUM, comm);
        return glob;
    }
};

// The matrix in the format of the backend, sorted by columns.
Tuple sorted(const Tuple &A) {
    Tuple B = A;
    for(ptrdiff_t i = 0; i < std::get<0>(A); ++i)
        amgcl::detail::sort_row(
                &std::get<2>(B)[0] + std::get<1>(B)[i],
                &std::get<3>(B)[0] + std::get<1>(B)[i],
                std::get<1>(B)[i+1] - std::get<1>(B)[i]);
    return B;
}

const Tuple& as(const Tuple &A, S1) { return A; }
auto as(const Tuple &A, S3) -> decltype(amgcl::adapter::block_matrix<Block>(A)) {
    return amgcl::adapter::block_matrix<Block>(A);
}

template <class Vec>
auto view(Vec &x, S1) -> decltype(amgcl::make_iterator_range(x.data(), x.data())) {
    return amgcl::make_iterator_range(x.data(), x.data() + x.size());
}

template <class T> struct rhs3 { typedef amgcl::static_matrix<double, 3, 1> type; };
template <class T> struct rhs3<const T> { typedef const amgcl::static_matrix<double, 3, 1> type; };

template <class T>
amgcl::iterator_range<typename rhs3<T>::type*> view3(T *x, size_t n) {
    auto p = reinterpret_cast<typename rhs3<T>::type*>(x);
    return amgcl::make_iterator_range(p, p + n / 3);
}
inline auto view(std::vector<double> &x, S3) -> decltype(view3(x.data(), 0)) { return view3(x.data(), x.size()); }
inline auto view(const std::vector<double> &x, S3) -> decltype(view3(x.data(), 0)) { return view3(x.data(), x.size()); }

double difference(const std::vector<double> &a, const std::vector<double> &b) {
    double d = 0, s = 0;
    for(size_t i = 0; i < a.size(); ++i) {
        d += (a[i] - b[i]) * (a[i] - b[i]);
        s += b[i] * b[i];
    }
    return std::sqrt(d / s);
}

// SPAI(0) does not depend on the partitioning, so a single application should
// be the same. BE is the backend for the elliptic unknowns.
template <class BE, class BS>
void same_as_serial(const mpi::communicator &comm, const std::string &name, int extra) {
    typedef amgcl::preconditioner::cptr<serial_spai0<BE>, serial_spai0<BS>> Serial;
    typedef mpi::cptr<mpi_spai0<BE>, mpi_spai0<BS>> Mpi;

    const int m = 13;
    const Tuple A = thermal(m, 2.0, extra), B = thermal(m, 20.0, extra, 3.0);
    const std::vector<double> f = rhs(A);
    const local_problem a(A, m * m, comm), b(B, m * m, comm);
    const Tuple Al = sorted(a.A), Bl = sorted(b.A);
    const std::vector<double> fl = a.part(f);

    typename Serial::params sprm;
    typename Mpi::params mprm;
    sprm.block_size = mprm.block_size = 3;
    if (extra) {
        sprm.active_rows = 3 * m * m;
        mprm.active_rows = a.active;
    }

    Serial S(as(A, BS()), sprm);
    Mpi    M(comm, as(Al, BS()), mprm);

    auto compare = [&](const std::string &what) {
        std::vector<double> x(f.size()), y(fl.size());
        auto X = view(x, BS());
        auto Y = view(y, BS());
        S.apply(view(f, BS()), X);
        M.apply(view(fl, BS()), Y);
        check(comm, difference(a.gather(y, x.size(), comm), x) < 1e-12, name + what);
    };

    compare("");
    S.rebuild(as(B, BS()));
    M.rebuild(as(Bl, BS()));
    compare(", rebuild");
}

template <class Solver>
size_t solve(const mpi::communicator &comm, const Solver &S, const Tuple &A, const local_problem &loc, const std::string &what) {
    typedef typename Solver::backend_type B;
    const std::vector<double> f = rhs(A), fl = loc.part(f);
    std::vector<double> x(fl.size(), 0.0);
    auto X = view(x, B());
    const size_t iters = std::get<0>(S(view(fl, B()), X));
    check(comm, residual(A, f, loc.gather(x, f.size(), comm)) < 1e-6, what + ": residual");
    return iters;
}

typedef mpi::make_solver<mpi::cptr<mpi_amg<S2>, mpi_ilu0<S3>>, mpi::solver::bicgstab<S3>> Solver;

void convergence(const mpi::communicator &comm) {
    typedef amgcl::make_solver<
        amgcl::preconditioner::cptr<serial_amg<S2>, serial_ilu0<S3>>, amgcl::solver::bicgstab<S3>
        > Serial;

    const int m = 64;
    for(double k : {1.0, 100.0}) {
        const Tuple A = thermal(m, k);
        const std::vector<double> f = rhs(A);
        std::vector<double> x(f.size(), 0.0);
        auto X = view(x, S3());
        const size_t n1 = std::get<0>(Serial(as(A, S3()))(view(f, S3()), X));

        const local_problem loc(A, m * m, comm);
        const std::string name = "conductivity " + std::to_string(k);
        const size_t n = solve(comm, Solver(comm, as(sorted(loc.A), S3())), A, loc, name);
        if (comm.rank == 0) std::cout << name << ": " << n << " iterations, serial " << n1 << std::endl;
        check(comm, n <= n1 + (comm.size == 1 ? 1 : n1 / 2 + 3), name + ": iterations");
    }
}

void rebuild(const mpi::communicator &comm) {
    const int m = 32;
    const Tuple A = thermal(m, 5.0), B = thermal(m, 20.0, 0, 3.0);
    const local_problem a(A, m * m, comm), b(B, m * m, comm);
    const Tuple Al = sorted(a.A), Bl = sorted(b.A);

    Solver::params prm;
    prm.precond.eprecond.allow_rebuild = true;
    Solver S(comm, as(Al, S3()), prm);
    solve(comm, S, A, a, "rebuild, first");
    S.precond().rebuild(as(Bl, S3()));
    const size_t n1 = solve(comm, S, B, b, "rebuild, second");
    const size_t n2 = solve(comm, Solver(comm, as(Bl, S3()), prm), B, b, "rebuild, new");
    check(comm, n1 <= n2 + 3, "rebuild: iterations");

    // Another pattern in the last of the processes: each row of its last cell
    // loses the first value.
    Tuple C = Bl;
    if (comm.rank + 1 == comm.size) {
        const ptrdiff_t n = std::get<0>(Bl);
        std::get<1>(C).assign(1, 0); std::get<2>(C).clear(); std::get<3>(C).clear();
        for(ptrdiff_t i = 0; i < n; ++i) {
            for(ptrdiff_t j = std::get<1>(Bl)[i] + (i + 3 >= n ? 3 : 0); j < std::get<1>(Bl)[i+1]; ++j) {
                std::get<2>(C).push_back(std::get<2>(Bl)[j]);
                std::get<3>(C).push_back(std::get<3>(Bl)[j]);
            }
            std::get<1>(C).push_back(std::get<2>(C).size());
        }
    }
    check(comm, !S.precond().try_rebuild(as(C, S3())), "try_rebuild with another pattern");
    check_throw(comm, "rebuild with another pattern", [&]() { S.precond().rebuild(as(C, S3())); });
    check(comm, solve(comm, S, B, b, "rebuild, intact") == n1, "intact after the error");
}

void runtime_and_scalar(const mpi::communicator &comm) {
    typedef mpi::make_solver<
        mpi::cptr<mpi_amg<S2>, amgcl::runtime::mpi::preconditioner<S1>>, mpi::solver::bicgstab<S1>
        > Scalar;

    const int m = 32, extra = 8;
    const Tuple A = thermal(m, 10.0, extra);
    const local_problem loc(A, m * m, comm);

    boost::property_tree::ptree prm;
    prm.put("precond.block_size", 3);
    prm.put("precond.active_rows", loc.active);
    prm.put("precond.eprecond.coarse_enough", 100);
    prm.put("precond.sprecond.class", "relaxation");
    prm.put("precond.sprecond.type", "ilu0");
    const Scalar S(comm, sorted(loc.A), prm);
    check(comm, solve(comm, S, A, loc, "scalar") <= 20, "scalar: iterations");

    // Wrong in one of the processes only
    if (comm.rank == 0) prm.put("precond.active_rows", loc.active - 1);
    check_throw(comm, "wrong number of active rows", [&]() { Scalar(comm, sorted(loc.A), prm); });
}

int main(int argc, char *argv[]) {
    mpi::init init(&argc, &argv);
    mpi::communicator comm(MPI_COMM_WORLD);

    for(int extra : {0, 7}) {
        same_as_serial<S2, S1>(comm, "2 elliptic, scalar", extra);
        same_as_serial<S1, S1>(comm, "1 elliptic, scalar", extra);
    }
    same_as_serial<S2, S3>(comm, "2 elliptic, blocks", 0);
    same_as_serial<S1, S3>(comm, "1 elliptic, blocks", 0);
    same_as_serial<S3, S3>(comm, "3 elliptic, blocks", 0);

    convergence(comm);
    rebuild(comm);
    runtime_and_scalar(comm);

    if (comm.rank == 0) std::cout << (failed ? "FAILED" : "OK") << std::endl;
    return failed;
}
