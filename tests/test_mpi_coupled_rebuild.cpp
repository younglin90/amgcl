// Rebuild of the distributed composite preconditioners (CPR and Schur pressure
// correction) with the new values of the system matrix.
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
#include <amgcl/backend/builtin.hpp>
#include <amgcl/mpi/amg.hpp>
#include <amgcl/mpi/coarsening/aggregation.hpp>
#include <amgcl/mpi/coarsening/smoothed_aggregation.hpp>
#include <amgcl/mpi/cpr.hpp>
#include <amgcl/mpi/cpr_drs.hpp>
#include <amgcl/mpi/make_solver.hpp>
#include <amgcl/mpi/preconditioner.hpp>
#include <amgcl/mpi/relaxation/as_preconditioner.hpp>
#include <amgcl/mpi/relaxation/ilu0.hpp>
#include <amgcl/mpi/relaxation/spai0.hpp>
#include <amgcl/mpi/schur_pressure_correction.hpp>
#include <amgcl/mpi/solver/preonly.hpp>
#include <amgcl/mpi/util.hpp>
#include <amgcl/profiler.hpp>
#include <amgcl/value_type/static_matrix.hpp>

#include "reservoir_problem.hpp"
#include "stokes_problem.hpp"

namespace amgcl { profiler<> prof; }

namespace mpi = amgcl::mpi;

typedef amgcl::static_matrix<double, 3, 3> Block;
typedef amgcl::backend::builtin<double>    Scalar;
typedef amgcl::backend::builtin<Block>     Blocks;

template <class B>
using ilu0 = mpi::relaxation::as_preconditioner< mpi::relaxation::ilu0<B> >;

typedef mpi::amg<Scalar, mpi::coarsening::aggregation<Scalar>, mpi::relaxation::spai0<Scalar>>          plain_amg;
typedef mpi::amg<Scalar, mpi::coarsening::smoothed_aggregation<Scalar>, mpi::relaxation::spai0<Scalar>> smoothed_amg;

template <class P>
using once = mpi::make_solver<P, mpi::solver::preonly<Scalar>>;

static int failed = 0;

static void check(const mpi::communicator &comm, bool ok, const std::string &what) {
    if (!comm.reduce(MPI_MIN, static_cast<int>(ok))) {
        ++failed;
        if (comm.rank == 0) std::cout << "FAILED: " << what << std::endl;
    }
}

// The aggregates do not depend on the values of the matrix, so the rebuilt
// hierarchy is the same as the new one.
static void setup(plain_amg::params &prm) {
    prm.coarsening.aggr.eps_strong = 0;
    prm.coarse_enough = 20;
    prm.allow_rebuild = true;
}
static void setup(smoothed_amg::params &prm) { prm.coarse_enough = 20; prm.allow_rebuild = true; }
template <class P> void setup(P&) {}

// Result of a single application of the preconditioner.
template <class Precond>
std::vector<double> apply(const Precond &P, size_t n) {
    typedef typename Precond::backend_type::value_type value_type;
    typedef typename amgcl::math::rhs_of<value_type>::type rhs_type;
    const size_t m = n / amgcl::math::static_rows<value_type>::value;

    std::vector<double> f(n), x(n, 0.0);
    for(size_t i = 0; i < n; ++i) f[i] = 1 + std::sin(3.0 * i);

    amgcl::backend::numa_vector<rhs_type> F(m), X(m);
    std::copy_n(reinterpret_cast<const rhs_type*>(f.data()), m, F.data());
    P.apply(F, X);
    std::copy_n(X.data(), m, reinterpret_cast<rhs_type*>(x.data()));
    return x;
}

static double difference(const mpi::communicator &comm, const std::vector<double> &a, const std::vector<double> &b) {
    double d = 0, s = 0;
    for(size_t i = 0; i < a.size(); ++i) {
        d += (a[i] - b[i]) * (a[i] - b[i]);
        s += b[i] * b[i];
    }
    return std::sqrt(comm.reduce(MPI_SUM, d) / comm.reduce(MPI_SUM, s));
}

template <class Matrix> const Matrix& as(const Matrix &A, Scalar) { return A; }
template <class Matrix>
auto as(const Matrix &A, Blocks) -> decltype(amgcl::adapter::block_matrix<Block>(A)) {
    return amgcl::adapter::block_matrix<Block>(A);
}

template <class Precond, class M>
void check_rebuild(mpi::communicator comm, const std::string &name, const typename Precond::params &prm,
        const M &A, const M &B, const M &C, size_t n, bool exact)
{
    Precond P(comm, A, prm), Q(comm, B, prm);
    const std::vector<double> a = apply(P, n), b = apply(Q, n);
    check(comm, difference(comm, a, b) > 1e-3, name + ": the matrices differ");

    P.rebuild(A);
    check(comm, difference(comm, apply(P, n), a) < 1e-12, name + ": same matrix");

    P.rebuild(B);
    if (exact) check(comm, difference(comm, apply(P, n), b) < 1e-12, name + ": other matrix");

    P.rebuild(A);
    P.rebuild(B);
    if (exact) check(comm, difference(comm, apply(P, n), b) < 1e-12, name + ": repeated");

    // The pattern of C is different in the last of the processes only, and all
    // of them should know.
    const std::vector<double> before = apply(P, n);
    bool thrown = false;
    try { P.rebuild(C); } catch(const std::runtime_error&) { thrown = true; }
    check(comm, thrown, name + ": changed pattern");
    check(comm, apply(P, n) == before, name + ": intact after the error");

    // A copy should not notice the change.
    Precond S(P);
    P.rebuild(A);
    check(comm, apply(S, n) == before, name + ": copy");

    if (comm.rank == 0) std::cout << name << std::endl;
}

// Removes the last 3x3 block in the rows of the second cell.
static strip drop(const mpi::communicator &comm, strip A) {
    if (comm.rank + 1 == comm.size) {
        const ptrdiff_t n = std::get<0>(A);
        const std::vector<ptrdiff_t> ptr = std::get<1>(A), col = std::get<2>(A);
        const std::vector<double> val = std::get<3>(A);
        const ptrdiff_t last = col[ptr[4] - 1]; // coupling to the pressure only
        std::vector<ptrdiff_t> p(1, 0), c;
        std::vector<double> v;
        for(ptrdiff_t i = 0; i < n; ++i) {
            for(ptrdiff_t j = ptr[i]; j < ptr[i+1]; ++j) {
                if (i / 3 == 1 && col[j] == last) continue;
                c.push_back(col[j]);
                v.push_back(val[j]);
            }
            p.push_back(c.size());
        }
        A = std::make_tuple(n, p, c, v);
    }
    return A;
}

template <class Precond, class B>
void test_cpr(mpi::communicator comm, const std::string &name, bool wells, bool exact, typename Precond::params prm = typename Precond::params()) {
    // Uneven partitioning
    const ptrdiff_t m = 16;
    std::vector<ptrdiff_t> part(1, 0), dom;
    for(int i = 1; i <= comm.size; ++i)
        part.push_back(m * m * i * (i + 1) / (comm.size * (comm.size + 1)));

    const strip A1 = reservoir(m, part, wells, dom).part(dom[comm.rank], dom[comm.rank+1]);
    const strip A2 = reservoir(m, part, wells, dom, 0.7).part(dom[comm.rank], dom[comm.rank+1]);
    const strip A3 = drop(comm, A1);

    prm.block_size = 3;
    if (wells) prm.active_rows = 3 * (part[comm.rank+1] - part[comm.rank]);
    setup(prm.pprecond);
    check_rebuild<Precond>(comm, name + (wells ? ", active rows" : ""), prm,
            as(A1, B()), as(A2, B()), as(A3, B()), std::get<0>(A1), exact);
}

// Velocity and pressure are both split evenly between the processes.
static strip split(const problem<double> &p, const mpi::communicator &comm, std::vector<char> &pmask, bool change = false) {
    std::vector<ptrdiff_t> renum(p.n), unknowns, ptr(1, 0), col;
    std::vector<double> val;
    ptrdiff_t next = 0;
    for(int r = 0; r < comm.size; ++r) {
        auto take = [&](ptrdiff_t beg, ptrdiff_t n) {
            for(ptrdiff_t i = beg + n * r / comm.size; i < beg + n * (r + 1) / comm.size; ++i) {
                renum[i] = next++;
                if (r == comm.rank) unknowns.push_back(i);
            }
        };
        take(0, p.nu);
        take(p.nu, p.n - p.nu);
    }

    pmask.clear();
    for(ptrdiff_t i : unknowns) {
        for(ptrdiff_t j = p.ptr[i]; j < p.ptr[i+1]; ++j) {
            col.push_back(renum[p.col[j]]);
            val.push_back(p.val[j]);
        }
        if (change && i + 1 == static_cast<ptrdiff_t>(p.n)) {
            col.pop_back();
            val.pop_back();
        }
        ptr.push_back(col.size());
        pmask.push_back(i >= static_cast<ptrdiff_t>(p.nu));
    }
    return std::make_tuple(static_cast<ptrdiff_t>(unknowns.size()), ptr, col, val);
}

template <class Schur>
void test_schur(mpi::communicator comm, const std::string &name, typename Schur::params prm, bool exact) {
    const auto p1 = stokes(16, 0.05, 1.0), p2 = stokes(16, 0.2, 200.0);
    const strip A1 = split(p1, comm, prm.pmask), A2 = split(p2, comm, prm.pmask), A3 = split(p1, comm, prm.pmask, true);
    check_rebuild<Schur>(comm, name, prm, A1, A2, A3, std::get<0>(A1), exact);
}

int main(int argc, char *argv[]) {
    mpi::init init(&argc, &argv);
    mpi::communicator comm(MPI_COMM_WORLD);

    for(bool wells : {false, true}) {
        test_cpr< mpi::cpr<ilu0<Scalar>, ilu0<Scalar>>, Scalar >(comm, "cpr, ilu0", wells, true);
        test_cpr< mpi::cpr<plain_amg,    ilu0<Scalar>>, Scalar >(comm, "cpr, plain aggregation", wells, true);
        test_cpr< mpi::cpr<smoothed_amg, ilu0<Scalar>>, Scalar >(comm, "cpr, smoothed aggregation", wells, false);
        test_cpr< mpi::cpr_drs<plain_amg, ilu0<Scalar>>, Scalar >(comm, "cpr_drs", wells, true);
    }
    test_cpr< mpi::cpr<plain_amg,     ilu0<Blocks>>, Blocks >(comm, "cpr, blocks", false, true);
    test_cpr< mpi::cpr_drs<plain_amg, ilu0<Blocks>>, Blocks >(comm, "cpr_drs, blocks", false, true);

    {
        typedef mpi::schur_pressure_correction<once<ilu0<Scalar>>, once<ilu0<Scalar>>> Schur;
        for(int type = 1; type <= 3; ++type)
            for(int adjust_p = 0; adjust_p <= 2; ++adjust_p)
                for(int opt = 0; opt < 4; ++opt) {
                    Schur::params prm;
                    prm.type = type;
                    prm.adjust_p = adjust_p;
                    prm.approx_schur = opt & 1;
                    prm.simplec_dia  = opt & 2;
                    test_schur<Schur>(comm, "schur, type " + std::to_string(type) + ", adjust_p " +
                            std::to_string(adjust_p) + ", options " + std::to_string(opt), prm, true);
                }
    }
    {
        typedef mpi::schur_pressure_correction<once<plain_amg>, once<plain_amg>> Schur;
        Schur::params prm;
        prm.adjust_p = 1; // the pressure block itself is singular
        setup(prm.usolver.precond);
        setup(prm.psolver.precond);
        test_schur<Schur>(comm, "schur, plain aggregation", prm, true);
    }
    {
        typedef mpi::schur_pressure_correction<once<smoothed_amg>, once<ilu0<Scalar>>> Schur;
        Schur::params prm;
        setup(prm.usolver.precond);
        test_schur<Schur>(comm, "schur, smoothed aggregation", prm, false);
    }

    // Each class of the runtime preconditioner as the pressure solver.
    typedef mpi::cpr<
        amgcl::runtime::mpi::preconditioner<Scalar>,
        amgcl::runtime::mpi::preconditioner<Scalar>
        > Runtime;
    for(std::string c : {"amg", "amg-no-rebuild", "relaxation", "dummy", "nested"}) {
        boost::property_tree::ptree prm;
        prm.put("sprecond.class", "relaxation");
        prm.put("sprecond.type", "ilu0");

        const std::string amg = c == "nested" ? "pprecond.precond." : "pprecond.";
        if (c == "relaxation") {
            prm.put("pprecond.class", "relaxation");
            prm.put("pprecond.type", "spai0");
        } else if (c == "dummy") {
            prm.put("pprecond.class", "dummy");
        } else {
            if (c == "nested") {
                prm.put("pprecond.class", "nested");
                prm.put("pprecond.solver.type", "preonly");
            }
            prm.put(amg + "class", "amg");
            prm.put(amg + "coarsening.type", "aggregation");
            prm.put(amg + "coarsening.aggr.eps_strong", 0.0);
            prm.put(amg + "coarse_enough", 20);
            prm.put(amg + "allow_rebuild", c != "amg-no-rebuild");
        }
        test_cpr<Runtime, Scalar>(comm, "runtime, " + c, false, true, prm);
    }

    return failed;
}
