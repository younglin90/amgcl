// The K-cycle and the aggregation with quality control in the distributed AMG.
#include <cmath>
#include <functional>
#include <iostream>
#include <map>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <boost/property_tree/ptree.hpp>

#include <amgcl/backend/builtin.hpp>
#include <amgcl/value_type/static_matrix.hpp>
#include <amgcl/adapter/crs_tuple.hpp>
#include <amgcl/mpi/util.hpp>
#include <amgcl/mpi/distributed_matrix.hpp>
#include <amgcl/mpi/make_solver.hpp>
#include <amgcl/mpi/preconditioner.hpp>
#include <amgcl/mpi/amg.hpp>
#include <amgcl/mpi/coarsening/smoothed_aggregation.hpp>
#include <amgcl/mpi/relaxation/spai0.hpp>
#include <amgcl/mpi/solver/runtime.hpp>

#include "convection_diffusion.hpp"

static int errors = 0;

#define CHECK(cond) do { if (!(cond)) { ++errors; \
    std::cerr << __FILE__ << ":" << __LINE__ << ": failed: " #cond << std::endl; } } while(0)

// Counts calls to MPI_Allreduce with the MPI profiling interface.
static int reductions = 0;
extern "C" int MPI_Allreduce(const void *s, void *r, int n, MPI_Datatype t, MPI_Op op, MPI_Comm c) {
    ++reductions;
    return PMPI_Allreduce(s, r, n, t, op, c);
}

template <class T> struct entry {
    static T get(double v) { return static_cast<T>(v); }
};

template <class T> struct entry< amgcl::static_matrix<T, 2, 2> > {
    static amgcl::static_matrix<T, 2, 2> get(double v) {
        amgcl::static_matrix<T, 2, 2> a;
        a(0, 0) = v; a(1, 1) = 2 * v;
        a(0, 1) = a(1, 0) = 0.1 * v;
        return a;
    }
};

template <class T>
struct test {
    typedef amgcl::backend::builtin<T> Backend;
    typedef typename amgcl::math::rhs_of<T>::type rhs_type;
    typedef amgcl::mpi::make_solver<
        amgcl::runtime::mpi::preconditioner<Backend>,
        amgcl::runtime::mpi::solver::wrapper<Backend>
        > Solver;

    amgcl::mpi::communicator comm;

    // Local part of the system matrix.
    void matrix(double peclet, std::vector<ptrdiff_t> &ptr, std::vector<ptrdiff_t> &col, std::vector<T> &val) {
        std::vector<ptrdiff_t> gptr, gcol;
        std::vector<double> gval;
        const ptrdiff_t n = convection_diffusion(24, peclet, true, gptr, gcol, gval);
        const ptrdiff_t beg = n * comm.rank / comm.size, end = n * (comm.rank + 1) / comm.size;

        ptr.assign(1, 0); col.clear(); val.clear();
        for(ptrdiff_t i = beg; i < end; ++i) {
            for(ptrdiff_t j = gptr[i]; j < gptr[i+1]; ++j) {
                col.push_back(gcol[j]);
                val.push_back(entry<T>::get(gval[j]));
            }
            ptr.push_back(col.size());
        }
    }

    test(amgcl::mpi::communicator comm) : comm(comm) {
        for(std::string coarsening : {"quality_aggregation", "smoothed_aggregation"}) {
            for(double peclet : {0.0, 10.0, 1e4}) {
                int r0, r1;
                run(coarsening, "standard", peclet, r0, false);
                run(coarsening, "kappa",    peclet, r1, false);
                CHECK(r0 == r1);

                run(coarsening, "krylov", peclet, r1, coarsening == "quality_aggregation");
                CHECK(r1 > r0);
                CHECK(r1 <= r0 + max_reductions);
            }
        }
    }

    int max_reductions;

    // Returns number of the reductions per application of the preconditioner.
    void run(const std::string &coarsening, const std::string &cycle, double peclet, int &nred, bool fast) {
        std::vector<ptrdiff_t> ptr, col;
        std::vector<T> val;
        matrix(peclet, ptr, col, val);
        const ptrdiff_t n = ptr.size() - 1;

        boost::property_tree::ptree prm;
        prm.put("solver.type", "fgmres");
        prm.put("solver.tol", 1e-8);
        prm.put("precond.class", "amg");
        prm.put("precond.coarsening.type", coarsening);
        prm.put("precond.relax.type", "ilu0");
        prm.put("precond.cycle.type", cycle);
        prm.put("precond.cycle.kappa", 2);
        prm.put("precond.coarse_enough", 100);
        prm.put("precond.allow_rebuild", true);

        Solver solve(comm, std::tie(n, ptr, col, val), prm);

        std::vector<rhs_type> rhs(n, amgcl::math::constant<rhs_type>(1));
        typename Backend::vector f(rhs), x(n), r(n);
        amgcl::mpi::inner_product dot(comm);

        for(int pass = 0; pass < 2; ++pass) {
            amgcl::backend::clear(x);
            size_t iters;
            double error;
            std::tie(iters, error) = solve(f, x);

            amgcl::backend::residual(f, solve.system_matrix(), x, r);
            const double true_error = std::sqrt(dot(r, r) / dot(f, f));

            if (comm.rank == 0)
                std::cout << coarsening << " " << cycle << " Pe " << peclet
                    << ": " << iters << " iterations, error " << true_error << std::endl;

            CHECK(true_error < 1.1e-8);
            if (fast) CHECK(iters <= 20);

            // The transfer operators are the ones for the original matrix.
            matrix(1.1 * peclet, ptr, col, val);
            solve.precond().rebuild(std::tie(n, ptr, col, val));
        }

        reductions = 0;
        solve.precond().apply(f, x);
        nred = reductions;

        // There are at most i visits to level i with kappa = 2, and at most two
        // reductions per visit. The hierarchies here have at most 7 levels.
        max_reductions = 2 * (1 + 2 + 3 + 4 + 5 + 6);
    }
};

// Counts the sweeps of the relaxation on each of the levels.
static std::map<ptrdiff_t, std::pair<int, int>, std::greater<ptrdiff_t>> sweeps;

template <class B>
struct counting : public amgcl::mpi::relaxation::spai0<B> {
    typedef amgcl::mpi::relaxation::spai0<B> Base;
    using Base::Base;

    template <class A, class F, class X, class T>
    void apply_pre(const A &a, const F &f, X &x, T &t) const {
        ++sweeps[a.glob_rows()].first;
        Base::apply_pre(a, f, x, t);
    }
    template <class A, class F, class X, class T>
    void apply_pre_zero(const A &a, const F &f, X &x, T &t) const {
        ++sweeps[a.glob_rows()].first;
        Base::apply_pre_zero(a, f, x, t);
    }
    template <class A, class F, class X, class T>
    void apply_post(const A &a, const F &f, X &x, T &t) const {
        ++sweeps[a.glob_rows()].second;
        Base::apply_post(a, f, x, t);
    }
};

void sweeps_per_level(amgcl::mpi::communicator comm) {
    typedef amgcl::backend::builtin<double> Backend;
    typedef amgcl::mpi::amg<
        Backend, amgcl::mpi::coarsening::smoothed_aggregation<Backend>, counting<Backend>
        > AMG;

    std::vector<ptrdiff_t> gptr, gcol, ptr(1, 0), col;
    std::vector<double> gval, val;
    const ptrdiff_t N = convection_diffusion(20, 0, true, gptr, gcol, gval);
    const ptrdiff_t beg = N * comm.rank / comm.size, end = N * (comm.rank + 1) / comm.size;
    const ptrdiff_t n = end - beg;
    for(ptrdiff_t i = beg; i < end; ++i) {
        col.insert(col.end(), gcol.begin() + gptr[i], gcol.begin() + gptr[i+1]);
        val.insert(val.end(), gval.begin() + gptr[i], gval.begin() + gptr[i+1]);
        ptr.push_back(col.size());
    }

    AMG::params prm;
    prm.npre  = {1, 2, 0};
    prm.npost = {2, 1, 3};
    prm.coarse_enough = 10;
    prm.direct_coarse = false;

    AMG P(comm, std::tie(n, ptr, col, val), prm);
    Backend::vector f(std::vector<double>(n, 1.0)), x(n);
    P.apply(f, x);

    size_t level = 0;
    for(auto &s : sweeps) {
        CHECK(s.second.first  == static_cast<int>(prm.npre[level]));
        CHECK(s.second.second == static_cast<int>(prm.npost[level]));
        ++level;
    }
    CHECK(level >= 3);
}

int main(int argc, char *argv[]) {
    amgcl::mpi::init mpi(&argc, &argv);
    amgcl::mpi::communicator world(MPI_COMM_WORLD);

    sweeps_per_level(world);

    test<double> scalar(world);
    test< amgcl::static_matrix<double, 2, 2> > block(world);

    MPI_Allreduce(MPI_IN_PLACE, &errors, 1, MPI_INT, MPI_SUM, world);
    return errors != 0;
}
