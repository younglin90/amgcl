// The distributed relaxation gives the same result as the shared memory version.
#include <algorithm>
#include <cmath>
#include <iostream>
#include <string>
#include <tuple>
#include <vector>

#include <boost/property_tree/ptree.hpp>

#include <amgcl/backend/builtin.hpp>
#include <amgcl/adapter/crs_tuple.hpp>
#include <amgcl/relaxation/runtime.hpp>
#include <amgcl/mpi/util.hpp>
#include <amgcl/mpi/distributed_matrix.hpp>
#include <amgcl/mpi/make_solver.hpp>
#include <amgcl/mpi/preconditioner.hpp>
#include <amgcl/mpi/relaxation/runtime.hpp>
#include <amgcl/mpi/solver/runtime.hpp>

#include "convection_diffusion.hpp"

static int errors = 0;

#define CHECK(cond) do { if (!(cond)) { ++errors; \
    std::cerr << __FILE__ << ":" << __LINE__ << ": failed: " #cond << std::endl; } } while(0)

typedef amgcl::backend::builtin<double> Backend;
typedef boost::property_tree::ptree     ptree;

struct problem {
    amgcl::mpi::communicator comm;
    ptrdiff_t n, beg, end;
    std::vector<ptrdiff_t> gptr, gcol, ptr, col;
    std::vector<double> gval, val;

    problem(amgcl::mpi::communicator comm, int m, double peclet) : comm(comm) {
        n   = convection_diffusion(m, peclet, true, gptr, gcol, gval);
        beg = n * comm.rank / comm.size;
        end = n * (comm.rank + 1) / comm.size;
        ptr.assign(1, 0);
        for(ptrdiff_t i = beg; i < end; ++i) {
            col.insert(col.end(), gcol.begin() + gptr[i], gcol.begin() + gptr[i+1]);
            val.insert(val.end(), gval.begin() + gptr[i], gval.begin() + gptr[i+1]);
            ptr.push_back(col.size());
        }
    }
};

typedef amgcl::backend::numa_vector<double> vec;

// Compares the local part of the vector.
double difference(const problem &p, const vec &loc, const vec &glob) {
    double d = 0, s = 0;
    for(ptrdiff_t i = p.beg; i < p.end; ++i) {
        d = std::max(d, std::abs(loc[i - p.beg] - glob[i]));
        s = std::max(s, std::abs(glob[i]));
    }
    double g[2] = {d, s};
    MPI_Allreduce(MPI_IN_PLACE, g, 2, MPI_DOUBLE, MPI_MAX, p.comm);
    return g[0] / g[1];
}

void same_as_serial(const problem &p, const ptree &prm) {
    amgcl::backend::crs<double> G(std::tie(p.n, p.gptr, p.gcol, p.gval));
    amgcl::runtime::relaxation::wrapper<Backend> S(G, prm);

    ptrdiff_t m = p.end - p.beg;
    amgcl::mpi::distributed_matrix<Backend> A(p.comm, std::tie(m, p.ptr, p.col, p.val), m);
    amgcl::runtime::mpi::relaxation::wrapper<Backend> D(A, prm);
    A.move_to_backend();

    vec gb(p.n), gx(p.n), gt(p.n), b(m), x(m), t(m);
    auto init = [&]() {
        for(ptrdiff_t i = 0; i < p.n; ++i) {
            gb[i] = std::sin(0.1 * i);
            gx[i] = std::cos(0.3 * i);
        }
        for(ptrdiff_t i = 0; i < m; ++i) {
            b[i] = gb[i + p.beg];
            x[i] = gx[i + p.beg];
        }
    };

    init(); S.apply_pre(G, gb, gx, gt);      D.apply_pre(A, b, x, t);      CHECK(difference(p, x, gx) < 1e-12);
    init(); S.apply_pre_zero(G, gb, gx, gt); D.apply_pre_zero(A, b, x, t); CHECK(difference(p, x, gx) < 1e-12);
    init(); S.apply_post(G, gb, gx, gt);     D.apply_post(A, b, x, t);     CHECK(difference(p, x, gx) < 1e-12);
    init(); S.apply(G, gb, gx);              D.apply(A, b, x);             CHECK(difference(p, x, gx) < 1e-12);
}

size_t solve(const problem &p, const ptree &relax, const std::string &solver) {
    typedef amgcl::mpi::make_solver<
        amgcl::runtime::mpi::preconditioner<Backend>,
        amgcl::runtime::mpi::solver::wrapper<Backend>
        > Solver;

    ptree prm;
    prm.put("precond.class", "amg");
    prm.put_child("precond.relax", relax);
    prm.put("solver.type", solver);

    ptrdiff_t m = p.end - p.beg;
    Solver S(p.comm, std::tie(m, p.ptr, p.col, p.val), prm);
    std::vector<double> f(m, 1.0), x(m, 0.0);
    size_t iters; double error;
    std::tie(iters, error) = S(f, x);
    CHECK(error < 1e-8);
    if (p.comm.rank == 0)
        std::cout << relax.get("type", "") << ": " << iters << " iterations" << std::endl;
    return iters;
}

void test_chebyshev(amgcl::mpi::communicator comm) {
    problem p(comm, 16, 0.0);
    for(int kind : {1, 4}) {
        for(bool optimal : {false, true}) {
            for(bool l1 : {false, true}) {
                for(unsigned degree : {1, 3}) {
                    ptree prm;
                    prm.put("type",    "chebyshev");
                    prm.put("degree",  degree);
                    prm.put("kind",    kind);
                    prm.put("optimal", optimal);
                    prm.put("l1",      l1);
                    same_as_serial(p, prm);
                }
            }
        }
        ptree prm;
        prm.put("type",    "chebyshev");
        prm.put("degree",  2);
        prm.put("kind",    kind);
        prm.put("optimal", true);
        prm.put("l1",      true);
        CHECK(solve(p, prm, "cg") <= 15);
    }
}

void test_fsai(amgcl::mpi::communicator comm) {
    for(double peclet : {0.0, 10.0, 1e4}) {
        problem p(comm, 16, peclet);
        for(unsigned max_row : {0, 2, 10}) {
            ptree prm;
            prm.put("type",    "fsai");
            prm.put("max_row", max_row);
            same_as_serial(p, prm);
        }
        ptree prm;
        prm.put("type", "fsai");
        CHECK(solve(p, prm, peclet > 0 ? "bicgstab" : "cg") <= 20);
    }
}

int main(int argc, char *argv[]) {
    amgcl::mpi::init mpi(&argc, &argv);
    amgcl::mpi::communicator comm(MPI_COMM_WORLD);

    test_chebyshev(comm);
    test_fsai(comm);

    MPI_Allreduce(MPI_IN_PLACE, &errors, 1, MPI_INT, MPI_SUM, comm);
    if (comm.rank == 0) std::cout << (errors ? "FAILED" : "OK") << std::endl;
    return errors ? 1 : 0;
}
