// Checks that a distributed AMG hierarchy may be rebuilt with any smoother.
#include <algorithm>
#include <cmath>
#include <iostream>
#include <memory>
#include <string>
#include <tuple>
#include <vector>

#include <boost/property_tree/ptree.hpp>

#include <amgcl/backend/builtin.hpp>
#include <amgcl/adapter/crs_tuple.hpp>
#include <amgcl/mpi/distributed_matrix.hpp>
#include <amgcl/mpi/make_solver.hpp>
#include <amgcl/mpi/amg.hpp>
#include <amgcl/mpi/coarsening/runtime.hpp>
#include <amgcl/mpi/relaxation/runtime.hpp>
#include <amgcl/mpi/direct_solver/runtime.hpp>
#include <amgcl/mpi/partition/runtime.hpp>
#include <amgcl/mpi/solver/runtime.hpp>
#include <amgcl/profiler.hpp>

#include "sample_problem.hpp"

namespace amgcl { profiler<> prof; }

typedef amgcl::backend::builtin<double> Backend;

typedef amgcl::mpi::amg<
    Backend,
    amgcl::runtime::mpi::coarsening::wrapper<Backend>,
    amgcl::runtime::mpi::relaxation::wrapper<Backend>,
    amgcl::runtime::mpi::direct::solver<double>,
    amgcl::runtime::mpi::partition::wrapper<Backend>
    > AMG;

// Local strip of a global problem.
struct strip {
    std::vector<ptrdiff_t> ptr, col;
    std::vector<double>    val;

    // Every skip-th row looses its connection to the next point.
    strip(const amgcl::mpi::communicator &comm, double anisotropy, int skip = 0) : ptr(1, 0) {
        std::vector<ptrdiff_t> gptr, gcol;
        std::vector<double>    gval, grhs;
        ptrdiff_t n = sample_problem(20, gval, gcol, gptr, grhs, anisotropy);

        ptrdiff_t beg = n * comm.rank / comm.size;
        ptrdiff_t end = n * (comm.rank + 1) / comm.size;

        for(ptrdiff_t i = beg; i < end; ++i) {
            for(ptrdiff_t j = gptr[i]; j < gptr[i+1]; ++j) {
                if (skip && i % skip == 0 && gcol[j] == i + 1) continue;
                col.push_back(gcol[j]);
                val.push_back(gval[j]);
            }
            ptr.push_back(col.size());
        }
    }

    std::shared_ptr< amgcl::mpi::distributed_matrix<Backend> >
    matrix(const amgcl::mpi::communicator &comm) const {
        ptrdiff_t n = ptr.size() - 1;
        return std::make_shared< amgcl::mpi::distributed_matrix<Backend> >(
                comm, std::tie(n, ptr, col, val));
    }
};

// Relative difference between the results of two preconditioners.
double difference(const amgcl::mpi::communicator &comm, const AMG &a, const AMG &b, ptrdiff_t n) {
    Backend::vector f(n), x(n), y(n);
    for(ptrdiff_t i = 0; i < n; ++i) f[i] = 1 + 0.5 * std::sin(1.0 * i);

    a.apply(f, x);
    b.apply(f, y);

    double norm = 0, diff = 0;
    for(ptrdiff_t i = 0; i < n; ++i) {
        norm = std::max(norm, std::abs(x[i]));
        diff = std::max(diff, std::abs(x[i] - y[i]));
    }
    norm = comm.reduce(MPI_MAX, norm);
    diff = comm.reduce(MPI_MAX, diff);

    return norm > 0 ? diff / norm : 1.0;
}

// The coarse matrices should not depend on the way those were computed: by the
// usual setup, by the setup that saves the sparsity patterns, by a rebuild with
// the saved patterns, or by a rebuild after the patterns have changed.
int test_patterns(const amgcl::mpi::communicator &comm, const std::string &coarsening, bool merge,
        bool one_point = false)
{
    boost::property_tree::ptree prm;
    prm.put("coarse_enough", 50);
    prm.put("coarsening.type", coarsening);
    prm.put("relax.type", "spai0");
    prm.put("repart.type", "merge");
    prm.put("repart.enable", merge);
    prm.put("repart.min_per_proc", 100000);
    prm.put("repart.shrink_ratio", 2);

    if (one_point) {
        prm.put("coarsening.one_point", true);
        prm.put("coarsening.drop_r", 0.05);
        // The removed entries are selected by the setup, but by the first rebuild
        // on the merged levels, so there the result depends on its matrix.
        prm.put("coarsening.drop_a", merge ? 0 : 0.01);
    }

    boost::property_tree::ptree keep = prm;
    keep.put("allow_rebuild", true);

    strip s1(comm, 1.0), s2(comm, 0.9), s3(comm, 1.1), s4(comm, 0.9, 7);
    const ptrdiff_t n = s1.ptr.size() - 1;

    int failed = 0;
    auto check = [&](const AMG &a, const AMG &b, const char *what) {
        const double d = difference(comm, a, b, n);
        if (!(d < 1e-12)) {
            ++failed;
            if (comm.rank == 0)
                std::cout << coarsening << (merge ? ", merged domains, " : ", ")
                    << what << ": " << d << std::endl;
        }
    };

    AMG a(comm, s1.matrix(comm), prm), b(comm, s1.matrix(comm), keep), c(comm, s1.matrix(comm), keep);
    check(a, b, "setup");

    b.rebuild(s1.matrix(comm));
    check(a, b, "rebuild with the same matrix");

    b.rebuild(s2.matrix(comm));
    b.rebuild(s3.matrix(comm));
    b.rebuild(s2.matrix(comm));
    c.rebuild(s2.matrix(comm));
    check(b, c, "several rebuilds");

    AMG d(comm, s1.matrix(comm), keep);
    b.rebuild(s4.matrix(comm));
    d.rebuild(s4.matrix(comm));
    check(b, d, "changed pattern");

    b.rebuild(s2.matrix(comm));
    check(b, c, "restored pattern");

    // The positions of the terms are saved again.
    b.rebuild(s1.matrix(comm));
    b.rebuild(s3.matrix(comm));
    b.rebuild(s2.matrix(comm));
    check(b, c, "several rebuilds after that");

    return failed;
}

int main(int argc, char *argv[]) {
    amgcl::mpi::init mpi(&argc, &argv);
    amgcl::mpi::communicator comm(MPI_COMM_WORLD);

    typedef amgcl::mpi::make_solver<
        AMG, amgcl::runtime::mpi::solver::wrapper<Backend>
        > Solver;

    // Local strip of the global problem.
    std::vector<ptrdiff_t> gptr, gcol, ptr(1, 0), col;
    std::vector<double>    gval, grhs, val;
    ptrdiff_t n = sample_problem(24, gval, gcol, gptr, grhs);

    ptrdiff_t beg = n * comm.rank / comm.size;
    ptrdiff_t end = n * (comm.rank + 1) / comm.size;

    for(ptrdiff_t i = beg; i < end; ++i) {
        for(ptrdiff_t j = gptr[i]; j < gptr[i+1]; ++j) {
            col.push_back(gcol[j]);
            val.push_back(gval[j]);
        }
        ptr.push_back(col.size());
    }

    ptrdiff_t chunk = end - beg;
    auto A = std::tie(chunk, ptr, col, val);
    std::vector<double> rhs(chunk, 1.0);

    int failed = 0;

    for(auto coarsening : {"aggregation", "smoothed_aggregation"}) {
        for(auto relaxation : {"spai0", "ilu0", "iluk", "ilut", "gauss_seidel", "damped_jacobi"}) {
            boost::property_tree::ptree prm;
            prm.put("precond.coarse_enough", 200);
            prm.put("precond.allow_rebuild", true);
            prm.put("precond.coarsening.type", coarsening);
            prm.put("precond.relax.type", relaxation);
            prm.put("solver.type", "bicgstab");

            Solver S(comm, A, prm);

            size_t iters0, iters1;
            double error0, error1;

            std::vector<double> x(chunk, 0.0);
            std::tie(iters0, error0) = S(rhs, x);

            // Rebuild with the same matrix twice, this should not change anything.
            for(int k = 0; k < 2; ++k)
                S.precond().rebuild(std::make_shared< amgcl::mpi::distributed_matrix<Backend> >(comm, A));

            std::fill(x.begin(), x.end(), 0.0);
            std::tie(iters1, error1) = S(rhs, x);

            if (error0 > 1e-8 || error1 > 1e-8 || iters0 != iters1) {
                ++failed;
                if (comm.rank == 0)
                    std::cout << coarsening << "/" << relaxation << ": "
                        << iters0 << " (" << error0 << ") -> "
                        << iters1 << " (" << error1 << ")" << std::endl;
            }
        }
    }

    for(auto coarsening : {"aggregation", "smoothed_aggregation", "smoothed_aggr_emin", "ruge_stuben", "lair", "quality_aggregation"})
        for(bool merge : {false, true})
            failed += test_patterns(comm, coarsening, merge);

    for(bool merge : {false, true})
        failed += test_patterns(comm, "lair", merge, /*one_point*/true);

    return failed;
}
