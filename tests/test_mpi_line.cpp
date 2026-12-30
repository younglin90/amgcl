// Distributed line relaxation and coarsening along the lines. Returns the number of failures.
#include <algorithm>
#include <cmath>
#include <iostream>
#include <string>
#include <tuple>
#include <vector>

#include <boost/property_tree/ptree.hpp>

#include <amgcl/backend/builtin.hpp>
#include <amgcl/backend/builtin_sell.hpp>
#include <amgcl/adapter/crs_tuple.hpp>
#include <amgcl/make_solver.hpp>
#include <amgcl/preconditioner/runtime.hpp>
#include <amgcl/solver/runtime.hpp>
#include <amgcl/mpi/make_solver.hpp>
#include <amgcl/mpi/amg.hpp>
#include <amgcl/mpi/coarsening/runtime.hpp>
#include <amgcl/mpi/direct_solver/runtime.hpp>
#include <amgcl/mpi/partition/runtime.hpp>
#include <amgcl/mpi/relaxation/runtime.hpp>
#include <amgcl/mpi/solver/runtime.hpp>
#include <amgcl/value_type/static_matrix.hpp>
#include <amgcl/profiler.hpp>

namespace amgcl { profiler<> prof; }

namespace mpi = amgcl::mpi;

static int failed = 0;

static void check(const mpi::communicator &comm, bool ok, const std::string &what) {
    if (!comm.reduce(MPI_MIN, static_cast<int>(ok))) {
        ++failed;
        if (comm.rank == 0) std::cout << "FAILED: " << what << std::endl;
    }
}

template <class T> T scalar(double v) { return v * amgcl::math::identity<T>(); }

// The pressure equation on m^3 cells with layers that grow from the wall by the
// factor of exp(beta). The value is only given at one of the sides. The columns of cells are numbered one after another
// when columns = true, and are only cut in a few places by the partitioning then.
// Otherwise those are cut by each of the boundaries between the processes.
template <class T>
struct problem {
    ptrdiff_t n;
    std::vector<ptrdiff_t> ptr, col;
    std::vector<T> val;

    problem(ptrdiff_t m, double beta, bool columns, int rank = 0, int size = 1) : ptr(1, 0) {
        std::vector<double> z(m + 1), h(m);
        for(ptrdiff_t k = 0; k <= m; ++k)
            z[k] = beta > 0 ? std::expm1(beta * k / m) / std::expm1(beta) : 1.0 * k / m;
        for(ptrdiff_t k = 0; k < m; ++k) h[k] = z[k+1] - z[k];
        const double d = 1.0 / m;

        const ptrdiff_t N = m * m * m, beg = N * rank / size, end = N * (rank + 1) / size;
        const ptrdiff_t sx = columns ? m : 1, sy = columns ? m * m : m, sz = columns ? 1 : m * m;

        n = end - beg;
        for(ptrdiff_t i = beg; i < end; ++i) {
            const ptrdiff_t k = i / sz % m;

            std::vector< std::pair<ptrdiff_t, double> > row;
            double dia = 0;
            auto add = [&](ptrdiff_t s, double v, double boundary) {
                const ptrdiff_t c = i / std::abs(s) % m + (s > 0 ? 1 : -1);
                const bool inside = c >= 0 && c < m;
                if (inside) row.emplace_back(i + s, -v);
                dia += inside ? v : boundary;
            };

            add(-sx, h[k], 0);
            add( sx, h[k], 0);
            add(-sy, h[k], 2 * h[k]);
            add( sy, h[k], 0);
            add(-sz, k         ? 2 * d * d / (h[k] + h[k-1]) : 0, 0);
            add( sz, k + 1 < m ? 2 * d * d / (h[k] + h[k+1]) : 0, 0);

            row.emplace_back(i, dia);
            std::sort(row.begin(), row.end());
            for(const auto &r : row) {
                col.push_back(r.first);
                val.push_back(scalar<T>(r.second));
            }
            ptr.push_back(col.size());
        }
    }

    std::tuple<
        const ptrdiff_t&, const std::vector<ptrdiff_t>&,
        const std::vector<ptrdiff_t>&, const std::vector<T>&
        >
    get() const { return std::tie(n, ptr, col, val); }
};

static boost::property_tree::ptree parameters(const char *coarsening, const char *relax, const char *solver) {
    boost::property_tree::ptree prm;
    prm.put("precond.coarsening.type", coarsening);
    prm.put("precond.relax.type", relax);
    prm.put("precond.allow_rebuild", true);
    prm.put("precond.coarse_enough", 200);
    prm.put("solver.type", solver);
    prm.put("solver.tol", 1e-8);
    return prm;
}

struct result {
    size_t iters, again;
    double error;
};

template <class PBackend, class SBackend, class T>
result run(const mpi::communicator &comm, const problem<T> &p, const boost::property_tree::ptree &prm) {
    typedef mpi::make_solver<
        mpi::amg<
            PBackend,
            amgcl::runtime::mpi::coarsening::wrapper<PBackend>,
            amgcl::runtime::mpi::relaxation::wrapper<PBackend>,
            amgcl::runtime::mpi::direct::solver<typename PBackend::value_type>,
            amgcl::runtime::mpi::partition::wrapper<PBackend>
            >,
        amgcl::runtime::mpi::solver::wrapper<SBackend>
        > Solver;

    typedef typename amgcl::math::rhs_of<T>::type rhs_type;

    Solver solve(comm, p.get(), prm);

    mpi::distributed_matrix<SBackend> A(comm, p.get(), p.n);
    A.move_to_backend();

    amgcl::backend::numa_vector<rhs_type> f(p.n), x(p.n), r(p.n);
    for(ptrdiff_t i = 0; i < p.n; ++i) {
        f[i] = amgcl::math::constant<rhs_type>(1);
        x[i] = amgcl::math::zero<rhs_type>();
    }

    result s;
    s.iters = std::get<0>(solve(A, f, x));

    amgcl::backend::residual(f, A, x, r);
    mpi::inner_product dot(comm);
    s.error = std::sqrt(std::abs(dot(r, r) / dot(f, f)));

    solve.precond().rebuild(p.get());
    amgcl::backend::clear(x);
    s.again = std::get<0>(solve(A, f, x));

    return s;
}

int main(int argc, char *argv[]) {
    mpi::init init(&argc, &argv);
    mpi::communicator comm(MPI_COMM_WORLD);

    typedef amgcl::backend::builtin<double>      D;
    typedef amgcl::backend::builtin_sell<double> SD;
    typedef amgcl::backend::builtin_sell<float>  SF;
    typedef amgcl::static_matrix<double, 2, 2>   block;
    typedef amgcl::backend::builtin<block>       BD;

    const auto sa   = parameters("smoothed_aggregation", "spai0", "cg");
    const auto line = parameters("line_aggregation",     "line",  "cg");

    auto report = [&](const std::string &name, const result &a, const result &b) {
        if (comm.rank == 0) std::cout << name << ": " << a.iters << " iterations with lines, "
            << b.iters << " with smoothed aggregation" << std::endl;
        check(comm, a.error < 1e-7, name + ": residual");
        check(comm, a.again == a.iters, name + ": rebuild");
    };

    for(bool columns : {true, false}) {
        const std::string name = columns ? "whole lines" : "cut lines";
        problem<double> p(48, 5, columns, comm.rank, comm.size);

        const result a = run<D, D>(comm, p, line);
        const result b = run<D, D>(comm, p, sa);
        report(name, a, b);
        check(comm, a.iters <= b.iters, name + ": iterations");

        const result c = run<SF, SD>(comm, p, line);
        report(name + ", builtin_sell<float>", c, b);
        check(comm, c.iters <= a.iters + 2, name + ": iterations in single precision");

        const result d = run<D, D>(comm, p, parameters("line_aggregation", "ilu0", "bicgstab"));
        report(name + ", ILU0", d, b);
    }

    {
        problem<block>  p(16, 7, true, comm.rank, comm.size);
        const result a = run<BD, BD>(comm, p, line);
        const result b = run<BD, BD>(comm, p, sa);
        report("block values", a, b);
        check(comm, a.iters <= 25, "block values: iterations");
    }

    {
        // Without the lines the hierarchy is the same as with smoothed aggregation.
        problem<double> p(16, 0, false, comm.rank, comm.size);
        const result a = run<D, D>(comm, p, line);
        const result b = run<D, D>(comm, p, sa);
        report("uniform grid", a, b);
        check(comm, a.iters == b.iters, "uniform grid: iterations");
    }

    if (comm.size == 1) {
        // Same as the shared memory version.
        problem<double> p(32, 7, false);
        amgcl::make_solver<
            amgcl::runtime::preconditioner<D>,
            amgcl::runtime::solver::wrapper<D>
            > solve(p.get(), line);
        std::vector<double> f(p.n, 1.0), x(p.n, 0.0);
        const size_t iters = std::get<0>(solve(f, x));
        const result a = run<D, D>(comm, p, line);
        check(comm, std::max(a.iters, iters) - std::min(a.iters, iters) <= 2, "shared memory version");
    }

    return failed;
}
