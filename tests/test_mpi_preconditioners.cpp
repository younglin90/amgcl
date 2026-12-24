// Checks the distributed CPR preconditioners, the deflated and the block
// solvers, and the runtime preconditioner classes. The results are compared
// with the shared memory versions when there is a single process.
#include <cmath>
#include <iostream>
#include <sstream>
#include <string>
#include <tuple>
#include <vector>

#include <boost/property_tree/ptree.hpp>

#include <amgcl/backend/builtin.hpp>
#include <amgcl/value_type/static_matrix.hpp>
#include <amgcl/adapter/crs_tuple.hpp>
#include <amgcl/adapter/block_matrix.hpp>
#include <amgcl/make_solver.hpp>
#include <amgcl/deflated_solver.hpp>
#include <amgcl/amg.hpp>
#include <amgcl/coarsening/ruge_stuben.hpp>
#include <amgcl/relaxation/spai0.hpp>
#include <amgcl/relaxation/ilu0.hpp>
#include <amgcl/relaxation/damped_jacobi.hpp>
#include <amgcl/relaxation/as_preconditioner.hpp>
#include <amgcl/preconditioner/cpr.hpp>
#include <amgcl/preconditioner/cpr_drs.hpp>
#include <amgcl/preconditioner/dummy.hpp>
#include <amgcl/solver/bicgstab.hpp>
#include <amgcl/solver/cg.hpp>

#include <amgcl/mpi/make_solver.hpp>
#include <amgcl/mpi/make_block_solver.hpp>
#include <amgcl/mpi/deflated_solver.hpp>
#include <amgcl/mpi/preconditioner.hpp>
#include <amgcl/mpi/dummy.hpp>
#include <amgcl/mpi/cpr.hpp>
#include <amgcl/mpi/cpr_drs.hpp>
#include <amgcl/mpi/amg.hpp>
#include <amgcl/mpi/coarsening/ruge_stuben.hpp>
#include <amgcl/mpi/relaxation/spai0.hpp>
#include <amgcl/mpi/relaxation/ilu0.hpp>
#include <amgcl/mpi/relaxation/damped_jacobi.hpp>
#include <amgcl/mpi/relaxation/as_preconditioner.hpp>
#include <amgcl/mpi/direct_solver/skyline_lu.hpp>
#include <amgcl/mpi/partition/merge.hpp>
#include <amgcl/mpi/solver/bicgstab.hpp>
#include <amgcl/mpi/solver/cg.hpp>
#include <amgcl/profiler.hpp>

namespace amgcl { profiler<> prof; }

namespace mpi = amgcl::mpi;

typedef boost::property_tree::ptree ptree;
typedef amgcl::static_matrix<double, 3, 3> Block;
typedef amgcl::backend::builtin<double> Scalar;
typedef amgcl::backend::builtin<Block>  Blocks;
typedef std::tuple<ptrdiff_t, std::vector<ptrdiff_t>, std::vector<ptrdiff_t>, std::vector<double>> strip;

static int failed = 0;

static void check(const mpi::communicator &comm, bool ok, const std::string &what) {
    if (!comm.reduce(MPI_MIN, static_cast<int>(ok))) {
        ++failed;
        if (comm.rank == 0) std::cout << "FAILED: " << what << std::endl;
    }
}

struct problem {
    std::vector<ptrdiff_t> ptr, col;
    std::vector<double>    val;

    problem() : ptr(1, 0) {}

    void add(ptrdiff_t c, double v) { col.push_back(c); val.push_back(v); }
    void end_row() { ptr.push_back(col.size()); }
    ptrdiff_t rows() const { return ptr.size() - 1; }

    strip part(ptrdiff_t beg, ptrdiff_t end) const {
        std::vector<ptrdiff_t> p;
        for(ptrdiff_t i = beg; i <= end; ++i) p.push_back(ptr[i] - ptr[beg]);
        return std::make_tuple(end - beg, p,
                std::vector<ptrdiff_t>(col.begin() + ptr[beg], col.begin() + ptr[end]),
                std::vector<double>(val.begin() + ptr[beg], val.begin() + ptr[end]));
    }
};

// Pressure (elliptic) and two transported unknowns in each of the m x m
// cells. Optionally each block of cells is followed by a well row coupled to
// some of the pressures; part[i] is the first cell of the process i.
static problem reservoir(ptrdiff_t m, const std::vector<ptrdiff_t> &part, bool wells, std::vector<ptrdiff_t> &dom) {
    const ptrdiff_t n = m * m;
    const int np = static_cast<int>(part.size()) - 1;

    std::vector<ptrdiff_t> shift(n);
    dom.assign(1, 0);
    for(int p = 0; p < np; ++p) {
        for(ptrdiff_t c = part[p]; c < part[p+1]; ++c) shift[c] = 3 * c + (wells ? p : 0);
        dom.push_back(3 * part[p+1] + (wells ? p + 1 : 0));
    }

    problem A;
    for(int p = 0; p < np; ++p) {
        for(ptrdiff_t c = part[p]; c < part[p+1]; ++c) {
            const ptrdiff_t i = c % m, j = c / m;
            const ptrdiff_t nbr[4] = {j > 0 ? c - m : -1, i > 0 ? c - 1 : -1, i + 1 < m ? c + 1 : -1, j + 1 < m ? c + m : -1};
            const bool well = wells && c == (part[p] + part[p+1]) / 2;

            for(int k = 0; k < 3; ++k) {
                auto off = [&](int d) {
                    if (nbr[d] < 0) return;
                    const double t = k == 0 ? -1.0 : -0.2 * k;
                    A.add(shift[nbr[d]], t * (1 + 0.1 * std::sin(1.0 * c * d)));
                    if (k > 0 && d < 2) A.add(shift[nbr[d]] + k, -0.5 * k);
                };
                off(0); off(1);
                for(int l = 0; l < 3; ++l)
                    A.add(shift[c] + l, k == l ? (k == 0 ? 4.8 : 2.0 + k) : (k == 0 ? 0.1 * l : (l == 0 ? 0.9 * k : 0.05)));
                if (well) A.add(dom[p+1] - 1, k == 0 ? -0.5 : 0.1);
                off(2); off(3);
                A.end_row();
            }
        }
        if (wells) {
            A.add(shift[(part[p] + part[p+1]) / 2], -0.5);
            A.add(dom[p+1] - 1, 2.0);
            A.end_row();
        }
    }

    // Sort the rows.
    for(ptrdiff_t i = 0; i < A.rows(); ++i)
        amgcl::detail::sort_row(&A.col[A.ptr[i]], &A.val[A.ptr[i]], static_cast<int>(A.ptr[i+1] - A.ptr[i]));
    return A;
}

template <class Matrix, class X>
static double rel_residual(mpi::communicator comm, const Matrix &A, const std::vector<X> &f, const std::vector<X> &x) {
    std::vector<X> r(f.size());
    mpi::inner_product dot(comm);
    amgcl::backend::residual(f, A, x, r);
    return std::sqrt(dot(r, r) / dot(f, f));
}

template <class B>
struct types {
    typedef amgcl::amg<Scalar, amgcl::coarsening::ruge_stuben, amgcl::relaxation::damped_jacobi> P;
    typedef amgcl::relaxation::as_preconditioner<B, amgcl::relaxation::ilu0> S;

    typedef mpi::amg<Scalar, mpi::coarsening::ruge_stuben<Scalar>, mpi::relaxation::damped_jacobi<Scalar>,
            mpi::direct::skyline_lu<double>, mpi::partition::merge<Scalar>> DP;
    typedef mpi::relaxation::as_preconditioner< mpi::relaxation::ilu0<B> > DS;
};

template <class Precond, class SerialPrecond, class B, class Matrix, class MatrixG>
static void cpr(mpi::communicator comm, const Matrix &A, const MatrixG &G, size_t active, const std::string &name)
{
    typedef mpi::make_solver< Precond, mpi::solver::bicgstab<B> > Solver;
    typedef typename amgcl::math::rhs_of<typename B::value_type>::type rhs_type;

    const ptrdiff_t n = amgcl::backend::rows(A);
    typename Solver::params prm;
    prm.precond.block_size = 3;
    prm.precond.active_rows = active;
    prm.precond.pprecond.coarse_enough = 50;

    Solver S(comm, A, prm);
    std::vector<rhs_type> f(n, amgcl::math::constant<rhs_type>(1.0)), x(n, amgcl::math::zero<rhs_type>());

    size_t iters, iters2;
    double error;
    std::tie(iters, error) = S(f, x);
    const double res = rel_residual(comm, S.system_matrix(), f, x);

    // Nothing should change after a partial update with the same matrix.
    S.precond().partial_update(A);
    std::fill(x.begin(), x.end(), amgcl::math::zero<rhs_type>());
    std::tie(iters2, error) = S(f, x);

    if (comm.rank == 0) std::cout << name << ": " << iters << " (" << res << ")" << std::endl;
    check(comm, res < 1e-7 && iters < 20 && iters == iters2, name);

    if (comm.size == 1) {
        typedef amgcl::make_solver< SerialPrecond, amgcl::solver::bicgstab<B> > SerialSolver;
        typename SerialSolver::params sprm;
        sprm.precond.block_size = 3;
        sprm.precond.active_rows = active;
        sprm.precond.pprecond.coarse_enough = 50;

        SerialSolver T(G, sprm);
        std::vector<rhs_type> y(n, amgcl::math::zero<rhs_type>());
        size_t it;
        std::tie(it, error) = T(f, y);

        double diff = 0;
        for(ptrdiff_t i = 0; i < n; ++i)
            diff = std::max<double>(diff, amgcl::math::norm(static_cast<rhs_type>(x[i] - y[i])));
        check(comm, it == iters && diff < 1e-10, name + ": same as serial");
    }
}

int main(int argc, char *argv[]) {
    mpi::init init(&argc, &argv);
    mpi::communicator comm(MPI_COMM_WORLD);

    // Uneven partitioning
    const ptrdiff_t m = 24;
    std::vector<ptrdiff_t> part(1, 0), dom;
    for(int i = 1; i <= comm.size; ++i)
        part.push_back(m * m * i * (i + 1) / (comm.size * (comm.size + 1)));

    typedef types<Scalar> TS;
    typedef types<Blocks> TB;

    for(bool wells : {false, true}) {
        problem G = reservoir(m, part, wells, dom);
        strip A = G.part(dom[comm.rank], dom[comm.rank+1]);
        strip F = G.part(0, G.rows());
        const size_t active = wells ? 3 * (part[comm.rank+1] - part[comm.rank]) : 0;
        const std::string suffix = wells ? ", active rows" : "";

        cpr< mpi::cpr<TS::DP, TS::DS>, amgcl::preconditioner::cpr<TS::P, TS::S>, Scalar >(comm, A, F, active, "cpr" + suffix);
        cpr< mpi::cpr_drs<TS::DP, TS::DS>, amgcl::preconditioner::cpr_drs<TS::P, TS::S>, Scalar >(comm, A, F, active, "cpr_drs" + suffix);

        if (!wells) {
            auto Ab = amgcl::adapter::block_matrix<Block>(A);
            auto Fb = amgcl::adapter::block_matrix<Block>(F);
            cpr< mpi::cpr<TB::DP, TB::DS>, amgcl::preconditioner::cpr<TB::P, TB::S>, Blocks >(comm, Ab, Fb, 0, "cpr, blocks");
            cpr< mpi::cpr_drs<TB::DP, TB::DS>, amgcl::preconditioner::cpr_drs<TB::P, TB::S>, Blocks >(comm, Ab, Fb, 0, "cpr_drs, blocks");

            // Scalar input for the block solver.
            typedef mpi::make_block_solver< TB::DS, mpi::solver::bicgstab<Blocks> > BlockSolver;
            BlockSolver S(comm, A);
            const ptrdiff_t n = std::get<0>(A);
            std::vector<double> f(n, 1.0), x(n, 0.0);
            size_t iters; double error;
            std::tie(iters, error) = S(f, x);

            mpi::distributed_matrix<Scalar> D(comm, A, n);
            D.move_to_backend();
            const double res = rel_residual(comm, D, f, x);
            if (comm.rank == 0) std::cout << "make_block_solver: " << iters << " (" << res << ")" << std::endl;
            check(comm, res < 1e-7, "make_block_solver");
        }
    }

    // Poisson problem with large jumps of the coefficient: the vectors that
    // are constant in the subregions remove the smallest eigenvalues.
    {
        const ptrdiff_t k = 40, n = k * k;
        problem G;
        auto region = [&](ptrdiff_t c) { return (c % k) * 2 / k + 2 * ((c / k) * 2 / k); };
        for(ptrdiff_t c = 0; c < n; ++c) {
            const ptrdiff_t i = c % k, j = c / k;
            const ptrdiff_t nbr[4] = {j > 0 ? c - k : -1, i > 0 ? c - 1 : -1, i + 1 < k ? c + 1 : -1, j + 1 < k ? c + k : -1};
            double d = 1e-6;
            double w[4];
            for(int q = 0; q < 4; ++q) {
                w[q] = nbr[q] < 0 ? 0 : region(nbr[q]) == region(c) ? 1 : 1e-5;
                d += w[q];
            }
            for(int q = 0; q < 2; ++q) if (nbr[q] >= 0) G.add(nbr[q], -w[q]);
            G.add(c, d);
            for(int q = 2; q < 4; ++q) if (nbr[q] >= 0) G.add(nbr[q], -w[q]);
            G.end_row();
        }

        const ptrdiff_t beg = n * comm.rank / comm.size, end = n * (comm.rank + 1) / comm.size, nl = end - beg;
        strip A = G.part(beg, end);

        std::vector<double> z(4 * nl, 0.0), f(nl), x(nl, 0.0);
        for(ptrdiff_t i = 0; i < nl; ++i) {
            z[region(beg + i) * nl + i] = 1;
            f[i] = 1 + std::sin(1.0 * (beg + i));
        }

        typedef mpi::relaxation::as_preconditioner< mpi::relaxation::spai0<Scalar> > Precond;
        typedef mpi::deflated_solver< Precond, mpi::solver::cg<Scalar> > Deflated;
        typedef mpi::make_solver< Precond, mpi::solver::cg<Scalar> > Plain;

        Plain::params pprm;
        pprm.solver.maxiter = 1000;
        Plain P(comm, A, pprm);
        size_t it0; double error;
        std::tie(it0, error) = P(f, x);

        Deflated::params prm;
        prm.nvec = 4;
        prm.vec  = z.data();
        prm.solver.maxiter = 1000;
        Deflated S(comm, A, prm);
        std::fill(x.begin(), x.end(), 0.0);
        size_t it1;
        std::tie(it1, error) = S(f, x);
        const double res = rel_residual(comm, S.system_matrix(), f, x);

        if (comm.rank == 0)
            std::cout << "deflated_solver: " << it1 << " (" << res << "), without deflation: " << it0 << std::endl;
        check(comm, res < 1e-7 && it1 < it0, "deflated_solver");

        // The complete problem with the shared memory version.
        typedef amgcl::deflated_solver<
            amgcl::relaxation::as_preconditioner<Scalar, amgcl::relaxation::spai0>,
            amgcl::solver::cg<Scalar>
            > Serial;
        std::vector<double> gz(4 * n, 0.0), gf(n), gx(n, 0.0);
        for(ptrdiff_t i = 0; i < n; ++i) {
            gz[region(i) * n + i] = 1;
            gf[i] = 1 + std::sin(1.0 * i);
        }
        Serial::params sprm;
        sprm.nvec = 4;
        sprm.vec  = gz.data();
        sprm.solver.maxiter = 1000;
        Serial T(G.part(0, n), sprm);
        size_t it2;
        std::tie(it2, error) = T(gf, gx);
        check(comm, it1 <= it2 + 2 && it2 <= it1 + 2, "deflated_solver: same as serial");
    }

    // Runtime preconditioner classes
    {
        std::vector<ptrdiff_t> d;
        problem G = reservoir(m, part, false, d);
        strip A = G.part(d[comm.rank], d[comm.rank+1]);
        const ptrdiff_t n = std::get<0>(A);
        std::vector<double> f(n, 1.0);

        typedef mpi::make_solver<
            amgcl::runtime::mpi::preconditioner<Scalar>,
            amgcl::runtime::mpi::solver::wrapper<Scalar>
            > Solver;

        size_t iters[4];
        int k = 0;
        for(std::string c : {"dummy", "relaxation", "amg", "nested"}) {
            ptree prm;
            prm.put("solver.type", "fgmres");
            prm.put("solver.maxiter", 500);
            prm.put("precond.class", c);
            if (c == "amg") prm.put("precond.coarse_enough", 100);
            if (c == "relaxation") prm.put("precond.type", "ilu0");
            if (c == "nested") {
                prm.put("precond.solver.type", "gmres");
                prm.put("precond.solver.tol", 1e-2);
                prm.put("precond.precond.class", "relaxation");
                prm.put("precond.precond.type", "ilu0");
            }

            Solver S(comm, A, prm);
            std::vector<double> x(n, 0.0);
            double error;
            std::tie(iters[k], error) = S(f, x);
            const double res = rel_residual(comm, S.system_matrix(), f, x);

            std::ostringstream out;
            out << S;

            if (comm.rank == 0) std::cout << c << ": " << iters[k] << " (" << res << ")" << std::endl;
            check(comm, res < 1e-7 && !out.str().empty(), c);
            ++k;
        }
        check(comm, iters[1] < iters[0] && iters[3] < iters[1], "order of the preconditioners");
    }

    return failed;
}
