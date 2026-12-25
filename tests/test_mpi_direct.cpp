// Distributed direct solvers for different value types and data distributions.
#include <cmath>
#include <complex>
#include <iostream>
#include <string>
#include <tuple>
#include <vector>

#include <amgcl/backend/builtin.hpp>
#include <amgcl/value_type/complex.hpp>
#include <amgcl/value_type/static_matrix.hpp>
#include <amgcl/adapter/crs_tuple.hpp>
#include <amgcl/mpi/util.hpp>
#include <amgcl/mpi/distributed_matrix.hpp>
#include <amgcl/mpi/direct_solver/skyline_lu.hpp>
#ifdef AMGCL_HAVE_EIGEN
#include <amgcl/mpi/direct_solver/eigen_splu.hpp>
#endif

#ifdef AMGCL_HAVE_PASTIX
#include <amgcl/mpi/direct_solver/pastix.hpp>

template <class T> using pastix_one = amgcl::mpi::direct::pastix<T, false>;

// Makes sure all of the processes take part in the solution.
template <class T> struct pastix_all : amgcl::mpi::direct::pastix<T, true> {
    typedef amgcl::mpi::direct::pastix<T, true> Base;

    template <class Matrix>
    pastix_all(amgcl::mpi::communicator comm, const Matrix &A) : Base(comm, A, params()) {}

    static typename Base::params params() {
        typename Base::params p;
        p.max_rows_per_process = 1;
        return p;
    }
};
#endif

// Uses the inverse matrix with a few processes.
template <class T> struct skyline_inverse : amgcl::mpi::direct::skyline_lu<T> {
    typedef amgcl::mpi::direct::skyline_lu<T> Base;

    template <class Matrix>
    skyline_inverse(amgcl::mpi::communicator comm, const Matrix &A) : Base(comm, A, params()) {}

    static typename Base::params params() {
        typename Base::params p;
        p.inverse = true;
        return p;
    }
};

// PaStiX 5 only works with a symmetric sparsity pattern.
#if defined(AMGCL_HAVE_PASTIX) && AMGCL_PASTIX_VERSION < 6
static const bool symmetric_pattern = true;
#else
static const bool symmetric_pattern = false;
#endif

static int errors = 0;

// Nonsymmetric matrix entries with noncommuting blocks.
template <class T> struct entry {
    static T get(double d, double r) { return static_cast<T>(d + r); }
};

template <class T> struct entry< std::complex<T> > {
    static std::complex<T> get(double d, double r) { return std::complex<T>(d, r); }
};

template <class T, int N> struct entry< amgcl::static_matrix<T, N, N> > {
    static amgcl::static_matrix<T, N, N> get(double d, double r) {
        amgcl::static_matrix<T, N, N> m;
        for(int i = 0; i < N; ++i)
            for(int j = 0; j < N; ++j)
                m(i,j) = (i == j ? d : 0) + r * (1 + i) / (N + j);
        return m;
    }
};

template <template <class> class Solver, class T>
void test(amgcl::mpi::communicator world, const std::string &name,
        ptrdiff_t nx, ptrdiff_t ny, bool holes, double tol)
{
    typedef typename amgcl::math::rhs_of<T>::type rhs_type;

    // Only the even ranks have rows when there are holes.
    const int parts = holes ? (world.size + 1) / 2 : world.size;
    const int part  = holes ? world.rank / 2 : world.rank;
    const bool active = !holes || world.rank % 2 == 0;

    const ptrdiff_t N = nx * ny;
    const ptrdiff_t beg = active ? N * part / parts : 0;
    const ptrdiff_t end = active ? N * (part + 1) / parts : 0;
    const ptrdiff_t n = end - beg;

    std::vector<ptrdiff_t> ptr(1, 0), col;
    std::vector<T> val;
    for(ptrdiff_t k = beg; k < end; ++k) {
        const ptrdiff_t i = k % nx, j = k / nx;
        auto add = [&](bool inside, ptrdiff_t c, double v) {
            if (!inside) return;
            col.push_back(c);
            val.push_back(entry<T>::get(v, 0.3 * std::sin(7.0 * k + 3.0 * c)));
        };
        // The sparsity pattern is not symmetric either.
        add(j > 0 && (symmetric_pattern || k % 5), k - nx, -1);
        add(i > 0,      k - 1,  -1);
        add(true,       k,       6);
        add(i + 1 < nx, k + 1,  -1);
        add(j + 1 < ny, k + nx, -1);
        ptr.push_back(col.size());
    }

    amgcl::mpi::distributed_matrix< amgcl::backend::builtin<T> > A(world, std::tie(n, ptr, col, val));
    Solver<T> solve(world, A);

    std::vector<rhs_type> f(n), x(n), r(n);
    for(ptrdiff_t i = 0; i < n; ++i)
        f[i] = amgcl::math::constant<rhs_type>(1 + std::sin(1.0 * (i + beg)));

    // The solver should be reusable.
    solve(f, x);
    solve(f, x);

    A.move_to_backend();
    amgcl::backend::residual(f, A, x, r);

    double res = 0;
    for(const auto &v : r) res = std::max<double>(res, amgcl::math::norm(v));
    res = world.reduce(MPI_MAX, res);

    if (!(res < tol)) ++errors;
    if (world.rank == 0)
        std::cout << name << ", " << N << " rows" << (holes ? ", idle processes" : "")
            << ": " << res << std::endl;
}

int main(int argc, char *argv[]) {
    amgcl::mpi::init mpi(&argc, &argv);
    amgcl::mpi::communicator world(MPI_COMM_WORLD);

    using amgcl::mpi::direct::skyline_lu;

    // Small problems are solved with the inverse matrix, the larger ones with
    // the replicated factors. The processes share the work on the factorization
    // of the largest ones.
    for(bool holes : {false, true}) {
        for(ptrdiff_t n : {1, 4, 12, 20, 60}) {
            test<skyline_lu, double>(world, "double", n + 1, n, holes, 1e-12);
            test<skyline_lu, float >(world, "float",  n + 1, n, holes, 1e-4);
            test<skyline_lu, std::complex<double> >(world, "complex", n + 1, n, holes, 1e-12);
            test<skyline_lu, amgcl::static_matrix<double, 3, 3> >(world, "blocks", n + 1, n, holes, 1e-12);
            test<skyline_inverse, double>(world, "inverse, double", n + 1, n, holes, 1e-12);
            test<skyline_inverse, amgcl::static_matrix<double, 3, 3> >(world, "inverse, blocks", n + 1, n, holes, 1e-12);
#ifdef AMGCL_HAVE_EIGEN
            test<amgcl::mpi::direct::eigen_splu, double>(world, "eigen_splu", n + 1, n, holes, 1e-12);
#endif
#ifdef AMGCL_HAVE_PASTIX
            test<pastix_one, double>(world, "spastix, double", n + 1, n, holes, 1e-12);
            test<pastix_one, float >(world, "spastix, float",  n + 1, n, holes, 1e-4);
            // PaStiX 5.2.3 fails an internal assertion with several processes.
            if (AMGCL_PASTIX_VERSION >= 6 || world.size == 1) {
                test<pastix_all, double>(world, "dpastix, double", n + 1, n, holes, 1e-12);
                test<pastix_all, float >(world, "dpastix, float",  n + 1, n, holes, 1e-4);
            }
#endif
        }
    }

    int glob = world.reduce(MPI_SUM, errors);
    if (world.rank == 0) std::cout << (glob ? "FAILED" : "OK") << std::endl;
    return glob ? 1 : 0;
}
