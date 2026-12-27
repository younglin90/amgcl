// The initial guess for a distributed system should be the same as the one
// computed in the shared memory, and needs a single global reduction.
#include <cmath>
#include <complex>
#include <iostream>
#include <tuple>
#include <vector>

#include <amgcl/backend/builtin.hpp>
#include <amgcl/value_type/complex.hpp>
#include <amgcl/adapter/crs_tuple.hpp>
#include <amgcl/mpi/util.hpp>
#include <amgcl/mpi/inner_product.hpp>
#include <amgcl/mpi/distributed_matrix.hpp>
#include <amgcl/initial_guess.hpp>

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
    static T get(double v, double) { return static_cast<T>(v); }
};

template <class T> struct entry< std::complex<T> > {
    static std::complex<T> get(double re, double im) { return std::complex<T>(re, im); }
};

// Rows [beg, end) of a 2D convection-diffusion problem.
template <class T>
std::shared_ptr< typename amgcl::backend::builtin<T>::matrix >
matrix(ptrdiff_t n, double conv, ptrdiff_t beg, ptrdiff_t end) {
    std::vector<ptrdiff_t> ptr(1, 0), col;
    std::vector<T> val;
    for(ptrdiff_t k = beg; k < end; ++k) {
        ptrdiff_t i = k % n, j = k / n;
        if (j > 0)     { col.push_back(k - n); val.push_back(entry<T>::get(-1 - conv, -0.1)); }
        if (i > 0)     { col.push_back(k - 1); val.push_back(entry<T>::get(-1 - conv, -0.1)); }
        col.push_back(k); val.push_back(entry<T>::get(4.2 + 2 * conv, 0));
        if (i + 1 < n) { col.push_back(k + 1); val.push_back(entry<T>::get(-1, 0.1)); }
        if (j + 1 < n) { col.push_back(k + n); val.push_back(entry<T>::get(-1, 0.1)); }
        ptr.push_back(col.size());
    }
    ptrdiff_t m = end - beg;
    auto A = std::make_shared<typename amgcl::backend::builtin<T>::matrix>(std::tie(m, ptr, col, val));
    A->ncols = n * n;
    return A;
}

template <class T>
std::vector<T> function(ptrdiff_t n, double t, ptrdiff_t beg, ptrdiff_t end) {
    std::vector<T> f;
    for(ptrdiff_t k = beg; k < end; ++k) {
        double x = (k % n + 1.0) / (n + 1), y = (k / n + 1.0) / (n + 1);
        f.push_back(entry<T>::get(std::exp(-9 * std::pow(x - 0.3 * std::sin(t), 2)) + y, std::cos(3 * y + t) * x));
    }
    return f;
}

template <class T>
void test(amgcl::mpi::communicator world, bool symmetric, bool constant, bool affine, double tol) {
    typedef amgcl::backend::builtin<T> Backend;
    typedef amgcl::initial_guess<Backend, amgcl::mpi::inner_product> Guess;
    typedef amgcl::initial_guess<Backend> SerialGuess;

    const ptrdiff_t n = 40, N = n * n;
    const ptrdiff_t beg = N * world.rank / world.size, end = N * (world.rank + 1) / world.size;

    typename Guess::params prm;
    prm.M = 4;
    prm.affine = affine;
    prm.symmetric = symmetric;
    prm.constant_matrix = constant;

    typename SerialGuess::params sprm;
    sprm.M = prm.M;
    sprm.affine = affine;
    sprm.symmetric = prm.symmetric;
    sprm.constant_matrix = prm.constant_matrix;

    Guess guess(end - beg, prm, typename Backend::params(), amgcl::mpi::inner_product(world));
    SerialGuess serial(N, sprm);

    for(int s = 0; s < 7; ++s) {
        const double t = 0.3 * s, conv = symmetric ? 0 : 1 + (constant ? 0 : t);

        amgcl::mpi::distributed_matrix<Backend> A(world, *matrix<T>(n, conv, beg, end), end - beg);
        A.move_to_backend();

        std::vector<T> f = function<T>(n, t, beg, end), x(end - beg);
        std::vector<T> F = function<T>(n, t, 0, N), X(N);

        reductions = 0;
        unsigned m = guess(A, f, x);
        CHECK(reductions == (s ? 1 : 0));

        unsigned M = serial(*matrix<T>(n, conv, 0, N), F, X);
        CHECK(m == M);

        double err = 0, nrm = 0;
        for(ptrdiff_t i = beg; i < end; ++i) {
            err = std::max<double>(err, std::abs(x[i - beg] - X[i]));
            nrm = std::max<double>(nrm, std::abs(X[i]));
        }
        err = world.reduce(MPI_MAX, err);
        nrm = world.reduce(MPI_MAX, nrm);
        CHECK(err <= tol * nrm);

        reductions = 0;
        guess.update(function<T>(n, 2 * t + 1, beg, end));
        CHECK(reductions == 0);
        serial.update(function<T>(n, 2 * t + 1, 0, N));
    }
}

int main(int argc, char *argv[]) {
    amgcl::mpi::init mpi(&argc, &argv);
    amgcl::mpi::communicator world(MPI_COMM_WORLD);

    for(bool symmetric : {false, true}) {
        for(bool constant : {false, true}) {
            for(bool affine : {false, true}) {
                test<double>(world, symmetric, constant, affine, 1e-8);
                test<float>(world, symmetric, constant, affine, 1e-2);
                test< std::complex<double> >(world, symmetric, constant, affine, 1e-8);
            }
        }
    }

    int glob = world.reduce(MPI_SUM, errors);
    if (world.rank == 0) std::cout << (glob ? "FAILED" : "OK") << std::endl;
    return glob ? 1 : 0;
}
