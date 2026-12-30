// Compares the opt-in features of the CUDA backend, see gpu_options.md.
//
// Prints one line per variant: setup, rebuild and solution time (the best of
// several runs), iterations, true residual and the memory of the hierarchy.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <string>
#include <tuple>
#include <vector>

#include <amgcl/backend/cuda.hpp>
#include <amgcl/backend/device_sell.hpp>
#include <amgcl/backend/device_setup.hpp>
#include <amgcl/relaxation/cusparse_ilu0.hpp>
#include <amgcl/relaxation/iluk.hpp>
#include <amgcl/relaxation/multicolor_dilu.hpp>
#include <amgcl/relaxation/spai0.hpp>
#include <amgcl/solver/bicgstab.hpp>
#include <amgcl/solver/device_dense.hpp>
#include <amgcl/coarsening/smoothed_aggregation.hpp>
#include <amgcl/adapter/crs_tuple.hpp>
#include <amgcl/amg.hpp>
#include <amgcl/make_solver.hpp>
#include <amgcl/io/mm.hpp>

using namespace amgcl;

typedef backend::cuda<double> D;
typedef backend::cuda<float>  F;
typedef backend::cuda<float, solver::device_dense<float>> FD;
typedef backend::builtin<double>::matrix host_matrix;

double now() {
    cudaDeviceSynchronize();
    return std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now().time_since_epoch()).count();
}

// Convection-diffusion on a unit cube with a recirculating flow and the upwind
// differences. The cell Peclet number pe = 0 gives the Poisson problem.
host_matrix convection_diffusion(ptrdiff_t n, double pe) {
    std::vector<ptrdiff_t> ptr(1, 0), col;
    std::vector<double> val;
    const double h = 2.0 / (n + 1);

    for(ptrdiff_t k = 0, id = 0; k < n; ++k) {
        for(ptrdiff_t j = 0; j < n; ++j) {
            for(ptrdiff_t i = 0; i < n; ++i, ++id) {
                const double x = (i+1)*h - 1, y = (j+1)*h - 1, z = (k+1)*h - 1;
                const double v[] = {
                    pe * y * (1 - x*x),
                    pe * (-x * (1 - y*y) + 0.5 * z * (1 - y*y)),
                    pe * -0.5 * y * (1 - z*z)
                };
                const ptrdiff_t pos[] = {i, j, k}, stride[] = {1, n, n*n};

                double dia = 0;
                for(int a = 0; a < 3; ++a) dia += 2 + std::abs(v[a]);

                auto add = [&](ptrdiff_t c, double a) {
                    col.push_back(c);
                    val.push_back(a / (1 + pe));
                };
                for(int a = 3; a-- > 0; )
                    if (pos[a] > 0) add(id - stride[a], -1 - std::max(v[a], 0.0));
                add(id, dia);
                for(int a = 0; a < 3; ++a)
                    if (pos[a] + 1 < n) add(id + stride[a], -1 + std::min(v[a], 0.0));
                ptr.push_back(col.size());
            }
        }
    }

    const size_t rows = ptr.size() - 1;
    return host_matrix(rows, rows, ptr, col, val);
}

struct problem {
    host_matrix A;
    std::vector<double> f;
    cusparseHandle_t handle;
    int runs;
};

template <class R> void set_jacobi(R &prm, int, decltype(prm.k)* = 0) {
    prm.k = 0;
    prm.solve.iters = 4;
    prm.solve.damping = 1;
}
template <class R> void set_jacobi(R&, long) {}

template <class R> void set_reuse(R &prm, bool reuse, int, decltype(prm.reuse_analysis)* = 0) {
    prm.reuse_analysis = reuse;
}
template <class R> void set_reuse(R&, bool, long) {}

template <class P, template <class> class Relax>
bool run(const char *name, const problem &p, bool reuse = false) {
    typedef make_solver<
        amg<P, coarsening::smoothed_aggregation, Relax>,
        solver::bicgstab<D>
        > Solver;

    const D::params bprm(p.handle);
    typename Solver::params prm;
    prm.solver.tol = 1e-8;
    prm.solver.maxiter = 500;
    prm.precond.allow_rebuild = true;
    set_jacobi(prm.precond.relax, 0);
    set_reuse(prm.precond.relax, reuse, 0);

    auto A = D::copy_matrix(std::make_shared<host_matrix>(p.A), bprm);

    thrust::device_vector<double> f(p.f.begin(), p.f.end()), x(p.f.size());

    double setup = 1e30, rebuild = 1e30, solve = 1e30;
    size_t iters = 0, bytes = 0;

    // The first run is not used, since it includes the initialization.
    for(int r = 0; r <= p.runs; ++r) {
        const double t0 = now();
        Solver S(p.A, prm, bprm);
        const double t1 = now();
        S.precond().rebuild(p.A, bprm);
        const double t2 = now();
        backend::clear(x);
        const double t3 = now();
        iters = std::get<0>(S(*A, f, x));
        const double t4 = now();
        bytes = S.precond().bytes();

        if (r == 0) continue;
        setup   = std::min(setup,   t1 - t0);
        rebuild = std::min(rebuild, t2 - t1);
        solve   = std::min(solve,   t4 - t3);
    }

    std::vector<double> y(p.f.size()), r(p.f.size());
    backend::copy(x, y);
    backend::residual(p.f, p.A, y, r);
    const double error = std::sqrt(
            backend::inner_product(r, r) / backend::inner_product(p.f, p.f));

    std::printf("%-22s %10.2f %10.2f %10.2f %6zu %10.2e %9.1f\n",
            name, setup, rebuild, solve, iters, error, bytes / 1048576.0);
    std::fflush(stdout);

    return error < 1e-6;
}

int main(int argc, char *argv[]) {
    try {
        // Either a matrix in the MatrixMarket format, or the size and Pe.
        std::string arg = argc > 1 ? argv[1] : "64";
        const bool file = arg.find_first_not_of("0123456789") != std::string::npos;
        const double pe = !file && argc > 2 ? std::stod(argv[2]) : 0;

        problem p;
        p.runs = argc > 3 ? std::stoi(argv[3]) : 3;

        if (file) {
            std::vector<ptrdiff_t> ptr, col;
            std::vector<double> val;
            size_t n, m;
            std::tie(n, m) = io::mm_reader(arg)(ptr, col, val);
            precondition(n == m, "The matrix should be square");
            p.A = host_matrix(n, n, ptr, col, val);
        } else {
            p.A = convection_diffusion(std::stol(arg), pe);
        }
        backend::sort_rows(p.A);
        p.f.assign(p.A.nrows, 1.0);

        precondition(cusparseCreate(&p.handle) == CUSPARSE_STATUS_SUCCESS, "No cuSPARSE");

        std::printf("rows %zu, nonzeros %zu, "
#ifdef AMGCL_GPU_ASYNC_OPS
                "asynchronous"
#else
                "synchronous"
#endif
                " kernels, times in ms\n", p.A.nrows, p.A.nnz);
        std::printf("%-22s %10s %10s %10s %6s %10s %9s\n",
                "variant", "setup", "rebuild", "solve", "iters", "residual", "MB");

        typedef backend::device_sell<F, backend::device_bfloat16>  S16;
        typedef backend::device_sell<FD, backend::device_bfloat16> S16D;

        bool ok = true;
        ok &= run<F,    relaxation::spai0>("spai0", p);
        ok &= run<backend::device_sell<F>, relaxation::spai0>("spai0, SELL", p);
        ok &= run<S16,  relaxation::spai0>("spai0, SELL16", p);
        ok &= run<FD,   relaxation::spai0>("spai0, dense coarse", p);
        ok &= run<backend::device_setup<S16D>, relaxation::spai0>("spai0, all on device", p);
        ok &= run<F,    relaxation::ilu0 >("ilu0", p);
        ok &= run<F,    relaxation::ilu0 >("ilu0, reuse analysis", p, true);
        ok &= run<F,    relaxation::iluk >("ilu0, 4 Jacobi sweeps", p);
        ok &= run<F,    relaxation::multicolor_dilu>("dilu", p);
        ok &= run<backend::device_setup<S16D>, relaxation::multicolor_dilu>("dilu, all on device", p);

        cusparseDestroy(p.handle);
        return ok ? 0 : 1;
    } catch(const std::exception &e) {
        std::cerr << e.what() << std::endl;
        return 2;
    }
}
