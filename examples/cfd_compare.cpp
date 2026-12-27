// Compile with -DAMGCL_BASELINE to compare against an older AMGCL checkout.
// Keep matrix loading, RHS construction and the true residual outside the timers.
#include <amgcl/backend/builtin.hpp>
#include <amgcl/adapter/crs_tuple.hpp>
#include <amgcl/amg.hpp>
#include <amgcl/coarsening/smoothed_aggregation.hpp>
#include <amgcl/relaxation/ilu0.hpp>
#include <amgcl/solver/bicgstab.hpp>
#include <amgcl/make_solver.hpp>
#include <amgcl/io/mm.hpp>
#include <algorithm>
#include <numeric>
#include <cstdint>
#include <limits>
#include <chrono>
#include <cmath>
#include <iostream>
#include <tuple>
#include <vector>

#include <amgcl/preconditioner/cpr.hpp>
#include <amgcl/relaxation/as_preconditioner.hpp>
#include <amgcl/solver/fgmres.hpp>
#include <string>

typedef amgcl::backend::builtin<double> Backend;
typedef amgcl::amg<Backend, amgcl::coarsening::smoothed_aggregation,
        amgcl::relaxation::ilu0> AMG;
typedef amgcl::make_solver<AMG, amgcl::solver::bicgstab<Backend> > Scalar;
typedef amgcl::make_solver<
        amgcl::preconditioner::cpr<AMG,
            amgcl::relaxation::as_preconditioner<Backend, amgcl::relaxation::ilu0> >,
        amgcl::solver::fgmres<Backend> > Coupled;

struct problem {
    std::string path;
    ptrdiff_t n;
    std::vector<ptrdiff_t> ptr, col;
    std::vector<double> val, b;
    double norm;

    explicit problem(const std::string &file) : path(file) {
        amgcl::io::mm_reader read(path);
        ptrdiff_t m;
        std::tie(n,m) = read(ptr,col,val);
        amgcl::precondition(n == m && n > 0, "Expected a nonempty square matrix");
        b.resize(n,0);
        for (ptrdiff_t i = 0; i < n; ++i)
            for (ptrdiff_t j = ptr[i]; j < ptr[i+1]; ++j)
                b[i] += val[j] * (1 + std::sin(0.013 * col[j]));
        norm = std::sqrt(std::inner_product(b.begin(),b.end(),b.begin(),0.0));
        amgcl::precondition(norm > 0 && std::isfinite(norm), "Invalid RHS norm");
    }

    template <class Solver>
    bool run(typename Solver::params p, const std::string &mode, int trial) const {
        typedef std::chrono::steady_clock clock;
        typedef std::chrono::duration<double,std::milli> ms;
        p.solver.maxiter = 300;
        p.solver.tol = 1e-8;
        std::vector<double> x(n,0);
        const auto t0 = clock::now();
        Solver solve(std::tie(n,ptr,col,val), p);
        const auto t1 = clock::now();
        size_t it;
        double reported;
        std::tie(it,reported) = solve(b,x);
        const auto t2 = clock::now();
        double r2 = 0;
        for (ptrdiff_t i = 0; i < n; ++i) {
            double r = b[i];
            for (ptrdiff_t j = ptr[i]; j < ptr[i+1]; ++j)
                r -= val[j] * x[col[j]];
            r2 += r * r;
        }
        const double rel = std::sqrt(r2) / norm;
        const bool pass = rel <= p.solver.tol;
        if (trial) std::cout << path << ',' << n << ',' << val.size() << ','
            << mode << ',' << trial << ',' << ms(t1-t0).count() << ','
            << ms(t2-t1).count() << ',' << it << ',' << reported << ','
            << rel << ',' << pass << std::endl;
        return pass;
    }
};

int main(int argc, char **argv) try {
    const std::string mode = argc > 1 ? argv[1] : "";
    bool valid = mode == "sa" || mode == "eps0" || mode == "cpr3";
#ifndef AMGCL_BASELINE
    valid = valid || mode == "fpf3" || mode == "pressure" || mode == "compact";
#endif
    if (argc < 3 || !valid) {
        std::cerr << "Usage: cfd_compare {sa|eps0|cpr3"
#ifndef AMGCL_BASELINE
                  << "|pressure|compact|fpf3"
#endif
                  << "} A.mtx [B.mtx ...]\n";
        return 2;
    }
    bool failed = false;
    std::cout << "matrix,rows,nnz,mode,run,setup_ms,solve_ms,iters,reported,true_residual,pass\n";
    for (int arg = 2; arg < argc; ++arg) {
        problem A(argv[arg]);
        for (int trial = 0; trial <= 3; ++trial) {
            if (mode == "cpr3" || mode == "fpf3") {
                amgcl::precondition(A.n % 3 == 0, "CPR requires triples of unknowns");
                Coupled::params p;
                p.precond.block_size = 3;
#ifndef AMGCL_BASELINE
                p.precond.post_smooth = mode == "fpf3";
#endif
                p.precond.pprecond.coarse_enough = 500;
                failed |= !A.run<Coupled>(p, mode, trial);
            } else {
                Scalar::params p;
                p.precond.coarse_enough = 500;
                if (mode == "eps0") p.precond.coarsening.aggr.eps_strong = 0;
#ifdef AMGCL_BASELINE
                failed |= !A.run<Scalar>(p, mode + "_upstream", trial);
#else
                if (mode == "compact" && A.n <= (std::numeric_limits<int32_t>::max)()) {
                    typedef amgcl::backend::builtin<double,int32_t,ptrdiff_t> B;
                    typedef amgcl::amg<B, amgcl::coarsening::smoothed_aggregation,
                            amgcl::relaxation::ilu0> PC;
                    typedef amgcl::make_solver<PC, amgcl::solver::bicgstab<B>> Compact;
                    Compact::params q;
                    q.precond.coarse_enough = 500;
                    q.precond.rows_per_thread = 4096;
                    q.precond.coarsening.estimate_spectral_radius = true;
                    q.precond.relax.damping_iters = 12;
                    failed |= !A.run<Compact>(q, mode, trial);
                    continue;
                }
                if (mode == "pressure" || mode == "compact") {
                    if (mode == "compact") p.precond.rows_per_thread = 4096;
                    // Real SPD pressure systems with positive ILU pivots.
                    p.precond.coarsening.estimate_spectral_radius = true;
                    p.precond.relax.damping_iters = 12;
                    failed |= !A.run<Scalar>(p, mode, trial);
                    continue;
                }
                // Alternate the order to reduce bias from the first run.
                for (int step = 0; step < 2; ++step) {
                    const bool sym = (step + trial) % 2;
                    p.precond.coarsening.aggr.symmetrize = sym;
                    failed |= !A.run<Scalar>(p, mode + (sym ? "_sym" : "_dir"), trial);
                }
#endif
            }
        }
    }
    return failed ? 1 : 0;
} catch (const std::exception &e) {
    std::cerr << e.what() << std::endl;
    return 2;
}
