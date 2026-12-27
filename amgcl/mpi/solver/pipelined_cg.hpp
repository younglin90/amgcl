#ifndef AMGCL_MPI_SOLVER_PIPELINED_CG_HPP
#define AMGCL_MPI_SOLVER_PIPELINED_CG_HPP

#include <cmath>
#include <tuple>
#include <vector>
#include <amgcl/mpi/distributed_matrix.hpp>

namespace amgcl {
namespace mpi {
namespace solver {

/// One-stage pipelined PCG (Ghysels and Vanroose). Real SPD operator,
/// fixed linear SPD preconditioner. All ranks use the same options.
struct pipelined_cg {
    typedef std::vector<double> vector;
    unsigned maxiter = 300;
    double tol = 1e-8;

    template<class Matrix, class Precond>
    std::tuple<unsigned,double> operator()(const Matrix &A, const Precond &P,
            const vector &b, vector &x) const {
        const communicator comm = A.comm();
        const ptrdiff_t N = A.loc_rows();
        precondition(comm.reduce(MPI_MIN, int(b.size() == size_t(N) &&
                    x.size() == size_t(N) && tol > 0 && tol < 1 &&
                    A.loc_cols() == N)), "pipelined_cg: invalid problem");
        vector r(N), u(N), w(N), m(N), n(N), p(N), s(N), q(N), z(N);
        const double b2 = comm.reduce(MPI_SUM, backend::inner_product(b,b));
        precondition(std::isfinite(b2), "pipelined_cg: invalid RHS");
        if (!b2) {
            backend::clear(x);
            return std::make_tuple(0u,0.0);
        }
        const double target = tol * tol * b2;
        double old = 0, alpha = 0;
        unsigned k = 0;
        bool restart = true;
        for (;;) {
            if (restart) {
                backend::residual(b,A,x,r);
                const double rr = comm.reduce(MPI_SUM, backend::inner_product(r,r));
                precondition(std::isfinite(rr), "pipelined_cg: nonfinite residual");
                if (rr <= target || k == maxiter)
                    return std::make_tuple(k,std::sqrt(rr/b2));
                P.apply(r,u);
                backend::spmv(1.,A,u,0.,w);
                old = 0;
                restart = false;
            }

            double gamma = 0, delta = 0, rr = 0;
#pragma omp parallel for reduction(+:gamma,delta,rr)
            for(ptrdiff_t i=0; i<N; ++i) {
                gamma += r[i]*u[i];
                delta += w[i]*u[i];
                rr += r[i]*r[i];
            }
            double dots[3] = {gamma,delta,rr};
            MPI_Request request;
            MPI_Iallreduce(MPI_IN_PLACE,dots,3,MPI_DOUBLE,MPI_SUM,comm,&request);
            try {
                P.apply(w,m);
                backend::spmv(1.,A,m,0.,n);
            } catch (...) {
                MPI_Wait(&request,MPI_STATUS_IGNORE);
                throw;
            }
            MPI_Wait(&request,MPI_STATUS_IGNORE);
            if (old && dots[2] <= target) {
                restart = true;
                continue;
            }
            const double beta = old ? dots[0]/old : 0;
            const double denom = dots[1] - (old ? beta*dots[0]/alpha : 0);
            if (!(dots[0] > 0 && denom > 0 && std::isfinite(denom))) {
                if (old) { restart = true; continue; }
                throw std::runtime_error("pipelined_cg: nonpositive curvature");
            }
            alpha = dots[0]/denom;
            old = dots[0];
#pragma omp parallel for
            for(ptrdiff_t i=0; i<N; ++i) {
                p[i] = u[i] + (beta ? beta*p[i] : 0);
                s[i] = w[i] + (beta ? beta*s[i] : 0);
                q[i] = m[i] + (beta ? beta*q[i] : 0);
                z[i] = n[i] + (beta ? beta*z[i] : 0);
                x[i] += alpha*p[i];
                r[i] -= alpha*s[i];
                u[i] -= alpha*q[i];
                w[i] -= alpha*z[i];
            }
            restart = ++k == maxiter;
        }
    }
};

} // namespace solver
} // namespace mpi
} // namespace amgcl
#endif
