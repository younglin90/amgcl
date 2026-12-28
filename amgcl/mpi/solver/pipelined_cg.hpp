#ifndef AMGCL_MPI_SOLVER_PIPELINED_CG_HPP
#define AMGCL_MPI_SOLVER_PIPELINED_CG_HPP

#include <algorithm>
#include <cmath>
#include <limits>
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
    unsigned replace_every = 0;
    bool overlap = true;
    bool poll = false;

    // Reusable scratch for repeated solves on the same process. Do not
    // share the workspace between simultaneous solves.
    struct workspace {
        vector r,u,w,m,n,p,s,q,z;
        size_t bytes() const {
            return sizeof(double)*(r.capacity()+u.capacity()+w.capacity()+m.capacity()+
                    n.capacity()+p.capacity()+s.capacity()+q.capacity()+z.capacity());
        }
    };

    template<class Matrix, class Precond>
    std::tuple<unsigned,double> operator()(const Matrix &A, const Precond &P,
            const vector &b, vector &x) const {
        workspace work;
        return (*this)(A,P,b,x,work);
    }

    template<class Matrix, class Precond>
    std::tuple<unsigned,double> operator()(const Matrix &A, const Precond &P,
            const vector &b, vector &x, workspace &work) const {
        const communicator comm = A.comm();
        const ptrdiff_t N = A.loc_rows();
        // Decide collectively whether the first residual needs a halo
        // exchange. A zero local guess is insufficient on a partition.
        const bool valid = b.size() == size_t(N) && x.size() == size_t(N) &&
            &b != &x && tol > 0 && tol < 1 && A.loc_cols() == N;
        double local = 0;
        for (double v : b) local = std::isfinite(v) ? (std::max)(local,std::abs(v))
            : (std::numeric_limits<double>::infinity)();
        const bool nonzero = std::any_of(x.begin(), x.end(), [](double v) { return v != 0; });
        double state[] = {valid ? 0.0 : 1.0, local, nonzero ? 1.0 : 0.0};
        if (comm.size > 1) MPI_Allreduce(MPI_IN_PLACE,state,3,MPI_DOUBLE,MPI_MAX,comm);
        precondition(!state[0], "pipelined_cg: invalid problem");
        const double scale = state[1];
        precondition(std::isfinite(scale), "pipelined_cg: invalid RHS");
        if (!scale) {
            backend::clear(x);
            return std::make_tuple(0u,0.0);
        }
        // Apply the same scale on every rank. Preserve the caller's guess
        // until the solve succeeds, even if a preconditioner throws.
        if (scale < 1e-60 || scale > 1e60) {
            vector f(N), y(N);
            for (ptrdiff_t i=0;i<N;++i) { f[i]=b[i]/scale; y[i]=x[i]/scale; }
            auto result=(*this)(A,P,f,y,work);
            for (ptrdiff_t i=0;i<N;++i) y[i]*=scale;
            double norms[2]={backend::inner_product(f,f),0};
            backend::residual(b,A,y,f);
            for (auto &v : f) v/=scale;
            norms[1]=backend::inner_product(f,f);
            if (comm.size > 1) MPI_Allreduce(MPI_IN_PLACE,norms,2,MPI_DOUBLE,MPI_SUM,comm);
            std::get<1>(result)=std::sqrt(norms[1]/norms[0]);
            precondition(std::isfinite(std::get<1>(result)), "pipelined_cg: invalid unscaled residual");
            x.swap(y);
            return result;
        }
        vector &r=work.r, &u=work.u, &w=work.w, &m=work.m, &n=work.n;
        vector &p=work.p, &s=work.s, &q=work.q, &z=work.z;
        for (auto v : {&r,&u,&w,&m,&n,&p,&s,&q,&z}) v->resize(N);
        double b2 = 0, target = 0;
        double old = 0, alpha = 0;
        unsigned k = 0;
        double gamma = 0, delta = 0, rr = 0;
        double last_rr = 0;
        bool restart = true, check_first = false;
        for (;;) {
            if (restart) {
                if (!k && !state[2]) {
                    r = b;
                    b2 = backend::inner_product(b,b);
                    if (comm.size > 1) b2 = comm.reduce(MPI_SUM,b2);
                    rr = b2;
                    target = tol*tol*b2;
                } else {
                    backend::residual(b,A,x,r);
                    rr = backend::inner_product(r,r);
                    if (k) {
                        if (comm.size > 1) rr=comm.reduce(MPI_SUM,rr);
                    } else {
                        double norms[2] = {backend::inner_product(b,b),rr};
                        if (comm.size > 1) MPI_Allreduce(MPI_IN_PLACE,norms,2,MPI_DOUBLE,MPI_SUM,comm);
                        b2=norms[0];
                        rr=norms[1];
                        target=tol*tol*b2;
                    }
                }
                precondition(std::isfinite(rr), "pipelined_cg: nonfinite residual");
                if (rr <= target || k == maxiter)
                    return std::make_tuple(k,std::sqrt(rr/b2));
                last_rr = rr;
                check_first = false;
                P.apply(r,u);
                backend::spmv(1.,A,u,0.,w);
                old = 0;
                restart = false;
                gamma = delta = 0;
#pragma omp parallel for reduction(+:gamma,delta)
                for(ptrdiff_t i=0; i<N; ++i) {
                    gamma += r[i]*u[i];
                    delta += w[i]*u[i];
                }
                // The fresh residual was already checked collectively.
                rr = 0;
            }
            double dots[3] = {gamma,delta,rr};
            // On one rank the dots are already global. Check stopping
            // before applying the preconditioner and multiplying again.
            const bool pending = overlap && comm.size > 1;
            if (!pending) {
                if (comm.size > 1) MPI_Allreduce(MPI_IN_PLACE,dots,3,MPI_DOUBLE,MPI_SUM,comm);
                if (old && dots[2] <= target) { restart = true; continue; }
            }
            MPI_Request request = MPI_REQUEST_NULL;
            if (pending) {
                MPI_Iallreduce(MPI_IN_PLACE,dots,3,MPI_DOUBLE,MPI_SUM,comm,&request);
                // Near convergence an extra AMG application can cost more
                // than waiting for the reduction. Use the previous global
                // norm so all ranks agree before entering P.apply().
                if (check_first && old) {
                    MPI_Wait(&request,MPI_STATUS_IGNORE);
                    if (dots[2] <= target) { restart = true; continue; }
                }
            }
            try {
                P.apply(w,m);
                if (request != MPI_REQUEST_NULL && poll) {
                    int complete=0;
                    MPI_Test(&request,&complete,MPI_STATUS_IGNORE);
                }
                backend::spmv(1.,A,m,0.,n);
            } catch (...) {
                if (request != MPI_REQUEST_NULL) MPI_Wait(&request,MPI_STATUS_IGNORE);
                throw;
            }
            if (request != MPI_REQUEST_NULL) MPI_Wait(&request,MPI_STATUS_IGNORE);
            if (old && dots[2] <= target) {
                restart = true;
                continue;
            }
            if (old) {
                // If the most recent reduction factor repeats, will the
                // next step reach tolerance? Keep overlapping on plateaus.
                check_first = dots[2] / last_rr <= target / dots[2];
                last_rr = dots[2];
            }
            const double beta = old ? dots[0]/old : 0;
            const double denom = dots[1] - (old ? beta*dots[0]/alpha : 0);
            if (!(dots[0] > 0 && denom > 0 && std::isfinite(denom))) {
                if (old) { restart = true; continue; }
                throw std::runtime_error("pipelined_cg: nonpositive curvature");
            }
            alpha = dots[0]/denom;
            old = dots[0];
            // Accumulate the next reduction while the updated entries
            // are still available, avoiding a separate pass over r,u,w.
            gamma = delta = rr = 0;
#pragma omp parallel for reduction(+:gamma,delta,rr)
            for(ptrdiff_t i=0; i<N; ++i) {
                p[i] = u[i] + (beta ? beta*p[i] : 0);
                s[i] = w[i] + (beta ? beta*s[i] : 0);
                q[i] = m[i] + (beta ? beta*q[i] : 0);
                z[i] = n[i] + (beta ? beta*z[i] : 0);
                x[i] += alpha*p[i];
                r[i] -= alpha*s[i];
                u[i] -= alpha*q[i];
                w[i] -= alpha*z[i];
                gamma += r[i]*u[i];
                delta += w[i]*u[i];
                rr += r[i]*r[i];
            }
            ++k;
            restart = k == maxiter || (replace_every && k % replace_every == 0);
        }
    }
};

} // namespace solver
} // namespace mpi
} // namespace amgcl
#endif
