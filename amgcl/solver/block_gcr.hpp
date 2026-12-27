#ifndef AMGCL_SOLVER_BLOCK_GCR_HPP
#define AMGCL_SOLVER_BLOCK_GCR_HPP
#include <amgcl/solver/detail/scaled_norm.hpp>
#include <vector>

namespace amgcl { namespace solver {

// Restarted block GCR. Real host CSR, zero initial guess. Share the image
// basis across columns, dropping dependent directions by reorthogonalization.
struct block_gcr {
    using vector = std::vector<double>;
    using panel = std::vector<vector>;
    unsigned restart=8, maxiter=100;
    double tol=1e-8;
    struct result { unsigned steps; vector relative; bool converged; };

    template<class CSR>
    result operator()(const CSR &A,const panel &b,panel &x) const {
        const size_t n=A.nrows,k=b.size();
        precondition(&b!=&x && n && n==A.ncols && k && restart && maxiter &&
            tol>0 && tol<1 && k<=size_t(-1)/restart,"invalid block GCR input");
        vector norm(k);
        panel f=b;
        for(size_t j=0;j<k;++j) {
            precondition(b[j].size()==n,"block RHS size");
            norm[j]=detail::scaled_norm(b[j]);
            precondition(std::isfinite(norm[j]),"invalid load");
            if(norm[j]) for(double &v:f[j]) v/=norm[j];
        }
        x.assign(k,vector(n));
        panel r=f, u(k*restart,vector(n)),c=u;
        result out{0,vector(k),false};
        size_t rank=0;
        double dot=0,original=0;
        bool stop=false;
        // No nested backend calls or allocations inside this persistent team.
#pragma omp parallel
        {
            for(unsigned step=0;step<maxiter;++step) {
#pragma omp single
                { if(step%restart==0) rank=0; stop=true; }
                for(size_t j=0;j<k;++j) {
#pragma omp single
                    dot=0;
#pragma omp for reduction(+:dot)
                    for(ptrdiff_t i=0;i<ptrdiff_t(n);++i) {
                        double a=f[j][i];
                        for(auto t=A.ptr[i];t<A.ptr[i+1];++t) a-=A.val[t]*x[j][A.col[t]];
                        r[j][i]=a;
                        dot+=a*a;
                    }
#pragma omp single
                    { out.relative[j]=std::sqrt(dot); if(!(out.relative[j]<=tol)) stop=false; }
                }
                if(stop) break;
                for(size_t j=0;j<k;++j) {
                    if(out.relative[j]<=tol) continue;
                    const size_t q=rank;
#pragma omp single
                    dot=0;
#pragma omp for reduction(+:dot)
                    for(ptrdiff_t i=0;i<ptrdiff_t(n);++i) {
                        double a=0;
                        for(auto t=A.ptr[i];t<A.ptr[i+1];++t) a+=A.val[t]*r[j][A.col[t]];
                        u[q][i]=r[j][i]; c[q][i]=a; dot+=a*a;
                    }
#pragma omp single
                    original=dot;
                    for(int pass=0;pass<2;++pass) for(size_t h=0;h<q;++h) {
#pragma omp single
                        dot=0;
#pragma omp for reduction(+:dot)
                        for(ptrdiff_t i=0;i<ptrdiff_t(n);++i) dot+=c[q][i]*c[h][i];
#pragma omp for
                        for(ptrdiff_t i=0;i<ptrdiff_t(n);++i) {
                            u[q][i]-=dot*u[h][i]; c[q][i]-=dot*c[h][i];
                        }
                    }
#pragma omp single
                    dot=0;
#pragma omp for reduction(+:dot)
                    for(ptrdiff_t i=0;i<ptrdiff_t(n);++i) dot+=c[q][i]*c[q][i];
                    const double length=std::sqrt(dot);
#pragma omp barrier
                    if(!(length>1e-12*std::sqrt(original)) || !std::isfinite(length)) continue;
#pragma omp for
                    for(ptrdiff_t i=0;i<ptrdiff_t(n);++i) {
                        u[q][i]/=length; c[q][i]/=length;
                    }
                    for(size_t h=0;h<k;++h) {
#pragma omp single
                        dot=0;
#pragma omp for reduction(+:dot)
                        for(ptrdiff_t i=0;i<ptrdiff_t(n);++i) dot+=c[q][i]*r[h][i];
#pragma omp for
                        for(ptrdiff_t i=0;i<ptrdiff_t(n);++i) {
                            x[h][i]+=dot*u[q][i]; r[h][i]-=dot*c[q][i];
                        }
                    }
#pragma omp single
                    ++rank;
                }
#pragma omp single
                ++out.steps;
            }
        }
        out.converged=true;
        for(size_t j=0;j<k;++j) {
            for(double &v:x[j]) v*=norm[j];
            backend::residual(b[j],A,x[j],r[j]);
            out.relative[j]=detail::scaled_norm(r[j])/(norm[j]?norm[j]:1);
            if(!(out.relative[j]<=tol)) out.converged=false;
        }
        return out;
    }
};
}}
#endif
