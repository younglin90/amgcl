#ifndef AMGCL_SOLVER_CFD_SESSION_HPP
#define AMGCL_SOLVER_CFD_SESSION_HPP
#include <algorithm>
#ifdef _OPENMP
#  include <omp.h>
#endif
#include <cmath>
#include <cstdint>
#include <deque>
#include <memory>
#include <vector>
#include <amgcl/solver/pressure.hpp>
#include <amgcl/solver/fgmres.hpp>

namespace amgcl { namespace solver {

/// Repeated real CPU solves. The session owns its operator and scratch.
/// One session per concurrent caller. Supply a full, sorted, square CSR.
template<class Index = int32_t>
class cfd_session {
public:
    typedef backend::builtin<double,Index,ptrdiff_t> B;
    typedef typename B::matrix matrix;
    typedef std::vector<double> vector;
    typedef amg<B,coarsening::smoothed_aggregation,relaxation::ilu0> hierarchy;
    enum method { automatic, bicg, flexible };
    struct params {
        method algorithm = automatic;
        unsigned maxiter = 300, restart = 30, check_interval = 0;
        unsigned rows_per_thread = 4096, history = 0;
        double tol = 1e-8, abstol = 0, stagnation = 0.9;
        double shift = 0, rebuild_threshold = 0.1;
        bool equilibrate = false, constant_nullspace = false, spd = true;
        bool fewer_reductions = false;
        bool adaptive_damping = false;
        // Optional sequence policies. Bound drift against the last full setup.
        double reuse_threshold = 0;
        size_t partial_rows = 0;
        bool retain_history = false;
        // Opt in to limiting setup and outer Krylov work as well as AMG.
        unsigned session_rows_per_thread = 0;
        // Keep the full team above this cutoff unless also capped by grain.
        size_t session_serial_below = 0;
    };
    struct result {
        unsigned iterations = 0, replacements = 0;
        double residual = 0;
        bool converged = false, recovered = false;
    };
    enum update { reused, rebuilt, reset, lagged, partial };

    explicit cfd_session(const pressure::matrix &A, const params &p=params())
      : cfg(p), n(A.nrows), krylov(n), r(n), dx(n), f(n), backup(n) {
        precondition(n && n<=size_t((std::numeric_limits<Index>::max)()) &&
                p.maxiter && p.restart && p.tol>0 && p.tol<1 && p.abstol>=0 &&
                std::isfinite(p.abstol) && p.stagnation>0 && p.stagnation<=1 &&
                p.shift>=0 && std::isfinite(p.shift) && p.rebuild_threshold>=0 &&
                p.reuse_threshold>=0 && p.reuse_threshold<=p.rebuild_threshold &&
                std::isfinite(p.reuse_threshold) &&
                (!p.constant_nullspace || p.spd), "invalid CFD session options");
        krylov.prm.fewer_reductions=cfg.fewer_reductions;
        set_matrix(A);
    }

    // Transfer operators are only reused on a matching sparsity pattern.
    update set_matrix(const pressure::matrix &A) {
#ifdef _OPENMP
        session_team team(n,cfg);
#endif
        precondition(A.nrows==n && A.ncols==n && A.ptr && A.ptr[0]==0 &&
                size_t(A.ptr[n])==A.nnz, "invalid CSR shape");
        bool same=op && op->nnz==A.nnz && std::equal(A.ptr,A.ptr+n+1,op->ptr);
        // A sequence of small updates must not bypass a full refresh forever.
        const matrix *reference = anchor ? anchor.get() : op.get();
        double change=0;
        bool identical=same;
        size_t dirty_rows=0;
        vector d(n,1);
        for (size_t i=0;i<n;++i) {
            precondition(A.ptr[i]>=0 && A.ptr[i]<=A.ptr[i+1] &&
                    size_t(A.ptr[i+1])<=A.nnz,"invalid CSR offsets");
            bool dirty=false;
            double diag=0, sum=0, mag=0;
            ptrdiff_t last=-1;
            for (ptrdiff_t j=A.ptr[i];j<A.ptr[i+1];++j) {
                const auto c=A.col[j];
                const double a=A.val[j];
                precondition(c>last && size_t(c)<n && std::isfinite(a),"invalid CSR row");
                last=c;
                if (size_t(c)==i) diag=a;
                sum+=a;
                mag+=std::abs(a);
                if (same) {
                    if (op->col[j]!=c) same=false;
                    else {
                        identical = identical && op->val[j]==a;
                        const double old = reference->val[j];
                        if (old!=a) {
                            dirty = true;
                            change=(std::max)(change,std::abs(a-old)/
                                    (std::max)(std::abs(a),std::abs(old)));
                        }
                    }
                }
            }
            dirty_rows += dirty;
            precondition(cfg.spd ? diag>0 : diag!=0,"missing or invalid diagonal");
            if (cfg.constant_nullspace)
                precondition(std::abs(sum)<=1e-12*mag,"matrix does not annihilate constants");
            if (cfg.equilibrate) d[i]=1/std::sqrt(std::abs(diag));
        }
        if (same && identical && pc && !stale) return reused;
        auto next=std::make_shared<matrix>(A);
        if (same && pc && !stale && !fine_changed &&
                cfg.reuse_threshold>0 && change<=cfg.reuse_threshold) {
            // Keep both the old preconditioner and its matching equilibration.
            // Krylov SpMVs and final checks always use the current matrix.
            if (!anchor) anchor = op;
            op = next;
            refresh_history();
            return lagged;
        }
        auto M=next;
        if (cfg.shift || cfg.equilibrate || cfg.constant_nullspace) {
            M=std::make_shared<matrix>(*next);
#pragma omp parallel for schedule(static)
            for (ptrdiff_t i=0;i<ptrdiff_t(n);++i)
                for (ptrdiff_t j=M->ptr[i];j<M->ptr[i+1];++j) {
                    const Index c=M->col[j];
                    double &a=M->val[j];
                    a*=d[i]*d[c];
                    if (c==i) a+=std::abs(a)*(cfg.shift+(cfg.constant_nullspace && !i ? 1 : 0));
                }
        }
        update action=reset;
        if (same && !stale && change<=cfg.rebuild_threshold && pc) {
            // In-place rebuild may fail after changing some levels.
            try {
                if (cfg.partial_rows && dirty_rows<=cfg.partial_rows &&
                        pc->rebuild_fine(M)) {
                    action=partial;
                } else {
                    pc->rebuild(M);
                    action=rebuilt;
                }
            }
            catch (...) { pc.reset(); throw; }
        } else {
            typename hierarchy::params q;
            q.allow_rebuild=true;
            q.coarse_enough=500;
            q.rows_per_thread=cfg.rows_per_thread;
            q.coarsening.estimate_spectral_radius=cfg.spd;
            q.relax.damping_iters=cfg.spd ? 12 : 0;
            q.relax.retry_spd_shift=cfg.spd;
            q.relax.adaptive_damping=cfg.spd && cfg.adaptive_damping;
            pc.reset(new hierarchy(M,q));
        }
        stale=false;
        fine_changed=action==partial;
        if (fine_changed) {
            if (!anchor) anchor=op;
        } else anchor.reset();
        op=next;
        scaling.swap(d);
        if (action==reset) basis.clear();
        else refresh_history();
        return action;
    }

    result solve(const vector &b, vector &x) {
#ifdef _OPENMP
        session_team team(n,cfg);
#endif
        precondition(pc && b.size()==n && &b!=&x,"invalid CFD session RHS");
        const double norm=detail::scaled_norm(b);
        precondition(std::isfinite(norm),"nonfinite RHS norm");
        result out;
        if (!norm) { x.assign(n,0); out.converged=true; return out; }
        const double scale=detail::rhs_scale(norm);
        long double sum=0;
        for (size_t i=0;i<n;++i) {
            f[i]=b[i]/scale;
            if (cfg.constant_nullspace) sum+=f[i];
        }
        if (cfg.constant_nullspace)
            precondition(std::abs(sum)<=1e-12L*std::sqrt(double(n))*(norm/scale),
                    "incompatible constant-nullspace RHS");
        x.assign(n,0);
        r=f;
        // The recycled pairs satisfy C=A U, with orthonormal columns C.
        for (const auto &v:basis) {
            const double a=backend::inner_product(v.c,r);
            backend::axpby(a,v.u,1.,x);
            backend::axpby(-a,v.c,1.,r);
        }
        double rel=basis.empty() ? 1 : verify(f,x,norm/scale);
        if (cfg.retain_history && (!std::isfinite(rel) || rel>1)) {
            // A numerically poor projection must never worsen a cold start.
            basis.clear();
            x.assign(n,0);
            r=f;
            rel=1;
        }
        const double goal=(std::max)(cfg.tol,cfg.abstol/norm);
        bool use_gmres=cfg.algorithm==flexible;
        unsigned remaining=cfg.maxiter;
        while (rel>goal && remaining) {
            const unsigned block=cfg.check_interval ? (std::min)(remaining,cfg.check_interval) : remaining;
            const double before=rel;
            const double local_tol=(std::min)(0.5,goal/rel);
            backend::clear(dx);
            unsigned used=0;
            try {
                scaled_pc P{*this};
                if (use_gmres) {
                    if (!gm) {
                        typename fgmres<B>::params q;
                        q.M=cfg.restart;
                        q.cgs2=true;
                        gm.reset(new fgmres<B>(n,q));
                    }
                    gm->prm.tol=local_tol;
                    gm->prm.maxiter=block;
                    used=std::get<0>((*gm)(*op,P,r,dx));
                } else {
                    krylov.prm.tol=local_tol;
                    krylov.prm.maxiter=block;
                    used=std::get<0>(krylov(*op,P,r,dx));
                }
            } catch (const std::runtime_error&) {
                if (use_gmres || cfg.algorithm!=automatic) throw;
                use_gmres=out.recovered=true;
                continue;
            }
            remaining-=(std::min)(remaining,(std::max)(1u,used));
            out.iterations+=used;
            backup=x;
            backend::axpby(1.,dx,1.,x);
            rel=verify(f,x,norm/scale);
            if (!std::isfinite(rel) || rel>=before) {
                x.swap(backup);
                rel=verify(f,x,norm/scale);
                if (use_gmres || cfg.algorithm!=automatic) break;
            }
            if (rel<=goal || !remaining) break;
            ++out.replacements;
            if (cfg.algorithm==automatic && (rel>=before*cfg.stagnation || used<block))
                use_gmres=out.recovered=true;
        }
        if (cfg.constant_nullspace) {
            long double mean=0;
            for (double a:x) mean+=a;
            for (double &a:x) a-=double(mean/n);
        }
        if (scale!=1) for (double &a:x) a*=scale;
        out.residual=verify(b,x,norm);
        out.converged=std::isfinite(out.residual) && out.residual<=goal;
        stale=!out.converged;
        if (out.converged && cfg.history && out.iterations) remember(x);
        return out;
    }

    std::vector<result> solve_many(const std::vector<vector> &b, std::vector<vector> &x) {
        precondition(&b!=&x,"aliased batch");
        x.resize(b.size());
        std::vector<result> info;
        for(size_t i=0;i<b.size();++i) info.push_back(solve(b[i],x[i]));
        return info;
    }
    size_t bytes() const {
        return (pc ? pc->bytes() : 0) + krylov.bytes() + (gm ? gm->bytes() : 0)
            + n*sizeof(double)*(5+2*basis.size())
            + (pc && op.get()!=pc->system_matrix_ptr().get() ? backend::bytes(*op) : 0)
            + (anchor && (!pc || anchor.get()!=pc->system_matrix_ptr().get())
                    ? backend::bytes(*anchor) : 0);
    }
private:
#ifdef _OPENMP
    // Restore the calling task's team limit on normal and exceptional exits.
    struct session_team {
        int previous = 0;
        session_team(size_t rows, const params &cfg) {
            const unsigned grain=cfg.session_rows_per_thread;
            const bool small=rows<cfg.session_serial_below;
            if (!small && !grain) return;
            const int limit = omp_get_max_threads();
            const size_t workers = small ? 1 : (std::max)(size_t(1), rows / grain);
            if (workers < static_cast<size_t>(limit)) {
                previous = limit;
                omp_set_num_threads(static_cast<int>(workers));
            }
        }
        ~session_team() { if (previous) omp_set_num_threads(previous); }
        session_team(const session_team&) = delete;
        session_team& operator=(const session_team&) = delete;
    };
#endif
    params cfg;
    size_t n;
    std::shared_ptr<matrix> op, anchor;
    bool fine_changed=false;
    std::unique_ptr<hierarchy> pc;
    bicgstab<B> krylov;
    std::unique_ptr<fgmres<B>> gm;
    vector r,dx,f,backup,scaling;
    bool stale=false;
    struct pair { vector u,c; };
    std::deque<pair> basis;
    struct scaled_pc {
        cfd_session &owner;
        template<class X,class Y> void apply(const X &x,Y &y) const {
            if (!owner.cfg.equilibrate) { owner.pc->apply(x,y); return; }
            auto &t=owner.backup;
            for(size_t i=0;i<owner.n;++i) t[i]=owner.scaling[i]*x[i];
            owner.pc->apply(t,y);
            for(size_t i=0;i<owner.n;++i) y[i]*=owner.scaling[i];
        }
    };
    double verify(const vector &b,const vector &x,double norm) {
        backend::residual(b,*op,x,r);
        return detail::scaled_norm(r)/norm;
    }
    void refresh_history() {
        if (!cfg.retain_history) { basis.clear(); return; }
        // Recompute A*U and orthogonalize against the new operator.
        std::deque<pair> previous;
        previous.swap(basis);
        for (const auto &v : previous) remember(v.u);
    }
    void remember(const vector &x) {
        pair v{x,vector(n)};
        backend::spmv(1.,*op,x,0.,v.c);
        double orig=detail::scaled_norm(v.c);
        for (int pass=0;pass<2;++pass) for(const auto &a:basis) {
            const double h=backend::inner_product(v.c,a.c);
            backend::axpby(-h,a.c,1.,v.c);
            backend::axpby(-h,a.u,1.,v.u);
        }
        double len=detail::scaled_norm(v.c);
        if (!(len>1e-10*orig && std::isfinite(len))) return;
        for (size_t i=0;i<n;++i) {
            v.u[i]/=len; v.c[i]/=len;
            if (!std::isfinite(v.u[i])) return;
        }
        if (basis.size()==cfg.history) basis.pop_front();
        basis.push_back(std::move(v));
    }
};
}}
#endif
