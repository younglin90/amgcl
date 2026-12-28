#ifndef AMGCL_MPI_SOLVER_PIPELINED_BICGSTAB_HPP
#define AMGCL_MPI_SOLVER_PIPELINED_BICGSTAB_HPP

#include <algorithm>
#include <cmath>
#include <limits>
#include <tuple>
#include <type_traits>
#include <vector>
#include <amgcl/mpi/distributed_matrix.hpp>

namespace amgcl { namespace mpi {
template<class Backend> class dummy;
namespace solver {

namespace bicgstab_detail {
template<class P> struct identity_bicgstab : std::false_type {};
template<class B> struct identity_bicgstab<mpi::dummy<B>> : std::true_type {};
}

/// FP64 right-preconditioned BiCGStab for a fixed linear inverse M.
/// Each regular iteration overlaps two reductions with applications of B=A M.
/// All ranks must use the same options. Results include an explicit residual.
struct pipelined_bicgstab {
    typedef std::vector<double> vector;
    unsigned maxiter = 300;
    unsigned replace_every = 50;
    double tol = 1e-8;
    bool overlap = true;
    bool poll = false;

    struct workspace {
        // Prefix m denotes application of M. v=Bp, z=Bv, w=Br, t=B(r-alpha v).
        // Keep the public s and t fields for compatibility. The solver
        // uses r and w in place and leaves these fields unallocated.
        vector r,h,w,v,z,s,t,u,mr,mp,mv,mt;
        size_t bytes() const {
            return sizeof(double)*(r.capacity()+h.capacity()+w.capacity()+v.capacity()+
                    z.capacity()+s.capacity()+t.capacity()+u.capacity()+mr.capacity()+
                    mp.capacity()+mv.capacity()+mt.capacity());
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
        const ptrdiff_t n = A.loc_rows();
        constexpr bool identity = bicgstab_detail::identity_bicgstab<Precond>::value;
        const bool valid = A.loc_cols()==n && b.size()==size_t(n) &&
            x.size()==size_t(n) && &b!=&x && tol>0 && tol<1;
        double local = 0;
        for (double a : b) local = std::isfinite(a) ? (std::max)(local,std::abs(a))
            : (std::numeric_limits<double>::infinity)();
        // All ranks must agree before skipping the initial residual exchange.
        const bool nonzero = std::any_of(x.begin(),x.end(),[](double a){return a!=0;});
        double state[] = {valid ? 0. : 1., local, nonzero ? 1. : 0.};
        if (comm.size>1) MPI_Allreduce(MPI_IN_PLACE,state,3,MPI_DOUBLE,MPI_MAX,comm);
        precondition(!state[0], "pipelined_bicgstab: invalid problem");
        const double scale = state[1];
        precondition(std::isfinite(scale),"pipelined_bicgstab: nonfinite RHS");
        if (scale==0) {
            backend::clear(x);
            return std::make_tuple(0u,0.);
        }
        if (scale<1e-60 || scale>1e60) {
            vector f(n), y(n);
            for (ptrdiff_t i=0;i<n;++i) { f[i]=b[i]/scale; y[i]=x[i]/scale; }
            auto result=(*this)(A,P,f,y,work);
            for (auto &a : y) a*=scale;
            double norms[2]={backend::inner_product(f,f),0};
            backend::residual(b,A,y,f);
            for (auto &a : f) a/=scale;
            norms[1]=backend::inner_product(f,f);
            MPI_Allreduce(MPI_IN_PLACE,norms,2,MPI_DOUBLE,MPI_SUM,comm);
            std::get<1>(result)=std::sqrt(norms[1]/norms[0]);
            precondition(std::isfinite(std::get<1>(result)),
                    "pipelined_bicgstab: invalid unscaled residual");
            x.swap(y);
            return result;
        }

        vector &r=work.r, &h=work.h, &w=work.w, &v=work.v, &z=work.z;
        // s and t replace the old residual and its image until the
        // next update. A restart recomputes both from scratch.
        vector &s=r, &t=w, &u=work.u;
        vector &mr=work.mr, &mp=work.mp, &mv=work.mv, &mt=work.mt;
        for (auto a : {&r,&h,&w,&v,&z,&u,&mp}) a->resize(n);
        if (!identity) for (auto a : {&mr,&mv,&mt}) a->resize(n);
        double b2=0, rho=0, vh=0, rr=0;
        unsigned k=0;
        bool restart=true;
        for (;;) {
            const bool fresh = restart;
            if (restart) {
                if (!k && !state[2]) {
                    r=b;
                    b2=backend::inner_product(b,b);
                    if (comm.size>1) b2=comm.reduce(MPI_SUM,b2);
                    rr=b2;
                } else {
                    backend::residual(b,A,x,r);
                    rr=backend::inner_product(r,r);
                    if (!k) {
                        double norms[2]={backend::inner_product(b,b),rr};
                        if (comm.size>1) MPI_Allreduce(MPI_IN_PLACE,norms,2,MPI_DOUBLE,MPI_SUM,comm);
                        b2=norms[0];
                        rr=norms[1];
                    } else if (comm.size>1) {
                        rr=comm.reduce(MPI_SUM,rr);
                    }
                }
                precondition(std::isfinite(rr),"pipelined_bicgstab: nonfinite residual");
                const double rel=std::sqrt(rr/b2);
                if (rel<=tol || k==maxiter) return std::make_tuple(k,rel);
                h=r;
                rho=rr;
                if (!identity) P.apply(r,mr);
                backend::spmv(1.,A,identity ? r : mr,0.,w);
                vh=0;
#pragma omp parallel for reduction(+:vh)
                for (ptrdiff_t i=0;i<n;++i) {
                    mp[i]=identity ? r[i] : mr[i];
                    v[i]=w[i];
                    vh+=v[i]*h[i];
                }
                rr=0; // Fresh residual was checked above.
                restart=false;
            }

            // The next alpha needs (v,h). The second image z=Bv is independent.
            double first[2]={vh,rr};
            reduce_apply(A,P,first,2,v,mv,z);
            if (!fresh && first[1]<=tol*tol*b2) { restart=true; continue; }
            precondition(first[0]!=0 && std::isfinite(first[0]) &&
                    rho!=0 && std::isfinite(rho), "pipelined_bicgstab: alpha breakdown");
            const double alpha=rho/first[0];
            precondition(std::isfinite(alpha),"pipelined_bicgstab: invalid alpha");

            // s = r-alpha v, t = Bs. Compute Bt while reducing omega products.
            double ss=0, st=0, tt=0, sh=0, th=0;
#pragma omp parallel for reduction(+:ss,st,tt,sh,th)
            for (ptrdiff_t i=0;i<n;++i) {
                s[i]=r[i]-alpha*v[i];
                t[i]=w[i]-alpha*z[i];
                ss+=s[i]*s[i];
                st+=s[i]*t[i];
                tt+=t[i]*t[i];
                sh+=s[i]*h[i];
                th+=t[i]*h[i];
            }
            double second[5]={ss,st,tt,sh,th};
            reduce_apply(A,P,second,5,t,mt,u);
            ++k;
            if (second[0]<=tol*tol*b2) {
                backend::axpby(alpha,mp,1.,x);
                restart=true;
                continue;
            }

            precondition(second[2]>0 && std::isfinite(second[2]),
                    "pipelined_bicgstab: zero image");
            const double omega=second[1]/second[2];
            precondition(omega!=0 && std::isfinite(omega),
                    "pipelined_bicgstab: omega breakdown");
            // Correct x in the original coordinates. Recurrences for M r and
            // M p avoid extra preconditioner calls and storage of p itself.
            const double next=second[3]-omega*second[4];
            const double beta=(next/rho)*(alpha/omega);
            restart = k==maxiter || (replace_every && k%replace_every==0) ||
                !std::isfinite(beta) || std::abs(next)<=
                std::sqrt(std::numeric_limits<double>::epsilon())*std::abs(second[3]);
            // Form the next two products while the updated values are hot.
            vh=rr=0;
#pragma omp parallel for reduction(+:vh,rr)
            for (ptrdiff_t i=0;i<n;++i) {
                const double ms=identity ? s[i] : mr[i]-alpha*mv[i];
                x[i]+=alpha*mp[i]+omega*ms;
                if (!restart) {
                    r[i]=s[i]-omega*t[i];
                    if (!identity) mr[i]=ms-omega*mt[i];
                    w[i]=t[i]-omega*u[i];
                    mp[i]=identity ? r[i]+beta*(mp[i]-omega*v[i])
                                   : mr[i]+beta*(mp[i]-omega*mv[i]);
                    v[i]=w[i]+beta*(v[i]-omega*z[i]);
                    vh+=v[i]*h[i];
                    rr+=r[i]*r[i];
                }
            }
            rho=next;
        }
    }

    private:
        template<class Matrix, class Precond>
        void reduce_apply(const Matrix &A, const Precond &P, double *dots, int count,
                const vector &f, vector &mf, vector &bf) const {
            MPI_Request request=MPI_REQUEST_NULL;
            if (overlap)
                MPI_Iallreduce(MPI_IN_PLACE,dots,count,MPI_DOUBLE,MPI_SUM,A.comm(),&request);
            else
                MPI_Allreduce(MPI_IN_PLACE,dots,count,MPI_DOUBLE,MPI_SUM,A.comm());
            try {
                constexpr bool identity = bicgstab_detail::identity_bicgstab<Precond>::value;
                if (!identity) P.apply(f,mf);
                if (overlap && poll) {
                    int done=0;
                    MPI_Test(&request,&done,MPI_STATUS_IGNORE);
                }
                backend::spmv(1.,A,identity ? f : mf,0.,bf);
            } catch (...) {
                if (overlap) MPI_Wait(&request,MPI_STATUS_IGNORE);
                throw;
            }
            if (overlap) MPI_Wait(&request,MPI_STATUS_IGNORE);
        }
};

}}} // namespace amgcl::mpi::solver
#endif
