#include "cfd_session.h"
#include <amgcl/solver/cfd_session.hpp>
namespace {
using session=amgcl::solver::cfd_session<>;
struct handle {
    int n;
    session s;
    handle(int n,const amgcl::solver::pressure::matrix &a,const session::params &p)
        :n(n),s(a,p){}
};
}
extern "C" void *amgcl_cfd_create(int n,ptrdiff_t nnz,const ptrdiff_t *p,
        const ptrdiff_t *c,const double *v,int mode,unsigned history) try {
    if(n<=0 || nnz<n || !p || !c || !v || p[0]!=0 || p[n]!=nnz || mode<0 || mode>2)
        return nullptr;
    for(int i=0;i<n;++i) if(p[i]<0 || p[i]>=p[i+1]) return nullptr;
    session::params prm;
    prm.algorithm=static_cast<session::method>(mode);
    prm.history=history;
    amgcl::solver::pressure::matrix A(n,n,std::vector<ptrdiff_t>(p,p+n+1),
            std::vector<ptrdiff_t>(c,c+nnz),std::vector<double>(v,v+nnz));
    return new handle(n,A,prm);
} catch (...) { return nullptr; }

extern "C" int amgcl_cfd_solve(void *h,int n,const double *rhs,double *x,
        unsigned *iterations,double *residual) try {
    handle *obj=static_cast<handle*>(h);
    if (!obj || n!=obj->n || !rhs || !x || !iterations || !residual) return -1;
    session::vector y;
    auto info=obj->s.solve(session::vector(rhs,rhs+n),y);
    std::copy(y.begin(),y.end(),x);
    *iterations=info.iterations;
    *residual=info.residual;
    return info.converged ? 0 : 1;
} catch (...) { return -1; }

extern "C" void amgcl_cfd_destroy(void *h) { delete static_cast<handle*>(h); }
