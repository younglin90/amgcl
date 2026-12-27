// Compare residual fusion and cached Galerkin updates with the scalar paths.
#include <amgcl/backend/builtin.hpp>
#include <amgcl/backend/fused.hpp>
#include <amgcl/coarsening/detail/galerkin.hpp>
#include <chrono>
#include <cmath>
#include <iostream>
#include <string>
#include <vector>
#include <stdexcept>

namespace be=amgcl::backend;
namespace co=amgcl::coarsening::detail;
using M=be::builtin<double>::matrix;
using V=std::vector<double>;
using Clock=std::chrono::steady_clock;

static void run(int n, bool cached) {
    std::vector<ptrdiff_t> p{0},c,t{0},k;
    V a,w,b(n,1),x(n),r(n);
    for(int i=0;i<n;i++) {
        if(i) { c.push_back(i-1); a.push_back(-1); }
        c.push_back(i); a.push_back(3);
        if(i+1<n) { c.push_back(i+1); a.push_back(-1); }
        p.push_back(c.size());
        k.push_back(i/2); t.push_back(i+1); w.push_back(1);
        x[i]=std::sin(i*.01);
    }
    M A(n,n,p,c,a),P(n,n/2,t,k,w);
    auto R=be::transpose(P);
    co::galerkin_workspace<M> work;
    double setup=0,apply=0;
    for(int it=0;it<6;it++) {
        A.val[0]=3+it*.01;
        auto start=Clock::now();
        auto C=cached?co::galerkin(A,P,*R,work):co::galerkin(A,P,*R);
        setup+=std::chrono::duration<double>(Clock::now()-start).count();
        if(C->nnz!=size_t(3*n/2-2)) throw std::logic_error("bad coarse pattern");
        for(int i=0;i<n/2;i++) for(auto j=C->ptr[i];j<C->ptr[i+1];j++) {
            double expected=C->col[j]==i?4+(i?0:it*.01):-1;
            if(!(std::abs(C->val[j]-expected)<1e-12)) throw std::logic_error("bad Galerkin update");
        }
        double rr=0;
        x[0]=it*.125;
        start=Clock::now();
        if(cached) be::fuse(be::fused::residual(b,A,x,r),be::fused::dot(rr,r,r));
        else { be::residual(b,A,x,r); rr=be::inner_product(r,r); }
        apply+=std::chrono::duration<double>(Clock::now()-start).count();
        double check=0;
        for(int i=0;i<n;i++) {
            double v=1-(i?3:A.val[0])*x[i]+(i?x[i-1]:0)+(i+1<n?x[i+1]:0);
            if(!(std::abs(v-r[i])<1e-12)) throw std::logic_error("bad residual");
            check+=v*v;
        }
        if(!(std::abs(rr-check)<1e-10*check)) throw std::logic_error("bad norm");
    }
    std::cout<<n<<" "<<cached<<" "<<setup<<" "<<apply<<"\n";
}
int main(int argc,char**argv) {
    int n=argc==2 && std::string(argv[1])=="--timing"?500000:1024;
    for(bool fast:{false,true,true,false}) run(n,fast);
}
