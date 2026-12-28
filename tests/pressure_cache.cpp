#include <amgcl/solver/pressure.hpp>
#include <amgcl/reorder/cache_order.hpp>
#include <amgcl/backend/host_operator.hpp>
#include <amgcl/io/mm.hpp>
#include <chrono>
#include <iostream>

using clock_type=std::chrono::steady_clock;
static double elapsed(clock_type::time_point start) {
    return std::chrono::duration<double>(clock_type::now()-start).count();
}

int main(int argc,char **argv) {
    const bool compare=argc==3 && std::string(argv[2])=="--guard";
    if(argc!=2 && !compare) return 2;
    using namespace amgcl;
    using P=solver::pressure;
    using H=backend::host_operator<>;
    using V=std::vector<double>;
    using I=std::vector<ptrdiff_t>;
    using R=reorder::cache_order<>;
    I ptr,col;
    V val;
    io::mm_reader reader(argv[1]);
    if(!reader.rows() || reader.rows()!=reader.cols()) return 2;
    reader(ptr,col,val);
    const ptrdiff_t n=ptr.size()-1;
    P::matrix A(n,n,ptr,col,val);
    V exact(n),b(n),x(n),r(n);
    for(ptrdiff_t i=0;i<n;++i) exact[i]=1+std::sin(.013*i);
    backend::spmv(1.,A,exact,0.,b);
    const double norm=solver::detail::scaled_norm(b);
    for(int mode : (compare ? I{0,1,2,2,1,0} : I{0,1,1,0})) {
        std::fill(x.begin(),x.end(),0.);
        const auto t=clock_type::now();
        R::result picked;
        P::params prm;
        P::result result;
        if(mode) {
            I order(n);
            picked=R::get(A,order,mode==2 ? 0.25 : 0.0);
            if(picked.selected!=R::original) {
                I inv(n),p(1,0),c;
                V v,g(n),y(n);
                c.reserve(col.size()); v.reserve(val.size());
                for(ptrdiff_t i=0;i<n;++i) inv[order[i]]=i;
                for(ptrdiff_t i=0;i<n;++i) {
                    auto k=order[i]; g[i]=b[k];
                    for(auto j=ptr[k];j<ptr[k+1];++j) {
                        c.push_back(inv[col[j]]); v.push_back(val[j]);
                    }
                    p.push_back(c.size());
                }
                P::matrix M(n,n,p,c,v);
                result=P::solve(M,g,y,prm);
                for(ptrdiff_t i=0;i<n;++i) x[order[i]]=y[i];
            } else result=P::solve(A,b,x,prm);
        } else result=P::solve(A,b,x,prm);
        double total=elapsed(t);
        backend::residual(b,A,x,r);
        double rel=solver::detail::scaled_norm(r)/norm;
        std::cout<<"solve "<<mode<<" "<<picked.selected<<" "<<picked.initial<<" "
                 <<picked.final<<" "<<result.iterations<<" "<<rel<<" "<<total<<std::endl;
        if(!(rel<=prm.tol && result.residual<=prm.tol)) return 1;
    }
    if(compare) return 0;
    auto M=std::make_shared<H::matrix>(n,n,ptr,col,val);
    for(auto mode:{H::native,H::weighted,H::automatic,H::automatic,H::weighted,H::native}) {
        const auto t=clock_type::now();
        H op(M,mode);
        auto out=op.create_output();
        auto start=clock_type::now();
        for(int j=0;j<32;++j) op.product(1.,exact,0.,*out);
        double products=elapsed(start);
        double total=elapsed(t);
        for(ptrdiff_t i=0;i<n;++i) r[i]=b[i]-(*out)[i];
        double rel=solver::detail::scaled_norm(r)/norm;
        std::cout<<"product "<<mode<<" "<<op.storage()<<" "<<products<<" "<<total<<" "<<rel<<std::endl;
        if(!(rel<1e-12)) return 1;
    }
}
