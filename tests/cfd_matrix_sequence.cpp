// Time the full session including setup, four coefficient updates and
// the external check of each new operator. Input and manufactured loads
// are excluded. Reuse is optional and never changes the Krylov operator.
#include <amgcl/solver/cfd_session.hpp>
#include <amgcl/io/mm.hpp>
#include <chrono>
#include <iostream>
#include <string>
using Session=amgcl::solver::cfd_session<>;
using Matrix=amgcl::solver::pressure::matrix;
using V=std::vector<double>;
using Clock=std::chrono::steady_clock;

int main(int argc,char **argv) {
    if(argc!=3) return 2;
    const std::string type(argv[1]);
    if(type!="spd" && type!="general") return 2;
    amgcl::io::mm_reader reader(argv[2]);
    if(reader.rows()!=reader.cols() || !reader.rows()) return 2;
    std::vector<ptrdiff_t> ptr,col;
    V val;
    reader(ptr,col,val);
    size_t n=ptr.size()-1;
    Matrix M(n,n,ptr,col,val);
    amgcl::backend::sort_rows(M);
    V exact(n),x,r(n);
    std::vector<V> rhs(5,V(n));
    for(size_t j=0;j<rhs.size();++j) {
        for(size_t i=0;i<n;++i) exact[i]=1+std::sin(.013*i+.001*j);
        amgcl::backend::spmv(1.,M,exact,0.,rhs[j]);
    }
    for(bool reuse : {false,true,true,false}) {
        Matrix A(M);
        Session::params p;
        p.spd=type=="spd";
        p.history=3;
        if(reuse) {
            p.reuse_threshold=.001;
            p.partial_rows=8;
            p.retain_history=true;
        }
        unsigned count=0;
        double worst=0;
        std::string actions;
        const auto start=Clock::now();
        try {
            Session solver(A,p);
            for(size_t j=0;j<rhs.size();++j) {
                if(j) {
                    // Small positive diagonal updates preserve SPD for SPD inputs.
                    for(size_t i=0;i<(std::min)(n,size_t(8));++i)
                        for(auto k=A.ptr[i];k<A.ptr[i+1];++k)
                            if(size_t(A.col[k])==i) A.val[k]*=1.0006;
                    auto change=solver.set_matrix(A);
                    actions+=change==Session::lagged ? 'L' : change==Session::partial ? 'P' :
                        change==Session::rebuilt ? 'B' : change==Session::reset ? 'R' : 'U';
                }
                auto result=solver.solve(rhs[j],x);
                count+=result.iterations;
                amgcl::backend::residual(rhs[j],A,x,r);
                double rel=amgcl::solver::detail::scaled_norm(r)/amgcl::solver::detail::scaled_norm(rhs[j]);
                if(!(result.converged && rel<=p.tol)) {
                    std::cerr<<"failed step "<<j<<" iterations "<<count<<" residual "<<rel<<std::endl;
                    return 1;
                }
                worst=std::max(worst,rel);
            }
        } catch(const std::exception &e) {
            std::cerr<<e.what()<<std::endl;
            return 1;
        }
        const double seconds=std::chrono::duration<double>(Clock::now()-start).count();
        std::cout<<argv[2]<<" "<<reuse<<" "<<actions<<" "<<count<<" "<<worst<<" "<<seconds<<std::endl;
    }
}
