// Time the full session including setup, four coefficient updates and
// the external check of each new operator. Input and manufactured loads
// are excluded. Reuse is optional and never changes the Krylov operator.
#include <amgcl/solver/cfd_session.hpp>
#include <amgcl/io/mm.hpp>
#include <chrono>
#include <iostream>
#include <iomanip>
#include <memory>
#include <stdexcept>
#include <string>
using Session=amgcl::solver::cfd_session<>;
using Matrix=amgcl::solver::pressure::matrix;
using V=std::vector<double>;
using Clock=std::chrono::steady_clock;

// Stream supplied operator/RHS pairs in chronological order. Keep the
// session across steps but never keep an entire trajectory in memory.
static int replay(bool spd, const std::string &policy, int files, char **paths) {
    if(files<4 || files%2 || (policy!="lag" && policy!="partial" &&
            policy!="history" && policy!="combined")) return 2;
    std::cout<<"run,policy,step,action,iterations,true_residual,update_s,solve_s,total_s\n"
             <<std::setprecision(12);
    for(int run=0;run<4;++run) {
        const bool candidate=run==1 || run==2;
        Session::params p;
        p.spd=spd;
        if(candidate) {
            if(policy=="lag" || policy=="combined") p.reuse_threshold=.001;
            if(policy=="partial" || policy=="combined") p.partial_rows=8;
            if(policy=="history" || policy=="combined") {
                p.history=3;
                p.retain_history=true;
            }
        }
        std::unique_ptr<Session> session;
        V x,r;
        for(int i=0;i<files;i+=2) {
            try {
                amgcl::io::mm_reader matrix(paths[i]), load(paths[i+1]);
                const auto n=matrix.rows();
                if(!n || matrix.cols()!=n || load.rows()!=n || load.cols()!=1 ||
                        (i && n!=x.size()))
                    throw std::runtime_error("incompatible matrix or RHS dimensions");
                Matrix A;
                V b;
                {
                    std::vector<ptrdiff_t> ptr,col;
                    V val;
                    matrix(ptr,col,val);
                    A=Matrix(n,n,ptr,col,val);
                }
                load(b);
                amgcl::backend::sort_rows(A);
                r.resize(n);
                const auto start=Clock::now();
                const char *action="setup";
                if(!session) session.reset(new Session(A,p));
                else {
                    switch(session->set_matrix(A)) {
                        case Session::reused: action="reused"; break;
                        case Session::lagged: action="lagged"; break;
                        case Session::partial: action="partial"; break;
                        case Session::rebuilt: action="rebuilt"; break;
                        case Session::reset: action="reset"; break;
                    }
                }
                const auto ready=Clock::now();
                const auto result=session->solve(b,x);
                const auto end=Clock::now();
                amgcl::backend::residual(b,A,x,r);
                using amgcl::solver::detail::scaled_norm;
                const double norm=scaled_norm(b);
                const double residual=scaled_norm(r);
                const double rel=norm ? residual/norm : residual;
                std::cout<<run<<","<<(candidate ? policy : "default")<<","<<i/2<<","
                         <<action<<","<<result.iterations<<","<<rel<<","
                         <<std::chrono::duration<double>(ready-start).count()<<","
                         <<std::chrono::duration<double>(end-ready).count()<<","
                         <<std::chrono::duration<double>(end-start).count()<<"\n";
                if(!(result.converged && rel<=(norm ? p.tol : 0.0)))
                    throw std::runtime_error("original system residual check failed");
            } catch(const std::exception &e) {
                std::cerr<<"run "<<run<<" step "<<i/2<<" ("<<paths[i]<<", "
                         <<paths[i+1]<<"): "<<e.what()<<std::endl;
                return 1;
            }
        }
    }
    return 0;
}

int main(int argc,char **argv) {
    if(argc<3) return 2;
    const std::string type(argv[1]);
    if(type!="spd" && type!="general") return 2;
    if(std::string(argv[2])=="--replay") {
        if(argc<4) return 2;
        return replay(type=="spd",argv[3],argc-4,argv+4);
    }
    if(argc!=3) return 2;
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
