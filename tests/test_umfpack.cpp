#include <amgcl/solver/umfpack.hpp>
#include <amgcl/solver/detail/scaled_norm.hpp>
#include <amgcl/io/mm.hpp>
#include <chrono>
#include <iostream>

using Solver=amgcl::solver::umfpack;
using Matrix=amgcl::backend::crs<double>;
using V=std::vector<double>;
using I=std::vector<ptrdiff_t>;
using Clock=std::chrono::steady_clock;

void check(bool ok) { amgcl::precondition(ok,"pivoted solve regression"); }

int main(int argc,char **argv) {
    Matrix A(2,2,I{0,1,3},I{1,0,1},V{2.,3.,4.});
    Solver s(A);
    V x{4,11};
    s(x,x);
    check(std::abs(x[0]-1.)<1e-13 && std::abs(x[1]-2.)<1e-13);
    check(s.set_matrix(A)==Solver::unchanged);
    A.val[1]=6;
    check(s.set_matrix(A)==Solver::refactored);
    A.val[1]=0;
    bool rejected=false;
    try { s.set_matrix(A); } catch(const std::runtime_error&) {rejected=true;}
    check(rejected);
    s(V{4,14},x);
    check(std::abs(x[0]-1.)<1e-13 && std::abs(x[1]-2.)<1e-13);
    Matrix B(2,2,I{0,1,2},I{0,1},V{1.,2.});
    check(s.set_matrix(B)==Solver::analyzed);
    s(V{3,4},x);
    check(x[0]==3. && x[1]==2.);
    amgcl::backend::crs<double,int,int> compact(2,2,I{0,2,4},I{0,1,0,1},V{1,2,3,5});
    check(s.set_matrix(compact)==Solver::analyzed);
    compact.col[1]=0;
    rejected=false;
    try { s.set_matrix(compact); } catch(const std::runtime_error&) {rejected=true;}
    check(rejected);
    compact.col[1]=1;
    compact.val[1]=std::numeric_limits<double>::infinity();
    rejected=false;
    try { s.set_matrix(compact); } catch(const std::runtime_error&) {rejected=true;}
    check(rejected);
    s(V{5,13},x);
    check(std::abs(x[0]-1.)<1e-12 && std::abs(x[1]-2.)<1e-12);
    for(int arg=1;arg<argc;++arg) {
        amgcl::io::mm_reader input(argv[arg]);
        I p,c; V v;
        input(p,c,v);
        const size_t n=p.size()-1;
        Matrix M(n,input.cols(),p,c,v);
        amgcl::backend::sort_rows(M);
        V b(n),r(n),exact(n);
        for(bool reuse:{false,true,true,false}) {
            std::unique_ptr<Solver> lu;
            double seconds=0,worst=0;
            for(int j=0;j<3;++j) {
                for(size_t i=0;i<n;++i) exact[i]=1+std::sin(.013*i+.1*j);
                amgcl::backend::spmv(1.,M,exact,0.,b);
                auto start=Clock::now();
                if(!reuse) lu.reset();
                if(!lu) lu.reset(new Solver(M));
                (*lu)(b,x);
                seconds+=std::chrono::duration<double>(Clock::now()-start).count();
                amgcl::backend::residual(b,M,x,r);
                double rel=amgcl::solver::detail::scaled_norm(r)/amgcl::solver::detail::scaled_norm(b);
                check(rel<=1e-8);
                worst=std::max(worst,rel);
            }
            std::cout<<argv[arg]<<" "<<reuse<<" "<<n<<" "<<worst<<" "<<seconds<<std::endl;
        }
    }
}
