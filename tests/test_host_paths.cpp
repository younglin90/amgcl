#include <amgcl/solver/verified.hpp>
#include <amgcl/backend/host_operator.hpp>
#include <amgcl/preconditioner/pressure_commutator.hpp>
#include <amgcl/coarsening/plain_aggregates.hpp>
#include <cmath>
#include <iostream>
using V=std::vector<double>;
using I=std::vector<ptrdiff_t>;
using B=amgcl::backend::builtin<double>;
using M=B::matrix;
struct inverse {
    V d;
    template<class X,class Y> void apply(const X &r,Y &x) const {
        for(size_t i=0;i<d.size();++i) x[i]=r[i]/d[i];
    }
};
int main(){
    using namespace amgcl;
    typedef backend::host_operator<> H;
    using namespace preconditioner;
    I p{0,2,4},c{0,1,0,1};
    V v{4,2,3,5}, r{4,9}, y(2);
    M F(2,2,p,c,v);
    auto bad=[](const V&,V&) { return std::make_tuple(1,0.); };
    auto good=[](const V&b,V&x) { x.assign(2,b[0]/6); return std::make_tuple(1,0.); };
    for(double s : {1e-170,1.,1e155}) {
        V rhs{6*s,8*s};
        if(solver::verified_solve(F,bad,rhs,y).converged ||
            !solver::verified_solve(F,good,rhs,y).converged) return 7;
    }
    inverse L{{2,3}}, Q{{4,5}};
    pcd<B,inverse,inverse> P(L,F,Q);
    P.apply(r,y);
    if(std::abs(y[0]-3.5)>1e-12 || std::abs(y[1]-4.2)>1e-12) return 1;
    I pp{0,2},cc{0,1},pt{0,1,2},ct{0,0};
    V w{2,5};
    M D(1,2,pp,cc,w),T(2,1,pt,ct,w);
    inverse S{{6}};
    lsc<B,inverse,inverse> R(S,D,T,F,Q);
    V z(1);
    R.apply(V{6},z);
    // Q^-1 B^T = (.5,1), F Q^-1 B^T = (4,6.5)
    if(std::abs(z[0]-8.5/6)>1e-12) return 2;
    coarsening::plain_aggregates::params params;
    params.region=std::make_shared<std::vector<int>>(std::initializer_list<int>{0,0,1,1});
    M grid(4,4,I{0,2,5,8,10},I{0,1,0,1,2,1,2,3,2,3},V{2,-1,-1,2,-1,-1,2,-1,-1,2});
    coarsening::plain_aggregates ag(grid,params);
    if(ag.strong_connection[4] || ag.strong_connection[5] || !ag.strong_connection[1]) return 3;
    for(int irregular : {0,1}) {
        I ptr{0},col;
        V val;
        int n=4096;
        for(int i=0;i<n;++i) {
            int width=irregular ? (i<n/4?96:i%4) : 6;
            for(int j=0;j<width;++j) { col.push_back((i+j)%n); val.push_back(1.+j); }
            ptr.push_back(col.size());
        }
        auto a=std::make_shared<H::matrix>(n,n,ptr,col,val);
        V b(n),x(n,1),reference(n),out(n);
        for(int i=0;i<n;++i) b[i]=i*.125;
        backend::residual(b,*a,x,reference);
        for (auto mode:{H::native,H::weighted,H::sliced,H::automatic}) {
            H op(a,mode);
            backend::residual(b,op,x,out);
            if(out!=reference) return 4;
            out=b;
            backend::spmv(-1.,op,x,1.,out);
            if(out!=reference) return 5;
            auto local=op.create_output();
            backend::residual(b,op,x,*local);
            for(int i=0;i<n;++i) if((*local)[i]!=reference[i]) return 8;
            if(!op.bytes()) return 6;
        }
    }
    std::cout<<"PASS"<<std::endl;
}
