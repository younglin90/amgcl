#include <amgcl/solver/recycled_gmres.hpp>
#include <iostream>
using V=std::vector<double>;
struct identity {void apply(const V &x,V &y)const {y=x;}};
int main() {
    std::vector<ptrdiff_t> p{0},c;
    V v;
    const int n=160;
    for(int i=0;i<n;++i) {
        if(i) { c.push_back(i-1);v.push_back(-1.1); }
        c.push_back(i);v.push_back(2.3);
        if(i+1<n) { c.push_back(i+1);v.push_back(-.9); }
        p.push_back(c.size());
    }
    amgcl::backend::crs<double> A(n,n,p,c,v);
    for(bool carry:{false,true}) {
        amgcl::solver::recycled_gmres solve(12,4,carry);
        for(int j=0;j<3;++j) {
            V b(n),x(n),r(n);
            for(int i=0;i<n;++i) b[i]=1+std::sin((.17+j*.001)*i);
            A.val[0]+=.001;
            auto ans=solve(A,identity(),b,x);
            amgcl::backend::residual(b,A,x,r);
            double rel=std::sqrt(amgcl::backend::inner_product(r,r)/amgcl::backend::inner_product(b,b));
            std::cout<<carry<<" "<<std::get<0>(ans)<<" "<<rel<<" "<<solve.retained()<<std::endl;
            if (!(rel<1e-8 && std::get<1>(ans)<=1e-8 && std::get<0>(ans)>12 &&
                        bool(solve.retained())==carry)) return 1;
        }
    }
}
