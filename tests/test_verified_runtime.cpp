#include <amgcl/solver/runtime.hpp>
#include <iostream>
struct identity {
    template<class X,class Y> void apply(const X &x,Y &y) const { amgcl::backend::copy(x,y); }
};
int main() {
    using B=amgcl::backend::builtin<double>;
    using S=amgcl::runtime::solver::wrapper<B>;
    using V=std::vector<double>;
    using I=std::vector<int>;
    B::matrix A(3,3,I{0,2,5,7},I{0,1,0,1,2,1,2},V{4,-1,-1,4,-1,-1,4});
    for(auto method:{"cg","bicgstab","bicgstabl","gmres","fgmres","lgmres","idrs","minres","sketched_gmres","richardson","preonly"}) {
        S::params p;
        p.put("type",method);
        if(std::string(method)=="richardson") p.put("damping",.2);
        S solve(3,p);
        for(double scale:{1e-170,1.,1e155}) {
            V x,b{scale,2*scale,3*scale};
            auto r=solve.verified(A,identity(),b,x);
            std::cout<<method<<" "<<r.residual<<std::endl;
            if(r.converged==(std::string(method)=="preonly")) return 1;
        }
    }
}
