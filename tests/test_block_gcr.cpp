#include <amgcl/backend/host_operator.hpp>
#include <amgcl/solver/block_gcr.hpp>
#include <iostream>
#include <limits>
int main(){
    using H=amgcl::backend::host_operator<>;
    using G=amgcl::solver::block_gcr;
    for(int d:{2,3,4,5,6,8}) {
        // Unequal row widths, an empty block row, and distinct off-diagonal
        // entries expose transposition and accumulation mistakes.
        {
            std::vector<int> ptr{0},col;
            std::vector<double> val;
            for(int i=0;i<3*d;++i) {
                if(i/d!=1) for(int j=0;j<(i/d==0?2:1)*d;++j) {
                    col.push_back(j+d);
                    val.push_back((3*i-j+2)*.125);
                }
                ptr.push_back(col.size());
            }
            auto M=std::make_shared<H::matrix>(3*d,3*d,ptr,col,val);
            H packed(M,H::blocked);
            G::vector u(3*d),y(3*d),ref(3*d);
            for(double beta : {0.,-.25}) {
                for(int i=0;i<3*d;++i) {
                    u[i]=(i-2)*.25+beta;
                    y[i]=ref[i]=beta==0 ? std::numeric_limits<double>::quiet_NaN() : i;
                }
                packed.product(1.5,u,beta,y);
                amgcl::backend::spmv(1.5,*M,u,beta,ref);
                if(y!=ref) return 5;
                packed.defect(u,u,y);
                amgcl::backend::residual(u,*M,u,ref);
                if(y!=ref) return 6;
            }
        }
        int n=d*64;
        std::vector<int> p{0},c;
        G::vector v;
        for(int i=0;i<n;++i) {
            for(int j=std::max(0,i/d-1)*d;j<std::min(n,(i/d+2)*d);++j) {
                c.push_back(j); v.push_back(i==j?4.:-.5/d);
            }
            p.push_back(c.size());
        }
        auto A=std::make_shared<H::matrix>(n,n,p,c,v);
        H op(A);
        if(op.storage()!=H::blocked) return 1;
        G::panel b(4,G::vector(n)),x;
        for(int i=0;i<n;++i) {
            b[0][i]=b[1][i]=std::sin(.1*i);
            b[2][i]=1e-170*std::cos(.2*i);
        }
        G solver;
        solver.restart=4;
        auto result=solver(*A,b,x);
        if(!result.converged) return 2;
        for(int j=0;j<4;++j) {
            G::vector y(n),z(n);
            amgcl::backend::residual(b[j],op,x[j],y);
            amgcl::backend::residual(b[j],*A,x[j],z);
            // The blocked and CSR kernels may contract different multiply-adds.
            // Check each against the row formula, including tiny and zero loads.
            for(int i=0;i<n;++i) {
                long double ref=b[j][i], scale=std::abs(ref);
                for(int k=p[i];k<p[i+1];++k) {
                    const long double term=static_cast<long double>(v[k])*x[j][c[k]];
                    ref-=term;
                    scale+=std::abs(term);
                }
                const long double bound=(2*(p[i+1]-p[i])+1)*
                    std::numeric_limits<double>::epsilon()*scale;
                if(!(std::abs(y[i]-ref)<=bound && std::abs(z[i]-ref)<=bound)) {
                    std::cerr<<"block "<<d<<" rhs "<<j<<" row "<<i
                        <<" blocked "<<y[i]<<" csr "<<z[i]<<" reference "<<ref
                        <<" bound "<<bound<<"\n";
                    return 3;
                }
            }
            using amgcl::solver::detail::scaled_norm;
            if(!(scaled_norm(y)<=solver.tol*scaled_norm(b[j]))) return 4;
        }
        std::cout<<d<<" "<<result.steps<<" "<<result.relative[0]<<" "<<result.relative[2]<<"\n";
    }
}
