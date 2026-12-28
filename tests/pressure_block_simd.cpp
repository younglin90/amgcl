// Manufactured SPD block systems for end-to-end host_operator timings.
// Usage: pressure_block_simd D grid W  or  pressure_block_simd D matrix file.mtx
// Output: D, rows, CG steps, CSR relative residual, pack, solve, total (seconds).
#include <cstdlib>
#include <string>
#include <cmath>
#include <amgcl/backend/host_operator.hpp>
#include <amgcl/solver/cg.hpp>
#include <amgcl/solver/detail/scaled_norm.hpp>
#include <chrono>
#include <iostream>
#include <amgcl/io/mm.hpp>
#include <iomanip>
using H=amgcl::backend::host_operator<>;
using B=amgcl::backend::builtin<double,int32_t,ptrdiff_t>;
struct identity {
    template<class X,class Y>
    void apply(const X& x,Y& y) const { amgcl::backend::copy(x,y); }
};

static int solve(int d,int n,const std::vector<ptrdiff_t>& p,const std::vector<int>& c,
        const std::vector<double>& v,const std::vector<double>& exact) {
    std::vector<double> b(n),x(n),r(n);
    auto A=std::make_shared<H::matrix>(n,n,p,c,v);
    amgcl::backend::spmv(1.,*A,exact,0.,b);
    using clock=std::chrono::steady_clock;
    using seconds=std::chrono::duration<double>;
    auto start=clock::now();
    H op(A,H::blocked);
    auto pack=clock::now();
    amgcl::solver::cg<B>::params q;
    q.tol=1e-9;
    q.maxiter=300;
    amgcl::solver::cg<B> cg(n,q);
    auto res=cg(op,identity(),b,x);
    auto end=clock::now();
    amgcl::backend::residual(b,*A,x,r);
    using amgcl::solver::detail::scaled_norm;
    const double rel=scaled_norm(r)/scaled_norm(b);
    std::cout<<d<<" "<<n<<" "<<std::get<0>(res)<<" "<<std::setprecision(10)<<rel<<" "
        <<seconds(pack-start).count()<<" "<<seconds(end-pack).count()<<" "
        <<seconds(end-start).count()<<std::endl;
    return rel<=1.e-8 ? 0 : 1;
}

static int grid(int d,int w) {
    if ((d!=2 && d!=3 && d!=4 && d!=5 && d!=6 && d!=8) || w<3 || w>64) return 2;
    const int cells=w*w*w, n=d*cells;
    std::vector<ptrdiff_t> p{0};
    std::vector<int> c;
    std::vector<double> v,exact(n);
    v.reserve(size_t(n)*7*d);
    c.reserve(size_t(n)*7*d);
    for (int i=0;i<cells;++i) for (int a=0;a<d;++a) {
        auto add=[&](int j,double s) {
            for(int k=0;k<d;++k) {
                c.push_back(j*d+k);
                v.push_back(s*(a==k ? 1.+.05*a : .02));
            }
        };
        if(i>=w*w) add(i-w*w,-1.);
        if(i/w%w) add(i-w,-1.);
        if(i%w) add(i-1,-1.);
        add(i,6.4);
        if(i%w!=w-1) add(i+1,-1.);
        if(i/w%w!=w-1) add(i+w,-1.);
        if(i<cells-w*w) add(i+w*w,-1.);
        p.push_back(c.size());
        exact[i*d+a]=std::sin(.21*i+.13*a)+1.;
    }
    return solve(d,n,p,c,v,exact);
}

static int matrix(int d,const char *file) {
    if (d!=2 && d!=4) return 2;
    amgcl::io::mm_reader reader(file);
    if (!reader.rows() || reader.rows()!=reader.cols() || reader.rows()>INT32_MAX/d) return 2;
    std::vector<ptrdiff_t> ip,ic;
    std::vector<double> iv;
    reader(ip,ic,iv);
    const int cells=ip.size()-1, n=d*cells;
    std::vector<double> scale(cells);
    for (int i=0;i<cells;++i) {
        for(auto j=ip[i];j<ip[i+1];++j)
            if (ic[j]==i) scale[i]=iv[j];
        if (!(scale[i]>0)) return 3;
        scale[i]=1/std::sqrt(scale[i]);
    }
    // Shifted diagonally scaled operator times a dense SPD coupling.
    std::vector<ptrdiff_t> p{0};
    std::vector<int> c;
    std::vector<double> v,exact(n);
    v.reserve(iv.size()*d*d);
    c.reserve(iv.size()*d*d);
    for (int i=0;i<cells;++i) for (int a=0;a<d;++a) {
        for (auto j=ip[i];j<ip[i+1];++j) {
            const double coeff=iv[j]*(scale[i]*scale[ic[j]])+(ic[j]==i ? 0.2 : 0.0);
            for (int k=0;k<d;++k) {
                c.push_back(ic[j]*d+k);
                v.push_back(coeff*(a==k ? 1.+.05*a : .02));
            }
        }
        p.push_back(c.size());
        exact[i*d+a]=std::sin(.21*i+.13*a)+1.;
    }
    return solve(d,n,p,c,v,exact);
}

int main(int argc,char **argv) {
    if(argc!=4) return 2;
    const int d=std::atoi(argv[1]);
    const std::string mode=argv[2];
    if(mode=="grid") return grid(d,std::atoi(argv[3]));
    if(mode=="matrix") return matrix(d,argv[3]);
    return 2;
}
