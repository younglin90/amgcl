// Standalone validation and timing for full symmetric Matrix Market input.
#include <amgcl/solver/pressure.hpp>
#include <amgcl/io/mm.hpp>
#include <chrono>
#include <iostream>

int main(int argc,char **argv) {

    typedef amgcl::solver::pressure P;
    typedef std::chrono::steady_clock clock;
    {
        std::vector<ptrdiff_t> p{0,1,2},c{0,1};
        std::vector<double> v{1,1},x;
        P::matrix I(2,2,p,c,v);
        for (double a : {1e-18,1e-170,1e155}) {
            auto result=P::solve(I,{a,-a},x,P::params());
            if (!(result.residual<=1e-8 && std::abs(x[0]/a-1)<1e-8 &&
                        std::abs(x[1]/a+1)<1e-8)) return 5;
        }
    }
    // A shared setup must sort only its internal matrix.
    {
        std::vector<ptrdiff_t> offsets{0,2,4}, columns{1,0,1,0};
        std::vector<double> values{-1,2,2,-1}, x;
        P::matrix A(2,2,offsets,columns,values);
        for(bool compact : {false,true}) {
            P::params q;
            q.compact=compact;
            q.serial_damping_iters=5;
            auto result=P::solve(A,{0.,3.},x,q);
            if (!(result.residual<=q.tol && std::abs(x[0]-1)<q.tol &&
                        std::abs(x[1]-2)<q.tol)) return 6;
            for (size_t j=0;j<values.size();++j)
                if(A.col[j]!=columns[j] || A.val[j]!=values[j]) return 7;
        }
    }
    std::vector<ptrdiff_t> ptr,col;
    std::vector<double> val;
    if (argc>1) {
        amgcl::io::mm_reader reader(argv[1]);
        if (reader.rows()!=reader.cols()) return 2;
        reader(ptr,col,val);
    } else {
        const int side=32;
        ptr.push_back(0);
        for(int i=0;i<side*side;++i) {
            auto add=[&](int j,double a) { col.push_back(j); val.push_back(a); };
            if(i>=side) add(i-side,-1);
            if(i%side) add(i-1,-1);
            add(i,4);
            if(i%side!=side-1) add(i+1,-1);
            if(i+side<side*side) add(i+side,-1);
            ptr.push_back(col.size());
        }
    }
    const ptrdiff_t n=ptr.size()-1;
    P::matrix A(n,n,ptr,col,val);
    std::vector<double> b(n),x(n),r(n);
    for(ptrdiff_t i=0;i<n;++i) x[i]=1+std::sin(.013*i);
    amgcl::backend::spmv(1.,A,x,0.,b);
    for(int mode : {-2,0,4,-1,-3,-4,-5}) {
        P::params p;
        p.color_block=(std::max)(0,mode);
        p.compact=mode!=-2;
        p.mixed=mode==-1;
        p.adaptive_damping=(mode!=-5);
        if(mode==-5) p.serial_damping_iters=0;
        if(mode==-4) p.serial_damping_iters=5;
        p.rows_per_thread=mode==-2?0:4096;
        auto start=clock::now();
        auto result=mode==-3 ? P::solve_cg(A,b,x,p) : P::solve(A,b,x,p);
        double seconds=std::chrono::duration<double>(clock::now()-start).count();
        amgcl::backend::residual(b,A,x,r);
        double rel=std::sqrt(amgcl::backend::inner_product(r,r)/amgcl::backend::inner_product(b,b));
        std::cout<<mode<<" "<<result.iterations<<" "<<rel<<" "<<result.fallback<<" "<<seconds<<std::endl;
        if (!(rel<=p.tol && result.residual<=p.tol && result.iterations<=p.maxiter)) return 1;
    }
    P::params p;
    if (p.serial_damping_iters!=-1) return 8;
    p.serial_damping_iters=-2;
    try {
        P::solve(A,b,x,p);
        return 9;
    } catch(const std::runtime_error&) {}
    p.serial_damping_iters=-1;
    p.maxiter=2;
    auto short_run=P::solve(A,b,x,p);
    if(short_run.iterations>p.maxiter) return 10;
    p.mixed=true;
    p.maxiter=2;
    p.mixed_probe=1;
    auto limited=P::solve(A,b,x,p);
    if(limited.iterations>2 || (limited.residual>p.tol && !limited.fallback)) return 3;
    std::fill(b.begin(),b.end(),0);
    if(P::solve(A,b,x,p).iterations || amgcl::backend::inner_product(x,x)) return 4;
}
