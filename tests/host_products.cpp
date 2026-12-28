#include <amgcl/backend/host_batch.hpp>
#include <amgcl/io/mm.hpp>
#include <chrono>
#include <iostream>
using M=amgcl::backend::crs<double>;
using V=std::vector<double>;
using Clock=std::chrono::steady_clock;
int main(int argc,char**argv) {
    if(argc!=2) return 2;
    amgcl::io::mm_reader mm(argv[1]);
    std::vector<ptrdiff_t> p,c;
    V v;
    mm(p,c,v);
    M A(mm.rows(),mm.cols(),p,c,v);
    const size_t n=A.nrows;
    if(n!=A.ncols || !n) return 2;
    const int K=8;
    std::vector<V> x(K,V(n)),y(K,V(n)),ref;
    for(int k=0;k<K;++k) for(size_t i=0;i<n;++i) x[k][i]=1+std::sin(.013*i+.23*k);
    for(int mode : {0,1,1,0,1,0,0,1}) {
        auto start=Clock::now();
        amgcl::backend::host_batch<K> batch;
        V u, w;
        if(mode) {
            u.resize(n*K);
            w.resize(n*K);
#pragma omp parallel for
            for(ptrdiff_t i=0;i<ptrdiff_t(n);++i)
                for(int k=0;k<K;++k) u[K*i+k]=x[k][i];
        }
        auto begin=Clock::now();
        for(int rep=0;rep<12;++rep) {
            if(mode) batch.product(A,u,w,1.,rep ? .25 : 0.);
            else for(int k=0;k<K;++k)
                amgcl::backend::spmv(1.,A,x[k],rep ? .25 : 0.,y[k]);
        }
        auto end=Clock::now();
        if(mode) {
#pragma omp parallel for
            for(ptrdiff_t i=0;i<ptrdiff_t(n);++i)
                for(int k=0;k<K;++k) y[k][i]=w[K*i+k];
        }
        auto total=std::chrono::duration<double>(Clock::now()-start).count();
        if(ref.empty()) ref=y;
        for(int k=0;k<K;++k) for(size_t i=0;i<n;++i)
            amgcl::precondition(std::abs(y[k][i]-ref[k][i])<=1e-11*(1+std::abs(ref[k][i])),"value");
        std::cout<<mode<<" "<<A.nnz<<" "<<std::chrono::duration<double>(end-begin).count()
                 <<" "<<total<<std::endl;
    }
}
