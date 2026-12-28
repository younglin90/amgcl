// Symmetric Gauss-Seidel factor solves on an SPD Matrix Market input.
#include <amgcl/backend/host_batch.hpp>
#include <amgcl/io/mm.hpp>
#include <chrono>
#include <iostream>

using M=amgcl::backend::crs<double>;
using V=std::vector<double>;
using I=std::vector<ptrdiff_t>;
using Clock=std::chrono::steady_clock;

template<unsigned K>
void trial(const M &L,const M &U,const V &inv) {
    using Batch=amgcl::backend::host_batch<K>;
    const size_t n=L.nrows;
    V b(K*n),x(K*n),tmp(K*n),r(K*n),ref;
    Batch op;
    // Build b = (I + L)(diag + U) x with known solution.
    auto apply=[&](const V &y,V &out) {
        op.product(U,y,tmp);
        for (size_t i=0;i<n;++i)
            for (unsigned j=0;j<K;++j) tmp[K*i+j]+=y[K*i+j]/inv[i];
        op.product(L,tmp,out);
        for (size_t i=0;i<out.size();++i) out[i]+=tmp[i];
    };
    for (size_t i=0;i<x.size();++i) x[i]=1+std::sin(.013*i);
    apply(x,b);
    for (int mode : {0,1,1,0,1,0,0,1}) {
        auto start=Clock::now();
        typename Batch::triangular t(L,U,inv,32768,true,mode ? 32768 : 0);
        double setup=std::chrono::duration<double>(Clock::now()-start).count();
        for (int j=0;j<8;++j) {
            x=b;
            t.solve(x);
        }
        double total=std::chrono::duration<double>(Clock::now()-start).count();
        if (ref.empty()) ref=x;
        apply(x,r);
        double worst=0;
        for (unsigned j=0;j<K;++j) {
            double den=0,num=0;
            for (size_t i=j;i<x.size();i+=K) {
                amgcl::precondition(std::abs(x[i]-ref[i])<=1e-12,"factor solution");
                const double d=b[i]-r[i];
                num+=d*d;
                den+=b[i]*b[i];
            }
            double rel=std::sqrt(num/den);
            amgcl::precondition(rel<=1e-12,"factor residual");
            worst=std::max(worst,rel);
        }
        std::cout<<K<<" "<<mode<<" "<<t.team_size()<<" "<<worst<<" "<<setup<<" "<<total<<std::endl;
    }
}

int main(int argc,char **argv) {
    if (argc!=2) return 2;
    amgcl::io::mm_reader mm(argv[1]);
    const size_t n=mm.rows();
    if (!n || n!=mm.cols()) return 2;
    I p,c,lp{0},lc,up{0},uc;
    V v,lv,uv,inv(n);
    mm(p,c,v);
    for (size_t i=0;i<n;++i) {
        for (auto j=p[i];j<p[i+1];++j) {
            const size_t k=c[j];
            if (k<i) {lc.push_back(k);lv.push_back(v[j]*inv[k]);}
            else if (k>i) {uc.push_back(k);uv.push_back(v[j]);}
            else if (v[j]>0) inv[i]=1/v[j];
        }
        amgcl::precondition(inv[i]>0,"expected positive diagonal");
        lp.push_back(lc.size());
        up.push_back(uc.size());
    }
    M L(n,n,lp,lc,lv),U(n,n,up,uc,uv);
    trial<1>(L,U,inv);
    trial<8>(L,U,inv);
}
