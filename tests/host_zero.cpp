// Compare separate sweeps, persistent sweeps, and a zero-start first sweep.
#include <amgcl/backend/host_batch.hpp>
#include <amgcl/io/mm.hpp>
#include <chrono>
#include <iostream>

using M=amgcl::backend::crs<double>;
using V=std::vector<double>;
using Clock=std::chrono::steady_clock;

template<unsigned K>
void trial(const M &A, const V &inv, bool shifted) {
    amgcl::backend::host_batch<K> op;
    V x(K*A.nrows),tmp(x.size()),b(x.size()),ref;
    for (size_t i=0;i<x.size();++i) x[i]=std::sin(.013*i)+1;
    op.product(A,x,b);
    double scale[K]={};
    for (size_t i=0;i<b.size();++i) scale[i%K]+=b[i]*b[i];

    double radius=0;
    V root(inv.size());
    for (size_t i=0;i<inv.size();++i) root[i]=std::sqrt(inv[i]);
    for (size_t i=0;i<inv.size();++i) {
        double sum=0;
        for(auto j=A.ptr[i];j<A.ptr[i+1];++j) sum+=std::abs(A.val[j])*root[A.col[j]];
        radius=std::max(radius,root[i]*sum);
    }

    const double omega=std::min(.7,1.6/radius);
    std::cerr<<K<<" "<<radius<<" "<<omega<<std::endl;
    int reference=0;
    for (int mode : {0,1,2,2,1,0,2,0,1,1,0,2}) {
        auto start=Clock::now();
        if (mode!=2) std::fill(x.begin(),x.end(),0.);
        int steps=0;
        double worst=0;
        do {
            if (mode==0) {
                for (int i=0;i<4;++i) op.jacobi(A,inv,b,x,tmp,1,omega);
            } else if (mode==2 && !steps) {
                op.jacobi_zero(A,inv,b,x,tmp,4,omega);
            } else {
                if (mode==2) x.swap(tmp);
                op.jacobi(A,inv,b,x,tmp,mode==2 ? 3 : 4,omega);
            }
            steps+=4;
            auto rr=mode==2 && shifted ? op.jacobi_check(A,inv,b,x,tmp,omega)
                                      : op.residual_squares(A,b,x);
            worst=0;
            for (unsigned k=0;k<K;++k) {
                const double rel=std::sqrt(rr[k]/scale[k]);
                amgcl::precondition(std::isfinite(rel),"nonfinite residual");
                worst=std::max(worst,rel);
            }
        } while (shifted && worst>1e-8 && steps<128);
        const double t=std::chrono::duration<double>(Clock::now()-start).count();
        if (ref.empty()) {ref=x;reference=steps;}
        amgcl::precondition(steps==reference && (!shifted || worst<=1e-8),"convergence");
        for (size_t i=0;i<x.size();++i)
            amgcl::precondition(std::abs(x[i]-ref[i])<1e-12,"solution mismatch");
        std::cout<<shifted<<" "<<K<<" "<<mode<<" "<<steps<<" "<<worst<<" "<<t<<std::endl;
    }
}

int main(int argc,char **argv) {
    if (argc!=2) return 2;
    amgcl::io::mm_reader mm(argv[1]);
    if (!mm.rows() || mm.rows()!=mm.cols()) return 2;
    std::vector<ptrdiff_t> p,c;
    V v,inv(mm.rows());
    mm(p,c,v);
    for (bool shifted : {false,true}) {
        for (size_t i=0;i<inv.size();++i) {
            ptrdiff_t d=-1;
            double off=0;
            for (auto j=p[i];j<p[i+1];++j) {
                if (c[j]==ptrdiff_t(i)) d=j;
                else off+=std::abs(v[j]);
            }
            amgcl::precondition(d>=0 && v[d]>0,"expected positive diagonal");
            if (shifted) v[d]+=2*off;
            inv[i]=1./v[d];
        }
        M A(mm.rows(),mm.cols(),p,c,v);
        trial<1>(A,inv,shifted);
        trial<8>(A,inv,shifted);
    }
}
