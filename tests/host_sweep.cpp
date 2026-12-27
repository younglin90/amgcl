// Compare repeated launches and one persistent team. Time the triangular
// schedule separately from applications to expose the setup amortization.
#include <amgcl/backend/host_batch.hpp>
#include <chrono>
#include <cmath>
#include <iostream>
#include <limits>
#include <vector>

using Clock=std::chrono::steady_clock;
using V=std::vector<double>;
using I=std::vector<ptrdiff_t>;
using M=amgcl::backend::crs<double>;

static double seconds(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now()-start).count();
}

static void same(const V &a,const V &b) {
    for(size_t i=0;i<a.size();++i)
        amgcl::precondition(std::abs(a[i]-b[i])<=1e-13,"different sweep results");
}

template<unsigned K>
void run(int n,int width) {
    using Batch=amgcl::backend::host_batch<K>;
    I p{0},c,lp{0},lc,up{0},uc;
    V val,lv,uv,inv(n,.25),b(K*n),x(K*n),scratch(K*n),ref;
    for(int i=0;i<n;++i) {
        if(i>=width) {
            lc.push_back(i-width); lv.push_back(-.25);
            c.push_back(i-width); val.push_back(-1.);
        }
        c.push_back(i); val.push_back(4.);
        if(i+width<n) {
            uc.push_back(i+width); uv.push_back(-1.);
            c.push_back(i+width); val.push_back(-1.);
        }
        lp.push_back(lc.size()); up.push_back(uc.size()); p.push_back(c.size());
    }
    for(size_t i=0;i<b.size();++i) b[i]=1.+std::sin(.037*i);
    M A(n,n,p,c,val),L(n,n,lp,lc,lv),U(n,n,up,uc,uv);
    Batch op;
    for(bool persistent : {false,true,true,false}) {
        std::fill(x.begin(),x.end(),0.);
        double relative=1;
        int steps=0;
        auto start=Clock::now();
        while(steps<128 && relative>1e-8) {
            int count=persistent ? 8 : 1;
            for(int step=0;step<8;step+=count) op.jacobi(A,inv,b,x,scratch,count,.8);
            steps+=8;
            op.residual(A,b,x,scratch);
            double r=0,f=0;
            for(size_t i=0;i<b.size();++i) {
                r+=scratch[i]*scratch[i];
                f+=b[i]*b[i];
            }
            relative=std::sqrt(r/f);
        }
        double total=seconds(start);
        amgcl::precondition(relative<=1e-8,"Jacobi failed");
        if(ref.empty()) ref=x;
        same(ref,x);
        std::cout<<"jacobi "<<n<<" "<<K<<" "<<persistent<<" "<<steps<<" "
                 <<relative<<" "<<total<<std::endl;
    }
    ref=b;
    for(int i=width;i<n;++i)
        for(unsigned j=0;j<K;++j) ref[K*i+j]+=.25*ref[K*(i-width)+j];
    for(int i=n;i-->0;) for(unsigned j=0;j<K;++j) {
        if(i+width<n) ref[K*i+j]+=ref[K*(i+width)+j];
        ref[K*i+j]*=.25;
    }
    for(int schedule : {0,1,2,2,1,0}) {
        auto start=Clock::now();
        typename Batch::triangular t(L,U,inv,schedule ? 32768 : (std::numeric_limits<size_t>::max)(),schedule==2);
        double setup=seconds(start);
        for(int i=0;i<16;++i) {
            x=b;
            t.solve(x);
        }
        double total=seconds(start);
        same(ref,x);
        std::cout<<"triangular "<<n<<" "<<K<<" "<<schedule<<" "<<t.team_size()
                 <<" "<<setup<<" "<<total<<std::endl;
    }
}

int main() {
    run<1>(2048,128);
    run<1>(262144,32768);
    run<8>(65536,8192);
}
