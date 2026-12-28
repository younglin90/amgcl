#include <amgcl/backend/host_batch.hpp>
#include <amgcl/reorder/cache_order.hpp>
#include <amgcl/adapter/reorder.hpp>
#include <chrono>
#include <limits>
#include <iostream>
#include <string>

using Matrix=amgcl::backend::crs<double>;
using Indices=std::vector<ptrdiff_t>;

static void check(bool pass) {
    if (!pass) throw std::runtime_error("host batch regression");
}

template<class T,unsigned K>
static void products() {
    using S=amgcl::backend::host_batch<K,T>;
    using V=std::vector<T>;
    const int n=1024;
    Indices p{0},c;
    V v, b(n*K), x(n*K), inv(n,T(.25)), tmp(n*K), y(n*K);
    for (int i=0;i<n;++i) {
        auto add=[&](int j,T a) { c.push_back(j);v.push_back(a); };
        if (i%8) {
            if (i) add(i-1,-1);
            add(i,4);
            if (i+1<n) add(i+1,-1);
        }
        if (i==1) for (int j=3;j<n;++j) add(j,T(.0001));
        p.push_back(c.size());
    }
    typename S::matrix A(n,n,p,c,v);
    for(size_t i=0;i<x.size();++i) {
        x[i]=T(std::sin(.017*i));
        b[i]=T(std::cos(.023*i));
    }
    auto ref=[&](const V &a,int i,unsigned k) {
        T sum=0;
        for (auto j=p[i];j<p[i+1];++j) sum+=v[j]*a[K*c[j]+k];
        return sum;
    };
    auto close=[](T a,T b){check(std::abs(a-b)<100*std::numeric_limits<T>::epsilon());};
    S op(1);
    y=b;
    op.product(A,x,y,T(2),T(-.5));
    for(int i=0;i<n;++i) for(unsigned k=0;k<K;++k)
        close(y[K*i+k],2*ref(x,i,k)-T(.5)*b[K*i+k]);
    op.residual(A,b,x,y);
    for(int i=0;i<n;++i) for(unsigned k=0;k<K;++k)
        close(y[K*i+k],b[K*i+k]-ref(x,i,k));
    const auto norms=op.residual_squares(A,b,x);
    V predicted(x.size()), actual=x;
    const auto before=op.jacobi_check(A,inv,b,x,predicted,T(.7));
    op.jacobi(A,inv,b,actual,tmp,1,T(.7));
    for (size_t i=0;i<x.size();++i) close(actual[i],predicted[i]);
    bool alias_rejected=false;
    try { op.jacobi_check(A,inv,b,x,x,T(.7)); }
    catch (const std::runtime_error&) { alias_rejected=true; }
    check(alias_rejected);
    for (unsigned k=0;k<K;++k) {
        double sum=0;
        for (int i=0;i<n;++i) {
            const double r=y[K*i+k];
            sum+=r*r;
        }
        check(std::abs(before[k]-sum)<=100*std::numeric_limits<T>::epsilon()*(1+sum));
        check(std::abs(norms[k]-sum)<=100*std::numeric_limits<T>::epsilon()*(1+sum));
    }
    for (unsigned steps : {0,1,2,5}) {
        V expected_zero(x.size(),0), tmp_zero(x.size());
        V dirty(x.size(),std::numeric_limits<T>::quiet_NaN()), other=dirty;
        op.jacobi(A,inv,b,expected_zero,tmp_zero,steps,T(.7));
        op.jacobi_zero(A,inv,b,dirty,other,steps,T(.7));
        for (size_t i=0;i<x.size();++i) close(dirty[i],expected_zero[i]);
        V expected=x;
        for (unsigned it=0;it<steps;++it) {
            V old=expected;
            for(int i=0;i<n;++i) for(unsigned k=0;k<K;++k)
                expected[K*i+k]+=T(.175)*(b[K*i+k]-ref(old,i,k));
        }
        op.jacobi(A,inv,b,x,tmp,steps,T(.7));
        for (size_t i=0;i<x.size();++i) close(x[i],expected[i]);
    }
    bool caught=false;
    try { op.product(A,x,x); } catch (const std::runtime_error&) { caught=true; }
    check(caught);
}

static void triangular(int width) {
    using S=amgcl::backend::host_batch<4>;
    constexpr int n=4096;
    Indices lp{0},lc,up{0},uc;
    std::vector<double> lv,uv,d(n,.5),x(4*n);
    for (int i=0;i<n;++i) {
        if (i>=width) {lc.push_back(i-width);lv.push_back(.2);}
        if (i+width<n) {uc.push_back(i+width);uv.push_back(-.3);}
        lp.push_back(lc.size()); up.push_back(uc.size());
    }
    for(size_t i=0;i<x.size();++i) x[i]=.001*i;
    Matrix L(n,n,lp,lc,lv), U(n,n,up,uc,uv);
    const auto initial=x;
    S::triangular solve(L,U,d,1);
    auto expected=x;
    for (int i=width;i<n;++i) for (int k=0;k<4;++k)
        expected[4*i+k]-=.2*expected[4*(i-width)+k];
    for (int i=n;i-->0;) for (int k=0;k<4;++k) {
        if(i+width<n) expected[4*i+k]+=.3*expected[4*(i+width)+k];
        expected[4*i+k]*=.5;
    }
    if(width==1) check(solve.team_size()==1);
#ifdef _OPENMP
    if(width==2048 && omp_get_max_threads()<=4)
        check(solve.team_size()==omp_get_max_threads());
#endif
    solve.solve(x);
    for (size_t i=0;i<x.size();++i) check(std::abs(expected[i]-x[i])<1e-12);
    S::triangular limited(L,U,d,1,false,(std::numeric_limits<size_t>::max)());
    check(limited.team_size()==1);
    x=initial;
    limited.solve(x);
    for (size_t i=0;i<x.size();++i) check(std::abs(expected[i]-x[i])<1e-12);
    S::triangular independent(L,U,d,1,true,(std::numeric_limits<size_t>::max)());
#ifdef _OPENMP
    if(width==2048 && omp_get_max_threads()<=4)
        check(independent.team_size()==omp_get_max_threads());
#endif
    x=initial;
    independent.solve(x);
    for (size_t i=0;i<x.size();++i) check(std::abs(expected[i]-x[i])<1e-12);
    bool caught=false;
    try { S::triangular bad(U,L,d); } catch (const std::runtime_error&) { caught=true; }
    check(caught);
}

static void mixed_distances(int lower,int upper) {
    using S=amgcl::backend::host_batch<1>;
    const int n=4103;
    Indices lp{0},lc,up{0},uc;
    std::vector<double> lv,uv,d(n,.5),x(n);
    for(int i=0;i<n;++i) {
        if(i>=lower) { lc.push_back(i-lower); lv.push_back(.25); }
        if(i+upper<n) { uc.push_back(i+upper); uv.push_back(-.125); }
        lp.push_back(lc.size());
        up.push_back(uc.size());
        x[i]=std::sin(.03*i);
    }
    Matrix L(n,n,lp,lc,lv), U(n,n,up,uc,uv);
    auto reference=x;
    for(int i=lower;i<n;++i) reference[i]-=.25*reference[i-lower];
    for(int i=n;i-->0;) {
        if(i+upper<n) reference[i]+=.125*reference[i+upper];
        reference[i]*=.5;
    }
    S::triangular solve(L,U,d,1,true);
    solve.solve(x);
    for(int i=0;i<n;++i) check(std::abs(reference[i]-x[i])<1e-13);
}

static void locality() {
    constexpr int cells=1024, n=2*cells;
    Indices p{0}, c, order(n);
    std::vector<double> v;
    for (int i=0;i<n;++i) {
        auto add=[&](int j,double a){ c.push_back(j);v.push_back(a); };
        add(i,4);
        add((i+2*317)%n,-1);
        add((i+n-2*317)%n,-1);
        p.push_back(c.size());
    }
    Matrix A(n,n,p,c,v);
    using Ordering=amgcl::reorder::cache_order<2>;
    auto stats=Ordering::get(A,order);
    check(stats.final<stats.initial);
    for(int i=0;i<n;i+=2) check(order[i]%2==0 && order[i+1]==order[i]+1);
    std::sort(order.begin(),order.end());
    for(int i=0;i<n;++i) check(order[i]==i);
    auto guarded=Ordering::get(A,order,1.0);
    check(guarded.selected==Ordering::original && guarded.initial==guarded.final);
    for(int i=0;i<n;++i) check(order[i]==i);
    auto zero=Ordering::get(A,order,0.0);
    check(zero.selected==stats.selected && zero.final==stats.final);
    bool rejected=false;
    try { Ordering::get(A,order,-0.01); }
    catch (const std::exception&) { rejected=true; }
    check(rejected);
    amgcl::adapter::reorder<Ordering> transform(A);
    std::vector<double> x(n),y(n),t(n),s(n);
    for (int i=0;i<n;++i) x[i]=i;
    transform.forward(x,t);
    Matrix R(transform(A));
    amgcl::backend::spmv(1.,A,x,0.,y);
    amgcl::backend::spmv(1.,R,t,0.,s);
    transform.inverse(s,t);
    check(t==y);
}

static void timing() {
    using S=amgcl::backend::host_batch<8>;
    using V=std::vector<double>;
    constexpr int n=8192;
    Indices p{0},c;
    V v,x(8*n),y(8*n);
    std::vector<V> inputs(8,V(n)),outputs(8,V(n));
    for(int i=0;i<n;++i) {
        for (int k=0;k<8;++k) inputs[k][i]=x[8*i+k]=std::sin(.012*(8*i+k));
        for (int j : {-1024,-64,-1,0,1,64,1024}) {
            c.push_back((i+n+j)%n);
            v.push_back(j ? -1 : 7);
        }
        p.push_back(c.size());
    }
    Matrix A(n,n,p,c,v);
    S op;
    for(bool batch : {false,true,true,false}) {
        auto start=std::chrono::steady_clock::now();
        for (int rep=0;rep<24;++rep) {
            if (batch) op.product(A,x,y);
            else for(int k=0;k<8;++k)
                amgcl::backend::spmv(1.,A,inputs[k],0.,outputs[k]);
        }
        double seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
        if (batch) for (int i=0;i<n;++i) for(int k=0;k<8;++k)
            check(std::abs(y[8*i+k]-outputs[k][i])<1e-12);
        std::cout << (batch ? "batch " : "csr ") << seconds << std::endl;
    }
    // Same stopping rule in both layouts, checking every eight iterations.
    V inverse(n,1./7),scratch(8*n),r(n);
    int reference_steps=0;
    for(bool batch : {false,true,true,false}) {
        std::fill(y.begin(),y.end(),0.);
        for(auto &out : outputs) std::fill(out.begin(),out.end(),0.);
        auto start=std::chrono::steady_clock::now();
        double worst=1;
        int it=0;
        while(it<256 && worst>1e-8) {
            it+=8;
            if(batch) op.jacobi(A,inverse,x,y,scratch,8,.72);
            else for (int k=0;k<8;++k) for(int j=0;j<8;++j) {
                amgcl::backend::residual(inputs[k],A,outputs[k],r);
                amgcl::backend::vmul(.72,inverse,r,1.,outputs[k]);
            }
            if(batch) op.residual(A,x,y,scratch);
            worst=0.;
            for(int k=0;k<8;++k) {
                if(!batch) amgcl::backend::residual(inputs[k],A,outputs[k],r);
                double rr=0,bb=0;
                for (int i=0;i<n;++i) {
                    double d=batch ? scratch[8*i+k] : r[i];
                    rr+=d*d;
                    bb+=inputs[k][i]*inputs[k][i];
                }
                check(std::isfinite(rr));
                worst=std::max(worst,std::sqrt(rr/bb));
            }
        }
        double seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
        if(!reference_steps) reference_steps=it;
        check(it==reference_steps && worst<=1e-8);
        std::cout<<(batch ? "batch_jacobi " : "csr_jacobi ")<<seconds
                 <<" steps "<<it<<" max_relative_residual "<<worst<<std::endl;
    }
}

int main(int argc,char **argv) {
    if (argc==2 && std::string(argv[1])=="--timing") {timing(); return 0;}
    products<double,1>();
    products<float,3>();
    products<double,8>();
    triangular(1);
    triangular(2048);
    triangular(173);
    mixed_distances(512,768);
    mixed_distances(512,769);
    mixed_distances(4103,4103);
    locality();
    std::cout<<"PASS"<<std::endl;
}
