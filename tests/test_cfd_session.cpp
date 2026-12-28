#include <amgcl/solver/cfd_session.hpp>
#include <amgcl/io/mm.hpp>
#include <chrono>
#include <iostream>

using S=amgcl::solver::cfd_session<>;
using A=amgcl::solver::pressure::matrix;
using V=std::vector<double>;
using I=std::vector<ptrdiff_t>;

static void check(bool ok) { if (!ok) throw std::runtime_error("session regression"); }

int main(int argc,char **argv) {
    V x;
    {
        I p{0,2,4}, c{0,1,0,1};
        V v{1,-1,-1,1};
        A K(2,2,p,c,v);
        S::params q; q.adaptive_damping=true; q.constant_nullspace=true;
        q.session_rows_per_thread=4096;
#ifdef _OPENMP
        const int original=omp_get_max_threads();
#endif
        S solve(K,q);
#ifdef _OPENMP
        check(omp_get_max_threads()==original);
#endif
        check(solve.solve({1,-1},x).converged && std::abs(x[0]-.5)<1e-10);
        bool caught=false;
        try { solve.solve({1,0},x); } catch(const std::runtime_error&) { caught=true; }
        check(caught);
#ifdef _OPENMP
        check(omp_get_max_threads()==original);
#endif
        check(solve.set_matrix(K)==S::reused);
        check(solve.solve({0,0},x).converged);
#ifdef _OPENMP
        check(omp_get_max_threads()==original);
#endif
        q.session_rows_per_thread=0;
        for (size_t cutoff : {2u,3u}) {
            q.session_serial_below=cutoff;
            S limited(K,q);
            check(limited.solve({1,-1},x).converged && std::abs(x[0]-.5)<1e-10);
            caught=false;
            try { limited.solve({1,0},x); } catch(const std::runtime_error&) { caught=true; }
            check(caught);
            check(limited.set_matrix(K)==S::reused);
#ifdef _OPENMP
            check(omp_get_max_threads()==original);
#endif
        }
        q.session_serial_below=0;
        K.val[0]=2; K.val[3]=4; K.val[1]=0.2;
        q.constant_nullspace=false; q.spd=false; q.equilibrate=true;
        q.algorithm=S::flexible; q.shift=1e-6;
        S general(K,q);
        for (double a : {0.,1e-170,1.,1e155}) {
            check(general.solve({2.2*a,3*a},x).converged);
            if (a) check(std::abs(x[0]/a-1)<1e-8 && std::abs(x[1]/a-1)<1e-8);
        }
    }
    I p,c;
    V v;
    if (argc>1) {
        amgcl::io::mm_reader reader(argv[1]);
        check(reader.rows()==reader.cols());
        reader(p,c,v);
    } else {
        const int m=32;
        p.push_back(0);
        for(int i=0;i<m*m;i++) {
            auto add=[&](int j,double a) { c.push_back(j); v.push_back(a); };
            if(i>=m) add(i-m,-1);
            if(i%m) add(i-1,-1);
            add(i,4);
            if(i%m<m-1) add(i+1,-1);
            if(i+m<m*m) add(i+m,-1);
            p.push_back(c.size());
        }
    }
    const size_t n=p.size()-1;
    A K(n,n,p,c,v);
    V exact(n),b(n),r(n);
    for(size_t i=0;i<n;++i) exact[i]=1+std::sin(.013*i);
    amgcl::backend::spmv(1.,K,exact,0.,b);
    typedef std::chrono::steady_clock clock;
    auto start=clock::now();
    S::params q; q.adaptive_damping=true; q.history=3;
    S solver(K,q);
    auto elapsed=[&]() {return std::chrono::duration<double>(clock::now()-start).count();};
    std::cout<<"setup "<<elapsed()<<" bytes "<<solver.bytes()<<std::endl;
    for(int i=0;i<4;++i) {
        start=clock::now();
        auto ans=solver.solve(b,x);
        double dt=elapsed();
        amgcl::backend::residual(b,K,x,r);
        double rel=std::sqrt(amgcl::backend::inner_product(r,r)/amgcl::backend::inner_product(b,b));
        std::cout<<i<<" "<<ans.iterations<<" "<<rel<<" "<<dt<<std::endl;
        check(ans.converged && rel<=q.tol);
        if (i==1) check(ans.iterations==0);
        if (i==1 || i==2) {
            for(size_t j=0;j<n;++j) exact[j]+=.02*std::cos((i+1)*.001*j);
            amgcl::backend::spmv(1.,K,exact,0.,b);
        }
    }
    check(solver.set_matrix(K)==S::reused);
    for(size_t j=0;j<K.nnz;++j) K.val[j]*=1.01;
    check(solver.set_matrix(K)==S::rebuilt);
    check(solver.solve(b,x).converged);
    for(size_t j=0;j<K.nnz;++j) K.val[j]*=2;
    check(solver.set_matrix(K)==S::reset);
    std::vector<V> batch;
    auto info=solver.solve_many({b,b,V(n)},batch);
    for (auto a:info) check(a.converged);
    std::cout<<"PASS"<<std::endl;
}
