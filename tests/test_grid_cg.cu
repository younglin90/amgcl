#include <amgcl/solver/cuda_grid_cg.hpp>
#include <iostream>
#include <vector>

template<class T> T* upload(const std::vector<T>& h){
    using amgcl::solver::grid_cg_detail::check;
    T *p=nullptr;
    check(cudaMalloc(&p,h.size()*sizeof(T)));
    check(cudaMemcpy(p,h.data(),h.size()*sizeof(T),cudaMemcpyHostToDevice));
    return p;
}
int main(int argc,char **argv){
    int n=argc>1?std::stoi(argv[1]):1025;
    if(n<3 || n>100000000) return 1;
    std::vector<int> p{0},c;
    std::vector<double> a,b(n),x(n);
    for(int i=0;i<n;++i) {
        if(i) {c.push_back(i-1);a.push_back(-1);}
        c.push_back(i);a.push_back(4);
        if(i+1<n){c.push_back(i+1);a.push_back(-1);}
        p.push_back(c.size());
    }
    auto P=upload(p),C=upload(c);
    auto A=upload(a),X=upload(x);
    amgcl::solver::cuda_grid_cg solver(n);
    for(double scale:{1.,1e-170,1e155,0.}) {
        for(int i=0;i<n;++i)b[i]=scale*(1+std::sin(.13*i));
        auto B=upload(b);
        auto r=solver.solve(P,C,A,B,X);
        if(cudaMemcpy(x.data(),X,n*sizeof(double),cudaMemcpyDeviceToHost)!=cudaSuccess) return 2;
        cudaFree(B);
        double err=0,norm=0;
        for(int i=0;i<n;++i){
            double z=b[i];
            for(int j=p[i];j<p[i+1];++j) z-=a[j]*x[c[j]];
            err=std::hypot(err,z);norm=std::hypot(norm,b[i]);
        }
        std::cout<<n<<" "<<r.steps<<" "<<r.code<<" "<<err/(norm?norm:1)<<std::endl;
        if(r.code!=1 || !(err<=1e-8*norm)) return 3;
    }
    b.assign(n,1.);
    auto B=upload(b);
    if(solver.solve(P,C,A,B,X,1).code!=0) return 4;
    for(double &v:a) v=-v;
    cudaFree(A);
    A=upload(a);
    if(solver.solve(P,C,A,B,X).code!=-2) return 5;
    cudaFree(B);
    cudaFree(P);cudaFree(C);cudaFree(A);cudaFree(X);
}
