#include <amgcl/solver/cuda_small_cg.hpp>
#include <iostream>
template<class T> T* upload(T *h,int n) {
    T *p=nullptr;
    if(cudaMalloc(&p,n*sizeof(T))!=cudaSuccess ||
            cudaMemcpy(p,h,n*sizeof(T),cudaMemcpyHostToDevice)!=cudaSuccess)
        throw std::runtime_error("device copy failed");
    return p;
}
int main(){
    int p[]={0,2,5,7},c[]={0,1,0,1,2,1,2},status=-1;
    double v[]={2,-1,-1,2,-1,-1,2};
    auto P=upload(p,4),C=upload(c,7),S=upload(&status,1);
    auto V=upload(v,7);
    for(double a:{0.,1.,1e-170,1e155}) {
        double b[]={a,a,a},x[3]={};
        auto B=upload(b,3),X=upload(x,3);
        amgcl::solver::cuda_small_cg(3,P,C,V,B,X,S);
        if(cudaMemcpy(x,X,sizeof(x),cudaMemcpyDeviceToHost)!=cudaSuccess ||
            cudaMemcpy(&status,S,sizeof(int),cudaMemcpyDeviceToHost)!=cudaSuccess) return 1;
        std::cout<<status<<" "<<x[1]<<std::endl;
        if(status!=(a?2:0) || x[0]!=1.5*a || x[1]!=2*a || x[2]!=1.5*a) return 2;
        cudaFree(B); cudaFree(X);
    }
    cudaFree(P); cudaFree(C); cudaFree(S); cudaFree(V);
}
