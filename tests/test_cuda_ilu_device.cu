#include <amgcl/backend/cuda_coarse.hpp>
#include <iostream>
template<class T> bool check(cusparseHandle_t h) {
    using B=amgcl::backend::cuda<T>;
    using R=amgcl::relaxation::ilu0<B>;
    using M=amgcl::backend::device_csr<T>;
    int p[]={0,2,5,8,10},c[]={0,1,0,1,2,1,2,3,2,3};
    T v[]={4,-1,-1,4,-1,-1,4,-1,-1,4};
    M A(4,4,10,p,c,v);
    typename R::params cfg; cfg.damping_iters=12;
    auto P=amgcl::backend::setup_ops<M>::template create_relaxation<R>(
        A,cfg,typename B::params(h));
    if(P->power_steps!=5 || P->prm.damping!=1) return false;
    // ILU(0) has no dropped fill on this tridiagonal operator.
    typename B::vector b(4),x(4);
    for(int k:{1,-3,7}) {
        T rhs[]={T(2*k),T(4*k),T(6*k),T(13*k)};
        thrust::copy(rhs,rhs+4,b.begin());
        P->apply(A,b,x);
        double err=0;
        for(int i=0;i<4;++i) err+=std::abs(double(x[i])-k*(i+1));
        std::cout<<sizeof(T)<<" "<<k<<" "<<err<<std::endl;
        if(!(err<(sizeof(T)==4 ? 1e-4:1e-11))) return false;
    }
    return true;
}
int main(){
    cusparseHandle_t h;
    if(cusparseCreate(&h)!=CUSPARSE_STATUS_SUCCESS) return 1;
    bool ok=check<double>(h) && check<float>(h);
    return !ok || cusparseDestroy(h)!=CUSPARSE_STATUS_SUCCESS;
}
