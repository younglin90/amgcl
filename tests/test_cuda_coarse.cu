#include <amgcl/backend/cuda_coarse.hpp>
#include <iostream>
template<class T> bool run(){
    using namespace amgcl::backend;
    using B=amgcl::backend::cuda<T,cuda_coarse_cholesky<T>>;
    int p[]={0,2,5,7},c[]={0,1,0,1,2,1,2};
    T v[]={2,-1,-1,2,-1,-1,2};
    auto A=std::make_shared<device_csr<T>>(3,3,7,p,c,v);
    auto S=setup_ops<device_csr<T>>::template create_solver<B>(A,typename B::params());
    thrust::device_vector<T> b(3,T(1)),x(3);
    (*S)(b,x);
    std::cout<<T(x[0])<<" "<<T(x[1])<<" "<<T(x[2])<<std::endl;
    return std::abs(T(x[0])-1.5)<1e-5 && std::abs(T(x[1])-2)<1e-5 && std::abs(T(x[2])-1.5)<1e-5;
}
int main(){return !(run<float>() && run<double>());}
