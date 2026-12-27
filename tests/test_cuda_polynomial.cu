#include <amgcl/backend/cuda_polynomial.hpp>
#include <iostream>
template<class T> bool test(bool graph) {
    int p[]={0,2,4},c[]={0,1,0,1};
    T v[]={2,-1,-1,2};
    amgcl::backend::device_csr<T> A(2,2,4,p,c,v);
    amgcl::backend::cuda_polynomial<T> P(A,3,T(1),graph);
    thrust::device_vector<double> b(2,1.),x(2);
    for(double value : {1.,-2.,4.}) {
        thrust::fill(b.begin(),b.end(),value);
        P.apply(b,x);
        std::cout<<graph<<" "<<value<<" "<<double(x[0])<<std::endl;
        if (double(x[0])!=.875*value || double(x[1])!=.875*value) return false;
    }
    thrust::device_vector<T> weight(1,T(.5));
    P.set_device_weight(weight);
    P.apply(b,x);
    // After three sweeps on the constant mode, x = (1 - .75^3) b.
    if (double(x[0])!=2.3125 || double(x[1])!=2.3125) return false;
    return true;
}
int main(){
    for (bool graph:{false,true}) if(!test<double>(graph) || !test<float>(graph)) return 1;
}
