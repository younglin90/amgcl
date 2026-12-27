// Standalone descriptor reuse and fused operation smoke test.
#include <amgcl/backend/cuda.hpp>
#include <amgcl/solver/bicgstab.hpp>
#include <cmath>
struct identity_pc {
    template<class V>
    void apply(const V &b, V &x) const { amgcl::backend::copy(b,x); }
};
#include <iostream>
int main() {
    using namespace amgcl::backend;
    typedef amgcl::backend::cuda<double> B;
    cusparseHandle_t handle;
    if (cusparseCreate(&handle)!=CUSPARSE_STATUS_SUCCESS) return 1;
    {
        const ptrdiff_t p[]={0,1,2,3}, c[]={0,1,2};
        const double v[]={1,2,3};
        B::matrix A(3,3,p,c,v,handle);
        B::vector x(3,1.), y(3,0.), z(3,0.);
        A.spmv(1.,x,0.,y);
        A.spmv(1.,y,0.,z);
        double a=0,b=0,d=0;
        fuse(fused::dot(a,x,x),fused::dot(b,y,y),fused::dot(d,x,z));
        std::cout << a << " " << b << " " << d << std::endl;
#if defined(AMGCL_GPU_AWARE_MPI) && defined(AMGCL_CUDA_ASYNC_HALO)
        B::gather pack(3,std::vector<ptrdiff_t>{2,0},B::params(handle));
        B::vector send(2);
        pack.start_pack(y,send);
        pack.finish_pack();
        if (double(send[0])!=3 || double(send[1])!=1) return 5;
#endif
        if (a!=3 || b!=14 || d!=14) return 2;
        fuse(fused::axpby(2.,x,1.,y),fused::axpbypcz(1.,x,2.,y,0.,z));
        for(int i=0;i<3;i++) if (double(z[i])!=7+2*i) return 3;
        amgcl::solver::bicgstab<B>::params params;
        for (bool reduced : {false,true}) {
        params.fewer_reductions = reduced;
        amgcl::solver::bicgstab<B> solve(3,params,B::params(handle));
        clear(z);
        auto result = solve(A,identity_pc(),x,z);
        residual(x,A,z,y);
        double rel = std::sqrt(inner_product(y,y)/3);
        std::cout << std::get<0>(result) << " " << rel << std::endl;
        if (!(rel <= 1e-8)) return 4;
        }
    }
    return cusparseDestroy(handle)!=CUSPARSE_STATUS_SUCCESS;
}
