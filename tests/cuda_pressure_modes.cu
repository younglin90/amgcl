#include <amgcl/backend/cuda_coarse.hpp>
#include <amgcl/io/mm.hpp>
#include <iostream>

// Compare the damping estimate on the original fine-grid matrix.
int main(int argc,char **argv) {
    if(argc!=2) return 2;
    using B=amgcl::backend::cuda<double>;
    using R=amgcl::relaxation::ilu0<B>;
    using M=amgcl::backend::device_csr<double>;
    std::vector<int> p,c;
    std::vector<double> v;
    amgcl::io::mm_reader mm(argv[1]);
    mm(p,c,v);
    cusparseHandle_t h;
    if(cusparseCreate(&h)!=CUSPARSE_STATUS_SUCCESS) return 1;
    M A(p.size()-1,p.size()-1,v.size(),p.data(),c.data(),v.data());
    for(bool adaptive : {true,false}) {
        R::params cfg;
        cfg.damping_iters=12;
        cfg.adaptive_damping=adaptive;
        auto P=amgcl::backend::setup_ops<M>::create_relaxation<R>(A,cfg,B::params(h));
        std::cout<<argv[1]<<" "<<adaptive<<" "<<P->power_steps<<" "<<P->prm.damping<<std::endl;
        if(!(P->prm.damping>0 && P->prm.damping<=1 && P->power_steps>=5 &&
                P->power_steps<=12 && (adaptive || P->power_steps==12))) return 1;
    }
    return cusparseDestroy(h)!=CUSPARSE_STATUS_SUCCESS;
}
