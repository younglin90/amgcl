#include <amgcl/mpi/cuda_staging.hpp>
#include <amgcl/adapter/crs_tuple.hpp>
#include <iostream>
int main(int argc,char **argv) {
    namespace mpi=amgcl::mpi;
    mpi::init init(&argc,&argv);
    mpi::communicator world(MPI_COMM_WORLD);
#ifdef AMGCL_GPU_AWARE_MPI
    if (!world.rank) std::cout<<"device halo "<<mpi::detail::direct_halo_supported()<<std::endl;
#endif
    const int gpu=mpi::bind_cuda_device(world);
    typedef amgcl::backend::cuda<double> B;
    cusparseHandle_t h;
    if(cusparseCreate(&h)!=CUSPARSE_STATUS_SUCCESS) return 1;
    {
        ptrdiff_t n=1;
        std::vector<ptrdiff_t> ptr{0,2},col{world.rank,(world.rank+1)%world.size};
        std::vector<double> val{3,-1};
        mpi::distributed_matrix<B> A(world,std::tie(n,ptr,col,val));
        A.move_to_backend(B::params(h));
        B::vector x(1),y(1);
        for(int step=0;step<5;++step) {
            x[0]=step+world.rank;
            amgcl::backend::spmv(1.,A,x,0.,y);
            double expected=3*(step+world.rank)-(step+(world.rank+1)%world.size);
            world.check(double(y[0])==expected,"wrong halo result");
        }
        std::cout<<"rank "<<world.rank<<" gpu "<<gpu<<" PASS"<<std::endl;
    }
    return cusparseDestroy(h)!=CUSPARSE_STATUS_SUCCESS;
}
