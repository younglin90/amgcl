#ifndef AMGCL_MPI_HIERARCHICAL_INNER_PRODUCT_HPP
#define AMGCL_MPI_HIERARCHICAL_INNER_PRODUCT_HPP
#include <amgcl/mpi/inner_product.hpp>
#include <memory>
namespace amgcl { namespace mpi {

/// Build collectively once per solver. All reductions use host scalars.
class hierarchical_inner_product {
    struct groups {
        MPI_Comm node=MPI_COMM_NULL,leaders=MPI_COMM_NULL;
        int local=0,size=0;
        groups(communicator world,int color) {
            if(color>=0) MPI_Comm_split(world,color,world.rank,&node);
            else MPI_Comm_split_type(world,MPI_COMM_TYPE_SHARED,world.rank,MPI_INFO_NULL,&node);
            MPI_Comm_rank(node,&local);
            MPI_Comm_size(node,&size);
            MPI_Comm_split(world,local ? MPI_UNDEFINED : 0,world.rank,&leaders);
        }
        ~groups() {
            int done=0;
            MPI_Finalized(&done);
            if (!done) {
                if(leaders!=MPI_COMM_NULL) MPI_Comm_free(&leaders);
                MPI_Comm_free(&node);
            }
        }
    };
    communicator comm;
    std::shared_ptr<groups> g;
public:
    // Supply a nonnegative locality group on every rank or omit on all ranks.
    explicit hierarchical_inner_product(communicator world,int color=-1)
        :comm(world),g(std::make_shared<groups>(world,color)) {}
    int rank() const {return comm.rank;}
    int local_rank() const {return g->local;}
    int local_size() const {return g->size;}
    template<class T> void sum(T *x,int n) const {
        if (g->size==comm.size) {
            MPI_Allreduce(MPI_IN_PLACE,x,n,datatype<T>(),MPI_SUM,comm);
            return;
        }
        if (!g->local) {
            MPI_Reduce(MPI_IN_PLACE,x,n,datatype<T>(),MPI_SUM,0,g->node);
            MPI_Allreduce(MPI_IN_PLACE,x,n,datatype<T>(),MPI_SUM,g->leaders);
        } else MPI_Reduce(x,nullptr,n,datatype<T>(),MPI_SUM,0,g->node);
        MPI_Bcast(x,n,datatype<T>(),0,g->node);
    }
    template<class X,class Y> auto operator()(const X &x,const Y &y) const
      -> decltype(backend::inner_product(x,y)) {
        auto v=backend::inner_product(x,y);
        sum(&v,1);
        return v;
    }
};
}}
#endif
