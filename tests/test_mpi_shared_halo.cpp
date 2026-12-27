#ifndef AMGCL_MPI_SHARED_HALO
#  define AMGCL_MPI_SHARED_HALO
#endif
#include <amgcl/backend/builtin.hpp>
#include <amgcl/adapter/crs_tuple.hpp>
#include <amgcl/mpi/distributed_matrix.hpp>
#include <iostream>
#include <thread>
#include <chrono>

namespace mpi = amgcl::mpi;

template<class T>
int test(mpi::communicator comm) {
    using B=amgcl::backend::builtin<T>;
    int errors=0;
    const ptrdiff_t n=5;
    std::vector<ptrdiff_t> ptr{0}, col;
    std::vector<T> val, x(n), y(n), f(n,7), r(n);
    for(int i=0;i<n;++i) {
        col.push_back(n*comm.rank+i);
        val.push_back(2);
        // Unequal peer message lengths, including send-only ranks.
        for(int rank=0;rank<comm.size;++rank) {
            if(rank==comm.rank || comm.rank%3==2 || i>(rank+comm.rank)%5) continue;
            col.push_back(rank*n+i);
            val.push_back(-1);
        }
        ptr.push_back(col.size());
    }

    MPI_Comm node;
    MPI_Comm_split_type(comm,MPI_COMM_TYPE_SHARED,comm.rank,MPI_INFO_NULL,&node);
    const bool one_node=mpi::communicator(node).size==comm.size;
    MPI_Comm_free(&node);

    for(int limit : {0,1,2,-1}) {
        mpi::distributed_matrix<B> A(comm,std::tie(n,ptr,col,val));
        A.move_to_backend();
        const auto &pattern=A.cpat();
        pattern.enable_shared_halo(std::max(limit,0),limit<0 ? 0 : 100000);
        auto local=comm.reduce(MPI_SUM,pattern.shared_send_count());
        auto total=comm.reduce(MPI_SUM,pattern.send.count());
        if((limit==1 || limit<0) && local) ++errors;
        if(one_node && limit==0 && local!=total) ++errors;
        if(one_node && limit==2 && comm.size>=4 && (!local || local==total)) ++errors;
        std::vector<T> outgoing(pattern.send.count()), incoming(pattern.recv.count());
        for(size_t i=0;i<outgoing.size();++i)
            outgoing[i]=n*comm.rank+pattern.send.col[i];
        pattern.exchange(outgoing.data(),incoming.data());
        for(size_t i=0;i<incoming.size();++i)
            if(incoming[i]!=pattern.remote_columns()[i]) ++errors;
        if(!comm.rank) std::cout<<"bytes/value="<<sizeof(T)<<" limit="<<limit
            <<" shared="<<local<<" fallback="<<total-local<<std::endl;
        for(int rep=1;rep<=20;++rep) {
            for(int i=0;i<n;++i) x[i]=10000*rep+n*comm.rank+i;
            pattern.start_exchange(x);
            if(comm.rank==rep%comm.size)
                std::this_thread::sleep_for(std::chrono::microseconds(100));
            pattern.finish_exchange();
            const auto &columns=pattern.remote_columns();
            for(size_t i=0;i<columns.size();++i)
                if((*pattern.x_rem)[i]!=10000*rep+columns[i]) ++errors;
            A.mul(T(1),x,T(0),y);
            A.residual(f,x,r);
            for(int i=0;i<n;++i) {
                T ref=0;
                for(ptrdiff_t k=ptr[i];k<ptr[i+1];++k)
                    ref+=val[k]*(10000*rep+col[k]);
                if(y[i]!=ref || r[i]!=f[i]-ref) ++errors;
            }
        }
    }
    return errors;
}

int main(int argc,char **argv) {
    mpi::init init(&argc,&argv);
    mpi::communicator comm(MPI_COMM_WORLD);
    int errors=test<double>(comm);
    errors+=test<float>(comm);
    return comm.reduce(MPI_SUM,errors) ? 1 : 0;
}
