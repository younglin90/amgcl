#ifndef AMGCL_MPI_READ_PARTITIONED_HPP
#define AMGCL_MPI_READ_PARTITIONED_HPP
#include <amgcl/io/mm.hpp>
#include <amgcl/mpi/util.hpp>
#include <limits>
#include <vector>

namespace amgcl { namespace mpi {
namespace detail {
// Ordered, bounded transfers also work with MPI-3's int counts.
template<class T>
void send_span(communicator comm,int peer,int tag,const std::vector<T> &src,
        ptrdiff_t offset,ptrdiff_t n,std::vector<T> &out) {
    if (!peer) {
        if (!comm.rank) out.assign(src.begin()+offset,src.begin()+offset+n);
        return;
    }
    if (comm.rank==peer) out.resize(n);
    for(ptrdiff_t i=0;i<n;) {
        int chunk=static_cast<int>((std::min)(n-i,ptrdiff_t((std::numeric_limits<int>::max)())));
        if (!comm.rank) MPI_Send(src.data()+offset+i,chunk,datatype<T>(),peer,tag,comm);
        else MPI_Recv(out.data()+i,chunk,datatype<T>(),0,tag,comm,MPI_STATUS_IGNORE);
        i+=chunk;
    }
}
}

// Collective. Only rank zero opens the file and must have memory for the
// full matrix. Return the first global row owned by this rank. Cut near
// equal work points, minimizing the number of directed crossing edges.
inline ptrdiff_t read_partitioned(communicator comm,const std::string &file,
        std::vector<ptrdiff_t> &ptr,std::vector<ptrdiff_t> &col,
        std::vector<double> &val,int block=1) {
    std::vector<ptrdiff_t> p,c,meta(3*comm.size);
    std::vector<double> v;
    int ok=1;
    if (!comm.rank) try {
        io::mm_reader rd(file);
        precondition(rd.rows()==rd.cols() && block>0 && rd.rows()%block==0,
                "expected square matrix partitionable into whole blocks");
        rd(p,c,v);
        const ptrdiff_t n=rd.rows(),nb=n/block;
        std::vector<ptrdiff_t> cut(nb+1);
        for(ptrdiff_t i=0;i<n;++i) for(ptrdiff_t j=p[i];j<p[i+1];++j) {
            const ptrdiff_t lo=(std::min)(i,c[j])/block,hi=(std::max)(i,c[j])/block;
            if (lo!=hi) { ++cut[lo+1]; --cut[hi+1]; }
        }
        std::partial_sum(cut.begin(),cut.end(),cut.begin());
        ptrdiff_t prev=0;
        const long double work=static_cast<long double>(p.back())+n;
        for(int rank=0;rank<comm.size;++rank) {
            ptrdiff_t end=nb;
            if (rank+1<comm.size && prev<nb) {
                const long double target=work*(rank+1)/comm.size;
                const ptrdiff_t maxend=nb>=comm.size ? nb-(comm.size-rank-1) : nb;
                long double best=(std::numeric_limits<long double>::max)();
                for(ptrdiff_t j=prev+1;j<=maxend;++j) {
                    const long double at=static_cast<long double>(p[j*block])+j*block;
                    const long double score=std::abs(at-target)+0.25L*cut[j];
                    if(score<best) {best=score; end=j;}
                    if(at>target+0.05L*work/comm.size) break;
                }
            }
            meta[3*rank]=prev*block;
            meta[3*rank+1]=(end-prev)*block;
            meta[3*rank+2]=p[end*block]-p[prev*block];
            prev=end;
        }
    } catch(const std::exception&) {ok=0;}
    MPI_Bcast(&ok,1,MPI_INT,0,comm);
    precondition(ok,"read_partitioned: invalid Matrix Market input or block size");
    ptrdiff_t local[3];
    MPI_Scatter(meta.data(),3,datatype<ptrdiff_t>(),local,3,datatype<ptrdiff_t>(),0,comm);
    for(int peer=0;peer<comm.size;++peer) if (!comm.rank || comm.rank==peer) {
        const ptrdiff_t *info=comm.rank ? local : &meta[3*peer];
        ptrdiff_t start=comm.rank ? 0 : p[info[0]];
        detail::send_span(comm,peer,1501,p,info[0],info[1]+1,ptr);
        detail::send_span(comm,peer,1502,c,start,info[2],col);
        detail::send_span(comm,peer,1503,v,start,info[2],val);
    }
    const ptrdiff_t shift=ptr.front();
    for(auto &i:ptr) i-=shift;
    return local[0];
}
}}
#endif
