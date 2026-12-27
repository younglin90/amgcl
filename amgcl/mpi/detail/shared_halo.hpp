#ifndef AMGCL_MPI_DETAIL_SHARED_HALO_HPP
#define AMGCL_MPI_DETAIL_SHARED_HALO_HPP

#include <amgcl/mpi/util.hpp>
#include <algorithm>
#include <cstring>
#include <limits>
#include <type_traits>
#include <vector>
#include <utility>

namespace amgcl { namespace mpi { namespace detail {

// Keep builds containing other backends valid even if the macro is global.
struct no_shared_halo {
    size_t shared_sends() const { return 0; }
    template<class X> void start(const X&) {}
    template<class Y> void finish(Y&) {}
};

/// Explicitly enabled on a CPU communicator. Only peers in the same MPI
/// shared-memory domain may access one another's window segments.
template<class T>
class shared_halo {
    static_assert(std::is_trivially_copyable<T>::value,
            "shared halos require trivially copyable entries");

    struct read {
        const unsigned char *base;
        ptrdiff_t offset, length;
    };

    MPI_Comm peers=MPI_COMM_NULL, node=MPI_COMM_NULL;
    MPI_Win win=MPI_WIN_NULL;
    MPI_Request published=MPI_REQUEST_NULL;
    unsigned char *base=nullptr;
    std::vector<ptrdiff_t> local_cols, peer_cols;
    std::vector<T> outgoing, incoming;
    std::vector<read> reads;
    std::vector<std::pair<ptrdiff_t,ptrdiff_t>> peer_ranges, local_ranges;
    std::vector<MPI_Request> requests;
    int slot=0;

    void post(T *ptr,ptrdiff_t len,int rank,bool send) {
        while (len>0) {
            const int count=static_cast<int>((std::min)(len,
                        ptrdiff_t((std::numeric_limits<int>::max)())));
            MPI_Request q;
            if (send) MPI_Send_init(ptr,count,datatype<T>(),rank,0,peers,&q);
            else MPI_Recv_init(ptr,count,datatype<T>(),rank,0,peers,&q);
            requests.push_back(q);
            len-=count;
            ptr+=count;
        }
    }

    public:
        // Use a separate context for the fallback path. Limit, when nonzero,
        // subdivides each physical node, never combines separate nodes.
        template<class Send, class Recv>
        shared_halo(communicator comm,const Send &send,const Recv &recv,
                int limit=0, size_t byte_limit=(std::numeric_limits<size_t>::max)()) {
            MPI_Comm_dup(comm,&peers);
            MPI_Comm_split_type(peers,MPI_COMM_TYPE_SHARED,comm.rank,MPI_INFO_NULL,&node);
            if (limit>0) {
                communicator shared(node);
                MPI_Comm part;
                MPI_Comm_split(node,shared.rank/limit,comm.rank,&part);
                MPI_Comm_free(&node);
                node=part;
            }
            communicator group(node);
            std::vector<int> ranks(group.size), local(comm.size,-1);
            MPI_Allgather(&comm.rank,1,MPI_INT,ranks.data(),1,MPI_INT,node);
            for (int i=0;i<group.size;++i) local[ranks[i]]=i;

            ptrdiff_t count=0;
            for (size_t i=0;i<send.nbr.size();++i)
                if (local[send.nbr[i]]>=0) count+=send.ptr[i+1]-send.ptr[i];

            // Segment sizes may differ. Peer data is laid out as two
            // consecutive copies per neighbor, so the reader knows the stride.
            const auto cap=(std::min)(byte_limit,
                    size_t((std::numeric_limits<MPI_Aint>::max)()));
            const int usable=group.reduce(MPI_MIN,int(size_t(count)<=cap/(2*sizeof(T))));
            if (!usable || !group.reduce(MPI_MAX,int(count>0))) {
                std::fill(local.begin(),local.end(),-1);
            } else {
                const MPI_Aint bytes=2*sizeof(T)*size_t(count);
                MPI_Win_allocate_shared(bytes,1,MPI_INFO_NULL,node,&base,&win);
                int *model=nullptr, present=0;
                MPI_Win_get_attr(win,MPI_WIN_MODEL,&model,&present);
                if (group.reduce(MPI_MIN,int(present && *model==MPI_WIN_UNIFIED))) {
                    MPI_Win_lock_all(0,win);
                } else {
                    MPI_Win_free(&win);
                    std::fill(local.begin(),local.end(),-1);
                }
            }

            outgoing.resize(send.count() - (win==MPI_WIN_NULL ? 0 : size_t(count)));
            std::vector<ptrdiff_t> offsets(group.size), remote(group.size);
            for (size_t i=0;i<send.nbr.size();++i) {
                const int rank=send.nbr[i], peer=local[rank];
                const ptrdiff_t first=send.ptr[i], last=send.ptr[i+1];
                if (peer>=0) {
                    offsets[peer]=local_cols.size();
                    local_ranges.emplace_back(offsets[peer],last-first);
                    local_cols.insert(local_cols.end(),send.col.begin()+first,send.col.begin()+last);
                } else {
                    const auto pos=peer_cols.size();
                    peer_cols.insert(peer_cols.end(),send.col.begin()+first,send.col.begin()+last);
                    post(outgoing.data()+pos,last-first,rank,true);
                }
            }
            if (win!=MPI_WIN_NULL) {
                MPI_Alltoall(offsets.data(),1,datatype<ptrdiff_t>(),
                        remote.data(),1,datatype<ptrdiff_t>(),node);
            }
            for (size_t i=0;i<recv.nbr.size();++i) {
                const int rank=recv.nbr[i], peer=local[rank];
                const ptrdiff_t first=recv.ptr[i], len=recv.ptr[i+1]-first;
                if (peer>=0) {
                    unsigned char *segment=nullptr;
                    MPI_Aint bytes=0;
                    int unit=0;
                    MPI_Win_shared_query(win,peer,&bytes,&unit,&segment);
                    reads.push_back({segment+2*sizeof(T)*size_t(remote[peer]),first,len});
                } else {
                    if (incoming.empty()) incoming.resize(recv.count());
                    post(incoming.data()+first,len,rank,false);
                    peer_ranges.emplace_back(first,len);
                }
            }
        }

        shared_halo(const shared_halo&) = delete;
        shared_halo& operator=(const shared_halo&) = delete;

        ~shared_halo() {
            int done=0;
            MPI_Finalized(&done);
            if (done) return;
            for (auto &q : requests) MPI_Request_free(&q);
            if (win!=MPI_WIN_NULL) {
                MPI_Win_unlock_all(win);
                MPI_Win_free(&win);
            }
            MPI_Comm_free(&node);
            MPI_Comm_free(&peers);
        }

        size_t shared_sends() const { return local_cols.size(); }
        size_t remote_sends() const { return peer_cols.size(); }

        template<class X>
        void start(const X &x) {
            for (size_t i=0;i<peer_cols.size();++i) outgoing[i]=x[peer_cols[i]];
            if (!requests.empty()) MPI_Startall(int(requests.size()),requests.data());
            if (win!=MPI_WIN_NULL) {
                for (const auto &r : local_ranges) {
                    auto dest=base+(2*size_t(r.first)+slot*size_t(r.second))*sizeof(T);
                    for (ptrdiff_t i=0;i<r.second;++i) {
                        const T value=x[local_cols[r.first+i]];
                        std::memcpy(dest+i*sizeof(T),&value,sizeof(T));
                    }
                }
                MPI_Win_sync(win);
                MPI_Ibarrier(node,&published);
            }
        }

        template<class Y>
        void finish(Y &y) {
            if (win!=MPI_WIN_NULL) {
                MPI_Wait(&published,MPI_STATUS_IGNORE);
                MPI_Win_sync(win);
                for (const auto &r : reads) {
                    std::memcpy(y.data()+r.offset,r.base+size_t(slot)*r.length*sizeof(T),
                            sizeof(T)*size_t(r.length));
                }
                // All readers of slot k must have finished before entering
                // the barrier for k+1. Only after completing k+1 can a
                // writer reuse slot k. No separate release barrier is needed.
                MPI_Win_sync(win);
                slot^=1;
            }
            if (!requests.empty()) MPI_Waitall(int(requests.size()),
                    requests.data(),MPI_STATUSES_IGNORE);
            for (const auto &r : peer_ranges)
                std::copy_n(incoming.data()+r.first,r.second,y.data()+r.first);
        }
};

}}} // namespace amgcl::mpi::detail
#endif
