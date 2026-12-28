#ifndef AMGCL_MPI_PARTITION_COMMUNICATION_HPP
#define AMGCL_MPI_PARTITION_COMMUNICATION_HPP

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <numeric>
#include <vector>
#include <amgcl/mpi/distributed_matrix.hpp>
#include <amgcl/mpi/partition/util.hpp>

namespace amgcl { namespace mpi { namespace partition {

/// Opt-in scalar pressure partitioning during setup, before move_to_backend().
/// The input graph stays distributed. All ranks must use the same options.
template<class Backend>
struct communication {
    using matrix = distributed_matrix<Backend>;
    using pointer = std::shared_ptr<matrix>;

    struct params {
        unsigned max_rounds = 128;
        double min_cut_fraction = .10;
        double min_savings = .10;
        double max_load_growth = .10;
        // Relative costs in units of one off-rank matrix entry.
        double halo_cost = 1;
        double message_cost = 0;
        double migration_cost = 0; // amortized over expected matrix applications
        bool sparse_frontier = false; // send newly discovered ghost offsets only
    } prm;

    struct metrics {
        ptrdiff_t cut = 0, halo = 0, messages = 0, peak_nnz = 0;
    };

    struct plan {
        metrics before, after;
        ptrdiff_t moved = 0;
        pointer I, J, reordered;
        explicit operator bool() const { return bool(reordered); }
    };

    explicit communication(const params &p = params()) : prm(p) {
        precondition(p.min_cut_fraction >= 0 && p.min_cut_fraction <= 1 &&
                p.min_savings >= 0 && p.min_savings <= 1 &&
                p.max_load_growth >= 0 && std::isfinite(p.max_load_growth) &&
                p.halo_cost >= 0 && std::isfinite(p.halo_cost) &&
                p.message_cost >= 0 && std::isfinite(p.message_cost) &&
                p.migration_cost >= 0 && std::isfinite(p.migration_cost),
                "invalid communication partition options");
    }

    /// Cheap per-level trigger. A disabled search skips all collectives.
    bool is_needed(const matrix &A) const {
        auto comm = A.comm();
        if (!prm.max_rounds || comm.size == 1 || A.glob_nonzeros() == 0) return false;
        check_graph(A);
        const auto cut = comm.reduce(MPI_SUM, ptrdiff_t(A.remote()->nnz));
        return cut && double(cut) >= prm.min_cut_fraction * A.glob_nonzeros();
    }

    /// Evaluate an existing distributed permutation, e.g. from ParMETIS.
    /// The permutation is trusted and must use A's communicator and row layout.
    plan evaluate(const matrix &A, pointer I) const {
        check_graph(A);
        auto comm = A.comm();
        comm.check(I && I->local() && I->remote() && I->loc_rows()==A.loc_rows() &&
                I->glob_cols()==A.glob_rows(), "invalid distributed permutation");
        plan result;
        result.before = measure(A);
        result.moved = comm.reduce(MPI_SUM, ptrdiff_t(I->remote()->nnz));
        auto J = transpose(*I);
        // The temporary A * I needs only its local and remote CSR blocks.
        auto reordered = product(*J, A, *I);
        result.after = measure(*reordered);
        const metrics &a=result.before, &b=result.after;
        const double proposed = score(b) + prm.migration_cost * result.moved;
        if (b.cut <= a.cut && b.halo <= a.halo &&
                b.peak_nnz <= (1+prm.max_load_growth)*a.peak_nnz &&
                proposed < score(a) && proposed <= (1-prm.min_savings)*score(a)) {
            result.I = I;
            result.J = J;
            result.reordered = reordered;
        }
        return result;
    }

    /// Standalone path returns the accepted matrix and both vector mappings.
    /// An empty result leaves A and its vector layout unchanged.
    plan select(const matrix &A) const {
        if (!is_needed(A)) return {};
        auto I = bfs(A);
        return I ? evaluate(A,I) : plan();
    }

    /// MPI AMG Repartition interface. is_needed() has already filtered levels.
    /// Use identity on rejected candidates and for grouped nullspace columns.
    pointer operator()(const matrix &A, unsigned block_size=1) const {
        if (block_size == 1) {
            check_graph(A);
            auto I = bfs(A);
            if (I) {
                auto trial = evaluate(A,I);
                if (trial) return trial.I;
            }
        }
        std::vector<ptrdiff_t> perm(A.loc_rows());
        const auto first=A.loc_col_shift();
        std::iota(perm.begin(),perm.end(),first);
        return graph_perm_matrix<Backend>(A.comm(),first,first+A.loc_rows(),perm);
    }

private:
    static void check_graph(const matrix &A) {
        auto comm=A.comm();
        comm.check(A.local() && A.remote() && A.loc_rows()==A.loc_cols(),
                "communication partition requires square distributed setup CSR");
    }

    static metrics measure(const matrix &A) {
        const auto &pattern=A.cpat();
        ptrdiff_t local[] = {ptrdiff_t(A.remote()->nnz),
            ptrdiff_t(pattern.recv.count()),ptrdiff_t(pattern.recv.nbr.size())};
        ptrdiff_t global[3];
        MPI_Allreduce(local,global,3,datatype<ptrdiff_t>(),MPI_SUM,A.comm());
        metrics result;
        result.cut=global[0];
        result.halo=global[1];
        result.messages=global[2];
        result.peak_nnz=A.comm().reduce(MPI_MAX,A.loc_nonzeros());
        return result;
    }

    double score(const metrics &m) const {
        return m.cut + prm.halo_cost*m.halo + prm.message_cost*m.messages;
    }

    // Number a frontier by rank, then local row. Empty ranks participate in
    // every exchange. Crossing edges are reduced to one flag per ghost.
    pointer bfs(const matrix &A) const {
        auto comm=A.comm();
        const auto &local=*A.local(), &remote=*A.remote();
        const auto &pattern=A.cpat();
        const ptrdiff_t n=A.loc_rows(), N=A.glob_rows(), base=A.loc_col_shift();
        std::vector<ptrdiff_t> perm(n,-1), front, next;
        std::vector<int> outgoing(pattern.recv.count()), incoming(pattern.send.count());
        const bool sparse = prm.sparse_frontier;
        std::vector<unsigned char> seen(sparse ? pattern.recv.count() : 0);
        std::vector<ptrdiff_t> changed;
        std::vector<MPI_Status> status(sparse ? pattern.send.nbr.size() : 0);
        if (sparse) {
            bool fits = true;
            for (size_t i=0;i<pattern.recv.nbr.size();++i)
                fits = fits && pattern.recv.ptr[i+1]-pattern.recv.ptr[i] <= (std::numeric_limits<int>::max)();
            comm.check(fits,"BFS neighbor offsets exceed MPI count range");
        }
        ptrdiff_t assigned=0, seed=0;
        for (unsigned round=0; assigned<N && round<prm.max_rounds; ++round) {
            const auto count=comm.reduce(MPI_SUM,ptrdiff_t(front.size()));
            if (!count) {
                // Start the next disconnected component from its first row.
                while (seed<n && perm[seed]!=-1) ++seed;
                auto root=comm.reduce(MPI_MIN,seed<n ? base+seed : N);
                if (seed<n && base+seed==root) front.push_back(seed);
            }
            ptrdiff_t size=front.size(), prefix=0;
            MPI_Exscan(&size,&prefix,1,datatype<ptrdiff_t>(),MPI_SUM,comm);
            if (!comm.rank) prefix=0;
            for (auto i:front) perm[i]=assigned+prefix++;
            assigned += count ? count : 1;
            if (assigned==N) break;

            next.clear();
            auto discover=[&](ptrdiff_t j) {
                if (perm[j]==-1) {
                    perm[j]=-2;
                    next.push_back(j);
                }
            };
            if (sparse) changed.clear();
            else std::fill(outgoing.begin(),outgoing.end(),0);
            for (auto i:front) {
                for (auto k=local.ptr[i]; k<local.ptr[i+1]; ++k)
                    discover(local.col[k]);
                for (auto k=remote.ptr[i]; k<remote.ptr[i+1]; ++k) {
                    const auto ghost=pattern.local_index(remote.col[k]);
                    if (!sparse) outgoing[ghost]=1;
                    else if (!seen[ghost]) {
                        seen[ghost]=1;
                        changed.push_back(ghost);
                    }
                }
            }
            if (sparse) {
                // Each ghost needs at most one notification in a traversal.
                // Sorted offsets preserve the dense receiver's discovery order.
                const auto &src=pattern.send;
                const auto &dst=pattern.recv;
                const int tag=1004;
                for(size_t i=0;i<src.nbr.size();++i)
                    MPI_Irecv(incoming.data()+src.ptr[i],src.ptr[i+1]-src.ptr[i],
                            MPI_INT,src.nbr[i],tag,comm,&src.req[i]);
                std::sort(changed.begin(),changed.end());
                size_t pos=0;
                for(size_t i=0;i<dst.nbr.size();++i) {
                    const auto first=dst.ptr[i];
                    int count=0;
                    while(pos<changed.size() && changed[pos]<dst.ptr[i+1])
                        outgoing[first+count++]=static_cast<int>(changed[pos++]-first);
                    MPI_Isend(outgoing.data()+first,count,MPI_INT,dst.nbr[i],tag,comm,&dst.req[i]);
                }
                if (!src.req.empty()) MPI_Waitall(src.req.size(),src.req.data(),status.data());
                if (!dst.req.empty()) MPI_Waitall(dst.req.size(),dst.req.data(),MPI_STATUSES_IGNORE);
                for(size_t i=0;i<src.nbr.size();++i) {
                    int count=0;
                    MPI_Get_count(&status[i],MPI_INT,&count);
                    const auto first=src.ptr[i];
                    for(int k=0;k<count;++k)
                        discover(src.col[first+incoming[first+k]]);
                }
            } else {
                pattern.reverse_exchange(outgoing.data(),incoming.data());
                for (size_t i=0;i<incoming.size();++i)
                    if (incoming[i]) discover(pattern.send.col[i]);
            }
            front.swap(next);
        }
        if (assigned!=N) return {};
        return graph_perm_matrix<Backend>(comm,base,base+n,perm);
    }
};

}}}
#endif
