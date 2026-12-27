#ifndef AMGCL_MPI_PARTITION_PRESSURE_HPP
#define AMGCL_MPI_PARTITION_PRESSURE_HPP

#include <algorithm>
#include <vector>
#include <cstddef>
#include <amgcl/util.hpp>

namespace amgcl { namespace mpi { namespace partition {

// For a full symmetric CSR before distributing consecutive row ranges.
// Returns new-to-old indices, or an empty vector to preserve the input order.
// Breadth-first traversal groups adjacent pressure cells. Keep it only if
// it removes at least half the off-rank entries without moving row bounds.
template<class Ptr, class Col>
std::vector<ptrdiff_t> pressure_order(ptrdiff_t n, const Ptr &ptr,
        const Col &col, int ranks) {
    precondition(n>=0 && ranks>0, "invalid pressure partition");
    if (ranks==1 || n<ranks) return {};
    std::vector<int> owner(n);
    for (int r=0; r<ranks; ++r)
        std::fill(owner.begin()+n*r/ranks,owner.begin()+n*(r+1)/ranks,r);
    ptrdiff_t cut=0;
    for(ptrdiff_t i=0;i<n;++i)
        for(auto j=ptr[i];j<ptr[i+1];++j)
            cut+=owner[i]!=owner[col[j]];
    if (cut<=ptr[n]/5) return {};
    std::vector<ptrdiff_t> order, inverse(n,-1);
    order.reserve(n);
    auto insert=[&](ptrdiff_t i) {
        if(inverse[i]<0) {
            inverse[i]=order.size();
            order.push_back(i);
        }
    };
    size_t next=0;
    for(ptrdiff_t seed=0;seed<n;++seed) {
        insert(seed);
        while(next<order.size()) {
            auto i=order[next++];
            for(auto j=ptr[i];j<ptr[i+1];++j) insert(col[j]);
        }
    }
    ptrdiff_t changed=0;
    for(ptrdiff_t i=0;i<n;++i)
        for(auto j=ptr[i];j<ptr[i+1];++j)
            changed+=owner[inverse[i]]!=owner[inverse[col[j]]];
    if(changed>cut/2) return {};
    return order;
}

}}}
#endif
