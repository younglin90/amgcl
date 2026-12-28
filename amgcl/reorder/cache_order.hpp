#ifndef AMGCL_REORDER_CACHE_ORDER_HPP
#define AMGCL_REORDER_CACHE_ORDER_HPP

#include <amgcl/backend/interface.hpp>
#include <amgcl/util.hpp>
#include <algorithm>
#include <numeric>
#include <vector>

namespace amgcl { namespace reorder {

/// Choose an order by unique lines of x accessed per window of output rows.
/// Block groups contiguous unknowns of one cell and preserves their order.
/// ValuesPerLine assumes a scalar FP64 x on 64-byte cache lines by default.
template<unsigned Block=1,unsigned Window=64,unsigned ValuesPerLine=8>
struct cache_order {
    static_assert(Block && Window && ValuesPerLine,"invalid cache order parameters");
    enum kind { original, breadth_first, reverse_degree };
    struct result {
        kind selected=original;
        size_t initial=0, final=0;
    };

    template<class Matrix,class Vector>
    static result get(const Matrix &A,Vector &perm) {
        return get(A,perm,0.0);
    }

    /// Require a fractional reduction in line touches to justify renumbering.
    /// This is a locality filter, not an estimate of solver iterations.
    template<class Matrix,class Vector>
    static result get(const Matrix &A,Vector &perm,double min_saving) {
        precondition(min_saving>=0 && min_saving<=1,"invalid cache saving fraction");
        const size_t n=backend::rows(A), cells=n/Block;
        precondition(backend::cols(A)==n && n%Block==0 && perm.size()==n,
                "invalid cache ordering dimensions");
        std::vector<size_t> degree(cells), inverse(n);
        for (size_t i=0;i<n;++i) {
            for (auto a=backend::row_begin(A,i);a;++a) {
                precondition(size_t(a.col())<n,"invalid cache ordering column");
                ++degree[i/Block];
            }
            perm[i]=i;
        }
        std::vector<size_t> touched(n/ValuesPerLine+1);
        auto score=[&](const Vector &order) {
            std::fill(touched.begin(),touched.end(),0);
            for (size_t i=0;i<n;++i) inverse[order[i]]=i;
            size_t cost=0;
            for (size_t i=0;i<n;++i) {
                const size_t tag=i/Window+1;
                for (auto a=backend::row_begin(A,order[i]);a;++a) {
                    auto &line=touched[inverse[a.col()]/ValuesPerLine];
                    if (line!=tag) { ++cost; line=tag; }
                }
            }
            return cost;
        };
        result picked;
        picked.initial=picked.final=score(perm);
        if (n<=Window || picked.initial==0) return picked;
        for (auto mode : {breadth_first,reverse_degree}) {
            std::vector<char> seen(cells);
            std::vector<size_t> queue;
            queue.reserve(cells);
            auto push=[&](size_t j) {
                if (!seen[j]) {
                    seen[j]=1;
                    queue.push_back(j);
                }
            };
            size_t cursor=0;
            for (size_t seed=0;seed<cells;++seed) {
                if (seen[seed]) continue;
                const size_t component=cursor;
                push(seed);
                while (cursor<queue.size()) {
                    const size_t row=Block*queue[cursor++];
                    const size_t start=queue.size();
                    for (unsigned k=0;k<Block;++k)
                        for (auto a=backend::row_begin(A,row+k);a;++a)
                            push(size_t(a.col())/Block);
                    if (mode==reverse_degree)
                        std::sort(queue.begin()+start,queue.end(),[&](size_t i,size_t j) {
                            return degree[i]==degree[j] ? i<j : degree[i]<degree[j];
                        });
                }
                if (mode==reverse_degree)
                    std::reverse(queue.begin()+component,queue.end());
            }
            Vector candidate(n);
            for (size_t i=0;i<cells;++i)
                for (unsigned k=0;k<Block;++k)
                    candidate[i*Block+k]=queue[i]*Block+k;
            const auto cost=score(candidate);
            if (cost<picked.final &&
                    double(picked.initial-cost)>=min_saving*picked.initial) {
                picked.final=cost;
                picked.selected=mode;
                for (size_t i=0;i<n;++i) perm[i]=candidate[i];
            }
        }
        return picked;
    }
};

}}
#endif
