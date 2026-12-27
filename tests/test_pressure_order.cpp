#include <amgcl/mpi/partition/pressure.hpp>
#include <algorithm>
#include <vector>

int main() {
    using amgcl::mpi::partition::pressure_order;
    // Interleaved numbering of a path. Both endpoints have Dirichlet data.
    const int n=96;
    for (bool interleave : {false,true}) {
        std::vector<int> p(1,0), c;
        auto index=[&](int i){return interleave ? (i%2)*(n/2)+i/2 : i;};
        for(int row=0;row<n;++row) {
            int i=interleave ? (row%(n/2))*2+row/(n/2) : row;
            if(i) c.push_back(index(i-1));
            c.push_back(row);
            if(i+1<n) c.push_back(index(i+1));
            p.push_back(c.size());
        }
        for(int ranks : {1,2,4,8}) {
            auto order=pressure_order(n,p,c,ranks);
            if(!interleave || ranks==1) {
                if(!order.empty()) return 1;
            } else {
                if(order.size()!=n) return 2;
                for(int i=0;i<n;++i) if(order[i]!=index(i)) return 3;
            }
        }
    }
    // Four disconnected components.
    std::vector<int> p{0,1,2,3,4}, c{0,1,2,3};
    return !pressure_order(4,p,c,2).empty();
}
