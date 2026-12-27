#include <amgcl/mpi/read_partitioned.hpp>
#include <amgcl/mpi/hierarchical_inner_product.hpp>
#include <cstdio>

int main(int argc,char **argv) {
    namespace mpi=amgcl::mpi;
    mpi::init init(&argc,&argv);
    mpi::communicator comm(MPI_COMM_WORLD);
    mpi::hierarchical_inner_product dot(comm);
    std::string name="partitioned-"+std::to_string(comm.size)+".mtx";
    if (!comm.rank) {
        std::ofstream file(name);
        file<<"%%MatrixMarket matrix coordinate real general\n6 6 6\n";
        for(int i=1;i<=6;++i) file<<i<<" "<<i<<" "<<i<<"\n";
    }
    std::vector<ptrdiff_t> p,c;
    std::vector<double> v;
    ptrdiff_t start=mpi::read_partitioned(comm,name,p,c,v,2);
    if (!comm.rank) std::remove(name.c_str());
    bool ok=c.size()%2==0 && c.size()+1==p.size() && p[0]==0;
    for(size_t j=0;j<c.size();++j) ok=ok && c[j]==ptrdiff_t(start+j) && v[j]==c[j]+1;
    comm.check(ok,"partition error");
    double sums[]={double(c.size()),double(comm.rank)};
    dot.sum(sums,2);
    mpi::hierarchical_inner_product split(comm,comm.rank/2);
    double count=double(c.size());
    split.sum(&count,1);
    const double squared=split(v,v);
    comm.check(count==6 && squared==91,"hierarchical reduction failed");
    return !(dot(v,v)==91 && sums[0]==6 && sums[1]==comm.size*(comm.size-1)/2);
}
