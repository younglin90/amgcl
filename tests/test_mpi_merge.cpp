#include <amgcl/backend/builtin.hpp>
#include <amgcl/adapter/crs_tuple.hpp>
#include <amgcl/mpi/amg.hpp>
#include <amgcl/mpi/coarsening/smoothed_aggregation.hpp>
#include <amgcl/mpi/relaxation/spai0.hpp>
#include <amgcl/mpi/inner_product.hpp>

#include <amgcl/solver/cg.hpp>
#include <algorithm>
#include <cmath>
#include <vector>

int main(int argc, char **argv) {
    namespace mpi = amgcl::mpi;
    namespace be = amgcl::backend;
    typedef be::builtin<double> B;
    typedef mpi::amg<B,mpi::coarsening::smoothed_aggregation<B>,mpi::relaxation::spai0<B>> AMG;
    typedef amgcl::solver::cg<B,mpi::inner_product> CG;
    mpi::init init(&argc,&argv);
    mpi::communicator comm(MPI_COMM_WORLD);
    const ptrdiff_t n = 96;
    const ptrdiff_t N = n*n, beg = N*comm.rank/comm.size, end = N*(comm.rank+1)/comm.size;
    const ptrdiff_t rows = end-beg;
    std::vector<ptrdiff_t> ptr(1,0), col;
    std::vector<double> val, b(rows,1), x(rows), r(rows);
    for(ptrdiff_t i=beg;i<end;++i) {
        auto add = [&](ptrdiff_t j,double v){ col.push_back(j); val.push_back(v); };
        if (i>=n) add(i-n,-1);
        if (i%n) add(i-1,-1);
        add(i,4);
        if (i%n!=n-1) add(i+1,-1);
        if (i+n<N) add(i+n,-1);
        ptr.push_back(col.size());
    }
    mpi::inner_product dot(comm);
    auto pressure = AMG::params::repart_params::pressure(comm.size);
    if (comm.size >= 8) {
        auto reordered = AMG::params::repart_params::pressure(comm.size, true);
        AMG::params defaults;
        if (reordered.target_rows != defaults.repart.target_rows ||
                reordered.min_per_proc != defaults.repart.min_per_proc) return 6;
    }
    if (comm.size < 4) {
        AMG::params defaults;
        if (pressure.min_per_proc != defaults.repart.min_per_proc ||
                pressure.target_rows != defaults.repart.target_rows) return 4;
    } else if (pressure.target_rows <= pressure.min_per_proc) return 5;

    for(bool active : {false,true}) for(int target : {0,500,-1}) {
        AMG::params p;
        p.coarse_enough=32;
        p.repart.min_per_proc=1500;
        p.repart.target_rows=target;
        if (target < 0) p.repart = pressure;
        p.active_communicators=active;
        AMG P(comm,std::tie(rows,ptr,col,val),p);
        const auto &A=P.system_matrix();
        // Inspect the mapping directly. Even the small 3-rank CTest case
        // must move the full domain to one leader without dropping rows.
        if ((target >= 0 || comm.size >= 4) && comm.size > 1 && comm.size <= 8 && N % comm.size == 0) {
            mpi::partition::merge<B> merge(p.repart);
            auto map = merge(A);
            const auto &part = *map->col_partition();
            int active = 0;
            for(int i=0; i<comm.size; ++i)
                active += part[i] < part[i+1];
            if (part.back()!=N || active!=(target ? comm.size/2 : 1)) return 3;
        }
        CG::params c;
        c.single_reduction=true;
        CG cg(rows,c,B::params(),dot);
        auto result = cg(A,P,b,x);
        be::residual(b,A,x,r);
        if (!(std::sqrt(dot(r,r)/dot(b,b)) <= 1e-8)) return 1;
        std::fill(x.begin(),x.end(),0);
        if (!std::get<0>(result)) return 2;
    }
}
