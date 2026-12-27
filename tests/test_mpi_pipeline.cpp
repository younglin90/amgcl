#include <amgcl/backend/builtin.hpp>
#include <amgcl/adapter/crs_tuple.hpp>
#include <amgcl/mpi/amg.hpp>
#include <amgcl/mpi/coarsening/smoothed_aggregation.hpp>
#include <amgcl/mpi/relaxation/spai0.hpp>
#include <amgcl/mpi/inner_product.hpp>
#include <amgcl/mpi/hierarchical_inner_product.hpp>
#include <amgcl/mpi/solver/pipelined_cg.hpp>
#include <amgcl/solver/cg.hpp>
#include <iostream>
#include <cstdlib>

int main(int argc, char **argv) {
    namespace mpi = amgcl::mpi;
    namespace be = amgcl::backend;
    typedef be::builtin<double> B;
    typedef mpi::amg<B,mpi::coarsening::smoothed_aggregation<B>,mpi::relaxation::spai0<B>> AMG;
    typedef amgcl::solver::cg<B,mpi::inner_product> CG;
    mpi::init init(&argc,&argv);
    mpi::communicator comm(MPI_COMM_WORLD);
    const ptrdiff_t n = argc > 1 ? std::atoi(argv[1]) : 48;
    if(n<=0) return 5;
    mpi::hierarchical_inner_product locality(comm);
    const int groups=comm.reduce(MPI_SUM,int(locality.local_rank()==0));
    if(!comm.rank) std::cout<<"shared_domains "<<groups<<std::endl;
    if(argc>2 && groups<std::atoi(argv[2])) return 6;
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
    if(locality(b,b)!=double(N)) return 7;
    {
        struct identity {
            void apply(const std::vector<double> &a,std::vector<double> &b) const { b=a; }
        };
        std::vector<ptrdiff_t> p{0,1}, c{comm.rank};
        std::vector<double> v{1};
        ptrdiff_t count=1;
        mpi::distributed_matrix<B> I(comm,std::tie(count,p,c,v));
        I.move_to_backend();
        mpi::solver::pipelined_cg solver;
        mpi::solver::pipelined_cg::workspace scratch;
        for(bool overlap : {true,false}) for(double a : {1.,1e-170,1e155}) {
            solver.overlap=overlap;
            solver.poll=true; solver.replace_every=2;
            std::vector<double> rhs(1,a), sol(1,0);
            auto ans=solver(I,identity(),rhs,sol,scratch);
            if (!(std::get<1>(ans)<=1e-8 && std::abs(sol[0]/a-1)<1e-8)) return 4;
        }
    }
    for(int target : {0,2000}) {
        AMG::params p;
        p.coarse_enough=32;
        p.repart.min_per_proc=1500;
        p.repart.target_rows=target;
        AMG P(comm,std::tie(rows,ptr,col,val),p);
        const auto &A=P.system_matrix();
        CG::params c;
        c.single_reduction=true;
        CG cg(rows,c,B::params(),dot);
        mpi::solver::pipelined_cg pipe;
        mpi::solver::pipelined_cg::workspace scratch;
        for(int round=0;round<4;round++) {
            for(int i=0;i<2;i++) {
                const bool overlap=(i+round)%2;
                std::fill(x.begin(),x.end(),0);
                MPI_Barrier(comm);
                const double start=MPI_Wtime();
                size_t it;
                double err;
                if (overlap) std::tie(it,err)=pipe(A,P,b,x,scratch);
                else std::tie(it,err)=cg(A,P,b,x);
                double ms=comm.reduce(MPI_MAX,(MPI_Wtime()-start)*1000);
                be::residual(b,A,x,r);
                double rel=std::sqrt(dot(r,r)/dot(b,b));
                if (round && !comm.rank)
                    std::cout<<comm.size<<" "<<target<<" "<<overlap<<" "<<it<<" "<<rel<<" "<<ms<<std::endl;
                if (!(rel<=1e-8)) return 1;
            }
        }
        if (std::get<0>(pipe(A,P,b,x)) != 0) return 2;
        std::vector<double> zero(rows);
        if (std::get<0>(pipe(A,P,zero,x)) || dot(x,x)!=0) return 3;
    }
}
