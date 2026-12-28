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
#include <limits>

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
    {
        // One nonzero guess changes a neighbor's residual too. Every rank
        // must make the same decision about the initial halo exchange.
        struct identity {
            void apply(const std::vector<double> &a,std::vector<double> &b) const { b=a; }
        };
        ptrdiff_t count=1;
        std::vector<ptrdiff_t> p{0}, c;
        std::vector<double> v;
        if (comm.rank) { c.push_back(comm.rank-1); v.push_back(-1); }
        c.push_back(comm.rank); v.push_back(4);
        if (comm.rank+1<comm.size) { c.push_back(comm.rank+1); v.push_back(-1); }
        p.push_back(c.size());
        mpi::distributed_matrix<B> A(comm,std::tie(count,p,c,v));
        A.move_to_backend();
        mpi::solver::pipelined_cg solver;
        mpi::solver::pipelined_cg::workspace work;
        std::vector<double> rhs(1,1), sol(1,0), residual(1);
        sol[0] = comm.rank ? 0 : 1;
        solver.maxiter=0;
        auto initial=solver(A,identity(),rhs,sol,work);
        be::residual(rhs,A,sol,residual);
        const double rel=std::sqrt(dot(residual,residual)/dot(rhs,rhs));
        comm.check(!std::get<0>(initial) && std::abs(std::get<1>(initial)-rel)<1e-13,
                "incorrect initial residual");
        solver.maxiter=100;
        for (bool overlap : {false,true}) for (unsigned period : {0u,1u,3u}) {
            solver.overlap=overlap;
            solver.replace_every=period;
            sol[0] = comm.rank ? 0 : 1;
            auto ans=solver(A,identity(),rhs,sol,work);
            be::residual(rhs,A,sol,residual);
            const double error=std::sqrt(dot(residual,residual)/dot(rhs,rhs));
            comm.check(error<=solver.tol && std::abs(error-std::get<1>(ans))<1e-13,
                    "incorrect replacement residual");
        }
        for(int error=0;error<3;++error) {
            std::vector<double> bad=rhs;
            if (!comm.rank) {
                if (error==0) bad.clear();
                if (error==1) bad[0]=std::numeric_limits<double>::infinity();
                if (error==2) bad[0]=std::numeric_limits<double>::quiet_NaN();
            }
            bool rejected=false;
            try { solver(A,identity(),bad,sol,work); }
            catch (const std::runtime_error&) { rejected=true; }
            comm.check(rejected,"invalid input not rejected collectively");
        }
    }
    {
        // The first step leaves a relative residual of about 4e-8.
        // The next step solves this two-eigenvalue system. Avoid applying
        // the preconditioner a fourth time just to discard its output.
        struct counted_identity {
            mutable int calls=0;
            void apply(const std::vector<double> &a,std::vector<double> &b) const {
                ++calls;
                b=a;
            }
        };
        ptrdiff_t count=2;
        std::vector<ptrdiff_t> p{0,1,2}, c{2*comm.rank,2*comm.rank+1};
        std::vector<double> v{1-4e-8,1+4e-8},rhs(2,1);
        mpi::distributed_matrix<B> A(comm,std::tie(count,p,c,v));
        A.move_to_backend();
        for(bool overlap : {true,false}) {
            mpi::solver::pipelined_cg solver;
            solver.overlap=overlap;
            solver.poll=true;
            counted_identity P;
            std::vector<double> sol(2);
            auto ans=solver(A,P,rhs,sol);
            comm.check(std::get<0>(ans)==2 && std::get<1>(ans)<=solver.tol && P.calls==3,
                    "unexpected speculative preconditioner application");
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
