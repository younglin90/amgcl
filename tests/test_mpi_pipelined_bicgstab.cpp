#include <amgcl/mpi/dummy.hpp>
#include <limits>
#include <amgcl/backend/builtin.hpp>
#include <amgcl/adapter/crs_tuple.hpp>
#include <amgcl/mpi/inner_product.hpp>
#include <amgcl/mpi/solver/pipelined_cg.hpp>
#include <amgcl/mpi/solver/pipelined_bicgstab.hpp>
#include <amgcl/solver/bicgstab.hpp>
#include <iostream>
#include <cmath>

namespace mpi = amgcl::mpi;
namespace be = amgcl::backend;
using vector = std::vector<double>;
using B = be::builtin<double>;
using Pipe = mpi::solver::pipelined_bicgstab;

static int blocking, async_calls;
extern "C" int MPI_Allreduce(const void *a, void *b, int n, MPI_Datatype t, MPI_Op op, MPI_Comm c) {
    ++blocking;
    return PMPI_Allreduce(a,b,n,t,op,c);
}
extern "C" int MPI_Iallreduce(const void *a, void *b, int n, MPI_Datatype t, MPI_Op op,
        MPI_Comm c, MPI_Request *q) {
    ++async_calls;
    return PMPI_Iallreduce(a,b,n,t,op,c,q);
}

struct diagonal {
    vector d;
    template<class X, class Y>
    void apply(const X &x, Y &y) const {
        for (size_t i=0;i<d.size();++i) y[i]=x[i]/d[i];
    }
};

int main(int argc,char **argv) {
    mpi::init init(&argc,&argv);
    mpi::communicator comm(MPI_COMM_WORLD);
    mpi::inner_product dot(comm);
    int errors = 0;
    ptrdiff_t n=48, begin=comm.rank*n;
    vector b(n), x(n), r(n), val;
    diagonal P;
    std::vector<ptrdiff_t> ptr{0},col;
    for (ptrdiff_t i=begin;i<begin+n;++i) {
        auto add=[&](ptrdiff_t j,double a) {
            col.push_back(j); val.push_back(a);
            b[i-begin]+=a*(1+std::sin(.075*j));
        };
        if (i) add(i-1,-3);
        P.d.push_back(6+i%5);
        add(i,P.d.back());
        if (i+1<n*comm.size) add(i+1,-1);
        ptr.push_back(col.size());
    }
    mpi::distributed_matrix<B> A(comm,std::tie(n,ptr,col,val));
    A.move_to_backend();
    Pipe pipe;
    Pipe::workspace work;
    for (int mode=0;mode<4;++mode) {
        std::fill(x.begin(),x.end(),.125);
        pipe.overlap=mode>=2;
        pipe.poll=mode==3;
        pipe.replace_every=mode==3 ? 4 : 0;
        blocking=async_calls=0;
        MPI_Barrier(comm);
        const double start=MPI_Wtime();
        size_t it;
        double reported;
        if (!mode) {
            amgcl::solver::bicgstab<B,mpi::inner_product> reference(n,{},B::params(),dot);
            std::tie(it,reported)=reference(A,P,b,x);
        } else {
            std::tie(it,reported)=pipe(A,P,b,x,work);
        }
        const int sync_count=blocking, async_count=async_calls;
        const double seconds=comm.reduce(MPI_MAX,MPI_Wtime()-start);
        be::residual(b,A,x,r);
        const double true_rel=std::sqrt(dot(r,r)/dot(b,b));
        if (!(true_rel<=pipe.tol && reported<=pipe.tol && it>0)) ++errors;
        if (mode && std::abs(true_rel-reported)>1e-14) ++errors;
        if (pipe.overlap ? async_count<int(2*it) : async_count!=0) ++errors;
        if (!comm.rank) std::cout<<mode<<" "<<it<<" "<<true_rel<<" "<<sync_count
            <<" "<<async_count<<" "<<seconds<<std::endl;
        if (std::get<0>(pipe(A,P,b,x,work))!=0) ++errors;
    }
    pipe.maxiter=1;
    be::clear(x);
    auto capped=pipe(A,P,b,x,work);
    be::residual(b,A,x,r);
    if (std::get<0>(capped)!=1 || std::abs(std::get<1>(capped)-
                std::sqrt(dot(r,r)/dot(b,b)))>1e-14) ++errors;
    if (std::get<0>(pipe(A,P,vector(n),x,work)) || dot(x,x)!=0) ++errors;

    // Verify the exact identity specialization, including a nonzero guess
    // on just one rank, and reuse the same workspace with a real inverse.
    mpi::dummy<B> unit(comm,std::tie(n,ptr,col,val));
    Pipe::workspace shared;
    pipe.maxiter=300;
    for (unsigned period : {0u, 1u, 4u}) {
        pipe.replace_every=period;
        pipe.overlap=period!=1;
        be::clear(x);
        if (period && !comm.rank) x.back()=0.25;
        auto ans=pipe(A,unit,b,x,shared);
        be::residual(b,A,x,r);
        const double rel=std::sqrt(dot(r,r)/dot(b,b));
        comm.check(rel<=pipe.tol && std::abs(rel-std::get<1>(ans))<1e-14,
                "incorrect identity preconditioner residual");
        comm.check(shared.s.empty() && shared.t.empty() && shared.mr.empty() &&
                shared.mv.empty() && shared.mt.empty(), "redundant identity buffers");
    }
    for (bool identity : {false,true}) {
        be::clear(x);
        auto ans=identity ? pipe(A,unit,b,x,shared) : pipe(A,P,b,x,shared);
        be::residual(b,A,x,r);
        const double rel=std::sqrt(dot(r,r)/dot(b,b));
        comm.check(rel<=pipe.tol && std::abs(rel-std::get<1>(ans))<1e-14,
                "workspace reuse changed convergence");
    }
    for (int kind : {0,1,2}) {
        vector bad=b;
        if (!comm.rank) {
            if (!kind) bad.clear();
            else bad.front()=kind==1 ? std::numeric_limits<double>::infinity()
                                    : std::numeric_limits<double>::quiet_NaN();
        }
        bool rejected=false;
        try { pipe(A,unit,bad,x,shared); }
        catch (const std::runtime_error&) { rejected=true; }
        comm.check(rejected,"invalid input on one rank accepted");
    }
    pipe.maxiter=1;

    // Empty domains and extreme RHS scaling. With a diagonal system the
    // first stage reaches the solution, so omega must never divide by zero.
    n=comm.rank ? 0 : 1;
    ptr.assign(n+1,0); if (n) ptr[1]=1;
    col.assign(n,0); val.assign(n,2.);
    mpi::distributed_matrix<B> I(comm,std::tie(n,ptr,col,val));
    I.move_to_backend();
    P.d=val;
    mpi::solver::pipelined_cg cg;
    for (double a : {1.,1e-165,1e160}) {
        b.assign(n,a);
        for (bool use_cg : {false,true}) {
            x.assign(n,0.);
            blocking=async_calls=0;
            auto ans=use_cg ? cg(I,P,b,x) : pipe(I,P,b,x,work);
            if (std::get<0>(ans)!=1 || !(std::get<1>(ans)<=1e-8) ||
                    (n && std::abs(x.front()/a-.5)>1e-12)) ++errors;
            if (!use_cg && a==1) {
                const int expected=comm.size==1 ? 0 : 3;
                if (blocking!=expected || async_calls!=2) ++errors;
            }
            if (use_cg && a==1) {
                // One fused setup reduction plus the initial and final
                // norms. A singleton keeps all of these operations local.
                const int expected=comm.size==1 ? 0 : 3;
                if (blocking!=expected || async_calls!=(comm.size==1 ? 0 : 2)) {
                    std::cerr<<"CG reductions rank "<<comm.rank<<" blocking "<<blocking
                             <<" nonblocking "<<async_calls<<std::endl;
                    ++errors;
                }
            }
        }
    }
    return comm.reduce(MPI_SUM,errors) ? 1 : 0;
}
