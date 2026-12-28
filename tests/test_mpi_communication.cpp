#include <amgcl/backend/builtin.hpp>
#include <amgcl/adapter/crs_tuple.hpp>
#include <amgcl/mpi/partition/communication.hpp>
#include <amgcl/mpi/amg.hpp>
#include <amgcl/mpi/coarsening/smoothed_aggregation.hpp>
#include <amgcl/mpi/relaxation/spai0.hpp>
#include <amgcl/mpi/inner_product.hpp>
#include <amgcl/solver/cg.hpp>
#include <cmath>
#include <iostream>

namespace mpi = amgcl::mpi;
namespace be = amgcl::backend;
using B = be::builtin<double>;
using Policy = mpi::partition::communication<B>;
using Matrix = mpi::distributed_matrix<B>;
using AMG = mpi::amg<B,mpi::coarsening::smoothed_aggregation<B>,
      mpi::relaxation::spai0<B>,mpi::direct::skyline_lu<double>,Policy>;
using CG = amgcl::solver::cg<B,mpi::inner_product>;

static void check_path(mpi::communicator comm, int active, bool interleaved, bool split) {
    const ptrdiff_t width=12, n=comm.rank<active ? width : 0, N=width*active;
    auto id=[&](ptrdiff_t i) {return interleaved ? i%active*width+i/active : i;};
    std::vector<ptrdiff_t> ptr{0}, col;
    std::vector<double> val, x(n);
    for (ptrdiff_t i=0; i<n; ++i) {
        ptrdiff_t j=interleaved ? i*active+comm.rank : comm.rank*width+i;
        auto add=[&](ptrdiff_t k,double a){ col.push_back(id(k)); val.push_back(a); };
        if (j && !(split && j==N/2)) add(j-1,-1);
        add(j,4);
        if (j+1<N && !(split && j+1==N/2)) add(j+1,-1);
        ptr.push_back(col.size());
        x[i]=.25+j;
    }
    Matrix A(comm,std::tie(n,ptr,col,val));
    Policy::params p;
    p.max_rounds=2;
    comm.check(!Policy(p).select(A),"search budget was ignored");
    p.max_rounds=N;
    Policy select(p);
    auto plan=select.select(A);
    auto sparse=p;
    sparse.sparse_frontier=true;
    auto compact=Policy(sparse).select(A);
    comm.check(bool(plan)==bool(compact),"sparse BFS acceptance differs");
    if (plan) {
        comm.check(plan.after.cut==compact.after.cut && plan.after.halo==compact.after.halo
                && plan.moved==compact.moved,"sparse BFS metrics differ");
        for(bool local : {true,false}) {
            auto a=local ? plan.I->local() : plan.I->remote();
            auto b=local ? compact.I->local() : compact.I->remote();
            comm.check(a->nnz==b->nnz && std::equal(a->ptr,a->ptr+n+1,b->ptr)
                    && (!a->nnz || std::equal(a->col,a->col+a->nnz,b->col)),
                    "sparse BFS permutation differs");
        }
    }
    comm.check(bool(plan)==(interleaved && active>1),"unexpected BFS decision");
    if (!plan) return;

    // The intermediate two-factor product has its own communication
    // pattern. Omitting it must preserve row order and all coefficients.
    auto ref = mpi::product(*plan.J, *mpi::product(A, *plan.I));
    for (bool local : {true,false}) {
        auto a=local ? ref->local() : ref->remote();
        auto b=local ? plan.reordered->local() : plan.reordered->remote();
        comm.check(a->nnz==b->nnz && std::equal(a->ptr,a->ptr+n+1,b->ptr)
                && (!a->nnz || (std::equal(a->col,a->col+a->nnz,b->col)
                    && std::equal(a->val,a->val+a->nnz,b->val))),
                "reordered matrix differs from two-product reference");
    }
    const auto cut=2*(active-1-(split && active%2==0));
    comm.check(plan.after.cut==cut && plan.after.halo==cut &&
            plan.before.cut>plan.after.cut && plan.moved>0,"unexpected communication counts");
    p.migration_cost=1000;
    comm.check(!Policy(p).evaluate(A,plan.I),"expensive migration not rejected");

    // The guarded policy also implements the coarse-level AMG interface.
    auto keep=select(A,2);
    comm.check(keep->remote()->nnz==0,"grouped nullspace columns were moved");

    std::vector<double> b(n), f(n), y(n), original(n), r(n);
    A.move_to_backend();
    plan.I->move_to_backend();
    plan.J->move_to_backend();
    be::spmv(1.,A,x,0.,b);
    be::spmv(1.,*plan.J,b,0.,f);
    AMG::params q;
    q.coarse_enough=8;
    AMG P(comm,plan.reordered,q);
    mpi::inner_product dot(comm);
    CG solve(n,CG::params(),B::params(),dot);
    auto result=solve(P.system_matrix(),P,f,y);
    be::spmv(1.,*plan.I,y,0.,original);
    be::residual(b,A,original,r);
    double rel=std::sqrt(dot(r,r)/dot(b,b));
    comm.check(rel<=1e-8,"original system residual failed");
    if (!comm.rank) std::cout << active << " " << plan.before.cut << " " << plan.after.cut
        << " " << plan.before.halo << " " << plan.after.halo << " " << std::get<0>(result)
        << " " << rel << std::endl;
}

// A diagonal congruence raises the row bound on rank zero only. All
// ranks, including those with no rows, must make the same selection.
static void check_transfer(mpi::communicator comm,int active,bool interleaved,bool scaled,
        bool uniform=false) {
    using SA=mpi::coarsening::smoothed_aggregation<B>;
    const ptrdiff_t width=12,n=comm.rank<active ? width : 0,N=width*active;
    auto id=[&](ptrdiff_t i){return interleaved ? i%active*width+i/active : i;};
    auto weight=[&](ptrdiff_t i){return scaled && (uniform ? i%(active+1)==0 : i==0) ? .01 : 1.;};
    std::vector<ptrdiff_t> ptr{0},col;
    std::vector<double> val;
    for (ptrdiff_t i=0;i<n;++i) {
        const ptrdiff_t j=interleaved ? i*active+comm.rank : comm.rank*width+i;
        auto add=[&](ptrdiff_t k,double v) {
            col.push_back(id(k));
            val.push_back(v*weight(j)*weight(k));
        };
        if(j) add(j-1,-1);
        add(j,4);
        if(j+1<N) add(j+1,-1);
        ptr.push_back(col.size());
    }
    Matrix A(comm,std::tie(n,ptr,col,val));
    SA::params p;
    p.estimate_spectral_radius=true;
    p.pressure_interpolation=true;
    SA policy(p);
    policy.transfer_operators(A);
    const bool change=interleaved && scaled && active>1 && !uniform;
    comm.check(policy.prm.relax==(change ? 1.4 : 1.) && !policy.prm.pressure_interpolation,
            "inconsistent pressure interpolation");
    if(change) {
        p.relax=.9;
        SA fixed(p);
        fixed.transfer_operators(A);
        comm.check(fixed.prm.relax==.9,"explicit relaxation changed");
    }
}

int main(int argc, char **argv) {
    mpi::init env(&argc,&argv);
    mpi::communicator comm(MPI_COMM_WORLD);
    check_transfer(comm,comm.size,false,true);
    check_transfer(comm,comm.size,true,false);
    check_transfer(comm,comm.size,true,true);
    // Uniformly large bounds, including an empty rank, need no adjustment.
    if(comm.size<=9) {
        check_transfer(comm,comm.size,true,true,true);
        if(comm.size>2) check_transfer(comm,comm.size-1,true,true,true);
    }
    if(comm.size>2) check_transfer(comm,comm.size-1,true,true);
    check_path(comm,comm.size,false,false);
    check_path(comm,comm.size,true,false);
    check_path(comm,comm.size,true,true);
    if (comm.size>2) check_path(comm,comm.size-1,true,false);
}
