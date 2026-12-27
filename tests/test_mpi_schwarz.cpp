#include <amgcl/backend/builtin.hpp>
#include <amgcl/adapter/crs_tuple.hpp>
#include <amgcl/mpi/schwarz.hpp>
#include <amgcl/mpi/inner_product.hpp>
#include <amgcl/solver/bicgstab.hpp>
#include <iostream>

namespace mpi = amgcl::mpi;
namespace be = amgcl::backend;
using B = be::builtin<double>;
using Schwarz = mpi::schwarz<B>;
using Vec = std::vector<double>;

// The tridiagonal principal submatrix has an exact ILU(0) factorization.
// Compute the reference independently with a Thomas solve per subdomain.
static void accumulate(ptrdiff_t lo, ptrdiff_t hi, ptrdiff_t beg, ptrdiff_t end,
        bool restricted, Vec &ref) {
    const ptrdiff_t n=hi-lo;
    Vec f(n), d(n,3.);
    for (ptrdiff_t i=0;i<n;++i) {
        f[i]=1.+.01*(lo+i);
        if (i) {
            d[i]-=.05/d[i-1];
            f[i]+=.05*f[i-1]/d[i-1];
        }
    }
    for (ptrdiff_t i=n;i-->0;) {
        f[i]=(f[i]+(i+1<n ? f[i+1] : 0))/d[i];
        if (!restricted || (lo+i>=beg && lo+i<end)) ref[lo+i]+=f[i];
    }
}

int main(int argc,char **argv) {
    mpi::init init(&argc,&argv);
    mpi::communicator comm(MPI_COMM_WORLD);
    mpi::inner_product dot(comm);
    using Solver = amgcl::solver::bicgstab<B,mpi::inner_product>;
    const ptrdiff_t n=12, beg=n*comm.rank, end=beg+n, N=n*comm.size;
    std::vector<ptrdiff_t> ptr{0}, col;
    Vec val, f(n), x(n), r(n);
    for (ptrdiff_t i=beg;i<end;++i) {
        if (i) { col.push_back(i-1); val.push_back(-.05); }
        col.push_back(i); val.push_back(3);
        if (i+1<N) { col.push_back(i+1); val.push_back(-1); }
        ptr.push_back(col.size());
        f[i-beg]=1.+.01*i;
    }
    int errors=0;
    for (int mode : {0,1,2}) for (bool restricted : {true,false}) {
        Schwarz::params p;
        p.overlap = mode!=0;
        p.strength = mode==2 ? .5 : 0;
        p.restricted = restricted;
#ifndef AMGCL_NO_BOOST
        boost::property_tree::ptree pt;
        p.get(pt);
        Schwarz::params copy(pt);
        if (p.strength!=copy.strength || p.restricted!=copy.restricted ||
                p.overlap!=copy.overlap) ++errors;
#endif
        MPI_Barrier(comm);
        const double start=MPI_Wtime();
        Schwarz P(comm,std::tie(n,ptr,col,val),p);
        const double setup=MPI_Wtime()-start;
        size_t ghosts=(mode==1 && beg>0) + (mode!=0 && end<N);
        if (ghosts!=P.ghost_rows()) ++errors;
        Vec ref(N);
        for (int j=0;j<comm.size;++j) {
            const ptrdiff_t a=n*j, b=a+n;
            accumulate(a-(mode==1 && a>0), b+(mode!=0 && b<N), a,b,restricted,ref);
        }
        x=f;
        P.apply(x,x);
        for (ptrdiff_t i=0;i<n;++i)
            if (!(std::abs(x[i]-ref[i+beg])<1e-12)) ++errors;
        be::clear(x);
        MPI_Barrier(comm);
        const double solve_start=MPI_Wtime();
        Solver solver(n,Solver::params(),B::params(),dot);
        auto result=solver(P.system_matrix(),P,f,x);
        const double elapsed=comm.reduce(MPI_MAX,setup+(MPI_Wtime()-solve_start));
        be::residual(f,P.system_matrix(),x,r);
        const double rel=std::sqrt(dot(r,r)/dot(f,f));
        if (!(rel<=1e-8)) ++errors;
        if (!comm.rank) std::cout<<comm.size<<" "<<mode<<" "<<restricted<<" "
            <<std::get<0>(result)<<" "<<rel<<" "<<elapsed<<std::endl;
    }
    // The zero-width owners still take part in setup and application.
    ptrdiff_t count=comm.rank ? 0 : 1;
    ptr.assign(count+1,0); if (count) ptr[1]=1;
    col.assign(count,0); val.assign(count,2.);
    Schwarz P(comm,std::tie(count,ptr,col,val));
    x.assign(count,1.);
    P.apply(x,x);
    if (count && x[0]!=.5) ++errors;
    return comm.reduce(MPI_SUM,errors) ? 1 : 0;
}
