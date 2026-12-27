#include <amgcl/backend/builtin.hpp>
#include <amgcl/adapter/crs_tuple.hpp>
#include <amgcl/mpi/relaxation/distributed_spd_ilu0.hpp>
#include <amgcl/mpi/amg.hpp>
#include <amgcl/mpi/coarsening/smoothed_aggregation.hpp>
#include <amgcl/mpi/inner_product.hpp>
#include <amgcl/solver/cg.hpp>
#include <iostream>

namespace mpi = amgcl::mpi;

// One row per active rank, with idle ranks beyond the second. The two
// partitions have identical structure but very different edge strengths.
template<class T>
void probe(mpi::communicator comm, T w) {
    using B = amgcl::backend::builtin<T>;
    using S = mpi::relaxation::distributed_spd_ilu0<B>;
    ptrdiff_t n = comm.rank < 2;
    std::vector<ptrdiff_t> ptr{0}, col;
    std::vector<T> val;
    if (n) {
        col.push_back(0);
        val.push_back(comm.rank ? -w : T(1));
        if (comm.size > 1) {
            col.push_back(1);
            val.push_back(comm.rank ? T(1) : -w);
        }
        ptr.push_back(col.size());
    }
    mpi::distributed_matrix<B> A(comm, std::tie(n,ptr,col,val));
    S smooth(A);
    const T d = smooth.local->prm.damping;
    const bool high = comm.size > 1 && w > 0.9;
    comm.check(high ? std::abs(d * (1 + w) - 1.5) < 1e-4 : d == 1,
            "probe did not distinguish interface strengths");
    comm.check((comm.size == 1 ? !smooth.probe_steps :
                smooth.probe_steps >= 5 && smooth.probe_steps <= 12),
            "wrong distributed probe count");

    auto p = S::defaults();
    p.adaptive_damping = false;
    S fixed(A,p);
    comm.check(fixed.probe_steps == 0 && fixed.local->prm.damping == 1,
            "fixed mode ignored");
    if (comm.size > 1) {
        bool rejected = false;
        p.adaptive_damping = comm.rank != 0;
        try { S inconsistent(A,p); }
        catch (const std::runtime_error&) { rejected = true; }
        comm.check(rejected, "mismatched adaptive mode accepted");
    }

    bool fixed_after_setup = true;
    if (n) {
        typename B::vector b(1), x(1), tmp(1);
        b[0] = 3;
        smooth.apply_pre_zero(*A.local(), b, x, tmp);
        const T first = x[0];
        smooth.apply_pre_zero(*A.local(), b, x, tmp);
        fixed_after_setup = first == x[0] && d == smooth.local->prm.damping;
    }
    comm.check(fixed_after_setup, "smoother changed after setup");
    if (!comm.rank)
        std::cout << "bytes=" << sizeof(T) << " w=" << w << " rho=" << smooth.estimate
                  << " d=" << d << " steps=" << smooth.probe_steps << std::endl;
}

int main(int argc, char **argv) {
    mpi::init init(&argc,&argv);
    mpi::communicator comm(MPI_COMM_WORLD);
    probe<float>(comm, 0.01f);
    probe<float>(comm, 0.99f);
    probe<double>(comm, 0.01);
    probe<double>(comm, 0.99);

    using B = amgcl::backend::builtin<double>;
    using AMG = mpi::amg<B,mpi::coarsening::smoothed_aggregation<B>,
        mpi::relaxation::distributed_spd_ilu0<B>>;
    using CG = amgcl::solver::cg<B,mpi::inner_product>;
    ptrdiff_t N = 192, n = N / comm.size;
    ptrdiff_t beg = n * comm.rank;
    if (comm.rank == comm.size-1) n = N - beg;
    std::vector<ptrdiff_t> p{0}, c;
    std::vector<double> v, b(n,1), x(n), r(n);
    for (ptrdiff_t i = beg; i < beg+n; ++i) {
        if (i) { c.push_back(i-1); v.push_back(-1); }
        c.push_back(i); v.push_back(2);
        if (i+1 < N) { c.push_back(i+1); v.push_back(-1); }
        p.push_back(c.size());
    }
    AMG::params cfg;
    cfg.coarse_enough = 16;
    AMG P(comm, std::tie(n,p,c,v), cfg);
    mpi::inner_product dot(comm);
    CG solver(n, CG::params(), B::params(), dot);
    auto result = solver(P.system_matrix(), P, b, x);
    amgcl::backend::residual(b, P.system_matrix(), x, r);
    const double rel = std::sqrt(dot(r,r)/dot(b,b));
    if (!comm.rank) std::cout << "steps=" << std::get<0>(result) << " rel=" << rel << std::endl;
    return !(rel <= 1e-8);
}
