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
    p.short_power = true;
    S quick(A,p);
    comm.check(quick.local->prm.damping == d,
            "short probe failed to preserve the two-row guard");
    if (comm.size > 1) {
        bool rejected = false;
        p.short_power = comm.rank != 0;
        try { S inconsistent(A,p); }
        catch (const std::runtime_error&) { rejected = true; }
        comm.check(rejected, "mismatched short probe accepted");
        p.short_power = true;
        p.damping_iters = 3;
        S capped(A,p);
        comm.check(capped.probe_steps == 3, "probe budget exceeded");
    }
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

// Two identity blocks with a single symmetric interface pair. The
// isolated eigenvalue 1 + weight may take many steps to dominate.
template<class T>
void sparse_interface(mpi::communicator comm, ptrdiff_t width, T weight) {
    using B = amgcl::backend::builtin<T>;
    using S = mpi::relaxation::distributed_spd_ilu0<B>;
    const ptrdiff_t n = comm.rank < 2 ? width : 0;
    std::vector<ptrdiff_t> ptr{0}, col;
    std::vector<T> val;
    for (ptrdiff_t i = 0; i < n; ++i) {
        if (!i && comm.rank) {col.push_back(0);val.push_back(-weight);}
        col.push_back(i+comm.rank*n);val.push_back(1);
        if (!i && !comm.rank) {col.push_back(n);val.push_back(-weight);}
        ptr.push_back(col.size());
    }
    mpi::distributed_matrix<B> A(comm, std::tie(n,ptr,col,val));
    auto p = S::defaults();
    p.damping = weight > T(0.9) ? T(0.85) : T(0.7);
    S ref(A,p);
    p.short_power = true;
    S quick(A,p);
    if (weight > T(0.9)) {
        comm.check(ref.multiplier < 1 && std::abs(quick.estimate - ref.estimate) < 1e-11 &&
                quick.probe_steps == ref.probe_steps, "missed a late interface mode");
    } else {
        comm.check(quick.probe_steps == 5 && ref.probe_steps > 5 &&
                quick.multiplier == 1 && ref.multiplier == 1,
                "weak mode was not shortened safely");
    }
    if (!comm.rank) std::cout << "late " << width << " " << weight << " "
        << ref.estimate << " " << quick.estimate << " " << ref.probe_steps
        << " " << quick.probe_steps << " " << ref.multiplier << " "
        << quick.multiplier << std::endl;
}

// The first rank drops a fill edge between two leaves. Its antisymmetric
// leaf mode has eigenvalue 1/(1-w*w) after local preconditioning.
template<class T>
void interface_margin(mpi::communicator comm, bool connected) {
    using B = amgcl::backend::builtin<T>;
    using S = mpi::relaxation::adaptive_spd_ilu0<B>;
    using Base = mpi::relaxation::spd_ilu0<B>;
    const T w = T(0.65);
    const ptrdiff_t n = !comm.rank ? 3 : comm.rank == 1 ? 1 : 0;
    const bool edge = connected && comm.size > 1;
    std::vector<ptrdiff_t> ptr{0}, col;
    std::vector<T> val;
    if (!comm.rank) {
        ptr = {0,3,5,7};
        col = {0,1,2, 0,1, 0,2};
        val = {1,w,w, w,1, w,1};
        if (edge) { col.push_back(3); val.push_back(T(-0.1)); ++ptr.back(); }
    } else if (comm.rank == 1) {
        if (edge) { col.push_back(2); val.push_back(T(-0.1)); }
        col.push_back(3);
        val.push_back(1);
        ptr.push_back(col.size());
    }
    mpi::distributed_matrix<B> A(comm, std::tie(n,ptr,col,val));
    auto p = S::defaults();
    Base ref(A,p);
    S test(A,p);
    const T d = ref.local->prm.damping;
    comm.check(comm.rank || (d > T(0.8) && d < T(1)), "expected a marginal mode");
    comm.check(std::abs(test.local->prm.damping - d * (edge ? T(0.8) : T(1))) < 1e-6,
            "wrong collective interface damping");
    p.damping = T(0.82);
    S capped(A,p);
    comm.check(capped.local->prm.damping == p.damping, "cap alone triggered damping");
    p.damping = 1;
    p.adaptive_damping = false;
    S fixed(A,p);
    Base control(A,p);
    comm.check(fixed.local->prm.damping == control.local->prm.damping,
            "nonadaptive damping changed");
    if (connected) {
        if (!comm.rank) p.damping_iters = -1;
        bool failed = false;
        try { S invalid(A,p); }
        catch (const std::runtime_error&) { failed = true; }
        comm.check(failed, "a local setup error did not propagate");
    }
}

int main(int argc, char **argv) {
    mpi::init init(&argc,&argv);
    mpi::communicator comm(MPI_COMM_WORLD);
    if (comm.size > 1) {
        sparse_interface<double>(comm,1,0.1);
        sparse_interface<float>(comm,1,0.1f);
        for (int n : {64,128,256,512,1024,2048,4096,8192})
            sparse_interface<double>(comm,n,0.99);
    }
    for (bool connected : {false, true}) {
        interface_margin<float>(comm, connected);
        interface_margin<double>(comm, connected);
    }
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
