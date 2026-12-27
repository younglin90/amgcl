#include <amgcl/backend/builtin.hpp>
#include <amgcl/adapter/crs_tuple.hpp>
#include <amgcl/mpi/relaxation/ilu0.hpp>

int main(int argc, char **argv) {
    namespace mpi = amgcl::mpi;
    using B = amgcl::backend::builtin<double>;
    using S = mpi::relaxation::spd_ilu0<B>;
    mpi::init init(&argc, &argv);
    mpi::communicator comm(MPI_COMM_WORLD);

    // Signed cycle with eigenvalues 1 +/- sqrt(2)*a. The last incomplete
    // pivot approaches zero as a approaches 1/sqrt(3) from below.
    ptrdiff_t n = 4;
    std::vector<ptrdiff_t> ptr{0,3,6,9,12}, col{0,1,3, 0,1,2, 1,2,3, 0,2,3};
    for (auto &j : col) j += n * comm.rank;
    double a = comm.rank ? 0.1 : 0.576;
    std::vector<double> val{1,a,-a, a,1,a, a,1,a, -a,a,1};
    mpi::distributed_matrix<B> A(comm, std::tie(n,ptr,col,val));
    auto p = S::defaults();
    p.short_power = true;
    if (comm.size > 1) {
        // One row per rank forces a cut above the interface threshold.
        ptrdiff_t rows = 1;
        std::vector<ptrdiff_t> offsets{0}, columns;
        std::vector<double> entries;
        for (int j=0; j<comm.size; ++j) {
            columns.push_back(j);
            entries.push_back(j==comm.rank ? comm.size+1. : -1.);
        }
        offsets.push_back(comm.size);
        mpi::distributed_matrix<B> cut(comm, std::tie(rows,offsets,columns,entries));
        auto tuned = S::defaults();
        tuned.damping = .5;
        using Tuned = mpi::relaxation::scaled_spd_ilu0<B,82>;
        S baseline(cut,tuned);
        Tuned adjusted(cut,tuned);
        tuned.adaptive_damping = false;
        Tuned fixed_cut(cut,tuned);
        const bool valid = std::abs(baseline.local->prm.damping-.4)<1e-14 &&
            std::abs(adjusted.local->prm.damping-.41)<1e-14 &&
            fixed_cut.local->prm.damping==.5;
        if (!comm.reduce(MPI_MIN,int(valid))) return 2;
    }
    S::Local original(*A.local(), p, B::params());
    S smoother(A, p);
    double before = original.prm.damping, after = smoother.local->prm.damping;
    bool ok = comm.rank ? before == after :
        (before < 0.5 && (comm.size == 1 ? after == before : after > before));
    p.adaptive_damping = false;
    S fixed(A, p);
    S::Local control(*A.local(), p, B::params());
    return !comm.reduce(MPI_MIN, int(ok && fixed.local->prm.damping == control.prm.damping));
}
