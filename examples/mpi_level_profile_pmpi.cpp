// Optional C MPI interception for AMGCL_MPI_LEVEL_PROFILE builds.
// Link into the executable once. No extra messages or synchronizations.
#include <amgcl/mpi/level_profile.hpp>

namespace {
using profile = amgcl::mpi::level_profile;

template<class F>
int measure(double profile::phase::*seconds, std::size_t profile::phase::*calls, F f) {
    auto p = profile::current();
    if (!p) return f();
    double begin = MPI_Wtime();
    int status = f();
    p->*seconds += MPI_Wtime() - begin;
    ++(p->*calls);
    return status;
}
}

extern "C" {
int MPI_Waitall(int n, MPI_Request *q, MPI_Status *s) {
    return measure(&profile::phase::wait, &profile::phase::waits,
            [&]{ return PMPI_Waitall(n, q, s); });
}
int MPI_Wait(MPI_Request *q, MPI_Status *s) {
    return measure(&profile::phase::wait, &profile::phase::waits,
            [&]{ return PMPI_Wait(q, s); });
}
int MPI_Startall(int n, MPI_Request *q) {
    return measure(&profile::phase::start, &profile::phase::starts,
            [&]{ return PMPI_Startall(n, q); });
}
int MPI_Allreduce(const void *a, void *b, int n, MPI_Datatype t, MPI_Op op, MPI_Comm c) {
    return measure(&profile::phase::collective, &profile::phase::collectives,
            [&]{ return PMPI_Allreduce(a, b, n, t, op, c); });
}
int MPI_Gatherv(const void *a, int n, MPI_Datatype t, void *b,
        const int *counts, const int *offsets, MPI_Datatype u, int root, MPI_Comm c) {
    return measure(&profile::phase::collective, &profile::phase::collectives,
            [&]{ return PMPI_Gatherv(a, n, t, b, counts, offsets, u, root, c); });
}
int MPI_Scatterv(const void *a, const int *counts, const int *offsets,
        MPI_Datatype t, void *b, int n, MPI_Datatype u, int root, MPI_Comm c) {
    return measure(&profile::phase::collective, &profile::phase::collectives,
            [&]{ return PMPI_Scatterv(a, counts, offsets, t, b, n, u, root, c); });
}
}
