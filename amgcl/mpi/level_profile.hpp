#ifndef AMGCL_MPI_LEVEL_PROFILE_HPP
#define AMGCL_MPI_LEVEL_PROFILE_HPP

#include <mpi.h>
#include <cstddef>
#include <ostream>
#include <vector>

namespace amgcl { namespace mpi {

/// Rank-local host times in seconds. Wait, collective and start are subsets
/// of the phase wall time when the optional PMPI adapter is linked.
struct level_profile {
    struct phase {
        std::size_t calls = 0;
        double wall = 0;
        double wait = 0;
        double collective = 0;
        double start = 0;
        std::size_t waits = 0;
        std::size_t collectives = 0;
        std::size_t starts = 0;
    };

    phase setup, coarsen, rebuild, pre, residual, restriction, prolongation, post, direct;
    std::ptrdiff_t local_rows = 0, global_rows = 0, global_nnz = 0;
    int active_ranks = 0;

    // Used by the optional profiling interface. Each thread attributes
    // MPI calls only to the innermost instrumented phase.
    static phase*& current() {
        static thread_local phase *p = nullptr;
        return p;
    }

    struct scope {
        phase &target;
        phase *previous;
        double begin;

        explicit scope(phase &p) : target(p), previous(current()), begin(MPI_Wtime()) {
            current() = &target;
        }

        ~scope() {
            current() = previous;
            target.wall += MPI_Wtime() - begin;
            ++target.calls;
        }

        scope(const scope&) = delete;
        scope& operator=(const scope&) = delete;
    };
};

/// Export one rank after the solve. Use one stream per rank to avoid interleaving.
inline void write_level_profile(std::ostream &out, int rank,
        const std::vector<level_profile> &levels) {
    out << "rank,level,local_rows,global_rows,global_nnz,active_ranks,phase,"
           "calls,wall_s,waits,wait_s,starts,start_s,collectives,collective_s\n";
    for (std::size_t i = 0; i < levels.size(); ++i) {
        const auto &l = levels[i];
        auto emit = [&](const char *name, const level_profile::phase &p) {
            if (!p.calls) return;
            out << rank << ',' << i << ',' << l.local_rows << ',' << l.global_rows
                << ',' << l.global_nnz << ',' << l.active_ranks << ',' << name
                << ',' << p.calls << ',' << p.wall << ',' << p.waits << ',' << p.wait
                << ',' << p.starts << ',' << p.start << ',' << p.collectives << ','
                << p.collective << '\n';
        };
        emit("setup", l.setup);
        emit("coarsen", l.coarsen);
        emit("rebuild", l.rebuild);
        emit("pre", l.pre);
        emit("residual", l.residual);
        emit("restriction", l.restriction);
        emit("prolongation", l.prolongation);
        emit("post", l.post);
        emit("direct", l.direct);
    }
}

}} // namespace amgcl::mpi
#endif
