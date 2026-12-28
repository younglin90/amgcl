#ifndef AMGCL_MPI_RELAXATION_DISTRIBUTED_SPD_ILU0_HPP
#define AMGCL_MPI_RELAXATION_DISTRIBUTED_SPD_ILU0_HPP

#include <amgcl/mpi/relaxation/ilu0.hpp>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <type_traits>
#include <vector>

namespace amgcl { namespace mpi { namespace relaxation {

/// Optional setup-only damping guard for real scalar SPD pressure systems.
/// Keep the local factorization and include actual interface weights in
/// the power probe. Like spd_ilu0, this is not a certified spectral bound.
template<class Backend>
struct distributed_spd_ilu0 : spd_ilu0<Backend> {
    using base = spd_ilu0<Backend>;
    using params = typename base::params;
    using matrix = distributed_matrix<Backend>;
    using scalar = typename Backend::value_type;
    static_assert(std::is_same<scalar, float>::value ||
                  std::is_same<scalar, double>::value,
                  "distributed_spd_ilu0 requires real float or double");

    int probe_steps = 0;
    double estimate = 0;
    double multiplier = 1;

    distributed_spd_ilu0(const matrix &A, params p = base::defaults(),
            const typename Backend::params &bprm = typename Backend::params())
        : base(A, checked(A, p), bprm)
    {
        auto comm = A.comm();
        if (comm.size == 1 || !p.adaptive_damping) return;
        const auto &R = *A.remote();
        if (!comm.reduce(MPI_MAX, int(R.nnz > 0))) return;

        const ptrdiff_t n = A.loc_rows();
        const auto &L = *A.local();
        const auto &C = A.cpat();
        std::vector<ptrdiff_t> idx(R.nnz);
        for (size_t j = 0; j < R.nnz; ++j) idx[j] = C.local_index(R.col[j]);
        std::vector<scalar> send(C.send.count()), recv(C.recv.count());
        backend::numa_vector<scalar> x(n, false), r(n, false), z(n, false);
        for (ptrdiff_t i = 0; i < n; ++i) {
            // Same seed at a global row regardless of the rank layout.
            std::uint32_t h = static_cast<std::uint32_t>(A.loc_col_shift() + i + 1);
            h ^= h >> 16;
            h *= 0x7feb352du;
            h ^= h >> 15;
            h *= 0x846ca68bu;
            h ^= h >> 16;
            x[i] = scalar((double(h) + 0.5) / 2147483648.0 - 1.0);
        }

        // B is the locally damped, block-diagonal inverse. BA is
        // self-adjoint in the A inner product, so use (Ax,B Ax)/(x,Ax).
        double first = 0, previous = 0, older = 0;
        for (int k = 0; k < p.damping_iters; ++k) {
            for (size_t i = 0; i < send.size(); ++i) send[i] = x[C.send.col[i]];
            C.exchange(send.data(), recv.data());
            if (n) backend::spmv(scalar(1), L, x, scalar(0), r);
#pragma omp parallel for
            for (ptrdiff_t i = 0; i < n; ++i) {
                scalar sum = 0;
                for (ptrdiff_t j = R.ptr[i]; j < R.ptr[i+1]; ++j)
                    sum += R.val[j] * recv[idx[j]];
                r[i] += sum;
            }
            if (n) this->local->apply(L, r, z);
            const scalar d = this->local->prm.damping;
            double den = 0, num = 0, norm2 = 0;
#pragma omp parallel for reduction(+:den,num,norm2)
            for (ptrdiff_t i = 0; i < n; ++i) {
                z[i] *= d;
                den += double(x[i]) * r[i];
                num += double(z[i]) * r[i];
                norm2 += double(z[i]) * z[i];
            }
            double sums[] = {den, num, norm2};
            MPI_Allreduce(MPI_IN_PLACE, sums, 3, MPI_DOUBLE, MPI_SUM, comm);
            const double rho = sums[0] > 0 ? sums[1] / sums[0] : 0;
            precondition(sums[0] > 0 && rho > 0 && std::isfinite(rho) &&
                    sums[2] > 0 && std::isfinite(sums[2]),
                    "distributed SPD ILU: invalid spectral probe");
            ++probe_steps;
            estimate = (std::max)(estimate, rho);
            if (k == 0) first = rho;
            if (probe_steps == p.damping_iters) break;
            const double change = std::abs(rho - previous);
            if (k >= 4 && change <= 0.001 * rho) break;
            // A late interface mode may still be accelerating at step
            // five. Only shorten a rising sequence when relative growth
            // slows and another increment would leave unit scaling.
            if (p.short_power && k >= 4 && first < 0.9 &&
                    rho > previous && previous > older &&
                    estimate + change < 1.5 &&
                    change / previous <= (previous - older) / older)
                break;
            older = previous;
            previous = rho;
            const double inv = 1.0 / std::sqrt(sums[2]);
#pragma omp parallel for
            for (ptrdiff_t i = 0; i < n; ++i) x[i] = scalar(z[i] * inv);
        }
        multiplier = (std::min)(1.0, 1.5 / estimate);
        const scalar damped = scalar(this->local->prm.damping * multiplier);
        comm.check(damped > 0 && std::isfinite(damped),
                "distributed SPD ILU: invalid damping");
        this->local->prm.damping = damped;
    }

private:
    // Reject inconsistent probe counts collectively before starting any
    // rank-dependent work. Normalize mpi::amg's default value as in the base.
    static params checked(const matrix &A, params &p) {
        if (!p.damping_iters) {
            p.adaptive_damping = true;
            p.damping_iters = 12;
        }
        const int steps = p.adaptive_damping && p.damping_iters > 0 ? p.damping_iters : 0;
        int invalid = p.damping_iters < 0 || !A.local() || !A.remote() ||
            A.loc_rows() != A.loc_cols();
        const int shorten = steps > 5 && p.short_power;
        int state[] = {steps, -steps, invalid, shorten, -shorten};
        MPI_Allreduce(MPI_IN_PLACE, state, 5, MPI_INT, MPI_MAX, A.comm());
        precondition(!state[2] && state[0] == -state[1] && state[3] == -state[4],
                "distributed SPD ILU: invalid matrix or mismatched probe settings");
        return p;
    }
};

}}}
#endif
