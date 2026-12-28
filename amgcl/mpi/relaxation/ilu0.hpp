#ifndef AMGCL_MPI_RELAXATION_ILU0_HPP
#define AMGCL_MPI_RELAXATION_ILU0_HPP

/*
The MIT License

Copyright (c) 2012-2022 Denis Demidov <dennis.demidov@gmail.com>

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
*/

/**
 * \file   amgcl/mpi/relaxation/ilu0.hpp
 * \author Denis Demidov <dennis.demidov@gmail.com>
 * \brief  Distributed memory incomplete LU with zero fill-in relaxation scheme.
 */

#include <type_traits>
#include <amgcl/relaxation/ilu0.hpp>
#include <amgcl/mpi/distributed_matrix.hpp>

namespace amgcl {
namespace mpi {
namespace relaxation {

template <class Backend>
struct ilu0 : public amgcl::relaxation::ilu0<Backend> {
    typedef Backend backend_type;
    typedef amgcl::relaxation::ilu0<Backend> Base;
    typedef typename Backend::params backend_params;
    typedef typename Base::params params;

    ilu0(
            const distributed_matrix<Backend> &A,
            const params &prm = params(),
            const backend_params &bprm = backend_params()
         ) : Base(*A.local(), prm, bprm)
    {}
};

// Collective SPD smoother. Local power iterations require no halo exchange.
// Agree on failure once per level and retain each block's own damping.
template<class Backend>
struct spd_ilu0 {
    using backend_type = Backend;
    using Local = amgcl::relaxation::ilu0<Backend>;
    using params = typename Local::params;

    static params defaults() {
        params p;
        p.damping_iters = 12;
        p.adaptive_damping = true;
        return p;
    }

    template<class P> static auto shorten(P &p,int) -> decltype(p.short_power=true,void()) {
        p.short_power=true;
    }
    template<class P> static void shorten(P&,long) {}
    std::shared_ptr<Local> local;
    template<unsigned InterfacePercent = 80, bool AdaptiveInterface = false>
    spd_ilu0(const distributed_matrix<Backend> &A, params p=defaults(),
            const typename Backend::params &bprm = typename Backend::params(),
            std::integral_constant<unsigned, InterfacePercent> = {},
            std::integral_constant<bool, AdaptiveInterface> = {}) {
        static_assert(InterfacePercent > 0 && InterfacePercent <= 100,
                "interface damping percentage must be in [1,100]");
        // mpi::amg value-initializes the ordinary ILU parameter object.
        if (!p.damping_iters) {
            p.damping_iters = 12;
            p.adaptive_damping = true;
        }
        shorten(p,0);
        try {
            // Prefer less perturbation on distributed blocks. Retain
            // the full shift if the smaller one cannot repair the pivots.
            if (A.comm().size > 1 && p.adaptive_damping) {
                try {
                    local = std::make_shared<Local>(*A.local(), p, bprm, false, 1.025);
                } catch (const std::runtime_error&) {
                    local = std::make_shared<Local>(*A.local(), p, bprm, true);
                }
            } else {
                local = std::make_shared<Local>(*A.local(), p, bprm);
            }
            // Positive pivots alone do not exclude a nearly singular block.
            // Retry with the same diagonal shift used for indefinite factors.
            if (A.comm().size > 1 && p.adaptive_damping && local->prm.damping < 0.5 * p.damping) {
                auto retry = std::make_shared<Local>(*A.local(), p, bprm, true, 1.025);
                if (retry->prm.damping > local->prm.damping) local.swap(retry);
            }
        } catch (const std::runtime_error&) {
            // All ranks must participate before reporting setup failure.
        }
        const auto comm = A.comm();
        const double d = local ? double(local->prm.damping) : -1.0;
        ptrdiff_t remote;
        if (AdaptiveInterface && comm.size > 1) {
            // A user cap in [0.8,1) alone is not evidence of a marginal
            // mode. Combine setup failures, triggers and cut in one sum.
            const bool limited = p.adaptive_damping && d < 1 && d < double(p.damping);
            ptrdiff_t counts[] = {!(d > 0), d < 0.8 || limited, ptrdiff_t(A.remote()->nnz)};
            MPI_Allreduce(MPI_IN_PLACE, counts, 3, mpi::datatype<ptrdiff_t>(), MPI_SUM, comm);
            amgcl::precondition(!counts[0], "MPI SPD ILU setup failed on at least one rank");
            if (!counts[1]) return;
            remote = counts[2];
        } else {
            const double minimum = comm.reduce(MPI_MIN, d);
            amgcl::precondition(minimum > 0, "MPI SPD ILU setup failed on at least one rank");
            if (comm.size == 1 || minimum >= 0.8) return;
            remote = comm.reduce(MPI_SUM, ptrdiff_t(A.remote()->nnz));
        }
        // Local probes omit interface couplings. Reserve a fixed margin
        // on heavily cut levels, with a higher threshold for two blocks.
        const double cut = double(remote) / (std::max)(ptrdiff_t(1), ptrdiff_t(A.glob_nonzeros()));
        const double threshold = comm.size == 2 ? 0.03 : 0.02;
        if (p.adaptive_damping && cut > threshold) local->prm.damping *= InterfacePercent / 100.0;
    }
    template<class... Args> void apply_pre(Args&&... args) const {
        local->apply_pre(std::forward<Args>(args)...);
    }
    template<class... Args> void apply_post(Args&&... args) const {
        local->apply_post(std::forward<Args>(args)...);
    }
    template<class... Args> void apply_pre_zero(Args&&... args) const {
        local->apply_pre_zero(std::forward<Args>(args)...);
    }
    size_t bytes() const { return local->bytes(); }
};

/// Extend the interface margin to levels with marginal local modes.
/// Like spd_ilu0 this is a setup heuristic, not a spectral bound.
template<class Backend>
struct adaptive_spd_ilu0 : spd_ilu0<Backend> {
    using base = spd_ilu0<Backend>;
    adaptive_spd_ilu0(const distributed_matrix<Backend> &A,
            const typename base::params &p = base::defaults(),
            const typename Backend::params &bprm = typename Backend::params())
        : base(A, p, bprm, std::integral_constant<unsigned, 80>(), std::true_type()) {}
};

/// Select the interface multiplier without changing the local ILU parameters.
template<class Backend, unsigned Percent>
struct scaled_spd_ilu0 : spd_ilu0<Backend> {
    using base = spd_ilu0<Backend>;
    scaled_spd_ilu0(const distributed_matrix<Backend> &A,
            const typename base::params &p = base::defaults(),
            const typename Backend::params &bprm = typename Backend::params())
        : base(A, p, bprm, std::integral_constant<unsigned, Percent>()) {}
};

} // namespace
} // mpi
} // amgcl

#endif
