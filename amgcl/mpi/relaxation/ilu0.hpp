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
    spd_ilu0(const distributed_matrix<Backend> &A, params p=defaults(),
            const typename Backend::params &bprm = typename Backend::params()) {
        // mpi::amg value-initializes the ordinary ILU parameter object.
        if (!p.damping_iters) {
            p.damping_iters = 12;
            p.adaptive_damping = true;
        }
        shorten(p,0);
        try {
            local = std::make_shared<Local>(*A.local(), p, bprm);
        } catch (const std::runtime_error&) {
            // All ranks must participate before reporting setup failure.
        }
        double d = A.comm().reduce(MPI_MIN, local ? double(local->prm.damping) : -1.0);
        amgcl::precondition(d>0, "MPI SPD ILU setup failed on at least one rank");
        // The fixed block-diagonal correction can use different positive scales.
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

} // namespace
} // mpi
} // amgcl

#endif
