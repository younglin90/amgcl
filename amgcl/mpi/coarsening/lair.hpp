#ifndef AMGCL_MPI_COARSENING_LAIR_HPP
#define AMGCL_MPI_COARSENING_LAIR_HPP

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
 * \file   amgcl/mpi/coarsening/lair.hpp
 * \brief  Distributed local approximate ideal restriction (lAIR).
 */

#include <limits>
#include <memory>
#include <tuple>
#include <type_traits>
#include <vector>

#include <amgcl/coarsening/detail/galerkin.hpp>
#include <amgcl/coarsening/lair.hpp>
#include <amgcl/mpi/util.hpp>
#include <amgcl/mpi/distributed_matrix.hpp>
#include <amgcl/mpi/coarsening/detail/galerkin.hpp>
#include <amgcl/mpi/coarsening/detail/selection_galerkin.hpp>
#include <amgcl/mpi/coarsening/detail/cf_split.hpp>

namespace amgcl {
namespace mpi {
namespace coarsening {

/// Distributed version of the local approximate ideal restriction.
/**
 * Gives the same transfer operators as the shared memory version independent
 * of the number of processes.
 *
 * \sa amgcl::coarsening::lair
 */
template <class Backend>
struct lair {
    typedef typename Backend::value_type               value_type;
    typedef typename math::scalar_of<value_type>::type scalar_type;
    typedef distributed_matrix<Backend>                matrix;
    typedef amgcl::coarsening::lair<Backend>           Base;
    typedef typename Base::params                      params;

    params prm;

    lair(const params &prm = params()) : prm(prm), base(prm) {}

    std::tuple< std::shared_ptr<matrix>, std::shared_ptr<matrix> >
    transfer_operators(const matrix &D) {
        communicator comm = D.comm();

        AMGCL_TIC("extended matrix");
        // Rows of R need the matrix rows of the fine points used there.
        detail::extended_matrix<Backend> E(D, prm.degree, true);
        const auto &A = *E.A;
        AMGCL_TOC("extended matrix");

        AMGCL_TIC("C/F split");
        const ptrdiff_t n = E.n;
        const amgcl::coarsening::detail::entry_norms<
            typename std::decay<decltype(A)>::type> nrm(A);
        std::vector<scalar_type> amax(E.size());

        cf = E.size() < static_cast<size_t>(std::numeric_limits<int>::max())
            ? split<int>(E, nrm, amax) : split<ptrdiff_t>(E, nrm, amax);

        // The ghost rows may be incomplete.
        E.exchange(amax);

        if (prm.dominance > 0) {
            cf.resize(E.size());
            E.exchange(cf);
            amgcl::coarsening::detail::improve_dominance(A, nrm, n, cf, prm.dominance,
                    [&comm](scalar_type &v) { v = comm.reduce(MPI_MAX, v); },
                    [&comm](std::vector<ptrdiff_t> &v) {
                        MPI_Allreduce(MPI_IN_PLACE, v.data(), v.size(), datatype<ptrdiff_t>(), MPI_SUM, comm);
                    });
            cf.resize(n);
        }

        // The flags of the ghosts are appended to the local ones here.
        detail::coarse_numbering N(comm, E, cf);
        AMGCL_TOC("C/F split");

        AMGCL_TIC("interpolation");
        auto p = base.interpolation(E.local_rows(), nrm, amax, cf, N.idx, N.end - N.beg);
        auto P = detail::make_distributed<Backend>(comm, *p, N.beg, N.end,
                [](ptrdiff_t c) { return c; });
        p.reset();
        AMGCL_TOC("interpolation");

        AMGCL_TIC("restriction");
        std::vector<ptrdiff_t> cpt;
        cpt.reserve(N.end - N.beg);
        for(ptrdiff_t i = 0; i < n; ++i)
            if (cf[i] == 'C') cpt.push_back(i);

        auto r = base.restriction(A, nrm, amax, cf, cpt);
        auto R = detail::make_distributed<Backend>(comm, *r, E.beg, E.beg + n,
                [&E](ptrdiff_t c) { return E.global_index(c); });
        AMGCL_TOC("restriction");

        cf.resize(n);

        return std::make_tuple(P, R);
    }

    /// C/F splitting of the local points found by the last call to transfer_operators().
    /** The points are marked with either 'C' or 'F'. */
    const std::vector<char>* splitting() const {
        return &cf;
    }

    std::shared_ptr<matrix>
    coarse_operator(const matrix &A, const matrix &P, const matrix &R) const {
        if (prm.one_point && detail::selection_product<Backend>::supports(P))
            return detail::selection_product<Backend>()(A, P, R, prm.drop_a);

        auto Ac = detail::galerkin(A, P, R);
        return prm.drop_a > 0 ? detail::lump_small(*Ac, prm.drop_a) : Ac;
    }

    /// Same as above, but reuses the sparsity patterns saved in the workspace.
    std::shared_ptr<matrix>
    coarse_operator(const matrix &A, const matrix &P, const matrix &R,
            detail::galerkin_workspace<Backend> &w) const
    {
        if (prm.one_point && !w.selection_checked) {
            if (detail::selection_product<Backend>::supports(P))
                w.selection = std::make_shared< detail::selection_product<Backend> >();
            w.selection_checked = true;
        }

        return w.selection ? (*w.selection)(A, P, R, prm.drop_a) : w(A, P, R, prm.drop_a);
    }

    private:
        Base base;
        std::vector<char> cf;

        template <class Index, class Norms>
        std::vector<char> split(const detail::extended_matrix<Backend> &E,
                const Norms &nrm, std::vector<scalar_type> &amax) const
        {
            typedef typename detail::extended_matrix<Backend>::build_matrix build_matrix;

            const build_matrix L = E.local_rows();
            const amgcl::coarsening::detail::strong_rows<
                Index, typename backend::ptr_type<build_matrix>::type
                > S(L, nrm, prm.eps_strong, amax.data());

            return detail::pmis(E.C->mpi_comm(), E, S);
        }
};

template <class Backend>
unsigned block_size(const lair<Backend>&) {
    return 1;
}

} // namespace coarsening
} // namespace mpi
} // namespace amgcl

#endif
