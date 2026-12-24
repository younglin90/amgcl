#ifndef AMGCL_MPI_COARSENING_RUGE_STUBEN_HPP
#define AMGCL_MPI_COARSENING_RUGE_STUBEN_HPP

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
 * \file   amgcl/mpi/coarsening/ruge_stuben.hpp
 * \brief  Distributed Ruge-Stuben coarsening with direct interpolation.
 */

#include <memory>
#include <tuple>
#include <vector>

#include <amgcl/coarsening/detail/galerkin.hpp>
#include <amgcl/coarsening/ruge_stuben.hpp>
#include <amgcl/mpi/util.hpp>
#include <amgcl/mpi/distributed_matrix.hpp>
#include <amgcl/mpi/coarsening/detail/galerkin.hpp>
#include <amgcl/mpi/coarsening/detail/cf_split.hpp>

namespace amgcl {
namespace mpi {
namespace coarsening {

/// Distributed version of the classic Ruge-Stuben coarsening.
/**
 * The classic C/F splitting is sequential by its nature, so it is applied to
 * the local subdomains only. The coarse points strongly connected to other
 * subdomains are discarded, and the points left undecided are split with a
 * parallel modified independent set algorithm (this combination is known as
 * HMIS). With a single process this is the same as the shared memory version.
 *
 * \sa amgcl::coarsening::ruge_stuben
 * \sa H. De Sterck, U. M. Yang, J. J. Heys. Reducing complexity in parallel
 * algebraic multigrid preconditioners. SIAM J. Matrix Anal. Appl. 27 (2006),
 * 1019-1039.
 */
template <class Backend>
struct ruge_stuben {
    typedef typename Backend::value_type           value_type;
    typedef distributed_matrix<Backend>            matrix;
    typedef amgcl::coarsening::ruge_stuben<Backend> Base;
    typedef typename Base::params                  params;

    static_assert(math::static_rows<value_type>::value == 1,
            "Ruge-Stuben coarsening does not support block values");

    params prm;

    ruge_stuben(const params &prm = params()) : prm(prm), base(prm) {}

    std::tuple< std::shared_ptr<matrix>, std::shared_ptr<matrix> >
    transfer_operators(const matrix &D) const {
        communicator comm = D.comm();

        AMGCL_TIC("extended matrix");
        detail::extended_matrix<Backend> E(D);
        const auto &A = *E.A;
        AMGCL_TOC("extended matrix");

        AMGCL_TIC("C/F split");
        const ptrdiff_t n = E.n;

        std::vector<char> cf(E.size(), 'U');
        backend::crs<char> S;

        // The rows of the ghosts are empty, so those are marked as fine here,
        // and do not take part in the local splitting.
        Base::connect(A, prm.eps_strong, S, cf);
        Base::cfsplit(A, S, cf);

        {
            detail::strength_graph G(comm, E, S.val);
            for(ptrdiff_t i = 0; i < n; ++i) {
                if (cf[i] == 'C' && G.is_interior(i)) continue;
                cf[i] = G.dependencies(i) || G.influence(i) ? 'U' : cf[i];
            }
            G.pmis(cf);
        }

        detail::coarse_numbering N(comm, E, cf);
        AMGCL_TOC("C/F split");

        AMGCL_TIC("interpolation");
        auto p = base.interpolation(E.local_rows(), S, cf, N.idx, N.end - N.beg);
        auto P = detail::make_distributed<Backend>(comm, *p, N.beg, N.end,
                [](ptrdiff_t c) { return c; });
        AMGCL_TOC("interpolation");

        return std::make_tuple(P, transpose(*P));
    }

    std::shared_ptr<matrix>
    coarse_operator(const matrix &A, const matrix &P, const matrix &R) const {
        return amgcl::coarsening::detail::galerkin(A, P, R);
    }

    /// Same as above, but reuses the sparsity patterns saved in the workspace.
    std::shared_ptr<matrix>
    coarse_operator(const matrix &A, const matrix &P, const matrix &R,
            detail::galerkin_workspace<Backend> &w) const
    {
        return w(A, P, R);
    }

    private:
        Base base;
};

template <class Backend>
unsigned block_size(const ruge_stuben<Backend>&) {
    return 1;
}

} // namespace coarsening
} // namespace mpi
} // namespace amgcl

#endif
