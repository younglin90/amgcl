#ifndef AMGCL_MPI_COARSENING_UNKNOWN_BASED_HPP
#define AMGCL_MPI_COARSENING_UNKNOWN_BASED_HPP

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
 * \file   amgcl/mpi/coarsening/unknown_based.hpp
 * \brief  Coarsens the unknowns of a distributed coupled system separately from each other.
 */

#include <limits>
#include <memory>
#include <tuple>
#include <vector>

#include <amgcl/coarsening/unknown_based.hpp>
#include <amgcl/coarsening/detail/galerkin.hpp>
#include <amgcl/coarsening/tentative_prolongation.hpp>
#include <amgcl/mpi/util.hpp>
#include <amgcl/mpi/distributed_matrix.hpp>
#include <amgcl/mpi/coarsening/detail/galerkin.hpp>
#include <amgcl/mpi/partition/util.hpp>

namespace amgcl {
namespace mpi {
namespace coarsening {

/// Distributed version of the unknown-based coarsening for systems of equations.
/**
 * \code
 * typedef amgcl::mpi::amg<
 *     Backend,
 *     amgcl::mpi::coarsening::unknown_based<
 *         amgcl::mpi::coarsening::smoothed_aggregation
 *         >::type<Backend>,
 *     amgcl::mpi::relaxation::ilu0<Backend>
 *     > Precond;
 * \endcode
 *
 * \sa amgcl::coarsening::unknown_based
 */
template <template <class> class Coarsening>
struct unknown_based {
    template <class Backend>
    struct type {
        typedef Coarsening<Backend>                  Base;
        typedef distributed_matrix<Backend>          matrix;
        typedef typename Backend::value_type         value_type;
        typedef backend::crs<value_type>             build_matrix;

        struct params : Base::params {
            /// The kind of each local unknown on the finest level.
            /**
             * The numbers should mean the same in each of the processes. The
             * runtime parameters are those of
             * amgcl::coarsening::unknown_based, and only describe the local
             * unknowns.
             */
            std::vector<int> kind;

            params() {}

#ifndef AMGCL_NO_BOOST
            params(const boost::property_tree::ptree &p)
                : Base::params(amgcl::coarsening::detail::without_kinds(p)),
                  kind(amgcl::coarsening::detail::read_kinds(p))
            {}

            void get(boost::property_tree::ptree &p, const std::string &path) const {
                Base::params::get(p, path);
            }
#endif
        };

        Base base;
        std::vector<int> kind;

        type(const params &prm = params()) : base(prm), kind(prm.kind) {}

        std::tuple< std::shared_ptr<matrix>, std::shared_ptr<matrix> >
        transfer_operators(const matrix &A) {
            communicator comm = A.comm();
            const ptrdiff_t n = A.loc_rows();

            // Some of the processes may have no rows, and so no kinds.
            if (!comm.reduce(MPI_MAX, static_cast<int>(!kind.empty())))
                return base.transfer_operators(A);

            comm.check(static_cast<size_t>(n) == kind.size(),
                    "Unknown-based coarsening: the number of kinds should be equal to the number of the local rows");

            const std::vector<int> ghost = ghosts(A, kind);

            auto T = base.transfer_operators(matrix(
                        comm, A.row_partition(), A.col_partition(),
                        filter(*A.local(),  [&](ptrdiff_t c) { return kind[c]; }),
                        filter(*A.remote(), [&](ptrdiff_t c) { return ghost[A.cpat().local_index(c)]; })
                        ));

            // The unknowns in a row of the prolongation have the same kind.
            const matrix &P = *std::get<0>(T);
            const build_matrix &P_loc = *P.local();
            const build_matrix &P_rem = *P.remote();
            const auto &C = P.cpat();

            const int unset = (std::numeric_limits<int>::min)();
            std::vector<int> coarse(P.loc_cols(), unset);
            std::vector<int> outer(C.recv.count(), unset), inner(C.send.count());

            for(ptrdiff_t i = 0; i < n; ++i) {
                for(ptrdiff_t j = P_loc.ptr[i], e = P_loc.ptr[i+1]; j < e; ++j)
                    coarse[P_loc.col[j]] = kind[i];
                for(ptrdiff_t j = P_rem.ptr[i], e = P_rem.ptr[i+1]; j < e; ++j)
                    outer[C.local_index(P_rem.col[j])] = kind[i];
            }

            // An aggregate may have all of its points in the other processes.
            C.reverse_exchange(outer.data(), inner.data());
            for(size_t i = 0; i < inner.size(); ++i) {
                int &k = coarse[C.send.col[i]];
                if (k == unset) k = inner[i];
            }

            kind.swap(coarse);

            return T;
        }

        std::shared_ptr<matrix>
        coarse_operator(const matrix &A, const matrix &P, const matrix &R) const {
            return base.coarse_operator(A, P, R);
        }

        /// Same as above, but reuses the sparsity patterns saved in the workspace.
        std::shared_ptr<matrix>
        coarse_operator(const matrix &A, const matrix &P, const matrix &R,
                detail::galerkin_workspace<Backend> &w) const
        {
            return base.coarse_operator(A, P, R, w);
        }

        friend unsigned block_size(const type &c) {
            return block_size(c.base);
        }

        /// The kinds follow the rows of the coarse matrix to the other processes.
        friend void move_rows(type &c, const matrix &I) {
            if (I.comm().reduce(MPI_MAX, static_cast<int>(!c.kind.empty()))) {
                amgcl::coarsening::nullspace_params v;
                v.cols = 1;
                v.B.assign(c.kind.begin(), c.kind.end());
                partition::move_nullspace(I, v);
                c.kind.assign(v.B.begin(), v.B.end());
            }
            move_base(c.base, I, 0);
        }

        private:
            static std::vector<int> ghosts(const matrix &A, const std::vector<int> &kind) {
                const auto &C = A.cpat();
                std::vector<int> send(C.send.count()), recv(C.recv.count());
                for(size_t i = 0; i < send.size(); ++i) send[i] = kind[C.send.col[i]];
                C.exchange(send.data(), recv.data());
                return recv;
            }

            // Leaves the couplings between the unknowns of the same kind.
            template <class Kind>
            std::shared_ptr<build_matrix> filter(const build_matrix &A, Kind &&column) const {
                const ptrdiff_t n = A.nrows;

                auto d = std::make_shared<build_matrix>();
                build_matrix &D = *d;
                D.set_size(n, A.ncols, true);

#pragma omp parallel for
                for(ptrdiff_t i = 0; i < n; ++i) {
                    ptrdiff_t w = 0;
                    for(ptrdiff_t j = A.ptr[i], e = A.ptr[i+1]; j < e; ++j)
                        if (column(A.col[j]) == kind[i]) ++w;
                    D.ptr[i+1] = w;
                }

                D.set_nonzeros(D.scan_row_sizes());

#pragma omp parallel for
                for(ptrdiff_t i = 0; i < n; ++i) {
                    ptrdiff_t head = D.ptr[i];
                    for(ptrdiff_t j = A.ptr[i], e = A.ptr[i+1]; j < e; ++j) {
                        if (column(A.col[j]) == kind[i]) {
                            D.col[head] = A.col[j];
                            D.val[head] = A.val[j];
                            ++head;
                        }
                    }
                }

                return d;
            }

            template <class C>
            static auto move_base(C &c, const matrix &I, int) -> decltype(near_nullspace(c), void()) {
                if (auto ns = near_nullspace(c)) partition::move_nullspace(I, *ns);
            }

            template <class C>
            static void move_base(C&, const matrix&, long) {}
    };
};

} // namespace coarsening
} // namespace mpi
} // namespace amgcl

#endif
