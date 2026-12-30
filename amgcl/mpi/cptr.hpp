#ifndef AMGCL_MPI_CPTR_HPP
#define AMGCL_MPI_CPTR_HPP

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
 * \file   amgcl/mpi/cptr.hpp
 * \brief  Distributed two stage preconditioner with several elliptic unknowns (CPTR).
 */

#include <cstdint>
#include <iostream>
#include <memory>
#include <vector>

#include <amgcl/backend/builtin.hpp>
#include <amgcl/backend/detail/mixing.hpp>
#include <amgcl/detail/cptr_cells.hpp>
#include <amgcl/util.hpp>
#include <amgcl/value_type/interface.hpp>
#include <amgcl/mpi/util.hpp>
#include <amgcl/mpi/distributed_matrix.hpp>
#include <amgcl/mpi/detail/rebuild.hpp>

namespace amgcl {
namespace mpi {

/// Distributed constrained pressure-temperature residual (CPTR) preconditioner.
/**
 * A cell should have all of its unknowns in the same process.
 *
 * \sa amgcl::preconditioner::cptr
 */
template <class EPrecond, class SPrecond>
class cptr {
    static_assert(
            backend::backends_compatible<
                typename EPrecond::backend_type,
                typename SPrecond::backend_type
                >::value,
            "Backends for the elliptic and the global preconditioners should coincide!"
            );

    public:
        typedef typename SPrecond::backend_type backend_type;
        typedef typename EPrecond::backend_type backend_type_e;

        typedef typename backend_type::value_type value_type;
        typedef typename backend_type::vector     vector;
        typedef typename backend_type::params     backend_params;
        typedef distributed_matrix<backend_type>  matrix;

        typedef typename backend_type_e::value_type value_type_e;
        typedef distributed_matrix<backend_type_e>  matrix_e;

        // Backend with scalar values for the transfer operators.
        typedef typename backend::detail::common_scalar_backend<
            backend_type_e, backend_type_e>::type backend_type_t;
        typedef typename backend_type_t::value_type value_type_t;
        typedef typename backend_type_t::matrix     matrix_t;
        typedef typename backend_type_t::vector     vector_t;

        typedef typename math::scalar_of<value_type>::type scalar_type;

        /// Number of the elliptic unknowns in a cell.
        static const int elliptic = math::static_rows<value_type_e>::value;

        struct params {
            typedef typename EPrecond::params eprecond_params;
            typedef typename SPrecond::params sprecond_params;

            eprecond_params eprecond; ///< Parameters for the elliptic unknowns.
            sprecond_params sprecond; ///< Parameters for the global preconditioner.

            /// Number of unknowns in a cell. The elliptic ones go first.
            int block_size;

            /// When not zero, only the first active_rows local rows belong to the cells.
            /** The rest of the unknowns is left to the global preconditioner. */
            size_t active_rows;

            params()
                : block_size(math::static_rows<value_type>::value == 1 ? elliptic + 1 : math::static_rows<value_type>::value),
                  active_rows(0) {}

#ifndef AMGCL_NO_BOOST
            params(const boost::property_tree::ptree &p)
                : AMGCL_PARAMS_IMPORT_CHILD(p, eprecond),
                  AMGCL_PARAMS_IMPORT_CHILD(p, sprecond),
                  AMGCL_PARAMS_IMPORT_VALUE(p, block_size),
                  AMGCL_PARAMS_IMPORT_VALUE(p, active_rows)
            {
                check_params(p, {"eprecond", "sprecond", "block_size", "active_rows"});
            }

            void get(boost::property_tree::ptree &p, const std::string &path = "") const
            {
                AMGCL_PARAMS_EXPORT_CHILD(p, path, eprecond);
                AMGCL_PARAMS_EXPORT_CHILD(p, path, sprecond);
                AMGCL_PARAMS_EXPORT_VALUE(p, path, block_size);
                AMGCL_PARAMS_EXPORT_VALUE(p, path, active_rows);
            }
#endif
        } prm;

        template <class Matrix>
        cptr(
                communicator comm,
                const Matrix &K,
                const params &prm = params(),
                const backend_params &bprm = backend_params()
           ) : prm(prm), comm(comm), n(backend::rows(K))
        {
            init(std::make_shared<matrix>(comm, K, n), bprm);
        }

        cptr(
                communicator comm,
                std::shared_ptr<matrix> K,
                const params &prm = params(),
                const backend_params &bprm = backend_params()
           ) : prm(prm), comm(comm), n(K->loc_rows())
        {
            init(K, bprm);
        }

        template <class Vec1, class Vec2>
        void apply(const Vec1 &rhs, Vec2 &&x) const {
            const auto one = math::identity<value_type_t>();
            const auto zero = math::zero<value_type_t>();

            backend::spmv(one, *R, rhs, zero, *re);
            AMGCL_TIC("eprecond");
            {
                auto &&f = backend::reinterpret_as_rhs<value_type_e>(*re);
                auto &&z = backend::reinterpret_as_rhs<value_type_e>(*xe);
                E->apply(f, z);
            }
            AMGCL_TOC("eprecond");
            backend::spmv(one, *Q, *xe, zero, x);

            backend::residual(rhs, S->system_matrix(), x, *rs);
            AMGCL_TIC("sprecond");
            S->apply(*rs, *xs);
            AMGCL_TOC("sprecond");
            backend::axpby(math::identity<scalar_type>(), *xs, math::identity<scalar_type>(), x);
        }

        /// Rebuild the preconditioner for the new values of the system matrix.
        /** See mpi::cpr::rebuild(). */
        template <class Matrix>
        void rebuild(
                const Matrix &K,
                const backend_params &bprm = backend_params()
                )
        {
            rebuild(std::make_shared<matrix>(comm, K, backend::rows(K)), bprm);
        }

        void rebuild(
                std::shared_ptr<matrix> K,
                const backend_params &bprm = backend_params()
                )
        {
            comm.check(try_rebuild(K, bprm),
                    "CPTR: the nonzero pattern of the matrix has changed, "
                    "rebuild() is not possible. Create a new preconditioner.");
        }

        /// Same as rebuild(), but returns false if the nonzero pattern of the matrix has changed.
        template <class Matrix>
        bool try_rebuild(
                const Matrix &K,
                const backend_params &bprm = backend_params()
                )
        {
            return try_rebuild(std::make_shared<matrix>(comm, K, backend::rows(K)), bprm);
        }

        bool try_rebuild(
                std::shared_ptr<matrix> K,
                const backend_params &bprm = backend_params()
                )
        {
            const int same = K->loc_rows() == n && detail::pattern_hash(*K) == pattern;
            if (!comm.reduce(MPI_MIN, same)) return false;

            AMGCL_TIC("rebuild");
            auto w = weights(*K);
            auto A = reduced_matrix(*K, *w);

            AMGCL_TIC("eprecond");
            amgcl::detail::rebuild_or_create(E, A, bprm, [&]() {
                    return std::make_shared<EPrecond>(comm, A, prm.eprecond, bprm); });
            AMGCL_TOC("eprecond");
            AMGCL_TIC("sprecond");
            amgcl::detail::rebuild_or_create(S, K, bprm, [&]() {
                    return std::make_shared<SPrecond>(comm, K, prm.sprecond, bprm); });
            AMGCL_TOC("sprecond");

            R = backend_type_t::copy_matrix(w, bprm);
            AMGCL_TOC("rebuild");

            return true;
        }

        std::shared_ptr<matrix> system_matrix_ptr() const {
            return S->system_matrix_ptr();
        }

        const matrix& system_matrix() const {
            return S->system_matrix();
        }

        const EPrecond& eprecond() const { return *E; }
        const SPrecond& sprecond() const { return *S; }

    private:
        typedef amgcl::detail::cptr_cells<value_type, value_type_e, value_type_t> cell_ops;
        typedef typename cell_ops::build_matrix_t build_matrix_t;

        communicator  comm;
        ptrdiff_t     n;
        std::uint64_t pattern;
        cell_ops      cells;

        std::shared_ptr<EPrecond> E;
        std::shared_ptr<SPrecond> S;

        std::shared_ptr<matrix_t> R, Q; // Restriction and interpolation
        std::shared_ptr<vector_t> re, xe;
        std::shared_ptr<vector>   rs, xs;

        void init(std::shared_ptr<matrix> K, const backend_params &bprm) {
            comm.check(cell_ops::valid(prm.block_size, n, prm.active_rows),
                    "CPTR: wrong block_size, or the number of active rows is not divisible by it");

            cells   = cell_ops(prm.block_size, n, prm.active_rows);
            pattern = detail::pattern_hash(*K);

            auto w = weights(*K);
            auto A = reduced_matrix(*K, *w);

            AMGCL_TIC("eprecond");
            E = std::make_shared<EPrecond>(comm, A, prm.eprecond, bprm);
            AMGCL_TOC("eprecond");
            AMGCL_TIC("sprecond");
            S = std::make_shared<SPrecond>(comm, K, prm.sprecond, bprm);
            AMGCL_TOC("sprecond");

            R = backend_type_t::copy_matrix(w, bprm);
            Q = backend_type_t::copy_matrix(cells.interpolation(), bprm);

            re = backend_type_t::create_vector(cells.nc * elliptic, bprm);
            xe = backend_type_t::create_vector(cells.nc * elliptic, bprm);
            rs = backend_type::create_vector(n, bprm);
            xs = backend_type::create_vector(n, bprm);
        }

        std::shared_ptr<build_matrix_t> weights(const matrix &K) {
            bool regular;
            auto w = cells.weights(*K.local(), regular);
            comm.check(regular, "CPTR: the diagonal block of the eliminated unknowns is singular");
            return w;
        }

        // Cells of the remote columns, numbered in the order of the global ones.
        struct ghost_columns {
            const comm_pattern<backend_type> &C;
            std::vector<ptrdiff_t> local;   // Number of the cell among the ghosts, or -1,
            std::vector<int>       offset;  // position of the column in the cell,
            std::vector<ptrdiff_t> global;  // and global numbers of the ghost cells.

            ghost_columns(communicator comm, const matrix &K, const cell_ops &cells)
                : C(K.cpat()), local(C.recv.count(), -1), offset(C.recv.count())
            {
                const std::vector<ptrdiff_t> &rows = *K.row_partition();
                const std::vector<ptrdiff_t>  dom  = comm.exclusive_sum(cells.nc);
                const ptrdiff_t s = cells.B / cell_ops::b();

                for(size_t i = 0; i < C.recv.nbr.size(); ++i) {
                    const ptrdiff_t d = C.recv.nbr[i];
                    for(ptrdiff_t k = C.recv.ptr[i]; k < C.recv.ptr[i+1]; ++k) {
                        const ptrdiff_t r = C.remote_columns()[k] - rows[d];
                        if (r / s >= dom[d+1] - dom[d]) continue;

                        const ptrdiff_t c = dom[d] + r / s;
                        if (global.empty() || global.back() != c) global.push_back(c);
                        local[k]  = global.size() - 1;
                        offset[k] = static_cast<int>(r % s);
                    }
                }
            }

            ptrdiff_t cell(ptrdiff_t col) const { return local[C.local_index(col)]; }
            int position(ptrdiff_t col) const { return offset[C.local_index(col)]; }
        };

        std::shared_ptr<matrix_e> reduced_matrix(const matrix &K, const build_matrix_t &W) const {
            const ghost_columns ghosts(comm, K, cells);

            auto loc = cells.reduced_matrix(*K.local(),  W, typename cell_ops::own_columns(cells), cells.nc);
            auto rem = cells.reduced_matrix(*K.remote(), W, ghosts, ghosts.global.size());

#pragma omp parallel for
            for(ptrdiff_t j = 0; j < static_cast<ptrdiff_t>(rem->nnz); ++j)
                rem->col[j] = ghosts.global[rem->col[j]];

            return std::make_shared<matrix_e>(comm, loc, rem);
        }

        friend std::ostream& operator<<(std::ostream &os, const cptr &p) {
            return os
                << "CPTR (two-stage preconditioner)\n"
                   "### Preconditioner for the " << elliptic << " elliptic unknowns:\n"
                << *p.E << "\n"
                   "### Global preconditioner:\n"
                << *p.S << std::endl;
        }
};

template <class E, class S>
const int cptr<E, S>::elliptic;

} // namespace mpi
} // namespace amgcl

#endif
