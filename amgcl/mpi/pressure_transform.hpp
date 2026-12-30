#ifndef AMGCL_MPI_PRESSURE_TRANSFORM_HPP
#define AMGCL_MPI_PRESSURE_TRANSFORM_HPP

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
 * \file   amgcl/mpi/pressure_transform.hpp
 * \brief  Distributed monolithic preconditioner for coupled pressure-velocity systems.
 */

#include <cstdint>
#include <iostream>
#include <memory>
#include <vector>

#include <amgcl/backend/builtin.hpp>
#include <amgcl/detail/pmask.hpp>
#include <amgcl/util.hpp>
#include <amgcl/mpi/util.hpp>
#include <amgcl/mpi/distributed_matrix.hpp>
#include <amgcl/mpi/detail/rebuild.hpp>
#include <amgcl/mpi/detail/subtract.hpp>

namespace amgcl {
namespace mpi {

/// Distributed preconditioner for a coupled system after a transformation of the unknowns.
/**
 * \tparam Precond Preconditioner for the transformed matrix, for example
 *         amgcl::mpi::amg with mpi::coarsening::unknown_based.
 *
 * \sa amgcl::preconditioner::pressure_transform
 */
template <class Precond>
class pressure_transform {
    public:
        typedef typename Precond::backend_type    backend_type;
        typedef typename backend_type::value_type value_type;
        typedef typename backend_type::vector     vector;
        typedef typename backend_type::params     backend_params;

        typedef typename math::scalar_of<value_type>::type scalar_type;

        typedef distributed_matrix<backend_type>                 matrix;
        typedef typename backend::builtin<value_type>::matrix    build_matrix;

        static_assert(math::static_rows<value_type>::value == 1,
                "The system matrix should have scalar values!");

        struct params {
            typedef typename Precond::params precond_params;

            /// Parameters of the preconditioner for the transformed matrix.
            precond_params precond;

            /// Nonzero for the pressure unknowns among the local rows.
            std::vector<char> pmask;

            params() {}

#ifndef AMGCL_NO_BOOST
            params(const boost::property_tree::ptree &p)
                : AMGCL_PARAMS_IMPORT_CHILD(p, precond),
                  pmask(amgcl::detail::read_pmask(p))
            {
                check_params(p, {"precond", "pmask_size"}, {"pmask", "pmask_pattern"});
            }

            void get(boost::property_tree::ptree &p, const std::string &path = "") const
            {
                AMGCL_PARAMS_EXPORT_CHILD(p, path, precond);
            }
#endif
        } prm;

        template <class Matrix>
        pressure_transform(
                communicator comm,
                const Matrix &K,
                const params &prm = params(),
                const backend_params &bprm = backend_params()
                ) : prm(prm), comm(comm)
        {
            init(std::make_shared<matrix>(comm, K, backend::rows(K)), bprm);
        }

        pressure_transform(
                communicator comm,
                std::shared_ptr<matrix> K,
                const params &prm = params(),
                const backend_params &bprm = backend_params()
                ) : prm(prm), comm(comm)
        {
            init(K, bprm);
        }

        template <class Vec1, class Vec2>
        void apply(const Vec1 &rhs, Vec2 &&x) const {
            const auto one = math::identity<scalar_type>();

            P->apply(rhs, x);

            backend::copy(x, *y);
            backend::spmv(-one, *W, *y, one, x);
        }

        /// Rebuild the preconditioner for the new values of the system matrix.
        /**
         * AMG with allow_rebuild set reuses its transfer operators, and any
         * other nested preconditioner is created anew.
         *
         * The nonzero pattern and the distribution of the matrix should not
         * change. Otherwise std::runtime_error is thrown by each of the
         * processes, and the preconditioner stays as it was.
         */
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
                    "pressure_transform: the nonzero pattern of the matrix has changed, "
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
            const int same = K->loc_rows() == this->K->loc_rows() && detail::pattern_hash(*K) == pattern;
            if (!comm.reduce(MPI_MIN, same)) return false;

            AMGCL_TIC("rebuild");
            auto KT = transform(K, bprm);
            amgcl::detail::rebuild_or_create(P, KT, bprm, [&]() {
                    return std::make_shared<Precond>(comm, KT, prm.precond, bprm); });
            AMGCL_TOC("rebuild");

            return true;
        }

        std::shared_ptr<matrix> system_matrix_ptr() const {
            return K;
        }

        const matrix& system_matrix() const {
            return *K;
        }

        const Precond& precond() const { return *P; }

    private:
        communicator  comm;
        std::uint64_t pattern;

        std::shared_ptr<matrix>  K; // The system matrix,
        std::shared_ptr<matrix>  W; // D^-1 Kup, so that T = I - W.
        std::shared_ptr<vector>  y;
        std::shared_ptr<Precond> P;

        void init(std::shared_ptr<matrix> K, const backend_params &bprm) {
            comm.check(static_cast<ptrdiff_t>(prm.pmask.size()) == K->loc_rows(),
                    "pressure_transform: the size of pmask should be equal to the number of the local rows");

            pattern = detail::pattern_hash(*K);
            y = backend_type::create_vector(K->loc_rows(), bprm);
            P = std::make_shared<Precond>(comm, transform(K, bprm), prm.precond, bprm);
        }

        // The parts of the system matrix.
        struct parts {
            std::shared_ptr<build_matrix>
                W,  // D^-1 Kup.
                L,  // The velocity columns of K without the diagonal of Kuu.
                Q;  // K without Kup, which is canceled by the diagonal of Kuu.
        };

        // Stores the system matrix and the transformation, and returns the
        // transformed matrix.
        std::shared_ptr<matrix> transform(std::shared_ptr<matrix> K, const backend_params &bprm)
        {
            const ptrdiff_t n = K->loc_rows();
            const std::vector<char> &p = prm.pmask;
            const auto &C = K->cpat();

            // Pressure unknowns among the remote columns
            std::vector<char> smask(C.send.count()), rmask(C.recv.count());
            for(size_t i = 0; i < smask.size(); ++i) smask[i] = p[C.send.col[i]];
            C.exchange(smask.data(), rmask.data());

            // Inverted diagonal of Kuu
            const build_matrix &K_loc = *K->local();
            backend::numa_vector<value_type> D(n, false);

#pragma omp parallel for
            for(ptrdiff_t i = 0; i < n; ++i) {
                value_type d = math::zero<value_type>();
                if (!p[i]) {
                    for(ptrdiff_t j = K_loc.ptr[i], e = K_loc.ptr[i+1]; j < e; ++j)
                        if (K_loc.col[j] == i) d += K_loc.val[j];
                    if (!math::is_zero(d)) d = math::inverse(d);
                }
                D[i] = d;
            }

            const parts loc = split(*K->local(), D, [&](ptrdiff_t c) { return p[c]; }, /*local = */true);
            const parts rem = split(*K->remote(), D, [&](ptrdiff_t c) { return rmask[C.local_index(c)]; }, false);

            ptrdiff_t bad = 0;
#pragma omp parallel for reduction(+:bad)
            for(ptrdiff_t i = 0; i < n; ++i)
                if (math::is_zero(D[i]) && (loc.W->ptr[i+1] > loc.W->ptr[i] || rem.W->ptr[i+1] > rem.W->ptr[i])) ++bad;

            comm.check(!bad, "pressure_transform: zero on the diagonal of the velocity block");

            const partition_ptr rows = K->row_partition(), cols = K->col_partition();

            auto W = std::make_shared<matrix>(comm, rows, cols, loc.W, rem.W);
            auto S = product(matrix(comm, rows, cols, loc.L, rem.L), *W);

            auto KT = std::make_shared<matrix>(comm, rows, cols,
                    detail::subtract(*loc.Q, *S->local()),
                    detail::subtract(*rem.Q, *S->remote()));

            this->W = W;
            this->K = K;

            W->move_to_backend(bprm);
            K->move_to_backend(bprm);

            return KT;
        }

        // Splits the local or the remote part of the system matrix.
        template <class Mask>
        parts split(const build_matrix &K, const backend::numa_vector<value_type> &D, Mask &&pressure, bool local) const {
            const ptrdiff_t n = K.nrows;
            const std::vector<char> &p = prm.pmask;

            parts r;
            r.W = std::make_shared<build_matrix>();
            r.L = std::make_shared<build_matrix>();
            r.Q = std::make_shared<build_matrix>();
            build_matrix &W = *r.W, &L = *r.L, &Q = *r.Q;

            W.set_size(n, K.ncols, true);
            L.set_size(n, K.ncols, true);
            Q.set_size(n, K.ncols, true);

#pragma omp parallel for
            for(ptrdiff_t i = 0; i < n; ++i) {
                ptrdiff_t up = 0, l = 0;
                for(ptrdiff_t j = K.ptr[i], e = K.ptr[i+1]; j < e; ++j) {
                    const ptrdiff_t c = K.col[j];
                    if (pressure(c)) {
                        if (!p[i]) ++up;
                    } else if (!local || c != i) {
                        ++l;
                    }
                }
                W.ptr[i+1] = up;
                L.ptr[i+1] = l;
                Q.ptr[i+1] = K.ptr[i+1] - K.ptr[i] - up;
            }

            W.set_nonzeros(W.scan_row_sizes());
            L.set_nonzeros(L.scan_row_sizes());
            Q.set_nonzeros(Q.scan_row_sizes());

#pragma omp parallel for
            for(ptrdiff_t i = 0; i < n; ++i) {
                ptrdiff_t w = W.ptr[i], l = L.ptr[i], q = Q.ptr[i];
                for(ptrdiff_t j = K.ptr[i], e = K.ptr[i+1]; j < e; ++j) {
                    const ptrdiff_t  c = K.col[j];
                    const value_type v = K.val[j];
                    const bool pc = pressure(c);

                    if (pc && !p[i]) {
                        W.col[w] = c;
                        W.val[w] = D[i] * v;
                        ++w;
                        continue;
                    }
                    if (!pc && !(local && c == i)) {
                        L.col[l] = c;
                        L.val[l] = v;
                        ++l;
                    }
                    Q.col[q] = c;
                    Q.val[q] = v;
                    ++q;
                }
            }

            return r;
        }

        friend std::ostream& operator<<(std::ostream &os, const pressure_transform &p) {
            return os << "Pressure transform\n\n" << *p.P << std::endl;
        }
};

} // namespace mpi
} // namespace amgcl

#endif
