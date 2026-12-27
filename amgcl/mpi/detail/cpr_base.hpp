#ifndef AMGCL_MPI_DETAIL_CPR_BASE_HPP
#define AMGCL_MPI_DETAIL_CPR_BASE_HPP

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
 * \file   amgcl/mpi/detail/cpr_base.hpp
 * \brief  Common part of the distributed two stage (CPR) preconditioners.
 */

#include <algorithm>
#include <memory>
#include <type_traits>
#include <utility>
#include <vector>

#include <amgcl/backend/builtin.hpp>
#include <amgcl/util.hpp>
#include <amgcl/value_type/interface.hpp>
#include <amgcl/mpi/util.hpp>
#include <amgcl/mpi/distributed_matrix.hpp>
#include <amgcl/mpi/detail/rebuild.hpp>

namespace amgcl {
namespace mpi {
namespace detail {

/// Common part of the distributed CPR preconditioners.
/**
 * The derived classes provide the weights used to combine the equations of a
 * cell into the pressure one. The system matrix may have either scalar or
 * block values.
 */
template <class PPrecond, class SPrecond>
class cpr_base {
    static_assert(
            math::static_rows<typename PPrecond::backend_type::value_type>::value == 1,
            "Pressure backend should have scalar value type!"
            );

    static_assert(
            backend::backends_compatible<
                typename PPrecond::backend_type,
                typename SPrecond::backend_type
                >::value,
            "Backends for pressure and flow preconditioners should coincide!"
            );

    public:
        typedef typename SPrecond::backend_type backend_type;
        typedef typename PPrecond::backend_type backend_type_p;

        typedef typename backend_type::value_type          value_type;
        typedef typename math::scalar_of<value_type>::type scalar_type;
        typedef typename math::element_of<value_type>::type element_type;
        typedef typename backend_type::vector              vector;
        typedef typename backend_type::params              backend_params;
        typedef distributed_matrix<backend_type>           matrix;
        typedef typename backend::builtin<value_type>::matrix build_matrix;

        typedef typename backend_type_p::value_type        value_type_p;
        typedef typename backend_type_p::matrix            bmatrix_p;
        typedef typename backend_type_p::vector            vector_p;
        typedef distributed_matrix<backend_type_p>         matrix_p;
        typedef typename backend::builtin<value_type_p>::matrix build_matrix_p;

        template <class Vec1, class Vec2>
        void apply(const Vec1 &rhs, Vec2 &&x) const {
            const auto one  = math::identity<scalar_type>();
            const auto zero = math::zero<scalar_type>();

            AMGCL_TIC("sprecond");
            S->apply(rhs, x);
            AMGCL_TOC("sprecond");
            backend::residual(rhs, S->system_matrix(), x, *rs);

            backend::spmv(one, *Fpp, *rs, zero, *rp);
            AMGCL_TIC("pprecond");
            P->apply(*rp, *xp);
            AMGCL_TOC("pprecond");

            backend::spmv(one, *Scatter, *xp, one, x);
        }

        std::shared_ptr<matrix> system_matrix_ptr() const {
            return S->system_matrix_ptr();
        }

        const matrix& system_matrix() const {
            return S->system_matrix();
        }

        const PPrecond& pprecond() const { return *P; }
        const SPrecond& sprecond() const { return *S; }

    protected:
        /// Data of a single cell used to find the weights of its equations.
        struct cell {
            int B;
            std::vector<element_type> dia; ///< Diagonal block (by rows).
            std::vector<scalar_type>  off; ///< Sums of the off-diagonal pressure couplings for each equation.
            std::vector<scalar_type>  top; ///< Sums of the couplings to each unknown in the pressure equation.

            explicit cell(int B) : B(B), dia(B * B), off(B), top(B) {}

            void clear() {
                std::fill(dia.begin(), dia.end(), math::zero<element_type>());
                std::fill(off.begin(), off.end(), math::zero<scalar_type>());
                std::fill(top.begin(), top.end(), math::zero<scalar_type>());
            }
        };

        static const bool is_scalar = math::static_rows<value_type>::value == 1;

        communicator comm;
        size_t n;

        std::shared_ptr<PPrecond> P;
        std::shared_ptr<SPrecond> S;

        std::shared_ptr<bmatrix_p> Fpp, Scatter;
        std::shared_ptr<vector_p> rp, xp;
        std::shared_ptr<vector>   rs;

        cpr_base(communicator comm, size_t n) : comm(comm), n(n) {}

        /// Number of the unknowns in a cell.
        static int cell_size(int block_size) {
            return is_scalar ? block_size : math::static_rows<value_type>::value;
        }

        template <class Weights>
        void init(std::shared_ptr<matrix> K,
                const typename PPrecond::params &pprm,
                const typename SPrecond::params &sprm,
                int block_size, size_t active_rows,
                const Weights &weights, const backend_params &bprm)
        {
            const int B = cell_size(block_size);
            const ptrdiff_t N = active_rows ? active_rows : n;

            pattern = pattern_hash(*K);

            comm.check(N <= static_cast<ptrdiff_t>(n) && (!is_scalar || N % B == 0),
                    "CPR: number of active rows should be divisible by the block size");

            const ptrdiff_t np = is_scalar ? N / B : N;

            std::shared_ptr<build_matrix_p> fpp;
            std::shared_ptr<matrix_p> App;
            std::tie(fpp, App) = pressure_system(*K, B, N, weights);

            auto scatter = std::make_shared<build_matrix_p>();
            const ptrdiff_t ns = is_scalar ? n : n * B;
            scatter->set_size(ns, np);
            scatter->set_nonzeros(np);
            scatter->ptr[0] = 0;
#pragma omp parallel for
            for(ptrdiff_t i = 0; i < ns; ++i)
                scatter->ptr[i+1] = std::min(np, i / B + 1);
#pragma omp parallel for
            for(ptrdiff_t ip = 0; ip < np; ++ip) {
                scatter->col[ip] = ip;
                scatter->val[ip] = math::identity<value_type_p>();
            }

            AMGCL_TIC("pprecond");
            P = std::make_shared<PPrecond>(comm, App, pprm, bprm);
            AMGCL_TOC("pprecond");
            AMGCL_TIC("sprecond");
            S = std::make_shared<SPrecond>(comm, K, sprm, bprm);
            AMGCL_TOC("sprecond");

            Fpp     = backend_type_p::copy_matrix(fpp, bprm);
            Scatter = backend_type_p::copy_matrix(scatter, bprm);

            rp = backend_type_p::create_vector(np, bprm);
            xp = backend_type_p::create_vector(np, bprm);
            rs = backend_type::create_vector(n, bprm);
        }

        /// Updates the global preconditioner, and optionally the restriction.
        template <class Weights>
        void update(std::shared_ptr<matrix> K, bool update_transfer_ops,
                const typename SPrecond::params &sprm,
                int block_size, size_t active_rows,
                const Weights &weights, const backend_params &bprm)
        {
            if (update_transfer_ops) {
                const int B = cell_size(block_size);
                const ptrdiff_t N  = active_rows ? active_rows : n;
                const ptrdiff_t np = is_scalar ? N / B : N;

                ghosts g(comm, *K, B, N);
                auto fpp = restriction(np, B);

#pragma omp parallel
                {
                    cell c(B);
#pragma omp for
                    for(ptrdiff_t ip = 0; ip < np; ++ip) {
                        collect(*K, g, ip, N, c);
                        weights(ip, c, fpp->val + ip * B);
                    }
                }

                Fpp = backend_type_p::copy_matrix(fpp, bprm);
            }

            S = std::make_shared<SPrecond>(comm, K, sprm, bprm);
        }

        /// Updates everything for the new values of the system matrix.
        /** Returns false if the nonzero pattern has changed in any of the processes. */
        template <class Weights>
        bool rebuild(std::shared_ptr<matrix> K,
                const typename PPrecond::params &pprm,
                const typename SPrecond::params &sprm,
                int block_size, size_t active_rows,
                const Weights &weights, const backend_params &bprm)
        {
            const int same = K->loc_rows() == static_cast<ptrdiff_t>(n) && pattern_hash(*K) == pattern;
            if (!comm.reduce(MPI_MIN, same)) return false;

            AMGCL_TIC("rebuild");
            std::shared_ptr<build_matrix_p> fpp;
            std::shared_ptr<matrix_p> App;
            std::tie(fpp, App) = pressure_system(*K,
                    cell_size(block_size), active_rows ? active_rows : n, weights);

            AMGCL_TIC("pprecond");
            amgcl::detail::rebuild_or_create(P, App, bprm, [&]() {
                    return std::make_shared<PPrecond>(comm, App, pprm, bprm); });
            AMGCL_TOC("pprecond");
            AMGCL_TIC("sprecond");
            amgcl::detail::rebuild_or_create(S, K, bprm, [&]() {
                    return std::make_shared<SPrecond>(comm, K, sprm, bprm); });
            AMGCL_TOC("sprecond");

            Fpp = backend_type_p::copy_matrix(fpp, bprm);
            AMGCL_TOC("rebuild");

            return true;
        }

    private:
        std::uint64_t pattern;

        // Global numbers of the pressure unknowns for the remote columns.
        struct ghosts {
            std::vector<ptrdiff_t> cell; // -1 when the row is not active
            std::vector<int>       unknown;

            ghosts(communicator comm, const matrix &K, int B, ptrdiff_t N)
                : cell(K.cpat().recv.count()), unknown(K.cpat().recv.count())
            {
                const std::vector<ptrdiff_t> rows   = comm.exclusive_sum(K.loc_rows());
                const std::vector<ptrdiff_t> active = comm.exclusive_sum(N);
                const int b = is_scalar ? B : 1;

                const auto &C = K.cpat();
                for(size_t i = 0; i < C.recv.nbr.size(); ++i) {
                    const int d = C.recv.nbr[i];
                    for(ptrdiff_t k = C.recv.ptr[i]; k < C.recv.ptr[i+1]; ++k) {
                        const ptrdiff_t r = C.remote_columns()[k] - rows[d];

                        cell[k] = r < active[d+1] - active[d] ? (active[d] + r) / b : -1;
                        unknown[k] = static_cast<int>(r % b);
                    }
                }
            }
        };

        // Returns the restriction and the pressure matrix.
        template <class Weights>
        std::tuple<std::shared_ptr<build_matrix_p>, std::shared_ptr<matrix_p>>
        pressure_system(const matrix &K, int B, ptrdiff_t N, const Weights &weights) const
        {
            const ptrdiff_t np = is_scalar ? N / B : N;

            ghosts g(comm, K, B, N);

            auto fpp = restriction(np, B);
            auto a_loc = std::make_shared<build_matrix_p>();
            auto a_rem = std::make_shared<build_matrix_p>();

            a_loc->set_size(np, np, true);
            a_rem->set_size(np, 0,  true);

            typedef std::vector< std::pair<ptrdiff_t, value_type_p> > row;

#pragma omp parallel
            {
                cell c(B);
                row loc, rem;

#pragma omp for
                for(ptrdiff_t ip = 0; ip < np; ++ip) {
                    collect(K, g, ip, N, c);
                    weights(ip, c, fpp->val + ip * B);
                    pressure_row(K, g, ip, N, B, fpp->val + ip * B, loc, rem);
                    a_loc->ptr[ip+1] = loc.size();
                    a_rem->ptr[ip+1] = rem.size();
                }
            }

            a_loc->set_nonzeros(a_loc->scan_row_sizes());
            a_rem->set_nonzeros(a_rem->scan_row_sizes());

#pragma omp parallel
            {
                row loc, rem;

#pragma omp for
                for(ptrdiff_t ip = 0; ip < np; ++ip) {
                    pressure_row(K, g, ip, N, B, fpp->val + ip * B, loc, rem);
                    copy_row(loc, *a_loc, ip);
                    copy_row(rem, *a_rem, ip);
                }
            }

            return std::make_tuple(fpp, std::make_shared<matrix_p>(comm, a_loc, a_rem));
        }

        std::shared_ptr<build_matrix_p> restriction(ptrdiff_t np, int B) const {
            auto fpp = std::make_shared<build_matrix_p>();
            fpp->set_size(np, is_scalar ? n : n * B);
            fpp->set_nonzeros(np * B);
            fpp->ptr[0] = 0;
#pragma omp parallel for
            for(ptrdiff_t ip = 0; ip < np; ++ip) {
                fpp->ptr[ip+1] = (ip + 1) * B;
                for(int i = 0; i < B; ++i) fpp->col[ip * B + i] = ip * B + i;
            }
            return fpp;
        }

        // Calls f(is_local, cell, equation, unknown, value) for each of the
        // scalar nonzeros in the active part of the cell equations.
        template <class F>
        static void visit(const matrix &K, const ghosts &g, ptrdiff_t ip, ptrdiff_t N, int B, F &&f) {
            visit(K, g, ip, N, B, f, std::integral_constant<bool, is_scalar>());
        }

        template <class F>
        static void visit(const matrix &K, const ghosts &g, ptrdiff_t ip, ptrdiff_t N, int B, F &f, std::true_type) {
            const auto &C = K.cpat();
            for(int i = 0; i < B; ++i) {
                for(auto a = K.local()->row_begin(ip * B + i); a; ++a)
                    if (a.col() < N) f(true, a.col() / B, i, static_cast<int>(a.col() % B), a.value());

                for(auto a = K.remote()->row_begin(ip * B + i); a; ++a) {
                    const int k = C.local_index(a.col());
                    if (g.cell[k] >= 0) f(false, g.cell[k], i, g.unknown[k], a.value());
                }
            }
        }

        template <class F>
        static void visit(const matrix &K, const ghosts &g, ptrdiff_t ip, ptrdiff_t N, int B, F &f, std::false_type) {
            const auto &C = K.cpat();
            for(auto a = K.local()->row_begin(ip); a; ++a) {
                if (a.col() >= N) continue;
                const value_type v = a.value();
                for(int i = 0; i < B; ++i)
                    for(int j = 0; j < B; ++j) f(true, a.col(), i, j, v(i,j));
            }

            for(auto a = K.remote()->row_begin(ip); a; ++a) {
                const ptrdiff_t c = g.cell[C.local_index(a.col())];
                if (c < 0) continue;
                const value_type v = a.value();
                for(int i = 0; i < B; ++i)
                    for(int j = 0; j < B; ++j) f(false, c, i, j, v(i,j));
            }
        }

        static void collect(const matrix &K, const ghosts &g, ptrdiff_t ip, ptrdiff_t N, cell &c) {
            c.clear();
            visit(K, g, ip, N, c.B, [&](bool local, ptrdiff_t col, int i, int j, const element_type &v) {
                const bool diagonal = local && col == ip;
                if (diagonal) c.dia[i * c.B + j] = v;
                if (i == 0) c.top[j] += math::norm(v);
                if (j == 0 && !diagonal) c.off[i] += math::norm(v);
            });
        }

        // Row of the pressure matrix. The nonzero pattern is that of the cells.
        template <class Row>
        static void pressure_row(const matrix &K, const ghosts &g, ptrdiff_t ip, ptrdiff_t N, int B,
                const value_type_p *d, Row &loc, Row &rem)
        {
            loc.clear();
            rem.clear();

            visit(K, g, ip, N, B, [&](bool local, ptrdiff_t col, int i, int j, const element_type &v) {
                const value_type_p a = j ? math::zero<value_type_p>() : static_cast<value_type_p>(d[i] * v);
                Row &r = local ? loc : rem;
                if (!r.empty() && r.back().first == col)
                    r.back().second += a;
                else
                    r.emplace_back(col, a);
            });

            merge(loc);
            merge(rem);
        }

        // Sorts the row and sums the duplicates.
        template <class Row>
        static void merge(Row &r) {
            typedef typename Row::value_type entry;
            std::stable_sort(r.begin(), r.end(),
                    [](const entry &a, const entry &b) { return a.first < b.first; });

            size_t head = 0;
            for(size_t j = 0; j < r.size(); ++j) {
                if (head && r[head-1].first == r[j].first)
                    r[head-1].second += r[j].second;
                else
                    r[head++] = r[j];
            }
            r.resize(head);
        }

        template <class Row>
        static void copy_row(const Row &r, build_matrix_p &A, ptrdiff_t i) {
            ptrdiff_t head = A.ptr[i];
            for(const auto &e : r) {
                A.col[head] = e.first;
                A.val[head] = e.second;
                ++head;
            }
        }
};

} // namespace detail
} // namespace mpi
} // namespace amgcl

#endif
