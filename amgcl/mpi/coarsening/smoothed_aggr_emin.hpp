#ifndef AMGCL_MPI_COARSENING_SMOOTHED_AGGR_EMIN_HPP
#define AMGCL_MPI_COARSENING_SMOOTHED_AGGR_EMIN_HPP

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
 * \file   amgcl/mpi/coarsening/smoothed_aggr_emin.hpp
 * \brief  Distributed smoothed aggregation with energy minimization.
 */

#include <algorithm>
#include <limits>
#include <memory>
#include <tuple>
#include <vector>

#include <amgcl/backend/builtin.hpp>
#include <amgcl/coarsening/detail/galerkin.hpp>
#include <amgcl/util.hpp>
#include <amgcl/mpi/util.hpp>
#include <amgcl/mpi/distributed_matrix.hpp>
#include <amgcl/mpi/coarsening/detail/galerkin.hpp>
#include <amgcl/mpi/coarsening/pmis.hpp>

namespace amgcl {
namespace mpi {
namespace coarsening {

/// Distributed smoothed aggregation with energy minimization.
/**
 * \sa amgcl::coarsening::smoothed_aggr_emin
 * \sa \cite Sala2008
 */
template <class Backend>
struct smoothed_aggr_emin {
    typedef typename Backend::value_type value_type;
    typedef typename math::scalar_of<value_type>::type scalar_type;
    typedef backend::crs<value_type>     build_matrix;
    typedef distributed_matrix<Backend>  matrix;

    struct params {
        // aggregation params
        typedef typename pmis<Backend>::params aggr_params;
        aggr_params aggr;

        params() {}

#ifndef AMGCL_NO_BOOST
        params(const boost::property_tree::ptree &p)
            : AMGCL_PARAMS_IMPORT_CHILD(p, aggr)
        {
            check_params(p, {"aggr"});
        }

        void get(boost::property_tree::ptree &p, const std::string &path) const {
            AMGCL_PARAMS_EXPORT_CHILD(p, path, aggr);
        }
#endif
    } prm;

    smoothed_aggr_emin(const params &prm = params()) : prm(prm) {}

    std::tuple< std::shared_ptr<matrix>, std::shared_ptr<matrix> >
    transfer_operators(const matrix &A) {
        AMGCL_TIC("aggregates");
        pmis<Backend> aggr(A, prm.aggr);
        prm.aggr.eps_strong *= 0.5;
        AMGCL_TOC("aggregates");

        AMGCL_TIC("interpolation");
        std::vector<value_type> dinv;
        auto Af = filter(A, *aggr.conn, dinv);

        std::vector<value_type> omega;
        auto P = interpolation(*Af, dinv, *aggr.p_tent, omega);
        auto R = restriction  (*Af, dinv, *aggr.p_tent, omega);
        AMGCL_TOC("interpolation");

        return std::make_tuple(P, R);
    }

    std::shared_ptr<matrix>
    coarse_operator(const matrix &A, const matrix &P, const matrix &R) const {
        return detail::galerkin(A, P, R);
    }

    /// Same as above, but reuses the sparsity patterns saved in the workspace.
    std::shared_ptr<matrix>
    coarse_operator(const matrix &A, const matrix &P, const matrix &R,
            detail::galerkin_workspace<Backend> &w) const
    {
        return w(A, P, R);
    }

    private:
        // Lumps the weak connections to the diagonal.
        template <class Conn>
        static std::shared_ptr<matrix> filter(
                const matrix &A, const Conn &conn, std::vector<value_type> &dinv)
        {
            const build_matrix &A_loc = *A.local();
            const build_matrix &A_rem = *A.remote();
            const auto &S_loc = *conn.local();
            const auto &S_rem = *conn.remote();

            const ptrdiff_t n = A.loc_rows();

            auto f_loc = std::make_shared<build_matrix>();
            auto f_rem = std::make_shared<build_matrix>();

            f_loc->set_size(n, A.loc_cols(), true);
            f_rem->set_size(n, 0, true);

            dinv.resize(n);

#pragma omp parallel for
            for(ptrdiff_t i = 0; i < n; ++i) {
                // The diagonal is always there.
                ptrdiff_t loc_width = 1, rem_width = 0;
                for(ptrdiff_t j = A_loc.ptr[i], e = A_loc.ptr[i+1]; j < e; ++j)
                    if (A_loc.col[j] != i && S_loc.val[j]) ++loc_width;
                for(ptrdiff_t j = A_rem.ptr[i], e = A_rem.ptr[i+1]; j < e; ++j)
                    if (S_rem.val[j]) ++rem_width;
                f_loc->ptr[i+1] = loc_width;
                f_rem->ptr[i+1] = rem_width;
            }

            f_loc->set_nonzeros(f_loc->scan_row_sizes());
            f_rem->set_nonzeros(f_rem->scan_row_sizes());

#pragma omp parallel for
            for(ptrdiff_t i = 0; i < n; ++i) {
                ptrdiff_t loc_head = f_loc->ptr[i];
                ptrdiff_t rem_head = f_rem->ptr[i];
                const ptrdiff_t dia_pos = loc_head++;

                value_type dia = math::zero<value_type>();

                for(ptrdiff_t j = A_loc.ptr[i], e = A_loc.ptr[i+1]; j < e; ++j) {
                    if (A_loc.col[j] == i || !S_loc.val[j]) {
                        dia += A_loc.val[j];
                    } else {
                        f_loc->col[loc_head] = A_loc.col[j];
                        f_loc->val[loc_head] = A_loc.val[j];
                        ++loc_head;
                    }
                }

                for(ptrdiff_t j = A_rem.ptr[i], e = A_rem.ptr[i+1]; j < e; ++j) {
                    if (!S_rem.val[j]) {
                        dia += A_rem.val[j];
                    } else {
                        f_rem->col[rem_head] = A_rem.col[j];
                        f_rem->val[rem_head] = A_rem.val[j];
                        ++rem_head;
                    }
                }

                f_loc->col[dia_pos] = i;
                f_loc->val[dia_pos] = dia;

                // Do not smooth the row when nothing is left of its diagonal.
                dinv[i] = math::is_zero(dia) ? dia : static_cast<value_type>(math::inverse(dia));
            }

            return std::make_shared<matrix>(A.comm(), f_loc, f_rem);
        }

        // Values of the ghosts by their owners.
        static std::vector<value_type> ghosts(
                const comm_pattern<Backend> &C, const std::vector<value_type> &x)
        {
            std::vector<value_type> send(C.send.count()), recv(C.recv.count());
            for(size_t i = 0; i < send.size(); ++i) send[i] = x[C.send.col[i]];
            C.exchange(send.data(), recv.data());
            return recv;
        }

        // Adds the contributions made to the ghosts to the owners of those.
        template <class T>
        static void accumulate(
                const comm_pattern<Backend> &C,
                const std::vector<T> &ghost, std::vector<T> &x)
        {
            std::vector<T> recv(C.send.count());
            C.reverse_exchange(ghost.data(), recv.data());
            for(size_t i = 0; i < recv.size(); ++i) x[C.send.col[i]] += recv[i];
        }

        // Scales rows with d.
        static void scale_rows(const std::vector<value_type> &d, build_matrix &A) {
#pragma omp parallel for
            for(ptrdiff_t i = 0; i < static_cast<ptrdiff_t>(A.nrows); ++i)
                for(ptrdiff_t j = A.ptr[i], e = A.ptr[i+1]; j < e; ++j)
                    A.val[j] = d[i] * A.val[j];
        }

        // Columnwise scalar products (A, B) and (B, B). The rows are sorted.
        // Columns of the matrices are converted with the ca and cb.
        template <class ColA, class ColB>
        static void column_products(
                const build_matrix &A, const build_matrix &B,
                const ColA &ca, const ColB &cb,
                std::vector<value_type> &ab, std::vector<value_type> &bb)
        {
            for(ptrdiff_t i = 0, n = A.nrows; i < n; ++i) {
                ptrdiff_t ja = A.ptr[i], ea = A.ptr[i+1];
                for(ptrdiff_t jb = B.ptr[i], eb = B.ptr[i+1]; jb < eb; ++jb) {
                    const value_type v = B.val[jb];
                    bb[cb(B.col[jb])] += v * v;

                    while(ja < ea && A.col[ja] < B.col[jb]) ++ja;
                    if (ja < ea && A.col[ja] == B.col[jb])
                        ab[ca(A.col[ja])] += A.val[ja] * v;
                }
            }
        }

        // Adds T to A, the pattern of T is contained in the one of A.
        static void add(const build_matrix &T, build_matrix &A) {
#pragma omp parallel for
            for(ptrdiff_t i = 0; i < static_cast<ptrdiff_t>(A.nrows); ++i) {
                ptrdiff_t j = A.ptr[i], e = A.ptr[i+1];
                for(ptrdiff_t k = T.ptr[i]; k < static_cast<ptrdiff_t>(T.ptr[i+1]); ++k) {
                    while(j < e && A.col[j] < T.col[k]) ++j;
                    if (j < e && A.col[j] == T.col[k]) A.val[j] += T.val[k];
                }
            }
        }

        // Squared norms of the columns of the tentative prolongation T, and of
        // those after the smoothing, T - D^-1 AP Omega. The rows are sorted.
        // Columns of the matrices are converted with the col.
        template <class ColC>
        static void column_norms(
                const build_matrix &T, const build_matrix &AP,
                const std::vector<value_type> &dinv, const std::vector<value_type> &omega,
                const ColC &col, std::vector<scalar_type> &before, std::vector<scalar_type> &after)
        {
            for(ptrdiff_t i = 0, n = AP.nrows; i < n; ++i) {
                ptrdiff_t jt = T.ptr[i], et = T.ptr[i+1];
                for(ptrdiff_t j = AP.ptr[i], e = AP.ptr[i+1]; j < e; ++j) {
                    const ptrdiff_t c = col(AP.col[j]);
                    value_type v = -dinv[i] * AP.val[j] * omega[c];

                    while(jt < et && T.col[jt] < AP.col[j]) ++jt;
                    if (jt < et && T.col[jt] == AP.col[j]) {
                        const scalar_type t = math::norm(T.val[jt]);
                        before[c] += t * t;
                        v += T.val[jt];
                    }

                    const scalar_type t = math::norm(v);
                    after[c] += t * t;
                }
            }
        }

        // Disables smoothing of the columns that would vanish because of it.
        // See the shared memory version of the coarsening for the details.
        static void keep_nonzero_columns(
                const matrix &P_tent, const matrix &AP, const std::vector<value_type> &dinv,
                std::vector<value_type> &omega)
        {
            const auto &C = AP.cpat();
            const scalar_type zero = 0;

            std::vector<scalar_type> before(omega.size(), zero), after(omega.size(), zero);
            column_norms(sorted(*P_tent.local()), *AP.local(), dinv, omega,
                    [](ptrdiff_t c) { return c; }, before, after);

            {
                std::vector<scalar_type> before_rem(C.recv.count(), zero), after_rem(C.recv.count(), zero);
                column_norms(sorted(*P_tent.remote()), *AP.remote(), dinv, ghosts(C, omega),
                        [&C](ptrdiff_t c) { return C.local_index(c); }, before_rem, after_rem);

                accumulate(C, before_rem, before);
                accumulate(C, after_rem,  after);
            }

            const scalar_type eps = std::numeric_limits<scalar_type>::epsilon();
            for(size_t i = 0; i < omega.size(); ++i)
                if (after[i] <= eps * before[i]) omega[i] = math::zero<value_type>();
        }

        // P = P_tent - D^-1 A P_tent Omega
        static std::shared_ptr<matrix> interpolation(
                const matrix &A, const std::vector<value_type> &dinv, const matrix &P_tent,
                std::vector<value_type> &omega
                )
        {
            auto P = product(A, P_tent);
            sort_rows(*P);
            build_matrix &P_loc = *P->local();
            build_matrix &P_rem = *P->remote();

            // Minimizes the energy norm of each column:
            // omega = (AP, A D^-1 AP) / (A D^-1 AP, A D^-1 AP)
            std::shared_ptr<matrix> B;
            {
                matrix DAP(A.comm(),
                        std::make_shared<build_matrix>(P_loc),
                        std::make_shared<build_matrix>(P_rem));
                scale_rows(dinv, *DAP.local());
                scale_rows(dinv, *DAP.remote());
                B = product(A, DAP);
                sort_rows(*B);
            }

            const auto &Cp = P->cpat();
            const auto &Cb = B->cpat();

            const ptrdiff_t nc = P->loc_cols();
            const value_type zero = math::zero<value_type>();

            std::vector<value_type> denum(nc, zero);
            omega.assign(nc, zero);

            auto same = [](ptrdiff_t c) { return c; };
            column_products(P_loc, *B->local(), same, same, omega, denum);

            {
                std::vector<value_type> omega_rem(Cp.recv.count(), zero);
                std::vector<value_type> denum_rem(Cb.recv.count(), zero);

                column_products(P_rem, *B->remote(),
                        [&Cp](ptrdiff_t c) { return Cp.local_index(c); },
                        [&Cb](ptrdiff_t c) { return Cb.local_index(c); },
                        omega_rem, denum_rem);

                accumulate(Cp, omega_rem, omega);
                accumulate(Cb, denum_rem, denum);
            }

            for(ptrdiff_t i = 0; i < nc; ++i)
                omega[i] = math::is_zero(denum[i]) ? zero
                    : static_cast<value_type>(math::inverse(denum[i]) * omega[i]);

            keep_nonzero_columns(P_tent, *P, dinv, omega);

            const std::vector<value_type> omega_rem = ghosts(Cp, omega);

#pragma omp parallel for
            for(ptrdiff_t i = 0; i < static_cast<ptrdiff_t>(P_loc.nrows); ++i) {
                const value_type d = -dinv[i];
                for(ptrdiff_t j = P_loc.ptr[i], e = P_loc.ptr[i+1]; j < e; ++j)
                    P_loc.val[j] = d * P_loc.val[j] * omega[P_loc.col[j]];
                for(ptrdiff_t j = P_rem.ptr[i], e = P_rem.ptr[i+1]; j < e; ++j)
                    P_rem.val[j] = d * P_rem.val[j] * omega_rem[Cp.local_index(P_rem.col[j])];
            }

            add_tentative(P_tent, *P);
            return P;
        }

        // R = R_tent - Omega R_tent A D^-1
        static std::shared_ptr<matrix> restriction(
                const matrix &A, const std::vector<value_type> &dinv, const matrix &P_tent,
                const std::vector<value_type> &omega
                )
        {
            auto R_tent = transpose(P_tent);
            auto R = product(*R_tent, A);
            sort_rows(*R);

            build_matrix &R_loc = *R->local();
            build_matrix &R_rem = *R->remote();
            const auto &C = R->cpat();

            const std::vector<value_type> dinv_rem = ghosts(C, dinv);

#pragma omp parallel for
            for(ptrdiff_t i = 0; i < static_cast<ptrdiff_t>(R_loc.nrows); ++i) {
                const value_type w = -omega[i];
                for(ptrdiff_t j = R_loc.ptr[i], e = R_loc.ptr[i+1]; j < e; ++j)
                    R_loc.val[j] = w * dinv[R_loc.col[j]] * R_loc.val[j];
                for(ptrdiff_t j = R_rem.ptr[i], e = R_rem.ptr[i+1]; j < e; ++j)
                    R_rem.val[j] = w * dinv_rem[C.local_index(R_rem.col[j])] * R_rem.val[j];
            }

            add_tentative(*R_tent, *R);
            return R;
        }

        static void add_tentative(const matrix &T, matrix &A) {
            add(sorted(*T.local()),  *A.local());
            add(sorted(*T.remote()), *A.remote());
        }

        static build_matrix sorted(const build_matrix &A) {
            build_matrix S(A);
            backend::sort_rows(S);
            return S;
        }
};

template <class Backend>
unsigned block_size(const smoothed_aggr_emin<Backend> &c) {
    return c.prm.aggr.block_size;
}

/// The near null-space vectors for the next level (follow the matrix rows).
template <class Backend>
amgcl::coarsening::nullspace_params* near_nullspace(smoothed_aggr_emin<Backend> &c) {
    return &c.prm.aggr.nullspace;
}

} // namespace coarsening
} // namespace mpi
} // namespace amgcl

#endif
