#ifndef AMGCL_MPI_COARSENING_PMIS_HPP
#define AMGCL_MPI_COARSENING_PMIS_HPP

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
 * \file   amgcl/mpi/coarsening/pmis.hpp
 * \author Denis Demidov <dennis.demidov@gmail.com>
 * \brief  Distributed PMIS aggregation.
 */

#include <algorithm>
#include <tuple>
#include <memory>
#include <numeric>
#include <cassert>

#include <amgcl/backend/builtin.hpp>
#include <amgcl/util.hpp>
#include <amgcl/mpi/util.hpp>
#include <amgcl/mpi/distributed_matrix.hpp>
#include <amgcl/coarsening/tentative_prolongation.hpp>
#include <amgcl/coarsening/detail/strength.hpp>
#include <amgcl/coarsening/detail/mis2_priority.hpp>

namespace amgcl {
namespace mpi {
namespace coarsening {

template <class Backend>
struct pmis {
    typedef typename Backend::value_type value_type;
    typedef typename math::scalar_of<value_type>::type scalar_type;
    typedef distributed_matrix<Backend> matrix;
    typedef comm_pattern<Backend> CommPattern;
    typedef backend::crs<value_type> build_matrix;
    typedef backend::builtin<char> bool_backend;
    typedef backend::crs<char>     bool_matrix;


    struct params {
        /// Near nullspace parameters.
        amgcl::coarsening::nullspace_params nullspace;

        // Strong connectivity threshold
        scalar_type eps_strong;

        // Symmetrize the matrix before looking for the strong connections
        // (enabled by default), see amgcl::coarsening::plain_aggregates::params.
        bool        symmetrize;

        // Threshold for the signed definition of the strong connections, see
        // amgcl::coarsening::plain_aggregates::params.
        float       eps_signed;

        // Build the aggregates around a maximal independent set of distance two
        // (disabled by default), see amgcl::coarsening::plain_aggregates::params.
        /*
         * Does not need the square of the connectivity graph, which makes the
         * setup cheaper: only the values for the adjacent variables of the other
         * processes are exchanged. The processes do not wait for each other, and
         * the aggregates do not depend on how the matrix is split between the
         * processes (as long as the order of the variables is the same).
         */
        bool        mis2;

        // Block size for non-scalar problems.
        unsigned    block_size;

        params() : eps_strong(0.08), symmetrize(true), eps_signed(0), mis2(false), block_size(1) { }

#ifndef AMGCL_NO_BOOST
        params(const boost::property_tree::ptree &p)
            : AMGCL_PARAMS_IMPORT_CHILD(p, nullspace),
              AMGCL_PARAMS_IMPORT_VALUE(p, eps_strong),
              AMGCL_PARAMS_IMPORT_VALUE(p, symmetrize),
              AMGCL_PARAMS_IMPORT_VALUE(p, eps_signed),
              AMGCL_PARAMS_IMPORT_VALUE(p, mis2),
              AMGCL_PARAMS_IMPORT_VALUE(p, block_size)
        {
            check_params(p, {"nullspace", "eps_strong", "symmetrize", "eps_signed", "mis2", "block_size"});
        }

        void get(boost::property_tree::ptree &p, const std::string &path) const {
            AMGCL_PARAMS_EXPORT_CHILD(p, path, nullspace);
            AMGCL_PARAMS_EXPORT_VALUE(p, path, eps_strong);
            AMGCL_PARAMS_EXPORT_VALUE(p, path, symmetrize);
            AMGCL_PARAMS_EXPORT_VALUE(p, path, eps_signed);
            AMGCL_PARAMS_EXPORT_VALUE(p, path, mis2);
            AMGCL_PARAMS_EXPORT_VALUE(p, path, block_size);
        }
#endif
    } &prm;

    std::shared_ptr< distributed_matrix<bool_backend> > conn;
    std::shared_ptr< matrix > p_tent;

    pmis(const matrix &A, params &prm) : prm(prm) {
        ptrdiff_t n = A.loc_rows();
        std::vector<ptrdiff_t> state(n);
        std::vector<int>       owner(n);

        if (prm.block_size == 1) {
            conn = conn_strength(A);

            ptrdiff_t naggr = prm.mis2
                ? aggregates_mis2(*conn, state, owner)
                : aggregates(*conn, state, owner);
            p_tent = tentative_prolongation(A, naggr, state, owner);
        } else {
            typedef typename math::scalar_of<value_type>::type scalar;
            typedef backend::builtin<scalar> sbackend;

            ptrdiff_t np = n / prm.block_size;

            assert(np * prm.block_size == n && "Matrix size should be divisible by block_size");

            auto pw_loc = pointwise_matrix(*A.local(),  prm.block_size);
            auto pw_rem = pointwise_matrix(*A.remote(), prm.block_size);

            // The norms of the blocks have no sign.
            if (prm.eps_signed > 0) {
                amgcl::coarsening::detail::pointwise_traces(*A.local(),  prm.block_size, *pw_loc);
                amgcl::coarsening::detail::pointwise_traces(*A.remote(), prm.block_size, *pw_rem);
            }

            distributed_matrix<sbackend> A_pw(A.comm(), pw_loc, pw_rem);

            auto conn_pw = conn_strength(A_pw);

            std::vector<ptrdiff_t> state_pw(np);
            std::vector<int>       owner_pw(np);

            ptrdiff_t naggr = prm.mis2
                ? aggregates_mis2(*conn_pw, state_pw, owner_pw)
                : aggregates(*conn_pw, state_pw, owner_pw);

            conn = std::make_shared< distributed_matrix<bool_backend> >(
                    A.comm(), A.row_partition(), A.col_partition(),
                    expand_conn(*A.local(),  *A_pw.local(),  *conn_pw->local(),  prm.block_size),
                    expand_conn(*A.remote(), *A_pw.remote(), *conn_pw->remote(), prm.block_size)
                    );

#pragma omp parallel for
            for(ptrdiff_t ip = 0; ip < np; ++ip) {
                ptrdiff_t i = ip * prm.block_size;
                ptrdiff_t s = state_pw[ip];
                int       o = owner_pw[ip];

                for(unsigned k = 0; k < prm.block_size; ++k) {
                    state[i + k] = (s < 0) ? s : (s * prm.block_size + k);
                    owner[i + k] = o;
                }
            }

            p_tent = tentative_prolongation(A, naggr * prm.block_size, state, owner);
        }
    }

    std::shared_ptr< distributed_matrix<bool_backend> >
    squared_interface(const distributed_matrix<bool_backend> &A) {
        const comm_pattern<bool_backend> &C = A.cpat();

        bool_matrix &A_loc = *A.local();
        bool_matrix &A_rem = *A.remote();

        ptrdiff_t A_rows = A.loc_rows();

        ptrdiff_t A_beg = A.loc_col_shift();
        ptrdiff_t A_end = A_beg + A_rows;

        auto a_nbr = remote_rows(C, A, false);
        bool_matrix &A_nbr = *a_nbr;

        // Build mapping from global to local column numbers in the remote part of
        // the square matrix.
        mpi::detail::column_index rem_idx;
        rem_idx.insert(A_rem.nnz, A_rem.col);
        rem_idx.insert(A_nbr.nnz, A_nbr.col, A_beg, A_end);
        rem_idx.finalize();

        const ptrdiff_t n_rem_cols = rem_idx.size();

        // Build the product.
        auto s_loc = std::make_shared<bool_matrix>();
        auto s_rem = std::make_shared<bool_matrix>();

        bool_matrix &S_loc = *s_loc;
        bool_matrix &S_rem = *s_rem;

        S_loc.set_size(A_rows, A_rows, false);
        S_rem.set_size(A_rows, 0,      false);

        S_loc.ptr[0] = 0;
        S_rem.ptr[0] = 0;

        AMGCL_TIC("analyze");
#pragma omp parallel
        {
            std::vector<ptrdiff_t> loc_marker(A_rows,     -1);
            std::vector<ptrdiff_t> rem_marker(n_rem_cols, -1);

#pragma omp for
            for(ptrdiff_t ia = 0; ia < A_rows; ++ia) {
                ptrdiff_t loc_cols = 0;
                ptrdiff_t rem_cols = 0;

                for(ptrdiff_t ja = A_rem.ptr[ia], ea = A_rem.ptr[ia + 1]; ja < ea; ++ja) {
                    ptrdiff_t  ca = C.local_index(A_rem.col[ja]);

                    for(ptrdiff_t jb = A_nbr.ptr[ca], eb = A_nbr.ptr[ca+1]; jb < eb; ++jb) {
                        ptrdiff_t  cb = A_nbr.col[jb];

                        if (cb >= A_beg && cb < A_end) {
                            cb -= A_beg;

                            if (loc_marker[cb] != ia) {
                                loc_marker[cb]  = ia;
                                ++loc_cols;
                            }
                        } else {
                            cb = rem_idx.find(cb);

                            if (rem_marker[cb] != ia) {
                                rem_marker[cb]  = ia;
                                ++rem_cols;
                            }
                        }
                    }
                }

                for(ptrdiff_t ja = A_loc.ptr[ia], ea = A_loc.ptr[ia + 1]; ja < ea; ++ja) {
                    ptrdiff_t  ca = A_loc.col[ja];

                    for(ptrdiff_t jb = A_rem.ptr[ca], eb = A_rem.ptr[ca+1]; jb < eb; ++jb) {
                        ptrdiff_t  cb = rem_idx.find(A_rem.col[jb]);

                        if (rem_marker[cb] != ia) {
                            rem_marker[cb]  = ia;
                            ++rem_cols;
                        }
                    }

                }

                if (rem_cols) {
                    for(ptrdiff_t ja = A_loc.ptr[ia], ea = A_loc.ptr[ia + 1]; ja < ea; ++ja) {
                        ptrdiff_t  ca = A_loc.col[ja];

                        for(ptrdiff_t jb = A_loc.ptr[ca], eb = A_loc.ptr[ca+1]; jb < eb; ++jb) {
                            ptrdiff_t  cb = A_loc.col[jb];

                            if (loc_marker[cb] != ia) {
                                loc_marker[cb]  = ia;
                                ++loc_cols;
                            }
                        }

                    }
                }

                S_rem.ptr[ia + 1] = rem_cols;
                S_loc.ptr[ia + 1] = rem_cols ? loc_cols : 0;
            }
        }
        AMGCL_TOC("analyze");

        S_loc.set_nonzeros(S_loc.scan_row_sizes(), false);
        S_rem.set_nonzeros(S_rem.scan_row_sizes(), false);

        AMGCL_TIC("compute");
#pragma omp parallel
        {
            std::vector<ptrdiff_t> loc_marker(A_rows,     -1);
            std::vector<ptrdiff_t> rem_marker(n_rem_cols, -1);

#pragma omp for
            for(ptrdiff_t ia = 0; ia < A_rows; ++ia) {
                ptrdiff_t loc_beg = S_loc.ptr[ia];
                ptrdiff_t rem_beg = S_rem.ptr[ia];
                ptrdiff_t loc_end = loc_beg;
                ptrdiff_t rem_end = rem_beg;

                if (rem_beg == S_rem.ptr[ia+1]) continue;

                for(ptrdiff_t ja = A_loc.ptr[ia], ea = A_loc.ptr[ia + 1]; ja < ea; ++ja) {
                    ptrdiff_t  ca = A_loc.col[ja];

                    for(ptrdiff_t jb = A_loc.ptr[ca], eb = A_loc.ptr[ca+1]; jb < eb; ++jb) {
                        ptrdiff_t  cb = A_loc.col[jb];

                        if (loc_marker[cb] < loc_beg) {
                            loc_marker[cb] = loc_end;
                            S_loc.col[loc_end] = cb;
                            ++loc_end;
                        }
                    }

                    for(ptrdiff_t jb = A_rem.ptr[ca], eb = A_rem.ptr[ca+1]; jb < eb; ++jb) {
                        ptrdiff_t  gb = A_rem.col[jb];
                        ptrdiff_t  cb = rem_idx.find(gb);

                        if (rem_marker[cb] < rem_beg) {
                            rem_marker[cb] = rem_end;
                            S_rem.col[rem_end] = gb;
                            ++rem_end;
                        }
                    }
                }

                for(ptrdiff_t ja = A_rem.ptr[ia], ea = A_rem.ptr[ia + 1]; ja < ea; ++ja) {
                    ptrdiff_t  ca = C.local_index(A_rem.col[ja]);

                    for(ptrdiff_t jb = A_nbr.ptr[ca], eb = A_nbr.ptr[ca+1]; jb < eb; ++jb) {
                        ptrdiff_t  gb = A_nbr.col[jb];

                        if (gb >= A_beg && gb < A_end) {
                            ptrdiff_t cb = gb - A_beg;

                            if (loc_marker[cb] < loc_beg) {
                                loc_marker[cb] = loc_end;
                                S_loc.col[loc_end] = cb;
                                ++loc_end;
                            }
                        } else {
                            ptrdiff_t cb = rem_idx.find(gb);

                            if (rem_marker[cb] < rem_beg) {
                                rem_marker[cb] = rem_end;
                                S_rem.col[rem_end] = gb;
                                ++rem_end;
                            }
                        }
                    }
                }
            }
        }
        AMGCL_TOC("compute");

        return std::make_shared< distributed_matrix<bool_backend> >(
                A.comm(), A.row_partition(), A.col_partition(), s_loc, s_rem);
    }

    // Transposes the remote part of the matrix with the given values.
    /*
     * The elements a_ji for the local i and the remote j are stored by the
     * owners of the rows j.
     */
    template <class B, typename T>
    static std::shared_ptr< backend::crs<T> >
    transposed_remote(const distributed_matrix<B> &A, backend::numa_vector<T> &val) {
        typedef backend::builtin<T> Tbackend;

        const ptrdiff_t n = A.loc_rows();
        auto &A_rem = *A.remote();

        auto loc = std::make_shared< backend::crs<T> >();
        auto rem = std::make_shared< backend::crs<T> >();

        // The local part is not needed here.
        loc->set_size(n, n, true);
        loc->set_nonzeros(0);

        rem->own_data = false;
        rem->nrows = A_rem.nrows;
        rem->ncols = A_rem.ncols;
        rem->nnz   = A_rem.nnz;
        rem->ptr   = A_rem.ptr;
        rem->col   = A_rem.col;
        rem->val   = val.data();

        distributed_matrix<Tbackend> R(A.row_partition(),
                std::make_shared< comm_pattern<Tbackend> >(A.cpat()),
                A.glob_nonzeros(), loc, rem);

        auto t = transpose(R)->remote();
        backend::sort_rows(*t);
        return t;
    }

    // The default definition of the strong connections, s_loc and s_rem are set
    // for the local and the remote elements of the matrix.
    template <class B>
    void find_connections(const distributed_matrix<B> &A, char *s_loc, char *s_rem) const {
        namespace strength = amgcl::coarsening::detail;

        typedef typename B::value_type val_type;

        const backend::crs<val_type> &A_loc = *A.local();
        const backend::crs<val_type> &A_rem = *A.remote();
        const comm_pattern<B> &C = A.cpat();

        const ptrdiff_t   n           = A.loc_rows();
        const scalar_type eps_squared = prm.eps_strong * prm.eps_strong;
        const bool        symmetrize  = prm.symmetrize;

        // Squared magnitudes of the elements a_ji for the remote j.
        std::shared_ptr< backend::crs<scalar_type> > a_trn;
        if (symmetrize) {
            backend::numa_vector<scalar_type> val(A_rem.nnz, false);

#pragma omp parallel for
            for(ptrdiff_t j = 0; j < static_cast<ptrdiff_t>(A_rem.nnz); ++j)
                val[j] = strength::magnitude(static_cast<val_type>(A_rem.val[j] * A_rem.val[j]));

            a_trn = transposed_remote(A, val);
        }

        // a_ij is used instead of a_ji when the latter is not stored.
        auto squared = [](const val_type &v) -> scalar_type {
            return strength::magnitude(static_cast<val_type>(v * v));
        };

        auto transposed = [&](ptrdiff_t i, ptrdiff_t c, const val_type &v) -> scalar_type {
            const ptrdiff_t k = strength::find_element(*a_trn, i, c);
            return k < 0 ? squared(v) : a_trn->val[k];
        };

        auto d = backend::diagonal(A_loc);
        backend::numa_vector<val_type> &D = *d;

        std::vector<val_type> D_loc(C.send.count());
        std::vector<val_type> D_rem(C.recv.count());

        for(size_t i = 0, nv = C.send.count(); i < nv; ++i)
            D_loc[i] = D[C.send.col[i]];

        C.exchange(D_loc.data(), D_rem.data());

#pragma omp parallel
        {
            // Rows are visited in the ascending order, and so are the elements
            // of each column. This is cheaper than to look for every element.
            strength::transposed_elements< backend::crs<val_type> > trn(A_loc, symmetrize ? n : 0);

#pragma omp for schedule(static)
            for(ptrdiff_t i = 0; i < n; ++i) {
                val_type eps_dia_i = eps_squared * D[i];

                for(ptrdiff_t j = A_loc.ptr[i], e = A_loc.ptr[i+1]; j < e; ++j) {
                    ptrdiff_t c = A_loc.col[j];
                    val_type  v = A_loc.val[j];

                    s_loc[j] = (c == i) || (symmetrize
                        ? strength::symmetrized_strong<val_type>(eps_dia_i * D[c], v * v,
                            [&]() {
                                const ptrdiff_t k = trn.find(c, i);
                                return squared(k < 0 ? v : A_loc.val[k]);
                            })
                        : (eps_dia_i * D[c] < v * v));
                }

                for(ptrdiff_t j = A_rem.ptr[i], e = A_rem.ptr[i+1]; j < e; ++j) {
                    ptrdiff_t c = C.local_index(A_rem.col[j]);
                    val_type  v = A_rem.val[j];

                    s_rem[j] = symmetrize
                        ? strength::symmetrized_strong<val_type>(eps_dia_i * D_rem[c], v * v,
                            [&]() { return transposed(i, A_rem.col[j], v); })
                        : (eps_dia_i * D_rem[c] < v * v);
                }
            }
        }
    }

    // Same as above for the signed definition.
    template <class B>
    void find_signed_connections(const distributed_matrix<B> &A, char *s_loc, char *s_rem) const {
        namespace strength = amgcl::coarsening::detail;

        typedef typename B::value_type val_type;

        const backend::crs<val_type> &A_loc = *A.local();
        const backend::crs<val_type> &A_rem = *A.remote();
        const ptrdiff_t n = A.loc_rows();

        auto d = backend::diagonal(A_loc);
        backend::numa_vector<val_type> &D = *d;

        // The criterion for the row itself comes first.
        std::vector<char> loc(A_loc.nnz);
        backend::numa_vector<char> rem(A_rem.nnz, false);

#pragma omp parallel for
        for(ptrdiff_t i = 0; i < n; ++i) {
            strength::signed_strength<scalar_type> s(strength::signed_value(D[i]), prm.eps_signed);

            for(ptrdiff_t j = A_loc.ptr[i], e = A_loc.ptr[i+1]; j < e; ++j)
                if (A_loc.col[j] != i) s.add(strength::signed_value(A_loc.val[j]));
            for(ptrdiff_t j = A_rem.ptr[i], e = A_rem.ptr[i+1]; j < e; ++j)
                s.add(strength::signed_value(A_rem.val[j]));

            for(ptrdiff_t j = A_loc.ptr[i], e = A_loc.ptr[i+1]; j < e; ++j)
                loc[j] = A_loc.col[j] == i || s(strength::signed_value(A_loc.val[j]));
            for(ptrdiff_t j = A_rem.ptr[i], e = A_rem.ptr[i+1]; j < e; ++j)
                rem[j] = s(strength::signed_value(A_rem.val[j]));
        }

        auto trn = transposed_remote(A, rem);

#pragma omp parallel for
        for(ptrdiff_t i = 0; i < n; ++i) {
            for(ptrdiff_t j = A_loc.ptr[i], e = A_loc.ptr[i+1]; j < e; ++j) {
                s_loc[j] = loc[j];
                if (loc[j]) continue;
                const ptrdiff_t k = strength::find_element(A_loc, A_loc.col[j], i);
                if (k >= 0) s_loc[j] = loc[k];
            }

            for(ptrdiff_t j = A_rem.ptr[i], e = A_rem.ptr[i+1]; j < e; ++j) {
                s_rem[j] = rem[j];
                if (rem[j]) continue;
                const ptrdiff_t k = strength::find_element(*trn, i, A_rem.col[j]);
                if (k >= 0) s_rem[j] = trn->val[k];
            }
        }
    }

    template <class B>
    std::shared_ptr< distributed_matrix<bool_backend> >
    conn_strength(const distributed_matrix<B> &A) const {
        typedef backend::crs<typename B::value_type> B_matrix;

        AMGCL_TIC("conn_strength");
        ptrdiff_t n = A.loc_rows();

        const B_matrix &A_loc = *A.local();
        const B_matrix &A_rem = *A.remote();

        auto s_loc = std::make_shared<bool_matrix>();
        auto s_rem = std::make_shared<bool_matrix>();

        bool_matrix &S_loc = *s_loc;
        bool_matrix &S_rem = *s_rem;

        S_loc.set_size(n, n, true);
        S_rem.set_size(n, 0, true);

        S_loc.val = new char[A_loc.nnz];
        S_rem.val = new char[A_rem.nnz];

        if (prm.eps_signed > 0)
            find_signed_connections(A, S_loc.val, S_rem.val);
        else
            find_connections(A, S_loc.val, S_rem.val);

#pragma omp parallel for
        for(ptrdiff_t i = 0; i < n; ++i) {
            for(ptrdiff_t j = A_loc.ptr[i], e = A_loc.ptr[i+1]; j < e; ++j)
                if (S_loc.val[j]) ++S_loc.ptr[i + 1];

            for(ptrdiff_t j = A_rem.ptr[i], e = A_rem.ptr[i+1]; j < e; ++j)
                if (S_rem.val[j]) ++S_rem.ptr[i + 1];
        }

        S_loc.nnz = S_loc.scan_row_sizes();
        S_rem.nnz = S_rem.scan_row_sizes();

        S_loc.col = new ptrdiff_t[S_loc.nnz];
        S_rem.col = new ptrdiff_t[S_rem.nnz];

#pragma omp parallel for
        for(ptrdiff_t i = 0; i < n; ++i) {
            ptrdiff_t loc_head = S_loc.ptr[i];
            ptrdiff_t rem_head = S_rem.ptr[i];

            for(ptrdiff_t j = A_loc.ptr[i], e = A_loc.ptr[i+1]; j < e; ++j)
                if (S_loc.val[j]) S_loc.col[loc_head++] = A_loc.col[j];

            for(ptrdiff_t j = A_rem.ptr[i], e = A_rem.ptr[i+1]; j < e; ++j)
                if (S_rem.val[j]) S_rem.col[rem_head++] = A_rem.col[j];
        }
        AMGCL_TOC("conn_strength");

        return std::make_shared< distributed_matrix<bool_backend> >(
                A.comm(), A.row_partition(), A.col_partition(), s_loc, s_rem);
    }

    ptrdiff_t aggregates(
            const distributed_matrix<bool_backend> &A,
            std::vector<ptrdiff_t> &loc_state,
            std::vector<int>       &loc_owner
            )
    {
        AMGCL_TIC("PMIS");
        static const int tag_exc_cnt = 4001;
        static const int tag_exc_pts = 4002;

        const bool_matrix &A_loc = *A.local();
        const bool_matrix &A_rem = *A.remote();

        ptrdiff_t n = A_loc.nrows;

        communicator comm = A.comm();

        // 1. Get symbolic square of the connectivity matrix.
        AMGCL_TIC("symbolic square");
        auto S = squared_interface(A);
        const bool_matrix &S_loc = *S->local();
        const bool_matrix &S_rem = *S->remote();
        const comm_pattern<bool_backend> &Sp = S->cpat();
        AMGCL_TOC("symbolic square");

        // 2. Apply PMIS algorithm to the symbolic square.
        ptrdiff_t n_undone = 0;

        // _undone is needed to solve a linker error on i386:
        //   https://bugs.debian.org/cgi-bin/bugreport.cgi?bug=1020834
        // Doing it this way resolves "pmis::undone" to the "undone" variable in
        // this class at compile time. Skipping _undone, and passing
        // pmis::undone directily into the std::vector constructor generates an
        // "undone" symbol reference that is never resolved. I don't know why,
        // but this fix is good
        const ptrdiff_t _undone = pmis::undone;
        std::vector<ptrdiff_t> rem_state(Sp.recv.count(), _undone);
        std::vector<int>       rem_owner(Sp.recv.count(), -1);
        std::vector<ptrdiff_t> send_state(Sp.send.count());
        std::vector<int>       send_owner(Sp.send.count());

        // Remove lonely nodes.
#pragma omp parallel for reduction(+:n_undone)
        for(ptrdiff_t i = 0; i < n; ++i) {
            ptrdiff_t wl = A_loc.ptr[i+1] - A_loc.ptr[i];
            ptrdiff_t wr = S_rem.ptr[i+1] - S_rem.ptr[i];

            if (wl + wr == 1) {
                loc_state[i] = pmis::deleted;
                ++n_undone;
            } else {
                loc_state[i] = pmis::undone;
            }

            loc_owner[i] = -1;
        }

        n_undone = n - n_undone;

        // Exchange state
        for(ptrdiff_t i = 0, m = Sp.send.count(); i < m; ++i)
            send_state[i] = loc_state[Sp.send.col[i]];
        Sp.exchange(send_state.data(), rem_state.data());

        std::vector< std::vector<ptrdiff_t> > send_pts(Sp.recv.nbr.size());
        std::vector<ptrdiff_t> recv_pts;

        std::vector<MPI_Request> send_cnt_req(Sp.recv.nbr.size());
        std::vector<MPI_Request> send_pts_req(Sp.recv.nbr.size());

        ptrdiff_t naggr = 0;

        std::vector<ptrdiff_t> nbr;

        while(true) {
            for(size_t i = 0; i < Sp.recv.nbr.size(); ++i)
                send_pts[i].clear();

            if (n_undone) {
                for(ptrdiff_t i = 0; i < n; ++i) {
                    if (loc_state[i] != pmis::undone) continue;

                    if (S_rem.ptr[i+1] > S_rem.ptr[i]) {
                        // Boundary points
                        bool selectable = true;
                        for(ptrdiff_t j = S_rem.ptr[i], e = S_rem.ptr[i+1]; j < e; ++j) {
                            int d,c;
                            std::tie(d,c) = Sp.remote_info(S_rem.col[j]);

                            if (rem_state[c] == pmis::undone && Sp.recv.nbr[d] > comm.rank) {
                                selectable = false;
                                break;
                            }
                        }

                        if (!selectable) continue;

                        ptrdiff_t id = naggr++;
                        loc_owner[i] = comm.rank;
                        loc_state[i] = id;
                        --n_undone;

                        // A gives immediate neighbors
                        for(ptrdiff_t j = A_loc.ptr[i], e = A_loc.ptr[i+1]; j < e; ++j) {
                            ptrdiff_t c = A_loc.col[j];
                            if (c != i) {
                                if (loc_state[c] == pmis::undone) --n_undone;
                                loc_owner[c] = comm.rank;
                                loc_state[c] = id;
                            }
                        }

                        for(ptrdiff_t j = A_rem.ptr[i], e = A_rem.ptr[i+1]; j < e; ++j) {
                            ptrdiff_t c = A_rem.col[j];
                            int d,k;
                            std::tie(d,k) = Sp.remote_info(c);

                            rem_state[k] = id;

                            send_pts[d].push_back(c);
                            send_pts[d].push_back(id);
                        }

                        // S gives removed neighbors
                        for(ptrdiff_t j = S_loc.ptr[i], e = S_loc.ptr[i+1]; j < e; ++j) {
                            ptrdiff_t c = S_loc.col[j];
                            if (c != i && loc_state[c] == pmis::undone) {
                                loc_owner[c] = comm.rank;
                                loc_state[c] = id;
                                --n_undone;
                            }
                        }

                        for(ptrdiff_t j = S_rem.ptr[i], e = S_rem.ptr[i+1]; j < e; ++j) {
                            ptrdiff_t c = S_rem.col[j];
                            int d,k;
                            std::tie(d,k) = Sp.remote_info(c);

                            if (rem_state[k] == pmis::undone) {
                                rem_state[k] = id;
                                send_pts[d].push_back(c);
                                send_pts[d].push_back(id);
                            }
                        }
                    } else {
                        // Inner points
                        ptrdiff_t id = naggr++;
                        loc_owner[i] = comm.rank;
                        loc_state[i] = id;
                        --n_undone;

                        nbr.clear();

                        for(ptrdiff_t j = A_loc.ptr[i], e = A_loc.ptr[i+1]; j < e; ++j) {
                            ptrdiff_t c = A_loc.col[j];

                            if (c != i && loc_state[c] != pmis::deleted) {
                                if (loc_state[c] == pmis::undone) --n_undone;
                                loc_owner[c] = comm.rank;
                                loc_state[c] = id;
                                nbr.push_back(c);
                            }
                        }

                        for(ptrdiff_t k : nbr) {
                            for(ptrdiff_t j = A_loc.ptr[k], e = A_loc.ptr[k+1]; j < e; ++j) {
                                ptrdiff_t c = A_loc.col[j];
                                if (c != k && loc_state[c] == pmis::undone) {
                                    loc_owner[c] = comm.rank;
                                    loc_state[c] = id;
                                    --n_undone;
                                }
                            }
                        }
                    }
                }
            }

            for(size_t i = 0; i < Sp.recv.nbr.size(); ++i) {
                int npts = send_pts[i].size();
                MPI_Isend(&npts, 1, MPI_INT, Sp.recv.nbr[i], tag_exc_cnt, comm, &send_cnt_req[i]);

                if (!npts) continue;
                MPI_Isend(&send_pts[i][0], npts, datatype<ptrdiff_t>(), Sp.recv.nbr[i], tag_exc_pts, comm, &send_pts_req[i]);
            }

            for(size_t i = 0; i < Sp.send.nbr.size(); ++i) {
                int npts;
                MPI_Recv(&npts, 1, MPI_INT, Sp.send.nbr[i], tag_exc_cnt, comm, MPI_STATUS_IGNORE);

                if (!npts) continue;
                recv_pts.resize(npts);
                MPI_Recv(&recv_pts[0], npts, datatype<ptrdiff_t>(), Sp.send.nbr[i], tag_exc_pts, comm, MPI_STATUS_IGNORE);

                for(int k = 0; k < npts; k += 2) {
                    ptrdiff_t c  = recv_pts[k] - Sp.loc_col_shift();
                    ptrdiff_t id = recv_pts[k+1];

                    if (loc_state[c] == pmis::undone) --n_undone;

                    loc_owner[c] = Sp.send.nbr[i];
                    loc_state[c] = id;
                }
            }

            for(size_t i = 0; i < Sp.recv.nbr.size(); ++i) {
                int npts = send_pts[i].size();
                MPI_Wait(&send_cnt_req[i], MPI_STATUS_IGNORE);
                if (!npts) continue;
                MPI_Wait(&send_pts_req[i], MPI_STATUS_IGNORE);
            }

            for(ptrdiff_t i = 0, m = Sp.send.count(); i < m; ++i)
                send_state[i] = loc_state[Sp.send.col[i]];
            Sp.exchange(send_state.data(), rem_state.data());

            if (0 == comm.reduce(MPI_SUM, n_undone))
                break;
        }

        // Some of the aggregates could potentially vanish during expansion
        // step (*) above. We need to exclude those and renumber the rest.
        AMGCL_TIC("drop empty aggregates");
        for(ptrdiff_t i = 0, m = Sp.send.count(); i < m; ++i)
            send_owner[i] = loc_owner[Sp.send.col[i]];
        Sp.exchange(send_owner.data(), rem_owner.data());

        std::vector<ptrdiff_t> new_id(naggr + 1, 0);
        for(ptrdiff_t i = 0; i < n; ++i) {
            if (loc_owner[i] == comm.rank && loc_state[i] >= 0)
                new_id[loc_state[i] + 1] = 1;
        }

        for(size_t i = 0; i < Sp.recv.count(); ++i) {
            if (rem_owner[i] == comm.rank && rem_state[i] >= 0)
                new_id[rem_state[i] + 1] = 1;
        }

        std::partial_sum(new_id.begin(), new_id.end(), new_id.begin());

        if (comm.reduce(MPI_SUM, naggr - new_id.back()) > 0) {
            naggr = new_id.back();

            for(ptrdiff_t i = 0; i < n; ++i) {
                if (loc_owner[i] == comm.rank && loc_state[i] >= 0) {
                    loc_state[i] = new_id[loc_state[i]];
                }
            }

            for(size_t i = 0; i < Sp.recv.nbr.size(); ++i) {
                send_pts[i].clear();
            }

            for(size_t d = 0; d < Sp.recv.nbr.size(); ++d) {
                for(ptrdiff_t k = Sp.recv.ptr[d]; k < Sp.recv.ptr[d+1]; ++k) {
                    if (rem_owner[k] == comm.rank && rem_state[k] >= 0) {
                        send_pts[d].push_back(Sp.remote_columns()[k]);
                        send_pts[d].push_back(new_id[rem_state[k]]);
                    }
                }
            }

            for(size_t i = 0; i < Sp.recv.nbr.size(); ++i) {
                int npts = send_pts[i].size();
                MPI_Isend(&npts, 1, MPI_INT, Sp.recv.nbr[i], tag_exc_cnt, comm, &send_cnt_req[i]);

                if (!npts) continue;
                MPI_Isend(&send_pts[i][0], npts, datatype<ptrdiff_t>(), Sp.recv.nbr[i], tag_exc_pts, comm, &send_pts_req[i]);
            }

            for(size_t i = 0; i < Sp.send.nbr.size(); ++i) {
                int npts;
                MPI_Recv(&npts, 1, MPI_INT, Sp.send.nbr[i], tag_exc_cnt, comm, MPI_STATUS_IGNORE);

                if (!npts) continue;
                recv_pts.resize(npts);
                MPI_Recv(&recv_pts[0], npts, datatype<ptrdiff_t>(), Sp.send.nbr[i], tag_exc_pts, comm, MPI_STATUS_IGNORE);

                for(int k = 0; k < npts; k += 2) {
                    ptrdiff_t c  = recv_pts[k] - Sp.loc_col_shift();
                    ptrdiff_t id = recv_pts[k+1];

                    loc_state[c] = id;
                }
            }

            for(size_t i = 0; i < Sp.recv.nbr.size(); ++i) {
                int npts = send_pts[i].size();
                MPI_Wait(&send_cnt_req[i], MPI_STATUS_IGNORE);
                if (!npts) continue;
                MPI_Wait(&send_pts_req[i], MPI_STATUS_IGNORE);
            }
        }

        AMGCL_TOC("drop empty aggregates");
        AMGCL_TOC("PMIS");

        return naggr;
    }

    // Gets the values for the ghosts, those follow the n local values.
    template <typename T>
    static void fill_ghosts(const comm_pattern<bool_backend> &C, ptrdiff_t n, std::vector<T> &v) {
        std::vector<T> buf(C.send.count());
        for(size_t i = 0; i < buf.size(); ++i) buf[i] = v[C.send.col[i]];
        C.exchange(buf.data(), v.data() + n);
    }

    // Updates the priorities of the ghosts, those follow the n local ones.
    /*
     * The priority may only change while it is undecided. So there are no more
     * messages between a pair of processes after the one without undecided
     * values, and both of the processes know that.
     */
    class ghost_priorities {
        public:
            ghost_priorities(const comm_pattern<bool_backend> &C, ptrdiff_t n, int tag)
                : C(C), n(n), tag(tag), comm(C.mpi_comm()), buf(C.send.count()),
                  sending(C.send.nbr.size()), receiving(C.recv.nbr.size())
            {
                for(size_t i = 0; i < sending.size();   ++i) sending[i]   = i;
                for(size_t i = 0; i < receiving.size(); ++i) receiving[i] = i;
            }

            // There is nothing left to exchange.
            bool done() const { return sending.empty() && receiving.empty(); }

            void operator()(std::vector<uint64_t> &v) {
                req.resize(sending.size() + receiving.size());
                MPI_Request *r = req.data();

                for(size_t i : receiving) {
                    const ptrdiff_t beg = C.recv.ptr[i], end = C.recv.ptr[i+1];
                    MPI_Irecv(&v[n + beg], static_cast<int>(end - beg), datatype<uint64_t>(),
                            static_cast<int>(C.recv.nbr[i]), tag, comm, r++);
                }

                for(size_t i : sending) {
                    const ptrdiff_t beg = C.send.ptr[i], end = C.send.ptr[i+1];
                    for(ptrdiff_t j = beg; j < end; ++j) buf[j] = v[C.send.col[j]];
                    MPI_Isend(&buf[beg], static_cast<int>(end - beg), datatype<uint64_t>(),
                            static_cast<int>(C.send.nbr[i]), tag, comm, r++);
                }

                AMGCL_TIC("MPI Wait");
                MPI_Waitall(static_cast<int>(req.size()), req.data(), MPI_STATUSES_IGNORE);
                AMGCL_TOC("MPI Wait");

                remove_decided(sending,   C.send.ptr, buf.data());
                remove_decided(receiving, C.recv.ptr, v.data() + n);
            }

        private:
            const comm_pattern<bool_backend> &C;
            ptrdiff_t n;
            int tag;
            communicator comm;
            std::vector<uint64_t> buf;
            std::vector<size_t> sending, receiving;
            std::vector<MPI_Request> req;

            static void remove_decided(std::vector<size_t> &nbr,
                    const std::vector<ptrdiff_t> &ptr, const uint64_t *v)
            {
                nbr.erase(std::remove_if(nbr.begin(), nbr.end(), [&](size_t i) {
                    return std::none_of(v + ptr[i], v + ptr[i+1], [](uint64_t p) {
                        return (p & amgcl::coarsening::detail::mis2_priority::undecided) != 0;
                    });
                }), nbr.end());
            }
    };

    // Builds the aggregates around a maximal independent set of distance two.
    /*
     * The distributed version of plain_aggregates::aggregate_mis2(). Only needs
     * the values for the ghosts of the connectivity graph: the variables within
     * the distance of two are reached with two exchanges. A process stops as soon
     * as there is nothing left to do for it and for its neighbors, so there are
     * no global reductions.
     *
     * N. Bell, S. Dalton, L. N. Olson, Exposing Fine-Grained Parallelism in
     * Algebraic Multigrid Methods, SIAM J. Sci. Comput. 34 (2012) C123-C152.
     * B. Kelley, S. Rajamanickam, Parallel, Portable Algorithms for Distance-2
     * Maximal Independent Set and Graph Coarsening, IPDPS 2022.
     */
    ptrdiff_t aggregates_mis2(
            const distributed_matrix<bool_backend> &A,
            std::vector<ptrdiff_t> &loc_state,
            std::vector<int>       &loc_owner
            )
    {
        typedef amgcl::coarsening::detail::mis2_priority priority;

        AMGCL_TIC("MIS2");
        const bool_matrix &A_loc = *A.local();
        const bool_matrix &A_rem = *A.remote();
        const comm_pattern<bool_backend> &C = A.cpat();

        communicator comm = A.comm();

        const ptrdiff_t n     = A_loc.nrows;
        const ptrdiff_t shift = A.loc_col_shift();
        const ptrdiff_t nrecv = C.recv.count();

        comm.check(static_cast<uint64_t>(A.glob_rows()) < (UINT64_C(1) << priority::index_bits),
                "The matrix is too big");

        std::vector<ptrdiff_t> ghost(A_rem.nnz);
#pragma omp parallel for
        for(ptrdiff_t j = 0; j < static_cast<ptrdiff_t>(A_rem.nnz); ++j)
            ghost[j] = C.local_index(A_rem.col[j]);

        // The values for the ghosts follow the local ones.
        std::vector<uint64_t> key(n + nrecv), top(n + nrecv);

        // The highest of the init and the priorities of the neighbors.
        auto highest = [&](ptrdiff_t i, uint64_t init, const std::vector<uint64_t> &p) {
            for(ptrdiff_t j = A_loc.ptr[i], e = A_loc.ptr[i+1]; j < e; ++j)
                init = std::max(init, p[A_loc.col[j]]);
            for(ptrdiff_t j = A_rem.ptr[i], e = A_rem.ptr[i+1]; j < e; ++j)
                init = std::max(init, p[n + ghost[j]]);
            return init;
        };

#pragma omp parallel for
        for(ptrdiff_t i = 0; i < n; ++i) {
            // Lonely nodes are only connected to themselves.
            const bool lonely =
                A_loc.ptr[i+1] - A_loc.ptr[i] + A_rem.ptr[i+1] - A_rem.ptr[i] == 1;

            loc_state[i] = lonely ? pmis::deleted : pmis::undone;
            key[i] = top[i] = lonely ? 0 : priority::get(i + shift);
        }

        ghost_priorities exchange_key(C, n, tag_mis2_key);
        ghost_priorities exchange_top(C, n, tag_mis2_top);

        // Variables that are still undecided, and the ones with an undecided
        // variable among the neighbors. Both lists get much shorter after each
        // iteration.
        std::vector<ptrdiff_t> free_key, free_top;
        free_key.reserve(n);
        for(ptrdiff_t i = 0; i < n; ++i)
            if (key[i]) free_key.push_back(i);
        free_top = free_key;

        auto update = [](std::vector<ptrdiff_t> &list, const std::vector<uint64_t> &p) {
            list.erase(std::remove_if(list.begin(), list.end(),
                        [&](ptrdiff_t i) { return !(p[i] & priority::undecided); }), list.end());
        };

        // At least the undecided variable with the highest priority is decided on
        // each iteration, so the loop always ends.
        while(!free_key.empty() || !exchange_key.done() || !exchange_top.done()) {
            exchange_key(key);

            const ptrdiff_t n_top = free_top.size();
#pragma omp parallel for schedule(dynamic,4096)
            for(ptrdiff_t k = 0; k < n_top; ++k) {
                const ptrdiff_t i = free_top[k];
                top[i] = highest(i, key[i], key);
            }
            update(free_top, top);

            exchange_top(top);

            const ptrdiff_t n_key = free_key.size();
#pragma omp parallel for schedule(dynamic,4096)
            for(ptrdiff_t k = 0; k < n_key; ++k) {
                const ptrdiff_t i = free_key[k];
                const uint64_t max = highest(i, top[i], top);

                if (max == key[i])
                    key[i] = priority::selected;
                else if (max & priority::selected)
                    key[i] = 0;
            }
            update(free_key, key);
        }

        // Global numbers of the aggregates.
        ptrdiff_t naggr = 0;
        for(ptrdiff_t i = 0; i < n; ++i)
            if (key[i] & priority::selected) ++naggr;

        const std::vector<ptrdiff_t> dom = comm.exclusive_sum(naggr);

        std::vector<ptrdiff_t> id(n + nrecv), prev;
        for(ptrdiff_t i = 0, k = dom[comm.rank]; i < n; ++i)
            id[i] = (key[i] & priority::selected) ? k++ : loc_state[i];

        // The rest of the variables are at most two steps away from the selected
        // ones. Those with several adjacent aggregates join the one they have the
        // most connections with. The connections are visited in the order of
        // their global numbers, so that the choice does not depend on the
        // partitioning.
        for(int step = 0; step < 2; ++step) {
            fill_ghosts(C, n, id);
            prev = id;

#pragma omp parallel
            {
                std::vector<ptrdiff_t> nbr;

#pragma omp for schedule(dynamic,4096)
                for(ptrdiff_t i = 0; i < n; ++i) {
                    if (prev[i] != pmis::undone) continue;

                    nbr.clear();
                    ptrdiff_t j = A_rem.ptr[i], e = A_rem.ptr[i+1];
                    for(; j < e && A_rem.col[j] < shift; ++j)
                        nbr.push_back(prev[n + ghost[j]]);
                    for(ptrdiff_t k = A_loc.ptr[i]; k < A_loc.ptr[i+1]; ++k)
                        nbr.push_back(prev[A_loc.col[k]]);
                    for(; j < e; ++j)
                        nbr.push_back(prev[n + ghost[j]]);

                    ptrdiff_t most = 0;
                    for(auto a = nbr.begin(); a != nbr.end(); ++a) {
                        if (*a < 0 || *a == id[i]) continue;

                        const ptrdiff_t m = std::count(a, nbr.end(), *a);
                        if (m > most) {
                            most  = m;
                            id[i] = *a;
                        }
                    }
                }
            }
        }

#pragma omp parallel for
        for(ptrdiff_t i = 0; i < n; ++i) {
            if (id[i] < 0) {
                loc_owner[i] = -1;
            } else {
                const int d = static_cast<int>(
                        std::upper_bound(dom.begin(), dom.end(), id[i]) - dom.begin()) - 1;
                loc_owner[i] = d;
                loc_state[i] = id[i] - dom[d];
            }
        }
        AMGCL_TOC("MIS2");

        return naggr;
    }

    std::shared_ptr<matrix>
    tentative_prolongation(const matrix &A, ptrdiff_t naggr,
            std::vector<ptrdiff_t> &state, std::vector<int> &owner)
    {
        communicator comm = A.comm();
        const ptrdiff_t n = A.loc_rows();
        partition_ptr columns;

        auto p_loc = std::make_shared<build_matrix>();
        auto p_rem = std::make_shared<build_matrix>();
        build_matrix &P_loc = *p_loc;
        build_matrix &P_rem = *p_rem;

        AMGCL_TIC("tentative prolongation");

        if (int null_cols = prm.nullspace.cols) {
            ptrdiff_t nba = naggr / prm.block_size;

            const std::vector<ptrdiff_t> &fdom = *A.row_partition();
            std::vector<ptrdiff_t> cdom = comm.exclusive_sum(naggr);

            std::vector<int> scounts(comm.size, 0);
            std::vector<int> rcounts(comm.size);

            // Precompute the shape of the prolongation operator.
            // Each row contains exactly nullspace.cols non-zero entries.
            // Rows that do not belong to any aggregate are empty.
            P_loc.set_size(n, null_cols * nba, true);
            P_rem.set_size(n, 0, true);

            // Also count the number of local DOFs in local aggregates
            ptrdiff_t loc_dofs = 0;

            for(ptrdiff_t i = 0; i < n; ++i) {
                if (state[i] == pmis::deleted) continue;

                if (owner[i] == comm.rank) {
                    P_loc.ptr[i+1] = null_cols;
                    ++loc_dofs;
                } else {
                    P_rem.ptr[i+1] = null_cols;
                    ++scounts[owner[i]];
                }
            }

            // Setup the exchange
            MPI_Request req;
            MPI_Ialltoall(
                    scounts.data(), 1, MPI_INT,
                    rcounts.data(), 1, MPI_INT,
                    comm, &req);

            P_loc.set_nonzeros(P_loc.scan_row_sizes());
            P_rem.set_nonzeros(P_rem.scan_row_sizes());

            MPI_Wait(&req, MPI_STATUS_IGNORE);

            int snbr = 0;
            int rnbr = 0;
            for(int i = 0; i < comm.size; ++i) {
                if (scounts[i]) ++snbr;
                if (rcounts[i]) ++rnbr;
            }

            std::vector<int> send_nbr; send_nbr.reserve(snbr);
            std::vector<int> recv_nbr; recv_nbr.reserve(rnbr);
            std::vector<int> send_ptr; send_ptr.reserve(snbr + 1); send_ptr.push_back(0);
            std::vector<int> recv_ptr; recv_ptr.reserve(rnbr + 1); recv_ptr.push_back(0);

            for(int i = 0; i < comm.size; ++i) {
                if (scounts[i]) {
                    send_nbr.push_back(i);
                    send_ptr.push_back(send_ptr.back() + scounts[i]);
                }
                if (rcounts[i]) {
                    recv_nbr.push_back(i);
                    recv_ptr.push_back(recv_ptr.back() + rcounts[i]);
                }
            }

            int send_dofs = send_ptr.back();
            int recv_dofs = recv_ptr.back();

            std::vector<ptrdiff_t> send_agg(send_dofs);             // IDs of the aggregates we are sending
            std::vector<ptrdiff_t> send_dof(send_dofs);             // DOFs included in the aggregates
            std::vector<double>    send_row(send_dofs * null_cols); // Rows of the nullspace matrix corresponding to the DOFs

            std::vector<ptrdiff_t> recv_agg(recv_dofs);             // IDs of the aggregates we are receiving
            std::vector<ptrdiff_t> recv_dof(recv_dofs);             // DOFs included in the aggregates
            std::vector<double>    recv_row(recv_dofs * null_cols); // Rows of the nullspace matrix corresponding to the DOFs

            // Prepare the data to send
            std::vector<ptrdiff_t> send_rank_ptr(comm.size + 1); send_rank_ptr[0] = 0;
            std::partial_sum(scounts.begin(), scounts.end(), send_rank_ptr.begin() + 1);
            for(ptrdiff_t i = 0; i < n; ++i) {
                auto s = state[i];
                auto o = owner[i];

                if (s == pmis::deleted) continue;
                if (o == comm.rank) continue;

                auto head = send_rank_ptr[o]++;

                send_agg[head] = s;
                send_dof[head] = i + fdom[comm.rank];
                std::copy_n(&prm.nullspace.B[i * null_cols], null_cols, &send_row[head * null_cols]);
            }

            // Exchange the data
            std::vector<MPI_Request> send_req(3 * snbr);
            std::vector<MPI_Request> recv_req(3 * rnbr);

            for(int i = 0; i < rnbr; ++i) {
                int n = recv_nbr[i];
                int p = recv_ptr[i];
                int w = recv_ptr[i + 1] - p;

                MPI_Request *req = &recv_req[3 * i];

                MPI_Irecv(&recv_agg[p], w, datatype<ptrdiff_t>(), n, tag_exc_agg, comm, &req[0]);
                MPI_Irecv(&recv_dof[p], w, datatype<ptrdiff_t>(), n, tag_exc_dof, comm, &req[1]);
                MPI_Irecv(&recv_row[null_cols * p], null_cols * w, datatype<double>(), n, tag_exc_row, comm, &req[2]);
            }

            for(int i = 0; i < snbr; ++i) {
                int n = send_nbr[i];
                int p = send_ptr[i];
                int w = send_ptr[i + 1] - p;

                MPI_Request *req = &send_req[3 * i];

                MPI_Isend(&send_agg[p], w, datatype<ptrdiff_t>(), n, tag_exc_agg, comm, &req[0]);
                MPI_Isend(&send_dof[p], w, datatype<ptrdiff_t>(), n, tag_exc_dof, comm, &req[1]);
                MPI_Isend(&send_row[null_cols * p], null_cols * w, datatype<double>(), n, tag_exc_row, comm, &req[2]);
            }

            AMGCL_TIC("MPI Wait");
            MPI_Waitall(recv_req.size(), recv_req.data(), MPI_STATUSES_IGNORE);
            MPI_Waitall(send_req.size(), send_req.data(), MPI_STATUSES_IGNORE);
            AMGCL_TOC("MPI Wait");

            // Sort the fine-level points by the aggregate number.
            // The order vector contains tuples of (aggr, dof, src, dst),
            // where src points to a row in B, and dst points to a row in P
            std::vector<std::tuple<ptrdiff_t, ptrdiff_t, double*, value_type*>> order;
            order.reserve(loc_dofs + recv_dofs);
            for(ptrdiff_t i = 0; i < n; ++i) {
                auto s = state[i];
                auto o = owner[i];

                if (s == pmis::deleted) continue;
                if (o != comm.rank) continue;

                order.emplace_back(s / prm.block_size, i + fdom[comm.rank],
                        &prm.nullspace.B[i * null_cols], &P_loc.val[P_loc.ptr[i]]);
            }
            for(ptrdiff_t i = 0; i < recv_dofs; ++i) {
                order.emplace_back(recv_agg[i] / prm.block_size, recv_dof[i],
                        &recv_row[i * null_cols], nullptr);
            }
            std::sort(order.begin(), order.end());

            std::vector<ptrdiff_t> aggr_ptr(nba + 1, 0);
            for(size_t i = 0; i < order.size(); ++i)
                ++aggr_ptr[std::get<0>(order[i])+1];
            std::partial_sum(aggr_ptr.begin(), aggr_ptr.end(), aggr_ptr.begin());

            // Compute the tentative prolongation operator and null-space vectors
            // for the coarser level.
            std::vector<double> Bnew;
            Bnew.resize(nba * null_cols * null_cols);

#pragma omp parallel
            {
                amgcl::detail::QR<double> qr;
                std::vector<double> Bpart;

#pragma omp for
                for(ptrdiff_t i = 0; i < nba; ++i) {
                    auto aggr_beg = aggr_ptr[i];
                    auto aggr_end = aggr_ptr[i+1];
                    auto d = aggr_end - aggr_beg;

                    Bpart.resize(d * null_cols);

                    for(ptrdiff_t j = aggr_beg, r = 0; j < aggr_end; ++j, ++r) {
                        auto src = std::get<2>(order[j]);
                        for(int c = 0; c < null_cols; ++c)
                            Bpart[r + d * c] = src[c];
                    }

                    qr.factorize(d, null_cols, &Bpart[0], amgcl::detail::col_major);

                    for(ptrdiff_t r = 0, k = i * null_cols * null_cols; r < null_cols; ++r)
                        for(int c = 0; c < null_cols; ++c, ++k)
                            Bnew[k] = qr.R(r,c);

                    for(ptrdiff_t j = aggr_beg, r = 0; j < aggr_end; ++j, ++r) {
                        auto src = std::get<2>(order[j]);
                        auto dst = std::get<3>(order[j]);

                        if (dst) {
                            // TODO: this is just a workaround to make non-scalar value
                            // types compile. Most probably this won't actually work.
                            for(int c = 0; c < null_cols; ++c)
                                dst[c] = qr.Q(r,c) * math::identity<value_type>();
                        } else {
                            for(int c = 0; c < null_cols; ++c)
                                src[c] = qr.Q(r,c);
                        }
                    }
                }
            }

            // Exchange the computed rows of the prolongation operator with the
            // owners.
            for(int i = 0; i < snbr; ++i) {
                int n = send_nbr[i];
                int p = send_ptr[i];
                int w = send_ptr[i + 1] - p;
                MPI_Irecv(&send_row[null_cols * p], null_cols * w, datatype<double>(), n, tag_exc_row, comm, &send_req[i]);
            }

            for(int i = 0; i < rnbr; ++i) {
                int n = recv_nbr[i];
                int p = recv_ptr[i];
                int w = recv_ptr[i + 1] - p;
                MPI_Isend(&recv_row[null_cols * p], null_cols * w, datatype<double>(), n, tag_exc_row, comm, &recv_req[i]);
            }

            // Fill column numbers
#pragma omp parallel for
            for(ptrdiff_t i = 0; i < n; ++i) {
                ptrdiff_t s = state[i];
                if (s == pmis::deleted) continue;

                int d = owner[i];
                if (d == comm.rank) {
                    auto col = &P_loc.col[P_loc.ptr[i]];
                    for (int j = 0; j < null_cols; ++j) {
                        col[j] = null_cols * (s / prm.block_size) + j;
                    }
                } else {
                    auto col = &P_rem.col[P_rem.ptr[i]];
                    for (int j = 0; j < null_cols; ++j) {
                        col[j] = null_cols * ((s + cdom[d]) / prm.block_size) + j;
                    }
                }
            }

            AMGCL_TIC("MPI Wait");
            MPI_Waitall(snbr, send_req.data(), MPI_STATUSES_IGNORE);
            MPI_Waitall(rnbr, recv_req.data(), MPI_STATUSES_IGNORE);
            AMGCL_TOC("MPI Wait");

            // Use the P rows computed by the neighbors
            for(ptrdiff_t k = 0; k < send_dofs; ++k) {
                auto i = send_dof[k] - fdom[comm.rank];
                auto src = &send_row[k * null_cols];
                auto dst = &P_rem.val[P_rem.ptr[i]];

                for(ptrdiff_t j = 0; j < null_cols; ++j) {
                    dst[j] = src[j] * math::identity<value_type>();
                }
            }

            std::swap(prm.nullspace.B, Bnew);
        } else {
            columns = make_partition(comm, naggr);
            const std::vector<ptrdiff_t> &dom = *columns;

            P_loc.set_size(n, naggr, true);
            P_rem.set_size(n, 0, true);

#pragma omp parallel for
            for(ptrdiff_t i = 0; i < n; ++i) {
                if (state[i] == pmis::deleted) continue;

                if (owner[i] == comm.rank) {
                    ++P_loc.ptr[i+1];
                } else {
                    ++P_rem.ptr[i+1];
                }
            }

            P_loc.set_nonzeros(P_loc.scan_row_sizes());
            P_rem.set_nonzeros(P_rem.scan_row_sizes());

#pragma omp parallel for
            for(ptrdiff_t i = 0; i < n; ++i) {
                ptrdiff_t s = state[i];
                if (s == pmis::deleted) continue;

                int d = owner[i];
                if (d == comm.rank) {
                    P_loc.col[P_loc.ptr[i]] = s;
                    P_loc.val[P_loc.ptr[i]] = math::identity<value_type>();
                } else {
                    P_rem.col[P_rem.ptr[i]] = s + dom[d];
                    P_rem.val[P_rem.ptr[i]] = math::identity<value_type>();
                }
            }
        }
        AMGCL_TOC("tentative prolongation");

        if (!columns) columns = make_partition(comm, p_loc->ncols);

        return std::make_shared<matrix>(comm, A.row_partition(), columns, p_loc, p_rem);
    }

    template <class pw_matrix>
    std::shared_ptr<bool_matrix>
    expand_conn(const build_matrix &A, const pw_matrix &Ap, const bool_matrix &Cp,
            unsigned block_size) const
    {
        ptrdiff_t np = Cp.nrows;
        ptrdiff_t n  = np * block_size;

        auto c = std::make_shared<bool_matrix>();
        bool_matrix &C = *c;

        C.set_size(n, n, true);
        C.val = new char[A.nnz];

#pragma omp parallel
        {
            std::vector<ptrdiff_t> j(block_size);
            std::vector<ptrdiff_t> e(block_size);

#pragma omp for
            for(ptrdiff_t ip = 0; ip < np; ++ip) {
                ptrdiff_t ia = ip * block_size;

                for(unsigned k = 0; k < block_size; ++k) {
                    j[k] = A.ptr[ia + k];
                    e[k] = A.ptr[ia + k + 1];
                }

                for(ptrdiff_t jp = Ap.ptr[ip], ep = Ap.ptr[ip+1]; jp < ep; ++jp) {
                    ptrdiff_t cp = Ap.col[jp];
                    bool      sp = Cp.val[jp];

                    ptrdiff_t col_end = (cp + 1) * block_size;

                    for(unsigned k = 0; k < block_size; ++k) {
                        ptrdiff_t beg = j[k];
                        ptrdiff_t end = e[k];

                        while(beg < end && A.col[beg] < col_end) {
                            C.val[beg++] = sp;

                            if (sp) ++C.ptr[ia + k + 1];
                        }

                        j[k] = beg;
                    }
                }
            }
        }

        C.nnz = C.scan_row_sizes();
        C.col = new ptrdiff_t[C.nnz];

#pragma omp parallel
        {
            std::vector<ptrdiff_t> j(block_size);
            std::vector<ptrdiff_t> e(block_size);
            std::vector<ptrdiff_t> h(block_size);

#pragma omp for
            for(ptrdiff_t ip = 0; ip < np; ++ip) {
                ptrdiff_t ia = ip * block_size;

                for(unsigned k = 0; k < block_size; ++k) {
                    j[k] = A.ptr[ia + k];
                    e[k] = A.ptr[ia + k + 1];
                    h[k] = C.ptr[ia + k];
                }

                for(ptrdiff_t jp = Ap.ptr[ip], ep = Ap.ptr[ip+1]; jp < ep; ++jp) {
                    ptrdiff_t cp = Ap.col[jp];
                    bool      sp = Cp.val[jp];

                    ptrdiff_t col_end = (cp + 1) * block_size;

                    for(unsigned k = 0; k < block_size; ++k) {
                        ptrdiff_t beg = j[k];
                        ptrdiff_t end = e[k];
                        ptrdiff_t hed = h[k];

                        while(beg < end && A.col[beg] < col_end) {
                            if (sp) C.col[hed++] = A.col[beg];
                            ++beg;
                        }

                        j[k] = beg;
                        h[k] = hed;
                    }
                }
            }
        }

        return c;
    }

    private:
        static const int undone = -2;
        static const int deleted = -1;

        static const int tag_mis2_key = 4021;
        static const int tag_mis2_top = 4022;

        static const int tag_exc_agg = 4011;
        static const int tag_exc_dof = 4012;
        static const int tag_exc_row = 4013;
};

} // namespace coarsening
} // namespace mpi
} // namespace amgcl

#endif
