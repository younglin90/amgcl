#ifndef AMGCL_MPI_SCHUR_PRESSURE_CORRECTION_HPP
#define AMGCL_MPI_SCHUR_PRESSURE_CORRECTION_HPP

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
 * \file   amgcl/mpi/schur_pressure_correction.hpp
 * \author Denis Demidov <dennis.demidov@gmail.com>
 * \brief  Distributed Schur complement pressure correction preconditioner.
 */

#include <algorithm>
#include <cstdint>
#include <memory>
#include <tuple>
#include <utility>
#include <vector>

#include <amgcl/util.hpp>
#include <amgcl/backend/builtin.hpp>
#include <amgcl/backend/detail/mixing.hpp>
#include <amgcl/mpi/inner_product.hpp>
#include <amgcl/mpi/distributed_matrix.hpp>
#include <amgcl/mpi/detail/rebuild.hpp>

namespace amgcl {
namespace mpi {

template <class USolver, class PSolver>
class schur_pressure_correction {
    static_assert(
            std::is_same<
                typename USolver::backend_type,
                typename PSolver::backend_type
                >::value,
            "Backends for pressure and flow preconditioners should coincide!"
            );

    public:
        typedef
            typename backend::detail::common_scalar_backend<
                typename USolver::backend_type,
                typename PSolver::backend_type
                >::type
            backend_type;

        typedef typename backend_type::value_type value_type;
        typedef typename math::scalar_of<value_type>::type scalar_type;
        typedef typename backend_type::matrix     bmatrix;
        typedef typename backend_type::vector     vector;
        typedef typename backend_type::params     backend_params;

        typedef distributed_matrix<backend_type> matrix;

        typedef typename backend::builtin<value_type>::matrix build_matrix;

        struct params {
            typedef typename USolver::params usolver_params;
            typedef typename PSolver::params psolver_params;

            usolver_params usolver;
            psolver_params psolver;

            std::vector<char> pmask;

            // Variant of block preconditioner to use in apply()
            // 1: schur pressure correction:
            //      S p = fp - Kpu Kuu^-1 fu
            //      Kuu u = fu - Kup p
            // 2: Block triangular:
            //      S p = fp
            //      Kuu u = fu - Kup p
            // 3: Block diagonal:
            //      Kuu u = fu
            //      -S p = fp
            //    Symmetric positive definite for a symmetric saddle point
            //    system with positive definite Kuu and symmetric positive
            //    definite nested solvers. Intended for use with MINRES.
            int type;

            // Approximate Kuu^-1 with inverted diagonal of Kuu during
            // construction of matrix-less Schur complement.
            // When false, USolver is used instead.
            bool approx_schur;

            // Adjust preconditioner matrix for the Schur complement system.
            // That is, use
            //   Kpp                                 when adjust_p == 0,
            //   Kpp - dia(Kpu * dia(Kuu)^-1 * Kup)  when adjust_p == 1,
            //   Kpp - Kpu * dia(Kuu)^-1 * Kup       when adjust_p == 2
            int adjust_p;

            // Use 1/sum_j(abs(Kuu_{i,j})) instead of dia(Kuu)^-1
            // as approximation for the Kuu^-1 (as in SIMPLEC algorithm)
            bool simplec_dia;

            int verbose;

            params() : type(1), approx_schur(false), adjust_p(0), simplec_dia(true), verbose(0) {}

#ifndef AMGCL_NO_BOOST
            params(const boost::property_tree::ptree &p)
                : AMGCL_PARAMS_IMPORT_CHILD(p, usolver),
                  AMGCL_PARAMS_IMPORT_CHILD(p, psolver),
                  AMGCL_PARAMS_IMPORT_VALUE(p, type),
                  AMGCL_PARAMS_IMPORT_VALUE(p, approx_schur),
                  AMGCL_PARAMS_IMPORT_VALUE(p, adjust_p),
                  AMGCL_PARAMS_IMPORT_VALUE(p, simplec_dia),
                  AMGCL_PARAMS_IMPORT_VALUE(p, verbose)
            {
                size_t n = 0;

                n = p.get("pmask_size", n);

                amgcl::precondition(n > 0,
                        "Error in schur_complement parameters: "
                        "pmask_size is not set");

                if (p.count("pmask_pattern")) {
                    pmask.resize(n, 0);

                    std::string pattern = p.get("pmask_pattern", std::string());
                    switch (pattern[0]) {
                        case '%':
                            {
                                int start  = std::atoi(pattern.substr(1).c_str());
                                int stride = std::atoi(pattern.substr(3).c_str());
                                for(size_t i = start; i < n; i += stride) pmask[i] = 1;
                            }
                            break;
                        case '<':
                            {
                                size_t m = std::atoi(pattern.c_str()+1);
                                for(size_t i = 0; i < std::min(m, n); ++i) pmask[i] = 1;
                            }
                            break;
                        case '>':
                            {
                                size_t m = std::atoi(pattern.c_str()+1);
                                for(size_t i = m; i < n; ++i) pmask[i] = 1;
                            }
                            break;
                        default:
                            amgcl::precondition(false, "Unknown pattern in pmask_pattern");
                    }
                } else if (p.count("pmask")) {
                    void *pm = 0;
                    pm = p.get("pmask", pm);
                    pmask.assign(static_cast<char*>(pm), static_cast<char*>(pm) + n);
                } else {
                    amgcl::precondition(false,
                            "Error in schur_complement parameters: "
                            "neither pmask_pattern, nor pmask is set"
                            );
                }

                check_params(p, {
                        "usolver", "psolver", "type", "approx_schur",
                        "adjust_p", "simplec_dia", "pmask_size", "verbose"
                        },
                        {"pmask", "pmask_pattern"});
            }

            void get(boost::property_tree::ptree &p, const std::string &path = "") const
            {
                AMGCL_PARAMS_EXPORT_CHILD(p, path, usolver);
                AMGCL_PARAMS_EXPORT_CHILD(p, path, psolver);
                AMGCL_PARAMS_EXPORT_VALUE(p, path, type);
                AMGCL_PARAMS_EXPORT_VALUE(p, path, approx_schur);
                AMGCL_PARAMS_EXPORT_VALUE(p, path, adjust_p);
                AMGCL_PARAMS_EXPORT_VALUE(p, path, simplec_dia);
                AMGCL_PARAMS_EXPORT_VALUE(p, path, verbose);
            }
#endif
        } prm;

        template <class Matrix>
        schur_pressure_correction(
                communicator comm,
                const Matrix &K,
                const params &prm = params(),
                const backend_params &bprm = backend_params()
                )
            : prm(prm), comm(comm)
        {
            this->K = std::make_shared<matrix>(comm, K, backend::rows(K));
            init(bprm);
        }

        schur_pressure_correction(
                communicator comm,
                std::shared_ptr<matrix> K,
                const params &prm = params(),
                const backend_params &bprm = backend_params()
                )
            : prm(prm), comm(comm), K(K)
        {
            init(bprm);
        }

        void init(const backend_params &bprm) {
            using std::make_shared;

            amgcl::precondition(prm.type >= 1 && prm.type <= 3,
                    "Unsupported type of mpi::schur_pressure_correction");
            amgcl::precondition(prm.adjust_p >= 0 && prm.adjust_p <= 2,
                    "Unsupported adjust_p in mpi::schur_pressure_correction");

            const ptrdiff_t n = K->loc_rows();
            pattern = detail::pattern_hash(*K);

            // Count pressure and flow variables.
            AMGCL_TIC("count pressure/flow vars");
            ptrdiff_t np, nu;
            std::vector<ptrdiff_t> idx = unknowns(n, np, nu);
            AMGCL_TOC("count pressure/flow vars");

            std::shared_ptr<matrix> Kuu, Kpp;
            std::tie(Kuu, Kpp) = split(idx, np, nu, bprm);

            AMGCL_TIC("usolver")
            U = make_shared<USolver>(comm, Kuu, prm.usolver, bprm);
            AMGCL_TOC("usolver")
            AMGCL_TIC("psolver")
            P = make_shared<PSolver>(comm, Kpp, prm.psolver, bprm);
            AMGCL_TOC("psolver")

            AMGCL_TIC("other");
            rhs_u = backend_type::create_vector(nu, bprm);
            rhs_p = backend_type::create_vector(np, bprm);

            u = backend_type::create_vector(nu, bprm);
            p = backend_type::create_vector(np, bprm);

            tmp = backend_type::create_vector(nu, bprm);

            // Scatter/Gather matrices
            AMGCL_TIC("scatter/gather");
            auto x2u = std::make_shared<build_matrix>();
            auto x2p = std::make_shared<build_matrix>();
            auto u2x = std::make_shared<build_matrix>();
            auto p2x = std::make_shared<build_matrix>();

            x2u->set_size(nu, n, true);
            x2p->set_size(np, n, true);
            u2x->set_size(n, nu, true);
            p2x->set_size(n, np, true);

            {
                ptrdiff_t x2u_head = 0, x2u_idx = 0;
                ptrdiff_t x2p_head = 0, x2p_idx = 0;
                ptrdiff_t u2x_head = 0, u2x_idx = 0;
                ptrdiff_t p2x_head = 0, p2x_idx = 0;

                for(ptrdiff_t i = 0; i < n; ++i) {
                    if (prm.pmask[i]) {
                        x2p->ptr[++x2p_idx] = ++x2p_head;
                        ++p2x_head;
                    } else {
                        x2u->ptr[++x2u_idx] = ++x2u_head;
                        ++u2x_head;
                    }

                    p2x->ptr[++p2x_idx] = p2x_head;
                    u2x->ptr[++u2x_idx] = u2x_head;
                }
            }

            x2u->set_nonzeros();
            x2p->set_nonzeros();
            u2x->set_nonzeros();
            p2x->set_nonzeros();

            {
                ptrdiff_t x2u_head = 0;
                ptrdiff_t x2p_head = 0;
                ptrdiff_t u2x_head = 0;
                ptrdiff_t p2x_head = 0;

                for(ptrdiff_t i = 0; i < n; ++i) {
                    ptrdiff_t j = idx[i];

                    if (prm.pmask[i]) {
                        x2p->col[x2p_head] = i;
                        x2p->val[x2p_head] = math::identity<value_type>();
                        ++x2p_head;

                        p2x->col[p2x_head] = j;
                        p2x->val[p2x_head] = math::identity<value_type>();
                        ++p2x_head;
                    } else {
                        x2u->col[x2u_head] = i;
                        x2u->val[x2u_head] = math::identity<value_type>();
                        ++x2u_head;

                        u2x->col[u2x_head] = j;
                        u2x->val[u2x_head] = math::identity<value_type>();
                        ++u2x_head;
                    }
                }
            }

            this->x2u = backend_type::copy_matrix(x2u, bprm);
            this->x2p = backend_type::copy_matrix(x2p, bprm);
            this->u2x = backend_type::copy_matrix(u2x, bprm);
            this->p2x = backend_type::copy_matrix(p2x, bprm);
            AMGCL_TOC("scatter/gather");
        }

        /// Rebuild the preconditioner for the new values of the system matrix.
        /**
         * Extracts the matrix subblocks again, and updates both of the nested
         * solvers. AMG with allow_rebuild set reuses its transfer operators,
         * and any other nested preconditioner is created anew.
         *
         * The nonzero pattern and the distribution of the matrix should not
         * change. Otherwise std::runtime_error is thrown by each of the
         * processes, and the preconditioner stays as it was.
         */
        template <class Matrix>
        void rebuild(
                const Matrix &A,
                const backend_params &bprm = backend_params()
                )
        {
            rebuild(std::make_shared<matrix>(comm, A, backend::rows(A)), bprm);
        }

        void rebuild(
                std::shared_ptr<matrix> A,
                const backend_params &bprm = backend_params()
                )
        {
            comm.check(try_rebuild(A, bprm),
                    "schur_pressure_correction: the nonzero pattern of the matrix has changed, "
                    "rebuild() is not possible. Create a new preconditioner.");
        }

        /// Same as rebuild(), but returns false if the nonzero pattern of the matrix has changed.
        template <class Matrix>
        bool try_rebuild(
                const Matrix &A,
                const backend_params &bprm = backend_params()
                )
        {
            return try_rebuild(std::make_shared<matrix>(comm, A, backend::rows(A)), bprm);
        }

        bool try_rebuild(
                std::shared_ptr<matrix> A,
                const backend_params &bprm = backend_params()
                )
        {
            const int same = A->loc_rows() == K->loc_rows() && detail::pattern_hash(*A) == pattern;
            if (!comm.reduce(MPI_MIN, same)) return false;

            AMGCL_TIC("rebuild");
            K = A;

            ptrdiff_t np, nu;
            std::vector<ptrdiff_t> idx = unknowns(K->loc_rows(), np, nu);

            std::shared_ptr<matrix> Kuu, Kpp;
            std::tie(Kuu, Kpp) = split(idx, np, nu, bprm);

            AMGCL_TIC("usolver");
            amgcl::detail::rebuild_or_create(U, Kuu, bprm, [&]() {
                    return std::make_shared<USolver>(comm, Kuu, prm.usolver, bprm); });
            AMGCL_TOC("usolver");
            AMGCL_TIC("psolver");
            amgcl::detail::rebuild_or_create(P, Kpp, bprm, [&]() {
                    return std::make_shared<PSolver>(comm, Kpp, prm.psolver, bprm); });
            AMGCL_TOC("psolver");
            AMGCL_TOC("rebuild");

            return true;
        }

        const USolver& usolver() const { return *U; }
        const PSolver& psolver() const { return *P; }

        std::shared_ptr<matrix> system_matrix_ptr() const {
            return K;
        }

        const matrix& system_matrix() const {
            return *K;
        }

        template <class Vec1, class Vec2>
        void apply(const Vec1 &rhs, Vec2 &&x) const {
            const auto one = math::identity<scalar_type>();
            const auto zero = math::zero<scalar_type>();

            AMGCL_TIC("split variables");
            backend::spmv(one, *x2u, rhs, zero, *rhs_u);
            backend::spmv(one, *x2p, rhs, zero, *rhs_p);
            AMGCL_TOC("split variables");

            if (prm.type == 1) {
                // Ai u = rhs_u
                AMGCL_TIC("solve U");
                backend::clear(*u);
                report("U1", (*U)(*rhs_u, *u));
                AMGCL_TOC("solve U");

                // rhs_p -= Kpu u
                AMGCL_TIC("solve P");
                backend::spmv(-one, *Kpu, *u, one, *rhs_p);

                // S p = rhs_p
                backend::clear(*p);
                report("P", (*P)(*this, *rhs_p, *p));
                AMGCL_TOC("solve P");

                // rhs_u -= Kup p
                AMGCL_TIC("Update U");
                backend::spmv(-one, *Kup, *p, one, *rhs_u);

                // Ai u = rhs_u
                backend::clear(*u);
                report("U2", (*U)(*rhs_u, *u));
                AMGCL_TOC("Update U");
            } else if (prm.type == 2) {
                // S p = rhs_p
                AMGCL_TIC("solve P");
                backend::clear(*p);
                report("P", (*P)(*this, *rhs_p, *p));
                AMGCL_TOC("solve P");

                // Ai u = fu - Kup p
                AMGCL_TIC("solve U");
                backend::spmv(-one, *Kup, *p, one, *rhs_u);
                backend::clear(*u);
                report("U", (*U)(*rhs_u, *u));
                AMGCL_TOC("solve U");
            } else if (prm.type == 3) {
                // Kuu u = rhs_u
                AMGCL_TIC("solve U");
                backend::clear(*u);
                report("U", (*U)(*rhs_u, *u));
                AMGCL_TOC("solve U");

                // -S p = rhs_p
                AMGCL_TIC("solve P");
                backend::clear(*p);
                report("P", (*P)(*this, *rhs_p, *p));
                AMGCL_TOC("solve P");
            }

            AMGCL_TIC("merge variables");
            backend::spmv(one, *u2x, *u, zero, x);
            backend::spmv(prm.type == 3 ? -one : one, *p2x, *p, one, x);
            AMGCL_TOC("merge variables");
        }

        template <class Alpha, class Vec1, class Beta, class Vec2>
        void spmv(Alpha alpha, const Vec1 &x, Beta beta, Vec2 &y) const {
            const auto one = math::identity<scalar_type>();
            const auto zero = math::zero<scalar_type>();

            // y = beta y + alpha S x, where S = Kpp - Kpu Kuu^-1 Kup
            AMGCL_TIC("matrix-free spmv");
            if (prm.adjust_p == 1) {
                backend::spmv(alpha, P->system_matrix(), x, beta, y);
                backend::vmul(alpha, *Ld, x, one, y);
            } else if (prm.adjust_p == 2) {
                backend::spmv(alpha, *Lm, x, beta, y);
            } else {
                backend::spmv(alpha, P->system_matrix(), x, beta, y);
            }

            backend::spmv(one, *Kup, x, zero, *tmp);

            if (prm.approx_schur) {
                backend::vmul(one, *M, *tmp, zero, *u);
            } else {
                backend::clear(*u);
                (*U)(*tmp, *u);
            }
            backend::spmv(-alpha, *Kpu, *u, one, y);
            AMGCL_TOC("matrix-free spmv");
        }
    private:
        typedef comm_pattern<backend_type> CommPattern;
        communicator comm;
        std::uint64_t pattern;

        std::shared_ptr<bmatrix>  x2p, x2u, p2x, u2x;
        std::shared_ptr<matrix> K, Kpu, Kup, Lm;
        std::shared_ptr<vector>  rhs_u, rhs_p, u, p, tmp;
        std::shared_ptr<typename backend_type::matrix_diagonal> M, Ld;

        std::shared_ptr<USolver> U;
        std::shared_ptr<PSolver> P;

        // Numbers of the unknowns in the corresponding (flow or pressure) block.
        std::vector<ptrdiff_t> unknowns(ptrdiff_t n, ptrdiff_t &np, ptrdiff_t &nu) const {
            std::vector<ptrdiff_t> idx(n);
            np = nu = 0;
            for(ptrdiff_t i = 0; i < n; ++i)
                idx[i] = (prm.pmask[i] ? np++ : nu++);
            return idx;
        }

        // Splits the system matrix K into the subblocks and moves it to the
        // backend. Stores everything that depends on the values of the matrix
        // except for the nested solvers, and returns the matrices for those.
        std::tuple<std::shared_ptr<matrix>, std::shared_ptr<matrix>>
        split(const std::vector<ptrdiff_t> &idx, ptrdiff_t np, ptrdiff_t nu, const backend_params &bprm)
        {
            using std::make_shared;

            auto _K_loc = K->local();
            auto _K_rem = K->remote();

            build_matrix &K_loc = *_K_loc;
            build_matrix &K_rem = *_K_rem;

            ptrdiff_t n = K->loc_rows();

            AMGCL_TIC("setup communication");
            // We know what points each of our neighbors needs from us;
            // and we know if those points are pressure or flow.
            // We can immediately provide them with our renumbering scheme.
            std::vector<ptrdiff_t> pdomain = comm.exclusive_sum(np);
            std::vector<ptrdiff_t> udomain = comm.exclusive_sum(nu);
            ptrdiff_t p_beg = pdomain[comm.rank];
            ptrdiff_t u_beg = udomain[comm.rank];

            const CommPattern &C = this->K->cpat();
            ptrdiff_t nsend = C.send.count(), nrecv = C.recv.count();
            std::vector<char>      smask(nsend), rmask(nrecv);
            std::vector<ptrdiff_t> s_idx(nsend), r_idx(nrecv);

            for(ptrdiff_t i = 0; i < nsend; ++i) {
                ptrdiff_t c = C.send.col[i];
                smask[i] = prm.pmask[c];
                s_idx[i] = idx[c] + (smask[i] ? p_beg : u_beg);
            }

            C.exchange(smask.data(), rmask.data());
            C.exchange(s_idx.data(), r_idx.data());
            AMGCL_TOC("setup communication");

            // Fill the subblocks of the system matrix.
            // K_rem->col may be used as direct indices into rmask and r_idx.
            AMGCL_TIC("schur blocks");
            this->K->move_to_backend(bprm);

            auto Kpp_loc = make_shared<build_matrix>();
            auto Kpp_rem = make_shared<build_matrix>();
            auto Kuu_loc = make_shared<build_matrix>();
            auto Kuu_rem = make_shared<build_matrix>();

            auto Kpu_loc = make_shared<build_matrix>();
            auto Kpu_rem = make_shared<build_matrix>();
            auto Kup_loc = make_shared<build_matrix>();
            auto Kup_rem = make_shared<build_matrix>();

            Kpp_loc->set_size(np, np, true);
            Kpp_rem->set_size(np, 0, true);

            Kuu_loc->set_size(nu, nu, true);
            Kuu_rem->set_size(nu, 0, true);

            Kpu_loc->set_size(np, nu, true);
            Kpu_rem->set_size(np, 0, true);

            Kup_loc->set_size(nu, np, true);
            Kup_rem->set_size(nu, 0, true);

#pragma omp parallel for
            for(ptrdiff_t i = 0; i < n; ++i) {
                ptrdiff_t ci = idx[i];
                char      pi = prm.pmask[i];

                for(auto a = row_begin(K_loc, i); a; ++a) {
                    char pj = prm.pmask[a.col()];

                    if (pi) {
                        if (pj) {
                            ++Kpp_loc->ptr[ci + 1];
                        } else {
                            ++Kpu_loc->ptr[ci + 1];
                        }
                    } else {
                        if (pj) {
                            ++Kup_loc->ptr[ci + 1];
                        } else {
                            ++Kuu_loc->ptr[ci + 1];
                        }
                    }
                }

                for(auto a = row_begin(K_rem, i); a; ++a) {
                    char pj = rmask[a.col()];

                    if (pi) {
                        if (pj) {
                            ++Kpp_rem->ptr[ci + 1];
                        } else {
                            ++Kpu_rem->ptr[ci + 1];
                        }
                    } else {
                        if (pj) {
                            ++Kup_rem->ptr[ci + 1];
                        } else {
                            ++Kuu_rem->ptr[ci + 1];
                        }
                    }
                }
            }

            Kpp_loc->set_nonzeros(Kpp_loc->scan_row_sizes());
            Kpp_rem->set_nonzeros(Kpp_rem->scan_row_sizes());

            Kuu_loc->set_nonzeros(Kuu_loc->scan_row_sizes());
            Kuu_rem->set_nonzeros(Kuu_rem->scan_row_sizes());

            Kpu_loc->set_nonzeros(Kpu_loc->scan_row_sizes());
            Kpu_rem->set_nonzeros(Kpu_rem->scan_row_sizes());

            Kup_loc->set_nonzeros(Kup_loc->scan_row_sizes());
            Kup_rem->set_nonzeros(Kup_rem->scan_row_sizes());

            // Fill subblocks of the system matrix.
#pragma omp parallel for
            for(ptrdiff_t i = 0; i < n; ++i) {
                ptrdiff_t ci = idx[i];
                char      pi = prm.pmask[i];

                ptrdiff_t pp_loc_head = 0, pp_rem_head = 0;
                ptrdiff_t uu_loc_head = 0, uu_rem_head = 0;
                ptrdiff_t pu_loc_head = 0, pu_rem_head = 0;
                ptrdiff_t up_loc_head = 0, up_rem_head = 0;

                if(pi) {
                    pp_loc_head = Kpp_loc->ptr[ci];
                    pp_rem_head = Kpp_rem->ptr[ci];
                    pu_loc_head = Kpu_loc->ptr[ci];
                    pu_rem_head = Kpu_rem->ptr[ci];
                } else {
                    uu_loc_head = Kuu_loc->ptr[ci];
                    uu_rem_head = Kuu_rem->ptr[ci];
                    up_loc_head = Kup_loc->ptr[ci];
                    up_rem_head = Kup_rem->ptr[ci];
                }

                for(auto a = row_begin(K_loc, i); a; ++a) {
                    ptrdiff_t  j = a.col();
                    value_type v = a.value();
                    char      pj = prm.pmask[j];
                    ptrdiff_t cj = idx[j];

                    if (pi) {
                        if (pj) {
                            Kpp_loc->col[pp_loc_head] = cj;
                            Kpp_loc->val[pp_loc_head] = v;
                            ++pp_loc_head;
                        } else {
                            Kpu_loc->col[pu_loc_head] = cj;
                            Kpu_loc->val[pu_loc_head] = v;
                            ++pu_loc_head;
                        }
                    } else {
                        if (pj) {
                            Kup_loc->col[up_loc_head] = cj;
                            Kup_loc->val[up_loc_head] = v;
                            ++up_loc_head;
                        } else {
                            Kuu_loc->col[uu_loc_head] = cj;
                            Kuu_loc->val[uu_loc_head] = v;
                            ++uu_loc_head;
                        }
                    }
                }

                for(auto a = row_begin(K_rem, i); a; ++a) {
                    ptrdiff_t  j = a.col();
                    value_type v = a.value();
                    char      pj = rmask[j];
                    ptrdiff_t cj = r_idx[j];

                    if (pi) {
                        if (pj) {
                            Kpp_rem->col[pp_rem_head] = cj;
                            Kpp_rem->val[pp_rem_head] = v;
                            ++pp_rem_head;
                        } else {
                            Kpu_rem->col[pu_rem_head] = cj;
                            Kpu_rem->val[pu_rem_head] = v;
                            ++pu_rem_head;
                        }
                    } else {
                        if (pj) {
                            Kup_rem->col[up_rem_head] = cj;
                            Kup_rem->val[up_rem_head] = v;
                            ++up_rem_head;
                        } else {
                            Kuu_rem->col[uu_rem_head] = cj;
                            Kuu_rem->val[uu_rem_head] = v;
                            ++uu_rem_head;
                        }
                    }
                }
            }

            auto Kpp = std::make_shared<matrix>(comm, Kpp_loc, Kpp_rem);
            auto Kuu = std::make_shared<matrix>(comm, Kuu_loc, Kuu_rem);

            Kpu = make_shared<matrix>(comm, Kpu_loc, Kpu_rem);
            Kup = make_shared<matrix>(comm, Kup_loc, Kup_rem);

            AMGCL_TOC("schur blocks");

            std::shared_ptr<backend::numa_vector<value_type>> Kuu_dia;
            if (prm.approx_schur || prm.adjust_p) {
                AMGCL_TIC("Kuu diagonal");
                if (prm.simplec_dia) {
                    Kuu_dia = std::make_shared<backend::numa_vector<value_type>>(nu, false);
#pragma omp parallel for
                    for(ptrdiff_t i = 0; i < nu; ++i) {
                        value_type s = math::zero<value_type>();
                        for(ptrdiff_t j = Kuu_loc->ptr[i], e = Kuu_loc->ptr[i+1]; j < e; ++j) {
                            s += math::norm(Kuu_loc->val[j]);
                        }
                        for(ptrdiff_t j = Kuu_rem->ptr[i], e = Kuu_rem->ptr[i+1]; j < e; ++j) {
                            s += math::norm(Kuu_rem->val[j]);
                        }
                        (*Kuu_dia)[i] = math::inverse(s);
                    }
                } else {
                    Kuu_dia = diagonal(*Kuu_loc, /*invert = */true);
                }
                AMGCL_TOC("Kuu diagonal");
            }

            if (prm.adjust_p) {
                AMGCL_TIC("adjust P");
                // dia(Kuu)^-1 * Kup
                auto Kup_hat = make_shared<matrix>(comm,
                        scaled_rows(*Kuu_dia, *Kup_loc), scaled_rows(*Kuu_dia, *Kup_rem));

                if (prm.adjust_p == 1) {
                    auto L = schur_diagonal(*Kpu, *Kup_hat);
                    Kpp = make_shared<matrix>(comm, subtract(*Kpp_loc, *as_matrix(*L)), Kpp_rem);
                    Ld = backend_type::copy_vector(L, bprm);
                } else {
                    auto S = product(*Kpu, *Kup_hat);
                    Lm = Kpp;
                    Kpp = make_shared<matrix>(comm,
                            subtract(*Kpp_loc, *S->local()),
                            subtract(*Kpp_rem, *S->remote()));
                    Lm->move_to_backend(bprm);
                }
                AMGCL_TOC("adjust P");
            }

            Kpu->move_to_backend(bprm);
            Kup->move_to_backend(bprm);

            if (prm.approx_schur)
                M = backend_type::copy_vector(Kuu_dia, bprm);

            return std::make_tuple(Kuu, Kpp);
        }

        // dia(D) * A
        static std::shared_ptr<build_matrix> scaled_rows(
                const backend::numa_vector<value_type> &D, const build_matrix &A)
        {
            auto B = std::make_shared<build_matrix>(A);
#pragma omp parallel for
            for(ptrdiff_t i = 0; i < static_cast<ptrdiff_t>(B->nrows); ++i)
                for(ptrdiff_t j = B->ptr[i], e = B->ptr[i+1]; j < e; ++j)
                    B->val[j] = D[i] * B->val[j];
            return B;
        }

        // Diagonal of the product A * B
        static std::shared_ptr<backend::numa_vector<value_type>> schur_diagonal(
                const matrix &A, const matrix &B)
        {
            const build_matrix &A_loc = *A.local();
            const build_matrix &A_rem = *A.remote();
            const build_matrix &B_loc = *B.local();

            auto b_nbr = remote_rows(A.cpat(), B);
            const build_matrix &B_nbr = *b_nbr;

            const ptrdiff_t n    = A.loc_rows();
            const ptrdiff_t beg  = B.loc_col_shift();

            auto D = std::make_shared<backend::numa_vector<value_type>>(n, false);

#pragma omp parallel for
            for(ptrdiff_t i = 0; i < n; ++i) {
                value_type s = math::zero<value_type>();

                for(ptrdiff_t j = A_loc.ptr[i], e = A_loc.ptr[i+1]; j < e; ++j) {
                    ptrdiff_t k = A_loc.col[j];
                    for(ptrdiff_t jj = B_loc.ptr[k], ee = B_loc.ptr[k+1]; jj < ee; ++jj)
                        if (B_loc.col[jj] == i) s += A_loc.val[j] * B_loc.val[jj];
                }

                for(ptrdiff_t j = A_rem.ptr[i], e = A_rem.ptr[i+1]; j < e; ++j) {
                    ptrdiff_t k = A.cpat().local_index(A_rem.col[j]);
                    // These have global column numbers
                    for(ptrdiff_t jj = B_nbr.ptr[k], ee = B_nbr.ptr[k+1]; jj < ee; ++jj)
                        if (B_nbr.col[jj] == beg + i) s += A_rem.val[j] * B_nbr.val[jj];
                }

                (*D)[i] = s;
            }

            return D;
        }

        static std::shared_ptr<build_matrix> as_matrix(const backend::numa_vector<value_type> &D) {
            const ptrdiff_t n = D.size();
            auto A = std::make_shared<build_matrix>();
            A->set_size(n, n, false);
            A->ptr[0] = 0;
#pragma omp parallel for
            for(ptrdiff_t i = 0; i < n; ++i) A->ptr[i+1] = i + 1;
            A->set_nonzeros(n);
#pragma omp parallel for
            for(ptrdiff_t i = 0; i < n; ++i) {
                A->col[i] = i;
                A->val[i] = D[i];
            }
            return A;
        }

        // A - B, with sorted rows. Does not depend on the number of columns, so
        // is suitable for remote blocks with global column numbers.
        static std::shared_ptr<build_matrix> subtract(const build_matrix &A, const build_matrix &B) {
            const ptrdiff_t n = A.nrows;

            auto c = std::make_shared<build_matrix>();
            build_matrix &C = *c;
            C.set_size(n, A.ncols, true);

            typedef std::pair<ptrdiff_t, value_type> entry;

            // Combines the rows of A and B, returns the row width.
            auto merge = [&](ptrdiff_t i, std::vector<entry> &row) -> ptrdiff_t {
                row.clear();
                for(ptrdiff_t j = A.ptr[i], e = A.ptr[i+1]; j < e; ++j)
                    row.push_back(entry(A.col[j], A.val[j]));
                for(ptrdiff_t j = B.ptr[i], e = B.ptr[i+1]; j < e; ++j)
                    row.push_back(entry(B.col[j], -B.val[j]));

                std::sort(row.begin(), row.end(), [](const entry &a, const entry &b) {
                        return a.first < b.first;
                        });

                ptrdiff_t w = 0;
                for(size_t j = 0; j < row.size(); ++j) {
                    if (w && row[w-1].first == row[j].first)
                        row[w-1].second += row[j].second;
                    else
                        row[w++] = row[j];
                }
                return w;
            };

#pragma omp parallel
            {
                std::vector<entry> row;
#pragma omp for
                for(ptrdiff_t i = 0; i < n; ++i)
                    C.ptr[i+1] = merge(i, row);
            }

            C.set_nonzeros(C.scan_row_sizes());

#pragma omp parallel
            {
                std::vector<entry> row;
#pragma omp for
                for(ptrdiff_t i = 0; i < n; ++i) {
                    ptrdiff_t w = merge(i, row);
                    for(ptrdiff_t j = 0, head = C.ptr[i]; j < w; ++j, ++head) {
                        C.col[head] = row[j].first;
                        C.val[head] = row[j].second;
                    }
                }
            }

            return c;
        }

#ifdef AMGCL_DEBUG
        template <typename I, typename E>
        void report(const std::string &name, const std::tuple<I, E> &c) const {
            if (comm.rank == 0 && prm.report >= 1) {
                std::cout << name << " (" << std::get<0>(c) << ", " << std::get<1>(c) << ")\n";
            }
        }
#else
        template <typename I, typename E>
        void report(const std::string&, const std::tuple<I, E>&) const {
        }
#endif

};

} // namespace mpi

namespace backend {

template <class US, class PS, class Alpha, class Beta, class Vec1, class Vec2>
struct spmv_impl< Alpha, mpi::schur_pressure_correction<US, PS>, Vec1, Beta, Vec2>
{
    static void apply(Alpha alpha, const mpi::schur_pressure_correction<US, PS> &A, const Vec1 &x, Beta beta, Vec2 &y)
    {
        A.spmv(alpha, x, beta, y);
    }
};

template <class US, class PS, class Vec1, class Vec2, class Vec3>
struct residual_impl< mpi::schur_pressure_correction<US, PS>, Vec1, Vec2, Vec3>
{
    static void apply(const Vec1 &rhs, const mpi::schur_pressure_correction<US, PS> &A, const Vec2 &x, Vec3 &r)
    {
        backend::copy(rhs, r);
        A.spmv(-1, x, 1, r);
    }
};

} // namespace backend
} // namespace amgcl


#endif
