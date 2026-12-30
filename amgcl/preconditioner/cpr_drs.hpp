#ifndef AMGCL_PRECONDITIONER_CPR_DRS_HPP
#define AMGCL_PRECONDITIONER_CPR_DRS_HPP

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
 * \file   amgcl/preconditioner/cpr_drs.hpp
 * \author Denis Demidov <dennis.demidov@gmail.com>
 * \brief  CPR preconditioner with Dynamic Row Sum modification.
 */

#include <vector>
#include <algorithm>

#include <memory>
#include <tuple>
#include <cstdint>

#include <amgcl/backend/builtin.hpp>
#include <amgcl/backend/detail/mixing.hpp>
#include <amgcl/backend/detail/update.hpp>
#include <amgcl/detail/rebuild.hpp>
#include <amgcl/detail/pressure_rows.hpp>
#include <amgcl/util.hpp>

namespace amgcl {
namespace preconditioner {

template <class PPrecond, class SPrecond>
class cpr_drs {
    static_assert(
            math::static_rows<typename PPrecond::backend_type::value_type>::value == 1,
            "Pressure backend should have scalar value type!"
            );

    static_assert(
            backend::detail::composable_backends<
                typename PPrecond::backend_type,
                typename SPrecond::backend_type
                >::value,
            "Backends for pressure and flow preconditioners should coincide!"
            );
    public:
        typedef typename SPrecond::backend_type backend_type;
        typedef typename PPrecond::backend_type backend_type_p;

        typedef typename backend_type::value_type   value_type;
        typedef typename math::scalar_of<value_type>::type scalar_type;
        typedef typename backend_type::matrix       matrix;
        typedef typename backend_type::vector       vector;
        typedef typename backend_type_p::value_type value_type_p;
        typedef typename backend_type_p::matrix     matrix_p;
        typedef typename backend_type_p::vector     vector_p;

        typedef typename backend_type::params       backend_params;

        typedef typename backend::builtin<value_type>::matrix   build_matrix;
        typedef typename backend::builtin<value_type_p>::matrix build_matrix_p;

        struct params {
            typedef typename PPrecond::params pprecond_params;
            typedef typename SPrecond::params sprecond_params;

            pprecond_params pprecond;
            sprecond_params sprecond;

            int    block_size;
            size_t active_rows;
            double eps_dd;
            double eps_ps;


            /// Only compute the residual of the pressure equations after the first stage.
            /**
             * The rows of the pressure equations are combined during the setup
             * and stored as another matrix. With the block size B it has B
             * times fewer values than the system matrix, and replaces the
             * product with that one on each application. The result only
             * differs by the rounding errors.
             */
            bool pressure_residual;

            std::vector<double> weights;

            params()
                : block_size(math::static_rows<value_type>::value == 1 ? 2 : math::static_rows<value_type>::value),
                  active_rows(0), eps_dd(0.2), eps_ps(0.02), pressure_residual(false) {}

#ifndef AMGCL_NO_BOOST
            params(const boost::property_tree::ptree &p)
                : AMGCL_PARAMS_IMPORT_CHILD(p, pprecond),
                  AMGCL_PARAMS_IMPORT_CHILD(p, sprecond),
                  AMGCL_PARAMS_IMPORT_VALUE(p, block_size),
                  AMGCL_PARAMS_IMPORT_VALUE(p, active_rows),
                  AMGCL_PARAMS_IMPORT_VALUE(p, eps_dd),
                  AMGCL_PARAMS_IMPORT_VALUE(p, eps_ps),
                  AMGCL_PARAMS_IMPORT_VALUE(p, pressure_residual)
            {
                void  *ptr = 0;
                size_t n   = 0;

                ptr = p.get("weights",      ptr);
                n   = p.get("weights_size", n);

                if (ptr) {
                    precondition(n > 0,
                            "Error in cpr_wdrs parameters: "
                            "weights is set, but weights_size is not"
                            );

                    weights.assign(
                            static_cast<double*>(ptr),
                            static_cast<double*>(ptr) + n);
                }

                check_params(p, {"pprecond", "sprecond", "block_size", "active_rows", "eps_dd", "eps_ps", "weights", "weights_size", "pressure_residual"});
            }

            void get(boost::property_tree::ptree &p, const std::string &path = "") const
            {
                AMGCL_PARAMS_EXPORT_CHILD(p, path, pprecond);
                AMGCL_PARAMS_EXPORT_CHILD(p, path, sprecond);
                AMGCL_PARAMS_EXPORT_VALUE(p, path, block_size);
                AMGCL_PARAMS_EXPORT_VALUE(p, path, active_rows);
                AMGCL_PARAMS_EXPORT_VALUE(p, path, eps_dd);
                AMGCL_PARAMS_EXPORT_VALUE(p, path, eps_ps);
                AMGCL_PARAMS_EXPORT_VALUE(p, path, pressure_residual);
            }
#endif
        } prm;

        template <class Matrix>
        cpr_drs(
                const Matrix &K,
                const params &prm = params(),
                const backend_params &bprm = backend_params()
               ) : prm(prm), n(backend::rows(K))
        {
            init(std::make_shared<build_matrix>(K), bprm);
        }

        cpr_drs(
                std::shared_ptr<build_matrix> K,
                const params &prm = params(),
                const backend_params &bprm = backend_params()
               ) : prm(prm), n(backend::rows(*K))
        {
            init(K, bprm);
        }

        template <class Vec1, class Vec2>
        void apply(const Vec1 &rhs, Vec2 &&x) const {
            const auto one = math::identity<scalar_type>();
            const auto zero = math::zero<scalar_type>();

            AMGCL_TIC("sprecond");
            S->apply(rhs, x);
            AMGCL_TOC("sprecond");

            if (Kp) {
                backend::spmv( one, *Fpp, rhs, zero, *rp);
                backend::spmv(-one, *Kp, x, one, *rp);
            } else {
                backend::residual(rhs, S->system_matrix(), x, *rs);
                backend::spmv(one, *Fpp, *rs, zero, *rp);
            }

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

        /* Perform a partial update of the CPR preconditioner. This function
         * leaves the AMG hierarchy intact, but updates the global preconditioner
         * SPrecond and optionally also the transfer operator Fpp.
         */
        template <class Matrix>
        void partial_update(
                const Matrix &K,
                bool update_transfer_ops = true,
                const backend_params &bprm = backend_params()
              )
        {
            auto K_ptr = std::make_shared<build_matrix>(K);
            // Update global preconditioner
            S = std::make_shared<SPrecond>(K_ptr, prm.sprecond, bprm);
            if(update_transfer_ops){
              // Update transfer operator Fpp
              update_transfer(
                  K_ptr,
                  bprm,
                  std::integral_constant<bool, math::static_rows<value_type>::value == 1>()
                );
            } else {
              set_pressure_rows(*K_ptr, bprm);
            }
        }

        /// Rebuild the preconditioner for the new values of the system matrix.
        /**
         * Computes the pressure matrix and the transfer operator again, and
         * updates both of the nested preconditioners. AMG with allow_rebuild
         * set reuses its transfer operators, and any other nested
         * preconditioner is created anew.
         *
         * The nonzero pattern of the matrix should not change. Otherwise
         * std::runtime_error is thrown, and the preconditioner stays as it was.
         */
        template <class Matrix>
        void rebuild(
                const Matrix &K,
                const backend_params &bprm = backend_params()
                )
        {
            rebuild(std::make_shared<build_matrix>(K), bprm);
        }

        void rebuild(
                std::shared_ptr<build_matrix> K,
                const backend_params &bprm = backend_params()
                )
        {
            precondition(try_rebuild(K, bprm),
                    "CPR: the nonzero pattern of the matrix has changed, "
                    "rebuild() is not possible. Create a new preconditioner.");
        }

        /// Same as rebuild(), but returns false if the nonzero pattern of the matrix has changed.
        template <class Matrix>
        bool try_rebuild(
                const Matrix &K,
                const backend_params &bprm = backend_params()
                )
        {
            return try_rebuild(std::make_shared<build_matrix>(K), bprm);
        }

        bool try_rebuild(
                std::shared_ptr<build_matrix> K,
                const backend_params &bprm = backend_params()
                )
        {
            if (backend::rows(*K) != n || detail::pattern_hash(*K) != pattern)
                return false;

            AMGCL_TIC("rebuild");
            std::shared_ptr<build_matrix_p> fpp, App;
            std::tie(fpp, App) = pressure_system(K, is_scalar());

            AMGCL_TIC("pprecond");
            detail::rebuild_or_create(P, App, bprm, [&]() {
                    return std::make_shared<PPrecond>(App, prm.pprecond, bprm); });
            AMGCL_TOC("pprecond");
            AMGCL_TIC("sprecond");
            detail::rebuild_or_create(S, K, bprm, [&]() {
                    return std::make_shared<SPrecond>(K, prm.sprecond, bprm); });
            AMGCL_TOC("sprecond");

            set_transfer(fpp, K, bprm);
            AMGCL_TOC("rebuild");

            return true;
        }

        const PPrecond& pprecond() const { return *P; }
        const SPrecond& sprecond() const { return *S; }

    private:
        typedef std::integral_constant<bool, math::static_rows<value_type>::value == 1> is_scalar;

        size_t n, np;
        std::uint64_t pattern;

        std::shared_ptr<PPrecond> P;
        std::shared_ptr<SPrecond> S;

        std::shared_ptr<matrix_p> Fpp, Scatter, Kp;
        std::shared_ptr<build_matrix_p> bFpp; // Only used with pressure_residual.
        std::shared_ptr<vector>   rs;
        std::shared_ptr<vector_p> rp, xp;

        // Returns pressure transfer operator fpp and (optionally)
        // partially constructed pressure system matrix App.
        std::tuple<std::shared_ptr<build_matrix_p>, std::shared_ptr<build_matrix_p>>
        first_scalar_pass(std::shared_ptr<build_matrix> K, bool get_app = true) {
            typedef typename backend::row_iterator<build_matrix>::type row_iterator;
            const int       B = prm.block_size;
            const ptrdiff_t N = (prm.active_rows ? prm.active_rows : n);

            np = N / B;

            auto fpp = std::make_shared<build_matrix_p>();
            fpp->set_size(np, n);
            fpp->set_nonzeros(n);
            fpp->ptr[0] = 0;

            std::shared_ptr<build_matrix_p> App;
            if (get_app) {
                App = std::make_shared<build_matrix_p>();
                App->set_size(np, np, true);
            }

#pragma omp parallel
            {
                std::vector<value_type> a_dia(B), a_off(B), a_top(B);
                std::vector<row_iterator> k; k.reserve(B);

#pragma omp for
                for(ptrdiff_t ip = 0; ip < static_cast<ptrdiff_t>(np); ++ip) {
                    ptrdiff_t ik = ip * B;
                    bool      done = true;
                    ptrdiff_t cur_col = 0;

                    std::fill(a_dia.begin(), a_dia.end(), 0);
                    std::fill(a_off.begin(), a_off.end(), 0);
                    std::fill(a_top.begin(), a_top.end(), 0);

                    k.clear();
                    for(int i = 0; i < B; ++i) {
                        k.push_back(backend::row_begin(*K, ik + i));

                        if (k.back() && k.back().col() < N) {
                            ptrdiff_t col = k.back().col() / B;
                            if (done) {
                                cur_col = col;
                                done = false;
                            } else {
                                cur_col = std::min(cur_col, col);
                            }
                        }
                    }

                    while (!done) {
                        if (get_app) ++App->ptr[ip+1];

                        ptrdiff_t end = (cur_col + 1) * B;

                        for(int i = 0; i < B; ++i) {
                            for(; k[i] && k[i].col() < end; ++k[i]) {
                                ptrdiff_t  c = k[i].col() % B;
                                value_type v = k[i].value();

                                if (i == 0) {
                                    a_top[c] += std::abs(v);
                                }

                                if (c == 0) {
                                    if (cur_col == ip) {
                                        a_dia[i] = v;
                                    } else {
                                        a_off[i] += std::abs(v);
                                    }
                                }
                            }
                        }

                        // Get next column number.
                        done = true;
                        for(int i = 0; i < B; ++i) {
                            if (k[i] && k[i].col() < N) {
                                ptrdiff_t col = k[i].col() / B;
                                if (done) {
                                    cur_col = col;
                                    done = false;
                                } else {
                                    cur_col = std::min(cur_col, col);
                                }
                            }
                        }
                    }

                    for(int i = 0; i < B; ++i) {
                        fpp->col[ik+i] = ik+i;
                        double delta = 1;

                        if (!prm.weights.empty())
                            delta *= prm.weights[ik+i];

                        if (i > 0) {
                            if (a_dia[i] < prm.eps_dd * a_off[i])
                                delta = 0;

                            if (a_top[i] < prm.eps_ps * std::abs(a_dia[0]))
                                delta = 0;
                        }

                        fpp->val[ik+i] = delta;
                    }

                    fpp->ptr[ip+1] = ik + B;
                }
            }

            if (get_app)
                App->set_nonzeros(App->scan_row_sizes());

            return std::make_tuple(fpp, App);
        }

        void init(std::shared_ptr<build_matrix> K, const backend_params &bprm) {
            pattern = detail::pattern_hash(*K);

            std::shared_ptr<build_matrix_p> fpp, App;
            std::tie(fpp, App) = pressure_system(K, is_scalar());

            AMGCL_TIC("pprecond");
            P = std::make_shared<PPrecond>(App, prm.pprecond, bprm);
            AMGCL_TOC("pprecond");
            AMGCL_TIC("sprecond");
            S = std::make_shared<SPrecond>(K,   prm.sprecond, bprm);
            AMGCL_TOC("sprecond");

            set_transfer(fpp, K, bprm);
            Scatter = backend_type_p::copy_matrix(scatter_matrix(), bprm);

            rp = backend_type_p::create_vector(np, bprm);
            xp = backend_type_p::create_vector(np, bprm);
            if (!prm.pressure_residual)
                rs = backend_type::create_vector(n, bprm);
        }

        // Stores the pressure transfer operator on the backend.
        void set_transfer(std::shared_ptr<build_matrix_p> fpp,
                std::shared_ptr<build_matrix> K, const backend_params &bprm)
        {
            if (prm.pressure_residual) bFpp = fpp;
            backend::detail::assign_matrix<backend_type_p>(Fpp, fpp, bprm);
            set_pressure_rows(*K, bprm);
        }

        // Stores the rows of the pressure equations for the system matrix K.
        void set_pressure_rows(const build_matrix &K, const backend_params &bprm) {
            if (prm.pressure_residual)
                backend::detail::assign_matrix<backend_type_p>(Kp, detail::pressure_rows(*bFpp, K), bprm);
        }

        // Adds the pressure correction to the first unknown in each cell.
        std::shared_ptr<build_matrix_p> scatter_matrix() const {
            const ptrdiff_t B = is_scalar::value ? prm.block_size : math::static_rows<value_type>::value;
            const ptrdiff_t m = is_scalar::value ? n : np * B;

            auto scatter = std::make_shared<build_matrix_p>();
            scatter->set_size(m, np);
            scatter->set_nonzeros(np);
            scatter->ptr[0] = 0;

#pragma omp parallel for
            for(ptrdiff_t i = 0; i < m; ++i)
                scatter->ptr[i+1] = std::min<ptrdiff_t>(np, i / B + 1);

#pragma omp parallel for
            for(ptrdiff_t ip = 0; ip < static_cast<ptrdiff_t>(np); ++ip) {
                scatter->col[ip] = ip;
                scatter->val[ip] = math::identity<value_type_p>();
            }

            return scatter;
        }

        // Returns the pressure transfer operator and the pressure matrix.
        // The system matrix has scalar values.
        std::tuple<std::shared_ptr<build_matrix_p>, std::shared_ptr<build_matrix_p>>
        pressure_system(std::shared_ptr<build_matrix> K, std::true_type)
        {
            typedef typename backend::row_iterator<build_matrix>::type row_iterator;
            const int       B = prm.block_size;
            const ptrdiff_t N = (prm.active_rows ? prm.active_rows : n);

            precondition(
                    prm.weights.empty() || prm.weights.size() == static_cast<size_t>(N),
                    "CPR: weights size is not equal to number of active rows.");

            np = N / B;

            std::shared_ptr<build_matrix_p> fpp, App;
            std::tie(fpp, App) = first_scalar_pass(K);

#pragma omp parallel
            {
                std::vector<row_iterator> k; k.reserve(B);

#pragma omp for
                for(ptrdiff_t ip = 0; ip < static_cast<ptrdiff_t>(np); ++ip) {
                    ptrdiff_t ik = ip * B;
                    ptrdiff_t head = App->ptr[ip];
                    bool      done = true;
                    ptrdiff_t cur_col = 0;

                    value_type_p *d = &fpp->val[ik];

                    k.clear();
                    for(int i = 0; i < B; ++i) {
                        k.push_back(backend::row_begin(*K, ik + i));

                        if (k.back() && k.back().col() < N) {
                            ptrdiff_t col = k.back().col() / B;
                            if (done) {
                                cur_col = col;
                                done = false;
                            } else {
                                cur_col = std::min(cur_col, col);
                            }
                        }
                    }

                    while (!done) {
                        ptrdiff_t  end = (cur_col + 1) * B;
                        value_type_p app = 0;

                        for(int i = 0; i < B; ++i) {
                            for(; k[i] && k[i].col() < end; ++k[i]) {
                                if (k[i].col() % B == 0) {
                                    app += d[i] * k[i].value();
                                }
                            }
                        }

                        App->col[head] = cur_col;
                        App->val[head] = app;
                        ++head;

                        // Get next column number.
                        done = true;
                        for(int i = 0; i < B; ++i) {
                            if (k[i] && k[i].col() < N) {
                                ptrdiff_t col = k[i].col() / B;
                                if (done) {
                                    cur_col = col;
                                    done = false;
                                } else {
                                    cur_col = std::min(cur_col, col);
                                }
                            }
                        }
                    }
                }
            }

            return std::make_tuple(fpp, App);
        }

        void update_transfer(std::shared_ptr<build_matrix> K, const backend_params bprm, std::true_type)
        {
            auto fpp = std::get<0>(first_scalar_pass(K, /*get_app*/false));
            set_transfer(fpp, K, bprm);
        }

        // The system matrix has block values.
        std::tuple<std::shared_ptr<build_matrix_p>, std::shared_ptr<build_matrix_p>>
        pressure_system(std::shared_ptr<build_matrix> K, std::false_type)
        {
            const int       B = math::static_rows<value_type>::value;
            const ptrdiff_t N = (prm.active_rows ? prm.active_rows : n);

            precondition(
                    prm.weights.empty() || prm.weights.size() == static_cast<size_t>(N * B),
                    "CPR: weights size is not equal to number of active rows.");

            np = N;

            auto fpp = std::make_shared<build_matrix_p>();
            fpp->set_size(np, np * B);
            fpp->set_nonzeros(np * B);
            fpp->ptr[0] = 0;

            auto App = std::make_shared<build_matrix_p>();
            App->set_size(np, np, true);
            App->set_nonzeros(K->nnz);
            App->ptr[0] = 0;

#pragma omp parallel for
            for (ptrdiff_t i = 0; i < static_cast<ptrdiff_t>(np); ++i) {
                ptrdiff_t ik = i * B;
                for(int k = 0; k < B; ++k, ++ik) {
                    fpp->col[ik] = ik;
                }
                fpp->ptr[i + 1] = ik;

                ptrdiff_t row_beg = K->ptr[i];
                ptrdiff_t row_end = K->ptr[i + 1];
                App->ptr[i+1] = row_end;

                value_type_p *d = &fpp->val[i * B];
                const double *w = prm.weights.empty() ? nullptr : &prm.weights[i * B];

                std::array<value_type_p, B> a_dia{};
                std::array<value_type_p, B> a_off{};
                std::array<value_type_p, B> a_top{};

                for(ptrdiff_t j = row_beg; j < row_end; ++j) {
                    ptrdiff_t  c = K->col[j];
                    value_type v = K->val[j];

                    for(int k = 0; k < B; ++k) {
                        a_top[k] += std::abs(v(0,k));
                        if (c == i) {
                            a_dia[k] = v(k,0);
                        } else {
                            a_off[k] += std::abs(v(k,0));
                        }
                    }
                }

                for(int k = 0; k < B; ++k) {
                    if (k > 0 &&
                            (a_dia[k] < prm.eps_dd * a_off[k] ||
                             a_top[k] < prm.eps_ps * std::abs(a_dia[0])
                            ))
                    {
                        d[k] = 0;
                    } else {
                        d[k] = w ? w[k] : 1.0;
                    }
                }

                for(ptrdiff_t j = row_beg; j < row_end; ++j) {
                    App->col[j] = K->col[j];

                    value_type_p app = 0;
                    for(int k = 0; k < B; ++k)
                        app += d[k] * K->val[j](k,0);

                    App->val[j] = app;
                }
            }

            return std::make_tuple(fpp, App);
        }

        void update_transfer(std::shared_ptr<build_matrix> K, const backend_params bprm, std::false_type)
        {
            const int       B = math::static_rows<value_type>::value;
            const ptrdiff_t N = (prm.active_rows ? prm.active_rows : n);

            precondition(
                    prm.weights.empty() || prm.weights.size() == static_cast<size_t>(N * B),
                    "CPR: weights size is not equal to number of active rows.");

            np = N;

            auto fpp = std::make_shared<build_matrix_p>();
            fpp->set_size(np, np * B);
            fpp->set_nonzeros(np * B);
            fpp->ptr[0] = 0;

#pragma omp parallel for
            for (ptrdiff_t i = 0; i < static_cast<ptrdiff_t>(np); ++i) {
                ptrdiff_t ik = i * B;
                for(int k = 0; k < B; ++k, ++ik) {
                    fpp->col[ik] = ik;
                }
                fpp->ptr[i + 1] = ik;

                ptrdiff_t row_beg = K->ptr[i];
                ptrdiff_t row_end = K->ptr[i + 1];

                value_type_p *d = &fpp->val[i * B];
                const double *w = prm.weights.empty() ? nullptr : &prm.weights[i * B];

                std::array<value_type_p, B> a_dia{};
                std::array<value_type_p, B> a_off{};
                std::array<value_type_p, B> a_top{};

                for(ptrdiff_t j = row_beg; j < row_end; ++j) {
                    ptrdiff_t  c = K->col[j];
                    value_type v = K->val[j];

                    for(int k = 0; k < B; ++k) {
                        a_top[k] += std::abs(v(0,k));
                        if (c == i) {
                            a_dia[k] = v(k,0);
                        } else {
                            a_off[k] += std::abs(v(k,0));
                        }
                    }
                }

                for(int k = 0; k < B; ++k) {
                    if (k > 0 &&
                            (a_dia[k] < prm.eps_dd * a_off[k] ||
                             a_top[k] < prm.eps_ps * std::abs(a_dia[0])
                            ))
                    {
                        d[k] = 0;
                    } else {
                        d[k] = w ? w[k] : 1.0;
                    }
                }
            }
            set_transfer(fpp, K, bprm);
        }


        friend std::ostream& operator<<(std::ostream &os, const cpr_drs &p) {
            os << "CPR_DRS (two-stage preconditioner)\n"
                  "### Pressure preconditioner:\n"
               << *p.P << "\n"
                  "### Global preconditioner:\n"
               << *p.S << std::endl;
            return os;
        }
};

} // namespace preconditioner
} // namespace amgcl


#endif
