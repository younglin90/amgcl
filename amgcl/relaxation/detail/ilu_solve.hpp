#ifndef AMGCL_RELAXATION_DETAIL_ILU_SOLVE_HPP
#define AMGCL_RELAXATION_DETAIL_ILU_SOLVE_HPP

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
 * \file   amgcl/relaxation/detail/ilu_solve.hpp
 * \author Denis Demidov <dennis.demidov@gmail.com>
 * \brief  Solver for sparse triangular systems obtained as a result of an
 *         incomplete LU factorization.
 */

#include <tuple>

#include <amgcl/backend/interface.hpp>
#include <amgcl/backend/builtin.hpp>
#include <amgcl/backend/builtin_hybrid.hpp>
#include <amgcl/relaxation/detail/level_schedule.hpp>
#include <amgcl/util.hpp>

namespace amgcl {
namespace relaxation {
namespace detail {

template <class Backend>
class ilu_solve {
    public:
        typedef typename Backend::params backend_params;
        typedef typename Backend::value_type value_type;
        typedef typename Backend::col_type col_type;
        typedef typename Backend::ptr_type ptr_type;
        typedef typename Backend::matrix matrix;
        typedef typename Backend::vector vector;
        typedef typename Backend::matrix_diagonal matrix_diagonal;
        typedef typename backend::builtin<value_type, col_type, ptr_type>::matrix build_matrix;
        typedef typename math::scalar_of<value_type>::type scalar_type;

        struct params {
            /// Number of Jacobi iterations.
            unsigned    iters;

            /// Damping factor.
            scalar_type damping;

            params() : iters(2), damping(0.72) {}

#ifndef AMGCL_NO_BOOST
            params(const boost::property_tree::ptree &p)
                : AMGCL_PARAMS_IMPORT_VALUE(p, iters)
                , AMGCL_PARAMS_IMPORT_VALUE(p, damping)
            {
                check_params(p, {"iters", "damping"});
            }

            void get(boost::property_tree::ptree &p, const std::string &path) const {
                AMGCL_PARAMS_EXPORT_VALUE(p, path, iters);
                AMGCL_PARAMS_EXPORT_VALUE(p, path, damping);
            }
#endif
        } prm;

    public:
        ilu_solve(
                std::shared_ptr<build_matrix> L,
                std::shared_ptr<build_matrix> U,
                std::shared_ptr<backend::numa_vector<value_type> > D,
                const params &prm = params(),
                const backend_params &bprm = backend_params()
                ) :
            prm(prm),
            L(Backend::copy_matrix(L, bprm)),
            U(Backend::copy_matrix(U, bprm)),
            D(Backend::copy_vector(D, bprm)),
            t1(Backend::create_vector(backend::rows(*L), bprm)),
            t2(Backend::create_vector(backend::rows(*L), bprm))
        {}

        template <class Vector>
        void solve(Vector &x) {
            vector *y0 = t1.get();
            vector *y1 = t2.get();

            backend::axpby(prm.damping, x, 0.0, *y0);
            for(unsigned i = 0; i < prm.iters; ++i) {
                backend::residual(x, *L, *y0, *y1);
                backend::axpby(prm.damping, *y1, (1-prm.damping), *y0);
            }

            backend::vmul(prm.damping, *D, *y0, 0.0, x);
            for(unsigned i = 0; i < prm.iters; ++i) {
                backend::residual(*y0, *U, x, *y1);
                backend::vmul(prm.damping, *D, *y1, (1-prm.damping), x);
            }
        }

        size_t bytes() const {
            return
                backend::bytes(*L) +
                backend::bytes(*U) +
                backend::bytes(*D) +
                backend::bytes(*t1) +
                backend::bytes(*t2);
        }

    private:
        std::shared_ptr<matrix> L;
        std::shared_ptr<matrix> U;
        std::shared_ptr<matrix_diagonal> D;
        std::shared_ptr<vector> t1, t2;
};

template <class value_type, class col_type, class ptr_type>
class ilu_solve< backend::builtin<value_type, col_type, ptr_type> > {
    public:
        typedef backend::builtin<value_type, col_type, ptr_type> Backend;
        typedef typename Backend::params backend_params;
        typedef typename Backend::matrix matrix;
        typedef typename Backend::vector vector;
        typedef typename Backend::matrix_diagonal matrix_diagonal;
        typedef typename backend::builtin<value_type, col_type, ptr_type>::matrix build_matrix;
        typedef typename Backend::rhs_type rhs_type;
        typedef typename math::scalar_of<value_type>::type scalar_type;

        struct params {
            /// Use serial version of the algorithm
            bool serial;

            /// Number of Jacobi iterations.
            unsigned    iters;

            /// Damping factor.
            scalar_type damping;

            params() : serial(num_threads() < 4), iters(0), damping(0.72) {}

#ifndef AMGCL_NO_BOOST
            params(const boost::property_tree::ptree &p)
                : AMGCL_PARAMS_IMPORT_VALUE(p, serial),
                  AMGCL_PARAMS_IMPORT_VALUE(p, iters)
                , AMGCL_PARAMS_IMPORT_VALUE(p, damping)
            {
                check_params(p, {"serial", "iters", "damping"});
            }

            void get(boost::property_tree::ptree &p, const std::string &path) const {
                AMGCL_PARAMS_EXPORT_VALUE(p, path, serial);
                AMGCL_PARAMS_EXPORT_VALUE(p, path, iters);
                AMGCL_PARAMS_EXPORT_VALUE(p, path, damping);
            }
#endif
        } prm;

        ilu_solve(
                std::shared_ptr<build_matrix> L,
                std::shared_ptr<build_matrix> U,
                std::shared_ptr<backend::numa_vector<value_type> > D,
                const params &prm = params(),
                const backend_params& bprm = backend_params()
                ) : prm(prm)
        {
            if(prm.iters == 0)
            {
                if (prm.serial)
                    serial_init(L, U, D);
                else
                    parallel_init(L, U, D);
            }
            else
            {
                serial_init(L, U, D);
                t1 = Backend::create_vector(backend::rows(*L), bprm);
                t2 = Backend::create_vector(backend::rows(*L), bprm);
            }
        }

        template <class Vector>
        void solve(Vector &x) {
            if(prm.iters == 0)
            {
                if (prm.serial)
                    serial_solve(x);
                else
                    parallel_solve(x);
            }
            else
                solve_jacobi(x);
        }

        size_t bytes() const {
            size_t b = 0;

            if (L) b += backend::bytes(*L);
            if (U) b += backend::bytes(*U);
            if (D) b += backend::bytes(*D);

            if (lower) b += lower->bytes();
            if (upper) b += upper->bytes();

            if(t1) b += backend::bytes(*t1);
            if(t2) b += backend::bytes(*t2);

            return b;
        }

    private:
        static int num_threads() {
#ifdef _OPENMP
            return omp_get_max_threads();
#else
            return 1;
#endif
        }

        static int team_size() {
#ifdef _OPENMP
            return omp_get_num_threads();
#else
            return 1;
#endif
        }

        static int thread_id() {
#ifdef _OPENMP
            return omp_get_thread_num();
#else
            return 0;
#endif
        }

        // copies of the input matrices for the fallback (serial)
        // implementation:
        std::shared_ptr<matrix>          L;
        std::shared_ptr<matrix>          U;
        std::shared_ptr<matrix_diagonal> D;

        std::shared_ptr<vector> t1, t2;

        void serial_init(
                std::shared_ptr<build_matrix>    L,
                std::shared_ptr<build_matrix>    U,
                std::shared_ptr<matrix_diagonal> D
                )
        {
            this->L = L;
            this->U = U;
            this->D = D;
        }

        template <class Vector>
        void serial_solve(Vector &x) {
            const size_t n = backend::rows(*L);

            const matrix          &L = *(this->L);
            const matrix          &U = *(this->U);
            const matrix_diagonal &D = *(this->D);

            for(size_t i = 0; i < n; i++) {
                for(ptrdiff_t j = L.ptr[i], e = L.ptr[i+1]; j < e; ++j)
                    x[i] -= L.val[j] * x[L.col[j]];
            }

            for(size_t i = n; i-- > 0;) {
                for(ptrdiff_t j = U.ptr[i], e = U.ptr[i+1]; j < e; ++j)
                    x[i] -= U.val[j] * x[U.col[j]];
                x[i] = D[i] * x[i];
            }
        }

        // OpenMP solver for sparse triangular systems.
        // The solver uses level scheduling approach, unless the levels are too
        // small for that.
        // Each level (a set of matrix rows that can be computed independently)
        // is split into tasks, a task per thread, and the matrix data is
        // distributed across threads to improve cache and NUMA locality.
        template <bool lower>
        struct sptr_solve {
            // a task is a set of rows that can be computed independently by a
            // single thread.
            struct task {
                ptrdiff_t beg, end; // rows to process

                task(ptrdiff_t beg, ptrdiff_t end) : beg(beg), end(end) {}
            };

            // The input matrix and the diagonal, if the levels are too small
            // to be split. The rows are then processed in the natural order by
            // a single thread, and the rest of the storage is not used.
            std::shared_ptr<build_matrix>    A;
            std::shared_ptr<matrix_diagonal> dia;

            // The number of tasks in a level. The tasks are created for the
            // threads available in the constructor, but any number of threads
            // may process them.
            int ntasks;
            ptrdiff_t nlev;

            // task-specific storage:
            std::vector< std::vector<task> > tasks;
            std::vector< backend::numa_vector<ptrdiff_t>  > ptr;
            std::vector< backend::numa_vector<ptrdiff_t>  > col;
            std::vector< backend::numa_vector<value_type> > val;
            std::vector< backend::numa_vector<ptrdiff_t>  > ord; // rows ordered by levels
            std::vector< backend::numa_vector<value_type> > D;

            sptr_solve(
                    std::shared_ptr<build_matrix> matrix,
                    std::shared_ptr<matrix_diagonal> diagonal,
                    const level_schedule &levels
                    )
                : ntasks(0), nlev(levels.size())
            {
                const build_matrix    &A  = *matrix;
                const matrix_diagonal &_D = *diagonal;

                const double work = 1.0 * backend::nonzeros(A) + 4.0 * backend::rows(A);

                if (!levels.pays_off(work, num_threads())) {
                    this->A = matrix;
                    if (!lower) dia = diagonal;
                    return;
                }

#pragma omp parallel
                {
#pragma omp single
                    {
                        ntasks = team_size();
                        std::vector< std::vector<task> >(ntasks).swap(tasks);
                        std::vector< backend::numa_vector<ptrdiff_t>  >(ntasks).swap(ptr);
                        std::vector< backend::numa_vector<ptrdiff_t>  >(ntasks).swap(col);
                        std::vector< backend::numa_vector<value_type> >(ntasks).swap(val);
                        std::vector< backend::numa_vector<ptrdiff_t>  >(ntasks).swap(ord);
                        if (!lower) std::vector< backend::numa_vector<value_type> >(ntasks).swap(D);
                    }

                    const int tid = thread_id();

                    // 1. Split each level into ntasks tasks. The tasks of a
                    //    thread are numbered consecutively in its storage.
                    std::vector<task> mine;
                    mine.reserve(nlev);

                    ptrdiff_t loc_rows = 0;
                    ptrdiff_t loc_cols = 0;

                    for(ptrdiff_t lev = 0; lev < nlev; ++lev) {
                        ptrdiff_t beg, end;
                        std::tie(beg, end) = levels.split(lev, tid, ntasks);

                        mine.push_back(task(loc_rows, loc_rows + end - beg));

                        loc_rows += end - beg;
                        for(ptrdiff_t r = beg; r < end; ++r) {
                            ptrdiff_t i = levels[r];
                            loc_cols += A.ptr[i+1] - A.ptr[i];
                        }
                    }

                    // 2. Reorganize matrix data for better cache and NUMA
                    //    locality. The descriptors of the arrays share cache
                    //    lines with those of the other threads, so only use
                    //    raw pointers in the loop.
                    ptr[tid].resize(loc_rows + 1, false);
                    ord[tid].resize(loc_rows,     false);
                    col[tid].resize(loc_cols,     false);
                    val[tid].resize(loc_cols,     false);
                    if (!lower) D[tid].resize(loc_rows, false);

                    ptrdiff_t  *p = ptr[tid].data();
                    ptrdiff_t  *o = ord[tid].data();
                    ptrdiff_t  *c = col[tid].data();
                    value_type *v = val[tid].data();
                    value_type *d = lower ? 0 : D[tid].data();

                    ptrdiff_t row  = 0;
                    ptrdiff_t head = 0;
                    p[0] = 0;

                    for(ptrdiff_t lev = 0; lev < nlev; ++lev) {
                        ptrdiff_t beg, end;
                        std::tie(beg, end) = levels.split(lev, tid, ntasks);

                        for(ptrdiff_t r = beg; r < end; ++r) {
                            const ptrdiff_t i = levels[r];

                            for(ptrdiff_t j = A.ptr[i], e = A.ptr[i+1]; j < e; ++j, ++head) {
                                c[head] = A.col[j];
                                v[head] = A.val[j];
                            }

                            if (!lower) d[row] = _D[i];
                            o[row] = i;
                            p[++row] = head;
                        }
                    }

                    tasks[tid].swap(mine);
                }
            }

            template <class Vector>
            void solve(Vector &x) const {
                if (A) {
                    serial_solve(x);
                    return;
                }

#pragma omp parallel
                {
                    const int tid = thread_id();
                    const int nt  = team_size();

                    for(ptrdiff_t lev = 0; lev < nlev; ++lev) {
                        // There is a single task per thread, unless the size
                        // of the team has changed since the setup.
                        for(int id = tid; id < ntasks; id += nt)
                            process(id, lev, x);

                        // rows of the next level depend on the current one, so
                        // we need to synchronize across threads at this point:
#pragma omp barrier
                    }
                }
            }

            template <class Vector>
            void process(int id, ptrdiff_t lev, Vector &x) const {
                const task &t = tasks[id][lev];

                const ptrdiff_t  *p = ptr[id].data();
                const ptrdiff_t  *o = ord[id].data();
                const ptrdiff_t  *c = col[id].data();
                const value_type *v = val[id].data();

                for(ptrdiff_t r = t.beg; r < t.end; ++r) {
                    const ptrdiff_t i = o[r];

                    rhs_type X = math::zero<rhs_type>();
                    for(ptrdiff_t j = p[r], e = p[r+1]; j < e; ++j)
                        X += v[j] * x[c[j]];

                    if (lower)
                        x[i] -= X;
                    else
                        x[i] = D[id][r] * (x[i] - X);
                }
            }

            // Does the same operations as the parallel version, so the results
            // are the same as well.
            template <class Vector>
            void serial_solve(Vector &x) const {
                const ptrdiff_t n = backend::rows(*A);

                for(ptrdiff_t k = 0; k < n; ++k) {
                    const ptrdiff_t i = lower ? k : n - 1 - k;

                    rhs_type X = math::zero<rhs_type>();
                    for(ptrdiff_t j = A->ptr[i], e = A->ptr[i+1]; j < e; ++j)
                        X += A->val[j] * x[A->col[j]];

                    if (lower)
                        x[i] -= X;
                    else
                        x[i] = (*dia)[i] * (x[i] - X);
                }
            }

            size_t bytes() const {
                size_t b = 0;

                if (A)   b += backend::bytes(*A);
                if (dia) b += backend::bytes(*dia);

                for(int i = 0; i < ntasks; ++i) {
                    b += sizeof(task) * tasks[i].size();
                    b += backend::bytes(ptr[i]);
                    b += backend::bytes(col[i]);
                    b += backend::bytes(val[i]);
                    b += backend::bytes(ord[i]);

                    if (!lower) b += backend::bytes(D[i]);
                }

                return b;
            }
        };

        template <class Vector>
        void solve_jacobi(Vector &x) {
            vector *y0 = t1.get();
            vector *y1 = t2.get();

            backend::axpby(prm.damping, x, 0.0, *y0);
            for(unsigned i = 0; i < prm.iters; ++i) {
                backend::residual(x, *L, *y0, *y1);
                backend::axpby(prm.damping, *y1, (1-prm.damping), *y0);
            }

            backend::vmul(prm.damping, *D, *y0, 0.0, x);
            for(unsigned i = 0; i < prm.iters; ++i) {
                backend::residual(*y0, *U, x, *y1);
                backend::vmul(prm.damping, *D, *y1, (1-prm.damping), x);
            }
        }

        std::shared_ptr< sptr_solve<true > > lower;
        std::shared_ptr< sptr_solve<false> > upper;

        void parallel_init(
                std::shared_ptr<build_matrix> L,
                std::shared_ptr<build_matrix> U,
                std::shared_ptr<backend::numa_vector<value_type> > D
                )
        {
            std::shared_ptr<level_schedule> llev, ulev;

#pragma omp parallel sections
            {
#pragma omp section
                llev = std::make_shared<level_schedule>(*L, true, num_threads());
#pragma omp section
                ulev = std::make_shared<level_schedule>(*U, false, num_threads());
            }

            lower = std::make_shared< sptr_solve<true > >(L, D, *llev);
            upper = std::make_shared< sptr_solve<false> >(U, D, *ulev);
        }

        template <class Vector>
        void parallel_solve(Vector &x) {
            lower->solve(x);
            upper->solve(x);
        }
};

template <class Block, class Col, class Ptr>
class ilu_solve< backend::builtin_hybrid<Block, Col, Ptr> >
    : public ilu_solve< backend::builtin<typename math::scalar_of<Block>::type, Col, Ptr> >
{
    typedef ilu_solve< backend::builtin<typename math::scalar_of<Block>::type, Col, Ptr> > Base;

    public:
        using Base::Base;
};

} // namespace detail
} // namespace relaxation
} // namespace amgcl

#endif
