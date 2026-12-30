#ifndef AMGCL_RELAXATION_DETAIL_LEVEL_SOLVER_HPP
#define AMGCL_RELAXATION_DETAIL_LEVEL_SOLVER_HPP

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
 * \file   amgcl/relaxation/detail/level_solver.hpp
 * \brief  OpenMP solver for sparse triangular systems with level scheduling.
 */

#include <cstddef>
#include <memory>
#include <type_traits>
#include <vector>

#ifdef _OPENMP
#  include <omp.h>
#endif

#include <amgcl/backend/builtin.hpp>
#include <amgcl/relaxation/detail/interleaved_rows.hpp>
#include <amgcl/relaxation/detail/level_schedule.hpp>

namespace amgcl {
namespace relaxation {
namespace detail {

/// Tasks that process the levels of a level schedule.
/**
 * Each level is split into tasks. These are created for the threads available
 * in the constructor, but any number of threads may process them.
 */
template <class Task>
class level_tasks {
    public:
        /// Creates Task(levels, id, ntasks, args...) for each of the threads.
        template <class... Args>
        level_tasks(const level_schedule &levels, const Args&... args)
            : nlev(levels.size())
        {
#pragma omp parallel
            {
#pragma omp single
                tasks.resize(team_size());

                // The memory is allocated by the thread that is going to use it
                const int id = thread_id();
                std::unique_ptr<Task> t(new Task(levels, id, tasks.size(), args...));
                tasks[id].swap(t);
            }
        }

        /// Calls f(task, level) for each of the tasks and levels.
        /**
         * The levels are processed one after another, starting from the last
         * one if reverse is set. Should be called by all of the threads of a
         * parallel region.
         */
        template <class F>
        void for_each(bool reverse, F &&f) const {
            const int nt = team_size();
            const int nb = tasks.size();

            for(ptrdiff_t k = 0; k < nlev; ++k) {
                const ptrdiff_t lev = reverse ? nlev - 1 - k : k;

                // There is a single task per thread, unless the size of the
                // team has changed since the setup.
                for(int id = thread_id(); id < nb; id += nt) f(*tasks[id], lev);

                // rows of the next level depend on the current one, so we need
                // to synchronize across threads at this point:
#pragma omp barrier
            }
        }

        size_t bytes() const {
            size_t b = 0;
            for(const auto &t : tasks) b += t->bytes();
            return b;
        }

    private:
        ptrdiff_t nlev;
        std::vector< std::unique_ptr<Task> > tasks;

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
};

/// Solves (I + A) x = f with lower = true, or (D^-1 + A) x = f otherwise.
/**
 * A is strictly triangular.
 */
/// Rhs is the type of the elements of a vector.
template <class Value, class Index, bool lower,
         class Rhs = typename math::rhs_of<Value>::type>
class level_solver {
    public:
        template <class Matrix, class Vector>
        level_solver(const level_schedule &levels, const Matrix &A, const Vector &D)
            : tasks(levels, A, D) {}

        /// Replaces the right-hand side with the solution.
        template <class Vector>
        void solve(Vector &x) const {
#pragma omp parallel
            tasks.for_each(false, [&x](const task &t, ptrdiff_t lev) { t.solve(lev, x); });
        }

        size_t bytes() const { return tasks.bytes(); }

    private:
        static const int max_lanes = simd_lanes<Rhs>::value;

        typedef Rhs rhs_type;
        typedef interleaved_rows<Index, max_lanes> row_storage;
        typedef typename row_storage::group        group;

        struct task {
            row_storage                      rows;
            interleaved_values<Value, Index> A;
            backend::numa_vector<Value>      D;

            template <class Matrix, class Vector>
            task(const level_schedule &levels, int id, int ntasks, const Matrix &A, const Vector &D)
                : rows(levels, id, ntasks, [&A](ptrdiff_t i) { return A.ptr[i+1] - A.ptr[i]; }),
                  A(rows, A)
            {
                if (!lower) interleave(rows, D, this->D);
            }

            template <class Vector>
            void solve(ptrdiff_t lev, Vector &x) const {
                rows.for_each(lev, [&](const group &g, const Index *first) {
                    if (g.lanes == 1)
                        this->template solve<1>(g, first, x);
                    else
                        this->template solve<max_lanes>(g, first, x);
                });
            }

            template <int lanes, class Vector>
            void solve(const group &g, const Index *first, Vector &x) const {
                typedef typename std::decay<decltype(x[0])>::type X;

                const ptrdiff_t *ptr = A.ptr.data() + g.step;
                const Index     *col = A.col.data();
                const Value     *val = A.val.data();
                const Value     *dia = lower ? 0 : D.data() + g.slot;

                for(int k = 0; k < g.steps; ++k) {
                    const int s = lower ? k : g.steps - 1 - k;

                    Index    row[lanes];
                    rhs_type sum[lanes];
                    X        res[lanes];

                    AMGCL_SIMD_LOOP
                    for(int i = 0; i < lanes; ++i) {
                        row[i] = first[i] + s;
                        sum[i] = math::zero<rhs_type>();
                    }

                    for(ptrdiff_t j = ptr[s], e = ptr[s+1]; j < e; j += lanes) {
                        AMGCL_SIMD_LOOP
                        for(int i = 0; i < lanes; ++i)
                            sum[i] += val[j+i] * x[col[j+i]];
                    }

                    // Some of the lanes may contain the same row, so nothing is
                    // written until everything is read.
                    if (lower) {
                        AMGCL_SIMD_LOOP
                        for(int i = 0; i < lanes; ++i)
                            res[i] = x[row[i]] - sum[i];
                    } else {
                        AMGCL_SIMD_LOOP
                        for(int i = 0; i < lanes; ++i)
                            res[i] = dia[s * lanes + i] * (x[row[i]] - sum[i]);
                    }

                    for(int i = 0; i < lanes; ++i) x[row[i]] = res[i];
                }
            }

            size_t bytes() const {
                return rows.bytes() + A.bytes() + backend::bytes(D);
            }
        };

        level_tasks<task> tasks;
};

} // namespace detail
} // namespace relaxation
} // namespace amgcl

#endif
