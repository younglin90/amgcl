#ifndef AMGCL_RELAXATION_DETAIL_STEP_SCHEDULE_HPP
#define AMGCL_RELAXATION_DETAIL_STEP_SCHEDULE_HPP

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
 * \file   amgcl/relaxation/detail/step_schedule.hpp
 * \brief  Triangular solution with few synchronizations between the threads.
 */

#include <algorithm>
#include <cstddef>
#include <functional>
#include <memory>
#include <numeric>
#include <vector>

#ifdef _OPENMP
#  include <omp.h>
#endif

#include <amgcl/backend/builtin.hpp>
#include <amgcl/util.hpp>

namespace amgcl {
namespace relaxation {
namespace detail {

/// Splits the rows of a triangular matrix into steps with balanced tasks.
/**
 * Each step has a task per thread. A row depends on the rows from the previous
 * steps, or on the preceding rows of its own task. The latter is what makes the
 * difference with the level schedule, where the threads have to be synchronized
 * after each of the levels.
 *
 * This follows the idea of GrowLocal from
 *
 *    T. Boehnlein, P. A. Papp, R. S. Steiner, C. K. Matzoros, A. N. Yzelman.
 *    Efficient Parallel Scheduling for Sparse Triangular Solvers, 2025,
 *    https://arxiv.org/abs/2503.05408.
 *
 * A step grows as long as this improves the ratio of the work to the time of
 * the slowest thread. The rows that became available only for the given thread
 * go first, then the available ones with the lowest numbers. The original
 * algorithm repeats each of the steps with several sizes and keeps the best one.
 * Here all tasks of a step grow together, and nothing is repeated. The setup is
 * about three times faster this way, which matters for a preconditioner.
 *
 * The matrix should only have nonzeros below the diagonal with lower = true, or
 * above it otherwise.
 */
template <class Index>
class step_schedule {
    public:
        /// Cost of a synchronization in the units of a single multiply-add.
        static double sync_cost(int ntasks) { return 200.0 * ntasks; }

        template <class Matrix>
        static double row_cost(const Matrix &A, ptrdiff_t i) {
            return 4.0 + (A.ptr[i+1] - A.ptr[i]);
        }

        template <class Matrix>
        step_schedule(const Matrix &A, bool lower, int ntasks)
            : nt(ntasks), n(backend::rows(A)), lower(lower), slowest(0),
              children_ptr(n + 1, 0), children(backend::nonzeros(A)),
              left(n), owner(n, none), last_step(n, -1),
              local(nt), assigned(nt), work(nt)
        {
            find_children(A);

            rows.reserve(n);
            start.push_back(0);

            for(ptrdiff_t k = 0; k < n; ++k)
                if (!left[row(k)]) ready.push_back(static_cast<Index>(k));

            while(static_cast<ptrdiff_t>(rows.size()) < n) add_step(A);

            release(children_ptr);
            release(children);
            release(left);
            release(owner);
            release(last_step);
            release(ready);
            release(blocked);
        }

        /// Number of steps.
        ptrdiff_t size() const { return (start.size() - 1) / nt; }

        int tasks() const { return nt; }

        /// The rows of the task are operator[](i) for begin <= i < end.
        ptrdiff_t begin(ptrdiff_t step, int task) const { return start[step * nt + task]; }
        ptrdiff_t end  (ptrdiff_t step, int task) const { return start[step * nt + task + 1]; }

        ptrdiff_t operator[](ptrdiff_t i) const { return rows[i]; }

        /// Estimated time of the solution, in the units of a single multiply-add.
        double cost() const { return slowest + sync_cost(nt) * size(); }

    private:
        // Owners of the rows that do not belong to a thread. Not static members,
        // because these would need a definition outside of the class in C++11.
        enum { none = -1, shared = -2 };

        const int       nt;
        const ptrdiff_t n;
        const bool      lower;

        double slowest; // Sum of the costs of the largest tasks.

        std::vector<Index>     rows;
        std::vector<ptrdiff_t> start;

        // What follows is only used by the constructor. The rows are referred
        // to by their positions in the natural order of the solution.
        std::vector<ptrdiff_t> children_ptr;
        std::vector<Index>     children;  // Rows that depend on the given one.
        std::vector<Index>     left;      // Number of dependencies that are not ready.
        std::vector<int>       owner;     // Task that has all of the dependencies from the current step.
        std::vector<Index>     last_step; // The step the owner is for.

        // Heaps with the lowest number on the top.
        std::vector<Index>                ready;   // Available for all tasks.
        std::vector< std::vector<Index> > local;   // Available for a single task.
        std::vector<Index>                blocked; // Available after the current step.

        std::vector< std::vector<Index> > assigned;
        std::vector<double> work;

        ptrdiff_t row(ptrdiff_t k) const { return lower ? k : n - 1 - k; }

        template <class T>
        static void release(std::vector<T> &v) { std::vector<T>().swap(v); }

        static void push(std::vector<Index> &heap, Index k) {
            heap.push_back(k);
            std::push_heap(heap.begin(), heap.end(), std::greater<Index>());
        }

        static Index pop(std::vector<Index> &heap) {
            std::pop_heap(heap.begin(), heap.end(), std::greater<Index>());
            const Index k = heap.back();
            heap.pop_back();
            return k;
        }

        template <class Matrix>
        void find_children(const Matrix &A) {
            for(ptrdiff_t i = 0; i < n; ++i) {
                left[i] = static_cast<Index>(A.ptr[i+1] - A.ptr[i]);
                for(ptrdiff_t j = A.ptr[i], e = A.ptr[i+1]; j < e; ++j)
                    ++children_ptr[A.col[j] + 1];
            }

            for(ptrdiff_t i = 0; i < n; ++i) children_ptr[i+1] += children_ptr[i];

            for(ptrdiff_t i = 0; i < n; ++i)
                for(ptrdiff_t j = A.ptr[i], e = A.ptr[i+1]; j < e; ++j)
                    children[children_ptr[A.col[j]]++] = static_cast<Index>(i);

            for(ptrdiff_t i = n; i > 0; --i) children_ptr[i] = children_ptr[i-1];
            children_ptr[0] = 0;
        }

        // Gives another row to the task. Returns false if there are none.
        template <class Matrix>
        bool grow(const Matrix &A, int task, Index step) {
            if (local[task].empty() && ready.empty()) return false;

            const Index     k = pop(local[task].empty() ? ready : local[task]);
            const ptrdiff_t i = row(k);

            assigned[task].push_back(k);
            work[task] += row_cost(A, i);

            for(ptrdiff_t j = children_ptr[i], e = children_ptr[i+1]; j < e; ++j) {
                const ptrdiff_t c = children[j];

                if (last_step[c] != step) {
                    last_step[c] = step;
                    owner[c] = task;
                } else if (owner[c] != task) {
                    owner[c] = shared;
                }

                if (--left[c] == 0) {
                    const Index next = static_cast<Index>(row(c)); // row() is its own inverse
                    if (owner[c] == task)
                        push(local[task], next);
                    else
                        blocked.push_back(next);
                }
            }

            return true;
        }

        // The rows that another step would be able to start with.
        size_t available() const {
            size_t m = ready.size() + blocked.size();
            for(const auto &q : local) m += q.size();
            return m;
        }

        template <class Matrix>
        void add_step(const Matrix &A) {
            static const double portion = 1000;

            const Index  step = static_cast<Index>(size());
            const double sync = sync_cost(nt);

            std::fill(work.begin(), work.end(), 0.0);
            double best = 0, sum = 0, max = 0;

            for(double target = portion; ; target += portion) {
                bool idle = true, starved = false;

                for(int t = 0; t < nt; ++t) {
                    while(work[t] < target) {
                        if (!grow(A, t, step)) {
                            starved = true;
                            break;
                        }
                        idle = false;
                    }
                }

                if (idle) break;

                sum = std::accumulate(work.begin(), work.end(), 0.0);
                max = *std::max_element(work.begin(), work.end());

                const double score = sum / (max + sync);
                best = std::max(best, score);

                if (score < 0.97 * best) break;

                // Some of the threads are waiting, and there is enough work for
                // all of these after a synchronization.
                if (starved && max > sync && sum < 0.8 * nt * max &&
                        available() >= static_cast<size_t>(4 * nt)) break;
            }

            slowest += max;

            for(int t = 0; t < nt; ++t) {
                std::sort(assigned[t].begin(), assigned[t].end());
                for(Index k : assigned[t]) rows.push_back(static_cast<Index>(row(k)));
                start.push_back(rows.size());
                assigned[t].clear();

                for(Index k : local[t]) push(ready, k);
                local[t].clear();
            }

            for(Index k : blocked) push(ready, k);
            blocked.clear();
        }
};

/// Solves (I + A) x = f with lower = true, or (D^-1 + A) x = f otherwise.
/**
 * A is strictly triangular. The operations are the same as in the substitution
 * in the natural order, and so are the results.
 */
template <class Value, class Index, bool lower,
         class Rhs = typename math::rhs_of<Value>::type>
class step_solver {
    public:
        template <class Matrix, class Vector>
        step_solver(const step_schedule<Index> &steps, const Matrix &A, const Vector &D)
            : nsteps(steps.size()), tasks(steps.tasks())
        {
            // The memory is allocated by the thread that is going to use it.
#pragma omp parallel for schedule(static,1) num_threads(steps.tasks())
            for(int t = 0; t < steps.tasks(); ++t) {
                std::unique_ptr<task> p(new task(steps, t, A, D));
                tasks[t].swap(p);
            }
        }

        /// Replaces the right-hand side with the solution.
        template <class Vector>
        void solve(Vector &x) const {
            const int nb = tasks.size();

#pragma omp parallel
            {
#ifdef _OPENMP
                const int id = omp_get_thread_num();
                const int nt = omp_get_num_threads();
#else
                const int id = 0;
                const int nt = 1;
#endif
                for(ptrdiff_t s = 0; s < nsteps; ++s) {
                    // There is a single task per thread, unless the size of the
                    // team has changed since the setup.
                    for(int t = id; t < nb; t += nt) tasks[t]->solve(s, x);

#pragma omp barrier
                }
            }
        }

        size_t bytes() const {
            size_t b = 0;
            for(const auto &t : tasks) b += t->bytes();
            return b;
        }

    private:
        typedef Rhs rhs_type;

        struct task {
            std::vector<ptrdiff_t>          step;
            backend::numa_vector<Index>     row;
            backend::numa_vector<ptrdiff_t> ptr;
            backend::numa_vector<Index>     col;
            backend::numa_vector<Value>     val;
            backend::numa_vector<Value>     dia;

            template <class Matrix, class Vector>
            task(const step_schedule<Index> &steps, int id, const Matrix &A, const Vector &D) {
                const ptrdiff_t ns = steps.size();

                step.reserve(ns + 1);
                step.push_back(0);
                for(ptrdiff_t s = 0; s < ns; ++s)
                    step.push_back(step.back() + steps.end(s, id) - steps.begin(s, id));

                const ptrdiff_t n = step.back();
                row.resize(n, false);
                ptr.resize(n + 1, false);
                if (!lower) dia.resize(n, false);

                ptr[0] = 0;
                for(ptrdiff_t s = 0, k = 0; s < ns; ++s) {
                    for(ptrdiff_t j = steps.begin(s, id), e = steps.end(s, id); j < e; ++j, ++k) {
                        const ptrdiff_t i = steps[j];
                        row[k]   = static_cast<Index>(i);
                        ptr[k+1] = ptr[k] + (A.ptr[i+1] - A.ptr[i]);
                        if (!lower) dia[k] = D[i];
                    }
                }

                col.resize(ptr[n], false);
                val.resize(ptr[n], false);
                for(ptrdiff_t k = 0; k < n; ++k) {
                    std::copy(A.col + A.ptr[row[k]], A.col + A.ptr[row[k]+1], col.data() + ptr[k]);
                    std::copy(A.val + A.ptr[row[k]], A.val + A.ptr[row[k]+1], val.data() + ptr[k]);
                }
            }

            template <class Vector>
            void solve(ptrdiff_t s, Vector &x) const {
                const Index     *prow = row.data();
                const ptrdiff_t *pptr = ptr.data();
                const Index     *pcol = col.data();
                const Value     *pval = val.data();
                const Value     *pdia = dia.data();

                for(ptrdiff_t k = step[s], m = step[s+1]; k < m; ++k) {
                    rhs_type X = math::zero<rhs_type>();
                    for(ptrdiff_t j = pptr[k], e = pptr[k+1]; j < e; ++j)
                        X += pval[j] * x[pcol[j]];

                    const Index i = prow[k];
                    if (lower)
                        x[i] -= X;
                    else
                        x[i] = pdia[k] * (x[i] - X);
                }
            }

            size_t bytes() const {
                return sizeof(step[0]) * step.size() +
                    backend::bytes(row) + backend::bytes(ptr) + backend::bytes(col) +
                    backend::bytes(val) + backend::bytes(dia);
            }
        };

        ptrdiff_t nsteps;
        std::vector< std::unique_ptr<task> > tasks;
};

} // namespace detail
} // namespace relaxation
} // namespace amgcl

#endif
