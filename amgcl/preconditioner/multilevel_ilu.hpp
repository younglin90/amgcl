#ifndef AMGCL_PRECONDITIONER_MULTILEVEL_ILU_HPP
#define AMGCL_PRECONDITIONER_MULTILEVEL_ILU_HPP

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
 * \file   amgcl/preconditioner/multilevel_ilu.hpp
 * \brief  Multilevel incomplete LU factorization with deferred pivots.
 */

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <queue>
#include <utility>
#include <vector>

#include <amgcl/backend/builtin.hpp>
#include <amgcl/util.hpp>
#include <amgcl/value_type/interface.hpp>

namespace amgcl {
namespace preconditioner {

namespace detail {

/// Sparse matrix that is assembled row by row during the factorization.
template <class T>
struct mlilu_matrix {
    ptrdiff_t rows, cols;
    std::vector<ptrdiff_t> ptr, col;
    std::vector<T> val;

    mlilu_matrix(ptrdiff_t rows = 0, ptrdiff_t cols = 0) : rows(rows), cols(cols), ptr(1, 0) {}

    size_t nonzeros() const { return col.size(); }

    size_t bytes() const {
        return sizeof(ptrdiff_t) * (ptr.size() + col.size()) + sizeof(T) * val.size();
    }

    mlilu_matrix transpose() const {
        mlilu_matrix B(cols, rows);
        B.ptr.assign(cols + 1, 0);
        for(ptrdiff_t j : col) ++B.ptr[j+1];
        std::partial_sum(B.ptr.begin(), B.ptr.end(), B.ptr.begin());

        B.col.resize(nonzeros());
        B.val.resize(nonzeros());
        std::vector<ptrdiff_t> head(B.ptr.begin(), B.ptr.end() - 1);
        for(ptrdiff_t i = 0; i < rows; ++i)
            for(ptrdiff_t j = ptr[i]; j < ptr[i+1]; ++j) {
                const ptrdiff_t h = head[col[j]]++;
                B.col[h] = i;
                B.val[h] = val[j];
            }
        return B;
    }
};

/// Permutation of the rows that maximizes the product of the diagonal values.
/**
 * Solves the assignment problem for the costs log(max_j |a_ij| / |a_ij|) with
 * the shortest augmenting paths, as proposed in I. S. Duff, J. Koster, On
 * algorithms for permuting large entries to the diagonal of a sparse matrix,
 * SIAM J. Matrix Anal. Appl. 22 (2001) 973-996.
 *
 * On output row[j] is the row for the j-th place, and all of the values of
 * dr[i] * |a_ij| * dc[j] are at most one, with ones on the new diagonal.
 * Returns false for a structurally singular matrix.
 */
template <class T, class S>
bool mlilu_matching(const mlilu_matrix<T> &A,
        std::vector<ptrdiff_t> &row, std::vector<S> &dr, std::vector<S> &dc)
{
    typedef std::pair<S, ptrdiff_t> node;

    const ptrdiff_t n = A.rows;
    const S inf = std::numeric_limits<S>::infinity();

    std::vector<S> rmax(n, 0), u(n, 0), v(n, inf), cost(A.nonzeros());

    for(ptrdiff_t i = 0; i < n; ++i) {
        for(ptrdiff_t k = A.ptr[i]; k < A.ptr[i+1]; ++k)
            rmax[i] = std::max<S>(rmax[i], math::norm(A.val[k]));
        if (!(rmax[i] > 0)) return false;
        for(ptrdiff_t k = A.ptr[i]; k < A.ptr[i+1]; ++k) {
            const S a = math::norm(A.val[k]);
            cost[k] = a > 0 ? std::log(rmax[i] / a) : inf;
            v[A.col[k]] = std::min(v[A.col[k]], cost[k]);
        }
    }
    for(ptrdiff_t j = 0; j < n; ++j) if (v[j] == inf) return false;

    // Greedy start
    std::vector<ptrdiff_t> place(n, -1);
    row.assign(n, -1);
    for(ptrdiff_t i = 0; i < n; ++i) {
        S m = inf;
        for(ptrdiff_t k = A.ptr[i]; k < A.ptr[i+1]; ++k)
            m = std::min(m, cost[k] - v[A.col[k]]);
        u[i] = m;
        for(ptrdiff_t k = A.ptr[i]; k < A.ptr[i+1]; ++k) {
            const ptrdiff_t j = A.col[k];
            if (row[j] < 0 && cost[k] - v[j] <= m) {
                row[j] = i;
                place[i] = j;
                break;
            }
        }
    }

    std::vector<S> dist(n, inf);
    std::vector<ptrdiff_t> from(n, -1), mark(n, -1), touched, done;

    for(ptrdiff_t start = 0; start < n; ++start) {
        if (place[start] >= 0) continue;

        std::priority_queue<node, std::vector<node>, std::greater<node>> q;
        touched.clear();
        done.clear();

        ptrdiff_t i = start, end = -1;
        S length = 0, best = inf; // Length of the current and of the best complete paths

        for(;;) {
            for(ptrdiff_t k = A.ptr[i]; k < A.ptr[i+1]; ++k) {
                const ptrdiff_t j = A.col[k];
                if (mark[j] == start || cost[k] == inf) continue;
                const S d = length + std::max<S>(0, cost[k] - u[i] - v[j]);
                if (d < best && d < dist[j]) {
                    if (dist[j] == inf) touched.push_back(j);
                    dist[j] = d;
                    from[j] = i;
                    if (row[j] < 0) {
                        best = d;
                        end = j;
                    } else {
                        q.push(node(d, j));
                    }
                }
            }

            ptrdiff_t j = -1;
            while(!q.empty()) {
                const node t = q.top();
                q.pop();
                if (mark[t.second] != start && t.first <= dist[t.second]) {
                    j = t.second;
                    break;
                }
            }
            if (j < 0 || dist[j] >= best) break;

            length = dist[j];
            mark[j] = start;
            done.push_back(j);
            i = row[j];
        }

        if (end < 0) return false;

        for(ptrdiff_t j : done) {
            const S d = best - dist[j];
            v[j] -= d;
            u[row[j]] += d;
        }
        u[start] += best;

        for(ptrdiff_t j = end; ; ) {
            const ptrdiff_t r = from[j], next = place[r];
            row[j] = r;
            place[r] = j;
            if (r == start) break;
            j = next;
        }
        for(ptrdiff_t j : touched) dist[j] = inf;
    }

    dr.resize(n);
    dc.resize(n);
    for(ptrdiff_t i = 0; i < n; ++i) {
        dr[i] = std::exp(u[i]) / rmax[i];
        dc[i] = std::exp(v[i]);
    }
    return true;
}

/// Reverse Cuthill-McKee order for the symmetrized pattern of the chosen unknowns.
template <class T>
std::vector<ptrdiff_t> mlilu_rcm(
        const mlilu_matrix<T> &A, const mlilu_matrix<T> &At, const std::vector<char> &use)
{
    const ptrdiff_t n = A.rows;
    std::vector<ptrdiff_t> degree(n, 0), start, order, level(n, -1), front, next;
    std::vector<char> visited(n, 0);

    auto neighbors = [&](ptrdiff_t i, const std::function<void(ptrdiff_t)> &f) {
        for(const mlilu_matrix<T> *M : {&A, &At})
            for(ptrdiff_t k = M->ptr[i]; k < M->ptr[i+1]; ++k)
                if (M->col[k] != i && use[M->col[k]]) f(M->col[k]);
    };
    auto by_degree = [&](ptrdiff_t a, ptrdiff_t b) {
        return degree[a] < degree[b] || (degree[a] == degree[b] && a < b);
    };

    for(ptrdiff_t i = 0; i < n; ++i) {
        if (!use[i]) continue;
        neighbors(i, [&](ptrdiff_t) { ++degree[i]; });
        start.push_back(i);
    }
    std::sort(start.begin(), start.end(), by_degree);
    order.reserve(start.size());

    for(ptrdiff_t s : start) {
        if (visited[s]) continue;

        // Look for a vertex on the periphery of the component.
        ptrdiff_t root = s, depth = -1;
        for(int trial = 0; trial < 4; ++trial) {
            front.assign(1, root);
            level[root] = 0;
            for(size_t h = 0; h < front.size(); ++h) {
                const ptrdiff_t i = front[h];
                neighbors(i, [&](ptrdiff_t j) {
                        if (level[j] < 0) {
                            level[j] = level[i] + 1;
                            front.push_back(j);
                        }
                    });
            }
            ptrdiff_t last = front.back();
            const ptrdiff_t d = level[last];
            for(ptrdiff_t j : front) {
                if (level[j] == d && by_degree(j, last)) last = j;
                level[j] = -1;
            }
            if (d <= depth) break;
            depth = d;
            root = last;
        }

        size_t h = order.size();
        order.push_back(root);
        visited[root] = 1;
        for(; h < order.size(); ++h) {
            next.clear();
            neighbors(order[h], [&](ptrdiff_t j) {
                    if (!visited[j]) {
                        visited[j] = 1;
                        next.push_back(j);
                    }
                });
            std::sort(next.begin(), next.end(), by_degree);
            order.insert(order.end(), next.begin(), next.end());
        }
    }

    std::reverse(order.begin(), order.end());
    return order;
}

} // namespace detail

/// Multilevel incomplete LU factorization.
/**
 * A general purpose preconditioner for the systems where the single-level
 * incomplete factorizations and AMG fail: saddle point problems, matrices with
 * zeros on the diagonal, or strongly nonsymmetric matrices. Nothing has to be
 * known about the unknowns.
 *
 * Each level of the preconditioner scales and reorders the matrix, and
 * factorizes its leading part,
 * \code
 *     | B  F |     | L_B   |   | D   |   | U_B  U_F |
 *     | E  C |  =  | L_E I | * |   S | * |       I  |
 * \endcode
 * The unknowns with a small pivot, or those that would make the estimated norms of
 * the inverse factors large, are deferred to the block C. The next level works with
 * the Schur complement S = C - L_E D U_F, and the smallest one is factorized as a
 * dense matrix. Small values are dropped taking the norms of the inverse factors
 * into account, and the number of nonzeros in a row or a column is limited with
 * a multiple of that in the system matrix, so that the memory is proportional to
 * the size of the problem.
 *
 * This is an independent implementation of the ideas described in
 *
 * Q. Chen, A. Ghai, X. Jiao, "HILUCSI: Simple, robust, and fast multilevel ILU
 * for large-scale saddle-point problems from PDEs", Numer. Linear Algebra Appl. 28
 * (2021), e2400, arXiv:1911.10139.
 *
 * The differences are: iterative scaling to the unit maximum norm in place of
 * the matching for the matrices with a symmetric pattern, reverse Cuthill-McKee
 * order on all of the levels, and no special version for symmetric matrices.
 *
 * The setup (except for the Schur complement) and the solution are serial.
 *
 * \tparam Backend builtin backend with scalar values.
 */
template <class Backend>
class multilevel_ilu {
    public:
        typedef Backend backend_type;

        typedef typename Backend::value_type value_type;
        typedef typename Backend::matrix     matrix;
        typedef typename Backend::vector     vector;
        typedef typename Backend::params     backend_params;

        typedef typename math::scalar_of<value_type>::type scalar_type;
        typedef typename backend::builtin<value_type, typename Backend::col_type, typename Backend::ptr_type>::matrix build_matrix;

        static_assert(math::static_rows<value_type>::value == 1,
                "multilevel_ilu: the matrix should have scalar values!");

        static_assert(Backend::provides_row_iterator::value,
                "multilevel_ilu: only builtin backends are supported!");

        struct params {
            /// Values below tau (relative to the pivot and the norms of the inverse factors) are dropped.
            double tau;

            /// Limit for the number of nonzeros in a row of U or in a column of L.
            /** Relative to the number of nonzeros in the row or column of the system matrix. */
            double fill;

            /// Limit for the inverses of the pivots and for the estimated norms of the inverse factors.
            /** The unknowns above the limit are deferred to the next level. */
            double cond;

            /// The Schur complement of this size is factorized as a dense matrix.
            unsigned dense_enough;

            /// Number of levels that keep the symmetry of the nonzero pattern.
            /**
             * The rows are reordered to have large values on the diagonal on the
             * rest of the levels, and for the matrices with a nonsymmetric pattern.
             */
            unsigned sym_levels;

            params() : tau(1e-2), fill(5), cond(5), dense_enough(500), sym_levels(2) {}

#ifndef AMGCL_NO_BOOST
            params(const boost::property_tree::ptree &p)
                : AMGCL_PARAMS_IMPORT_VALUE(p, tau),
                  AMGCL_PARAMS_IMPORT_VALUE(p, fill),
                  AMGCL_PARAMS_IMPORT_VALUE(p, cond),
                  AMGCL_PARAMS_IMPORT_VALUE(p, dense_enough),
                  AMGCL_PARAMS_IMPORT_VALUE(p, sym_levels)
            {
                check_params(p, {"tau", "fill", "cond", "dense_enough", "sym_levels"});
            }

            void get(boost::property_tree::ptree &p, const std::string &path = "") const
            {
                AMGCL_PARAMS_EXPORT_VALUE(p, path, tau);
                AMGCL_PARAMS_EXPORT_VALUE(p, path, fill);
                AMGCL_PARAMS_EXPORT_VALUE(p, path, cond);
                AMGCL_PARAMS_EXPORT_VALUE(p, path, dense_enough);
                AMGCL_PARAMS_EXPORT_VALUE(p, path, sym_levels);
            }
#endif
        } prm;

        template <class Matrix>
        multilevel_ilu(
                const Matrix &K,
                const params &prm = params(),
                const backend_params &bprm = backend_params()
                ) : prm(prm)
        {
            init(std::make_shared<build_matrix>(K), bprm);
        }

        multilevel_ilu(
                std::shared_ptr<build_matrix> K,
                const params &prm = params(),
                const backend_params &bprm = backend_params()
                ) : prm(prm)
        {
            init(K, bprm);
        }

        template <class Vec1, class Vec2>
        void apply(const Vec1 &rhs, Vec2 &&x) const {
            solve(0, rhs, x);
        }

        std::shared_ptr<matrix> system_matrix_ptr() const { return K; }
        const matrix& system_matrix() const { return *K; }

        /// Number of nonzeros in the factors relative to the system matrix.
        double fill_ratio() const {
            size_t nnz = dense.size();
            for(const auto &l : levels)
                nnz += l.L.nonzeros() + l.U.nonzeros() + l.E.nonzeros() + l.F.nonzeros() + l.D.size();
            return static_cast<double>(nnz) / std::max<size_t>(1, backend::nonzeros(*K));
        }

        size_t bytes() const {
            size_t b = backend::bytes(*K)
                + sizeof(value_type) * dense.size() + sizeof(ptrdiff_t) * pivot.size();
            for(const auto &l : levels)
                b += l.L.bytes() + l.U.bytes() + l.E.bytes() + l.F.bytes()
                   + sizeof(value_type) * (l.D.size() + l.f.size() + l.x.size())
                   + sizeof(ptrdiff_t) * (l.row.size() + l.col.size())
                   + sizeof(scalar_type) * (l.dr.size() + l.dc.size());
            return b;
        }

    private:
        typedef detail::mlilu_matrix<value_type> crs;
        typedef std::pair<ptrdiff_t, value_type> entry;
        typedef std::vector<entry> sparse;

        struct level {
            ptrdiff_t n, nb;                 // Size of the level and of its block B.
            std::vector<ptrdiff_t> row, col; // Old numbers of the rows and columns.
            std::vector<scalar_type> dr, dc; // Scaling in the new order.
            crs L, U, E, F;                  // L and U without the unit diagonals.
            std::vector<value_type> D;       // Inverted.
            mutable std::vector<value_type> f, x;
        };

        std::shared_ptr<matrix> K;
        std::vector<level> levels;

        // The last level:
        std::vector<value_type> dense;
        std::vector<ptrdiff_t>  pivot;

        void init(std::shared_ptr<build_matrix> A, const backend_params &bprm) {
            precondition(backend::rows(*A) == backend::cols(*A), "Matrix should be square!");
            K = Backend::copy_matrix(A, bprm);

            crs S(backend::rows(*A), backend::rows(*A));
            S.ptr.assign(A->ptr, A->ptr + A->nrows + 1);
            S.col.assign(A->col, A->col + A->nnz);
            S.val.assign(A->val, A->val + A->nnz);

            // Sizes of the rows and columns of the system matrix.
            std::vector<double> row_size(S.rows), col_size(S.rows, 0.0);
            for(ptrdiff_t i = 0; i < S.rows; ++i) row_size[i] = static_cast<double>(S.ptr[i+1] - S.ptr[i]);
            for(ptrdiff_t j : S.col) ++col_size[j];
            const double avg = static_cast<double>(S.nonzeros()) / std::max<ptrdiff_t>(1, S.rows);

            double cond = prm.cond;
            while(S.rows > 0) {
                const double n = static_cast<double>(S.rows);
                if (n <= prm.dense_enough || (n <= 4000 && S.nonzeros() > 0.3 * n * n)) {
                    factorize_dense(S);
                    break;
                }

                const size_t k = levels.size();
                if (k == 1) cond = std::min(cond, std::max(2.0, prm.cond / 2));

                const ptrdiff_t left = factorize(S, row_size, col_size, avg,
                        k ? prm.tau / 10 : prm.tau, k == 1 ? 2 * prm.fill : prm.fill, cond);

                // Too few of the unknowns were eliminated.
                if (left > 0.9 * n) cond *= 10;
                precondition(cond < 1e12 && k < 100, "multilevel_ilu: the factorization has failed");
            }
        }

        // Adds a level for the matrix A, and replaces A with the Schur complement.
        ptrdiff_t factorize(crs &A, std::vector<double> &row_size, std::vector<double> &col_size,
                double avg, double tau, double fill, double cond)
        {
            const ptrdiff_t n = A.rows;
            level lvl;

            std::vector<ptrdiff_t> row(n); // Place i is taken by row[i].
            std::vector<scalar_type> dr, dc;

            if (levels.size() < prm.sym_levels && symmetric_pattern(A)) {
                std::iota(row.begin(), row.end(), static_cast<ptrdiff_t>(0));
                equilibrate(A, dr);
                dc = dr;
            } else {
                precondition(detail::mlilu_matching(A, row, dr, dc),
                        "multilevel_ilu: the matrix is structurally singular");
            }

            crs M(n, n);
            M.ptr.reserve(n + 1);
            M.col.reserve(A.nonzeros());
            M.val.reserve(A.nonzeros());
            std::vector<char> use(n, 0);
            for(ptrdiff_t i = 0; i < n; ++i) {
                const ptrdiff_t r = row[i];
                for(ptrdiff_t k = A.ptr[r]; k < A.ptr[r+1]; ++k) {
                    const ptrdiff_t c = A.col[k];
                    const value_type v = (dr[r] * dc[c]) * A.val[k];
                    M.col.push_back(c);
                    M.val.push_back(v);
                    if (c == i && math::norm(v) * cond >= 1) use[i] = 1;
                }
                M.ptr.push_back(M.nonzeros());
            }
            const crs Mt = M.transpose();
            A = crs(); // Not needed anymore

            const std::vector<ptrdiff_t> order = detail::mlilu_rcm(M, Mt, use);

            // Crout version of the factorization. Each value is stored both
            // by rows and by columns. The numbers of the unknowns do not change
            // when those are deferred: pos[i] is the number of the pivot i, or -1.
            std::vector<sparse> Lrow(n), Lcol(n), Urow(n), Ucol(n);
            std::vector<ptrdiff_t> Lbeg(n, 0), Ubeg(n, 0); // Skip the rows and columns that are done
            std::vector<ptrdiff_t> pos(n, -1), done;
            std::vector<value_type> D(n, math::zero<value_type>());

            // Estimates for the inverse factors, |L^-1| >= max |x|, |U^-T| >= max |y|,
            // where L x = e, U^T y = e, and the signs in e are chosen on the go.
            std::vector<value_type> x(n, math::zero<value_type>()), y(x);
            double norm_l = 1, norm_u = 1;

            struct workspace {
                std::vector<value_type> val;
                std::vector<ptrdiff_t> mark, idx;
                const std::vector<ptrdiff_t> &pos;

                workspace(ptrdiff_t n, const std::vector<ptrdiff_t> &pos) : val(n), mark(n, -1), pos(pos) {}

                void add(ptrdiff_t step, ptrdiff_t j, value_type v) {
                    if (pos[j] >= 0) return;
                    if (mark[j] != step) {
                        mark[j] = step;
                        val[j] = math::zero<value_type>();
                        idx.push_back(j);
                    }
                    val[j] += v;
                }

                // Subtracts f * v, and moves the finished part of v to its beginning.
                void update(ptrdiff_t step, value_type f, sparse &v, ptrdiff_t &beg) {
                    for(ptrdiff_t k = beg, e = v.size(); k < e; ++k) {
                        if (pos[v[k].first] >= 0) std::swap(v[k], v[beg++]);
                        else add(step, v[k].first, -f * v[k].second);
                    }
                }

                // Drops the small values, and keeps the largest of the rest.
                void drop(double limit, size_t size) {
                    idx.erase(std::remove_if(idx.begin(), idx.end(), [&](ptrdiff_t j) {
                                return !(math::norm(val[j]) > limit); }), idx.end());
                    if (idx.size() > size) {
                        std::nth_element(idx.begin(), idx.begin() + size, idx.end(), [&](ptrdiff_t a, ptrdiff_t b) {
                                const auto va = math::norm(val[a]), vb = math::norm(val[b]);
                                return va > vb || (va == vb && a < b); });
                        idx.resize(size);
                    }
                }
            } u(n, pos), l(n, pos);

            auto limit = [&](double size) {
                return static_cast<size_t>(std::ceil(fill * std::max(size, 0.85 * avg)));
            };

            for(ptrdiff_t i : order) {
                value_type d = math::zero<value_type>();
                for(ptrdiff_t k = M.ptr[i]; k < M.ptr[i+1]; ++k)
                    if (M.col[k] == i) d += M.val[k];
                for(auto a = Lrow[i].begin(), b = Ucol[i].begin(); a != Lrow[i].end() && b != Ucol[i].end(); ) {
                    if (a->first == b->first) {
                        d -= a->second * D[a->first] * b->second;
                        ++a; ++b;
                    } else if (pos[a->first] < pos[b->first]) {
                        ++a;
                    } else {
                        ++b;
                    }
                }
                if (!(math::norm(d) * cond >= 1)) continue;

                const value_type xi = estimate(Lrow[i], x), yi = estimate(Ucol[i], y);
                if (!(math::norm(xi) <= cond && math::norm(yi) <= cond)) continue;

                x[i] = xi;
                y[i] = yi;
                norm_l = std::max<double>(norm_l, math::norm(xi));
                norm_u = std::max<double>(norm_u, math::norm(yi));

                D[i] = d;
                pos[i] = done.size();
                done.push_back(i);

                u.idx.clear();
                l.idx.clear();
                for(ptrdiff_t k = M.ptr[i];  k < M.ptr[i+1];  ++k) u.add(i, M.col[k], M.val[k]);
                for(ptrdiff_t k = Mt.ptr[i]; k < Mt.ptr[i+1]; ++k) l.add(i, Mt.col[k], Mt.val[k]);
                for(const entry &e : Lrow[i]) u.update(i, e.second * D[e.first], Urow[e.first], Ubeg[e.first]);
                for(const entry &e : Ucol[i]) l.update(i, D[e.first] * e.second, Lcol[e.first], Lbeg[e.first]);

                const double scale = math::norm(d) * tau / cond;
                u.drop(scale / norm_u, limit(row_size[row[i]]));
                l.drop(scale / norm_l, limit(col_size[i]));

                const value_type di = math::inverse(d);
                Urow[i].reserve(u.idx.size());
                Lcol[i].reserve(l.idx.size());
                for(ptrdiff_t j : u.idx) {
                    const value_type v = di * u.val[j];
                    Urow[i].push_back(entry(j, v));
                    Ucol[j].push_back(entry(i, v));
                }
                for(ptrdiff_t j : l.idx) {
                    const value_type v = l.val[j] * di;
                    Lcol[i].push_back(entry(j, v));
                    Lrow[j].push_back(entry(i, v));
                }
            }

            const ptrdiff_t nb = done.size(), nc = n - nb;

            // The new order: pivots, then the deferred unknowns.
            std::vector<ptrdiff_t> old(done), num(n);
            for(ptrdiff_t i = 0; i < n; ++i) if (pos[i] < 0) old.push_back(i);
            for(ptrdiff_t i = 0; i < n; ++i) num[old[i]] = i;

            // Schur complement
            std::vector<sparse> UF(nb), S(nc);
            for(ptrdiff_t i = nb; i < n; ++i) {
                const ptrdiff_t r = old[i];
                keep_largest(Lrow[r], limit(row_size[row[r]]));
                keep_largest(Ucol[r], limit(col_size[r]));
                for(const entry &e : Ucol[r]) UF[num[e.first]].push_back(entry(i - nb, e.second));
            }

#pragma omp parallel
            {
                std::vector<value_type> val(nc);
                std::vector<ptrdiff_t>  mark(nc, -1), idx;

#pragma omp for schedule(dynamic, 64)
                for(ptrdiff_t i = 0; i < nc; ++i) {
                    const ptrdiff_t r = old[nb + i];
                    idx.clear();
                    auto add = [&](ptrdiff_t j, value_type v) {
                        if (mark[j] != i) {
                            mark[j] = i;
                            val[j] = math::zero<value_type>();
                            idx.push_back(j);
                        }
                        val[j] += v;
                    };

                    for(ptrdiff_t k = M.ptr[r]; k < M.ptr[r+1]; ++k)
                        if (num[M.col[k]] >= nb) add(num[M.col[k]] - nb, M.val[k]);
                    for(const entry &e : Lrow[r]) {
                        const value_type f = e.second * D[e.first];
                        for(const entry &c : UF[num[e.first]]) add(c.first, -f * c.second);
                    }

                    std::sort(idx.begin(), idx.end());
                    S[i].reserve(idx.size());
                    for(ptrdiff_t j : idx) if (!math::is_zero(val[j])) S[i].push_back(entry(j, val[j]));
                }
            }

            A = pack(S, nc);

            std::vector<double> rs(nc), cs(nc);
            for(ptrdiff_t i = 0; i < nc; ++i) {
                rs[i] = row_size[row[old[nb + i]]];
                cs[i] = col_size[old[nb + i]];
            }
            row_size.swap(rs);
            col_size.swap(cs);

            if (nb == 0) return n; // Would be a copy of the previous level

            // Store the level.
            lvl.n  = n;
            lvl.nb = nb;
            lvl.row.resize(n);
            lvl.col = old;
            lvl.dr.resize(n);
            lvl.dc.resize(n);
            for(ptrdiff_t i = 0; i < n; ++i) {
                lvl.row[i] = row[old[i]];
                lvl.dr[i]  = dr[row[old[i]]];
                lvl.dc[i]  = dc[old[i]];
            }
            lvl.D.resize(nb);
            for(ptrdiff_t i = 0; i < nb; ++i) lvl.D[i] = math::inverse(D[old[i]]);

            std::vector<sparse> L(nb), U(nb), E(nc), F(nb);
            for(ptrdiff_t i = 0; i < n; ++i) {
                const ptrdiff_t r = old[i];
                if (i < nb) {
                    for(const entry &e : Lrow[r]) L[i].push_back(entry(num[e.first], e.second));
                    for(const entry &e : Urow[r])
                        if (num[e.first] < nb) U[i].push_back(entry(num[e.first], e.second));
                }
                for(ptrdiff_t k = M.ptr[r]; k < M.ptr[r+1]; ++k) {
                    const ptrdiff_t c = num[M.col[k]];
                    if (i < nb && c >= nb) F[i].push_back(entry(c - nb, M.val[k]));
                    if (i >= nb && c < nb) E[i - nb].push_back(entry(c, M.val[k]));
                }
            }
            lvl.L = pack(L, nb);
            lvl.U = pack(U, nb);
            lvl.E = pack(E, nb);
            lvl.F = pack(F, nc);

            lvl.f.resize(n);
            lvl.x.resize(n);
            levels.push_back(std::move(lvl));
            return nc;
        }

        // Next component of the solution of L x = e, where e = +-1 is chosen to make it larger.
        static value_type estimate(const sparse &row, const std::vector<value_type> &x) {
            value_type s = math::zero<value_type>();
            for(const entry &e : row) s += e.second * x[e.first];
            const value_type one = math::identity<value_type>();
            const value_type a = one - s, b = -one - s;
            return math::norm(a) >= math::norm(b) ? a : b;
        }

        static void keep_largest(sparse &v, size_t size) {
            if (v.size() <= size) return;
            std::nth_element(v.begin(), v.begin() + size, v.end(), [](const entry &a, const entry &b) {
                    const auto na = math::norm(a.second), nb = math::norm(b.second);
                    return na > nb || (na == nb && a.first < b.first); });
            v.resize(size);
        }

        static crs pack(std::vector<sparse> &rows, ptrdiff_t cols) {
            crs A(rows.size(), cols);
            size_t nnz = 0;
            for(const sparse &r : rows) nnz += r.size();
            A.ptr.reserve(rows.size() + 1);
            A.col.reserve(nnz);
            A.val.reserve(nnz);
            for(sparse &r : rows) {
                std::sort(r.begin(), r.end(), [](const entry &a, const entry &b) { return a.first < b.first; });
                for(const entry &e : r) {
                    A.col.push_back(e.first);
                    A.val.push_back(e.second);
                }
                A.ptr.push_back(A.col.size());
                sparse().swap(r);
            }
            return A;
        }

        // Almost all of the nonzeros have a symmetric counterpart.
        static bool symmetric_pattern(const crs &A) {
            const crs B = A.transpose();
            std::vector<ptrdiff_t> mark(A.rows, -1);
            size_t common = 0;
            for(ptrdiff_t i = 0; i < A.rows; ++i) {
                for(ptrdiff_t k = A.ptr[i]; k < A.ptr[i+1]; ++k) mark[A.col[k]] = i;
                for(ptrdiff_t k = B.ptr[i]; k < B.ptr[i+1]; ++k) if (mark[B.col[k]] == i) ++common;
            }
            return common > 0.9 * A.nonzeros();
        }

        // Symmetric scaling with the values of at most one in each row and column.
        static void equilibrate(const crs &A, std::vector<scalar_type> &d) {
            d.assign(A.rows, 1);
            std::vector<scalar_type> m(A.rows);
            for(int iter = 0; iter < 8; ++iter) {
                std::fill(m.begin(), m.end(), 0);
                for(ptrdiff_t i = 0; i < A.rows; ++i)
                    for(ptrdiff_t k = A.ptr[i]; k < A.ptr[i+1]; ++k) {
                        const ptrdiff_t   j = A.col[k];
                        const scalar_type v = math::norm(A.val[k]) * d[i] * d[j];
                        m[i] = std::max(m[i], v);
                        m[j] = std::max(m[j], v);
                    }
                for(ptrdiff_t i = 0; i < A.rows; ++i) {
                    precondition(m[i] > 0, "multilevel_ilu: the matrix has an empty row and column");
                    d[i] /= std::sqrt(m[i]);
                }
            }
        }

        // LU factorization with partial pivoting
        void factorize_dense(const crs &A) {
            const ptrdiff_t n = A.rows;
            dense.assign(n * n, math::zero<value_type>());
            pivot.resize(n);

            scalar_type amax = 0;
            for(ptrdiff_t i = 0; i < n; ++i)
                for(ptrdiff_t k = A.ptr[i]; k < A.ptr[i+1]; ++k) {
                    dense[i * n + A.col[k]] = A.val[k];
                    amax = std::max<scalar_type>(amax, math::norm(A.val[k]));
                }
            const scalar_type tiny = std::max(std::numeric_limits<scalar_type>::min(),
                    amax * std::numeric_limits<scalar_type>::epsilon());

            for(ptrdiff_t k = 0; k < n; ++k) {
                ptrdiff_t p = k;
                for(ptrdiff_t i = k + 1; i < n; ++i)
                    if (math::norm(dense[i * n + k]) > math::norm(dense[p * n + k])) p = i;
                pivot[k] = p;
                if (p != k) std::swap_ranges(&dense[k * n], &dense[k * n] + n, &dense[p * n]);

                // Allow for a (nearly) singular matrix, such as with an arbitrary constant in the pressure.
                if (!(math::norm(dense[k * n + k]) > tiny))
                    dense[k * n + k] = tiny * math::identity<value_type>();
                const value_type d = dense[k * n + k] = math::inverse(dense[k * n + k]);

#pragma omp parallel for if(n - k > 64)
                for(ptrdiff_t i = k + 1; i < n; ++i) {
                    const value_type f = dense[i * n + k] *= d;
                    if (math::is_zero(f)) continue;
                    for(ptrdiff_t j = k + 1; j < n; ++j) dense[i * n + j] -= f * dense[k * n + j];
                }
            }
        }

        // x = B^-1 x
        static void solve_block(const level &l, value_type *x) {
            for(ptrdiff_t i = 0; i < l.nb; ++i) {
                value_type s = x[i];
                for(ptrdiff_t k = l.L.ptr[i]; k < l.L.ptr[i+1]; ++k) s -= l.L.val[k] * x[l.L.col[k]];
                x[i] = s;
            }
            for(ptrdiff_t i = l.nb; i --> 0; ) {
                value_type s = l.D[i] * x[i];
                for(ptrdiff_t k = l.U.ptr[i]; k < l.U.ptr[i+1]; ++k) s -= l.U.val[k] * x[l.U.col[k]];
                x[i] = s;
            }
        }

        template <class Vec1, class Vec2>
        void solve(size_t k, const Vec1 &rhs, Vec2 &sol) const {
            if (k == levels.size()) {
                solve_dense(rhs, sol);
                return;
            }

            const level &l = levels[k];
            value_type *f = l.f.data(), *x = l.x.data();
            const ptrdiff_t nb = l.nb, nc = l.n - nb;

            for(ptrdiff_t i = 0; i < l.n; ++i) f[i] = l.dr[i] * static_cast<value_type>(rhs[l.row[i]]);

            std::copy(f, f + nb, x);
            solve_block(l, x);

            if (nc) {
                // S x_c = f_c - E B^-1 f_b, x_b = B^-1 (f_b - F x_c)
                for(ptrdiff_t i = 0; i < nc; ++i) {
                    value_type s = f[nb + i];
                    for(ptrdiff_t j = l.E.ptr[i]; j < l.E.ptr[i+1]; ++j) s -= l.E.val[j] * x[l.E.col[j]];
                    f[nb + i] = s;
                }

                value_type *fc = f + nb, *xc = x + nb;
                solve(k + 1, fc, xc);

                for(ptrdiff_t i = 0; i < nb; ++i) {
                    value_type s = math::zero<value_type>();
                    for(ptrdiff_t j = l.F.ptr[i]; j < l.F.ptr[i+1]; ++j) s += l.F.val[j] * xc[l.F.col[j]];
                    f[i] = s;
                }
                solve_block(l, f);
                for(ptrdiff_t i = 0; i < nb; ++i) x[i] -= f[i];
            }

            for(ptrdiff_t i = 0; i < l.n; ++i) sol[l.col[i]] = l.dc[i] * x[i];
        }

        template <class Vec1, class Vec2>
        void solve_dense(const Vec1 &rhs, Vec2 &x) const {
            const ptrdiff_t n = pivot.size();
            const value_type *A = dense.data();

            for(ptrdiff_t i = 0; i < n; ++i) x[i] = rhs[i];
            for(ptrdiff_t i = 0; i < n; ++i) if (pivot[i] != i) std::swap(x[i], x[pivot[i]]);
            for(ptrdiff_t i = 0; i < n; ++i) {
                value_type s = x[i];
                for(ptrdiff_t j = 0; j < i; ++j) s -= A[i * n + j] * x[j];
                x[i] = s;
            }
            for(ptrdiff_t i = n; i --> 0; ) {
                value_type s = x[i];
                for(ptrdiff_t j = i + 1; j < n; ++j) s -= A[i * n + j] * x[j];
                x[i] = A[i * n + i] * s;
            }
        }

        friend std::ostream& operator<<(std::ostream &os, const multilevel_ilu &p) {
            os << "Multilevel ILU"
               << "\n  Unknowns: " << backend::rows(*p.K)
               << "\n  Nonzeros: " << backend::nonzeros(*p.K)
               << "\n  Fill:     " << p.fill_ratio()
               << "\n  Memory:   " << human_readable_memory(p.bytes())
               << "\n  Levels:  ";
            for(const auto &l : p.levels) os << " " << l.n;
            return os << " " << p.pivot.size() << " (dense)" << std::endl;
        }
};

} // namespace preconditioner
} // namespace amgcl

#endif
