#ifndef AMGCL_SOLVER_PRESSURE_HPP
#define AMGCL_SOLVER_PRESSURE_HPP

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <vector>
#include <amgcl/amg.hpp>
#include <amgcl/coarsening/smoothed_aggregation.hpp>
#include <amgcl/relaxation/ilu0.hpp>
#include <amgcl/solver/bicgstab.hpp>
#include <amgcl/make_solver.hpp>
#include <amgcl/solver/detail/scaled_norm.hpp>

namespace amgcl {
namespace solver {

/// One-shot CPU solve for a real SPD pressure operator, with a double residual.
struct pressure {
    typedef backend::crs<double> matrix;
    struct params {
        unsigned rows_per_thread = 4096;
        unsigned color_block = 0;
        bool mixed = false;
        bool compact = true;
        unsigned maxiter = 300;
        double tol = 1e-8;
        unsigned mixed_probe = 0; // cap initial FP32 trial if nonzero
        double mixed_progress = 0.25;
    };

    struct result {
        unsigned iterations = 0;
        double residual = 0;
        bool fallback = false;
        bool mixed_breakdown = false;
    };

    // Greedy coloring of contiguous row blocks. SPD input must be stored
    // in full. Sorting within a color by original index retains locality.
    static std::vector<ptrdiff_t> order(const matrix &A, unsigned block) {
        const ptrdiff_t n = A.nrows;
        std::vector<ptrdiff_t> perm(n);
        if (!block) {
            std::iota(perm.begin(), perm.end(), ptrdiff_t(0));
            return perm;
        }
        const ptrdiff_t nb = n ? 1 + (n - 1) / block : 0;
        std::vector<ptrdiff_t> color(nb), used(nb,-1), offset(nb+1,0);
        for(ptrdiff_t b = 0; b < nb; ++b) {
            const ptrdiff_t first = b * block;
            const ptrdiff_t end = first + (std::min)(n-first, ptrdiff_t(block));
            for(ptrdiff_t j = A.ptr[first]; j < A.ptr[end]; ++j) {
                const ptrdiff_t c = A.col[j] / block;
                if (c < b) used[color[c]] = b;
            }
            ptrdiff_t k = 0;
            while(used[k] == b) ++k;
            color[b] = k;
            offset[k+1] += end - first;
        }
        std::partial_sum(offset.begin(), offset.end(), offset.begin());
        for(ptrdiff_t i = 0; i < n; ++i) perm[offset[color[i/block]]++] = i;
        return perm;
    }

    static result solve(const matrix &A, const std::vector<double> &b,
            std::vector<double> &x, const params &p) {
        precondition(A.nrows == A.ncols && A.nrows == b.size() && !b.empty(),
                "pressure: invalid dimensions");
        precondition(p.tol > 0 && p.tol < 1 && p.maxiter > 0, "pressure: invalid tolerance or budget");
        const ptrdiff_t n = A.nrows;
        for(size_t j = 0; j < A.nnz; ++j)
            precondition(A.col[j] >= 0 && A.col[j] < n, "pressure: column out of range");
        if (p.compact && n <= (std::numeric_limits<int32_t>::max)())
            return run<int32_t>(A,b,x,p);
        return run<ptrdiff_t>(A,b,x,p);
    }

private:
    template<class V, class I>
    static unsigned correction(const backend::crs<double,I,ptrdiff_t> &A,
            const backend::numa_vector<double> &r, backend::numa_vector<double> &dx,
            const params &p, unsigned budget, double tol) {
        typedef backend::builtin<V,I,ptrdiff_t> B;
        typedef make_solver<amg<B,coarsening::smoothed_aggregation,relaxation::ilu0>,
            bicgstab<backend::builtin<double,I,ptrdiff_t> > > Solver;
        typename Solver::params q;
        q.solver.maxiter = budget;
        q.solver.tol = tol;
        q.precond.coarse_enough = 500;
        q.precond.rows_per_thread = p.rows_per_thread;
        q.precond.coarsening.estimate_spectral_radius = true;
        q.precond.relax.damping_iters = 12;
        Solver S(A,q);
        backend::clear(dx);
        return static_cast<unsigned>(std::get<0>(S(A,r,dx)));
    }

    template<class I>
    static result run(const matrix &A, const std::vector<double> &b,
            std::vector<double> &x, const params &p) {
        const ptrdiff_t n = A.nrows;
        const auto perm = order(A,p.color_block);
        std::vector<I> inverse(n);
        backend::crs<double,I,ptrdiff_t> H;
        H.set_size(n,n);
        H.ptr[0] = 0;
        for(ptrdiff_t i = 0; i < n; ++i) {
            const ptrdiff_t k = perm[i];
            inverse[k] = static_cast<I>(i);
            H.ptr[i+1] = H.ptr[i] + A.ptr[k+1] - A.ptr[k];
        }
        H.set_nonzeros(A.nnz);
        backend::numa_vector<double> f(n,false), r(n,false), dx(n,false), y(n,false);
        // First touch CSR storage and work vectors on the owning threads.
#pragma omp parallel for schedule(static)
        for(ptrdiff_t i = 0; i < n; ++i) {
            const ptrdiff_t k = perm[i];
            f[i] = r[i] = b[k];
            y[i] = dx[i] = 0;
            ptrdiff_t z = H.ptr[i];
            for(ptrdiff_t j = A.ptr[k]; j < A.ptr[k+1]; ++j, ++z) {
                H.col[z] = inverse[A.col[j]];
                H.val[z] = A.val[j];
            }
        }
        backend::sort_rows(H);
        const double norm = detail::scaled_norm(f);
        precondition(std::isfinite(norm), "pressure: invalid RHS norm");
        result out;
        if (!norm) { x.assign(n,0); return out; }
        const double scale=detail::rhs_scale(norm);
        if (scale!=1) {
            for (ptrdiff_t i=0;i<n;++i) r[i]=f[i]/scale;
        }
        auto check = [&]() {
            if (scale!=1) {
                for (ptrdiff_t i=0;i<n;++i) dx[i]=scale*y[i];
                backend::residual(f,H,dx,r);
            } else backend::residual(f,H,y,r);
            const double rel=detail::scaled_norm(r)/norm;
            if (scale!=1) for (ptrdiff_t i=0;i<n;++i) r[i]/=scale;
            return rel;
        };
        out.residual = 1;
        if (p.mixed && p.maxiter >= 2) {
            const unsigned budget = p.maxiter/2;
            try {
                const unsigned probe=p.mixed_probe ? (std::min)(budget,p.mixed_probe) : budget;
                out.iterations = correction<float>(H,r,dx,p,probe,p.tol);
                backend::copy(dx,y);
                out.residual = check();
                if (probe<budget && out.residual>p.tol && out.residual<p.mixed_progress) {
                    out.iterations+=correction<float>(H,r,dx,p,budget-probe,p.tol/out.residual);
                    backend::axpby(1.,dx,1.,y);
                    out.residual=check();
                }
            } catch (const std::runtime_error&) {
                // A rounded factorization may break down. Charge its budget.
                out.mixed_breakdown=true;
                out.iterations = budget;
                out.residual = 1;
            }
            if (!(out.residual < 1)) {
                backend::clear(y);
                for (ptrdiff_t i=0;i<n;++i) r[i]=f[i]/scale;
                out.residual = 1;
            }
            out.fallback = out.residual > p.tol;
        }
        if (out.residual > p.tol) {
            out.iterations += correction<double>(H,r,dx,p,p.maxiter-out.iterations,
                    (std::min)(0.5,p.tol/out.residual));
            backend::axpby(1.,dx,1.,y);
            out.residual = check();
        }
        x.resize(n);
#pragma omp parallel for schedule(static)
        for(ptrdiff_t i = 0; i < n; ++i) x[perm[i]] = scale*y[i];
        return out;
    }
};

} // namespace solver
} // namespace amgcl
#endif
