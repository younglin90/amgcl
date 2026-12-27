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
#include <amgcl/solver/cg.hpp>
#include <type_traits>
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
        // Serial, uncolored FP64 BiCGStab only. -1 adapts per level,
        // 0 preserves the legacy setup, positive values fix the power count.
        int serial_damping_iters = -1;
        // Extend per-level estimation to threaded, mixed, colored and CG solves.
        bool adaptive_damping = false;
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
        return dispatch<false>(A,b,x,p);
    }

    // Opt-in for SPD problems with a fixed SPD preconditioner.
    static result solve_cg(const matrix &A, const std::vector<double> &b,
            std::vector<double> &x, const params &p) {
        precondition(!p.mixed,"pressure CG requires FP64");
        return dispatch<true>(A,b,x,p);
    }
private:
    template<bool CG>
    static result dispatch(const matrix &A, const std::vector<double> &b,
            std::vector<double> &x, const params &p) {
        precondition(A.nrows == A.ncols && A.nrows == b.size() && !b.empty(),
                "pressure: invalid dimensions");
        precondition(p.serial_damping_iters >= -1, "pressure: invalid serial damping iterations");
        precondition(p.tol > 0 && p.tol < 1 && p.maxiter > 0, "pressure: invalid tolerance or budget");
        const ptrdiff_t n = A.nrows;
        for(size_t j = 0; j < A.nnz; ++j)
            precondition(A.col[j] >= 0 && A.col[j] < n, "pressure: column out of range");
        if (p.compact && n <= (std::numeric_limits<int32_t>::max)())
            return run<CG,int32_t>(A,b,x,p);
        return run<CG,ptrdiff_t>(A,b,x,p);
    }

    // Reuse the owned, sorted matrix for uncolored FP64 adaptive solves.
    template<class V>
    static bool shared_setup(const params &p) {
#ifdef _OPENMP
        if (omp_get_max_threads()!=1 && !(p.adaptive_damping && p.serial_damping_iters==-1)) return false;
#endif
        return p.serial_damping_iters != 0 && std::is_same<V,double>::value && !p.mixed && !p.color_block;
    }

    template<bool CG,class V, class I>
    static unsigned correction(const std::shared_ptr<backend::crs<double,I,ptrdiff_t>> &owner,
            const backend::numa_vector<double> &r, backend::numa_vector<double> &dx,
            const params &p, unsigned budget, double tol) {
        typedef backend::builtin<V,I,ptrdiff_t> B;
        using Outer=backend::builtin<double,I,ptrdiff_t>;
        typedef make_solver<amg<B,coarsening::smoothed_aggregation,relaxation::ilu0>,
            typename std::conditional<CG,cg<Outer>,bicgstab<Outer>>::type> Solver;
        typename Solver::params q;
        q.solver.maxiter = budget;
        q.solver.tol = tol;
        q.precond.coarse_enough = 500;
        q.precond.rows_per_thread = p.rows_per_thread;
        q.precond.coarsening.estimate_spectral_radius = true;
        q.precond.relax.adaptive_damping = p.serial_damping_iters == -1 &&
            (p.adaptive_damping || (!CG && shared_setup<V>(p)));
        // A fixed power count still needs positive incomplete pivots.
        q.precond.relax.retry_spd_shift = true;
        q.precond.relax.short_power = !CG && !p.mixed && p.adaptive_damping;
        q.precond.relax.damping_iters = !CG && shared_setup<V>(p) && p.serial_damping_iters > 0
            ? p.serial_damping_iters : 12;
        if (!CG && !shared_setup<V>(p)) {
            Solver S(*owner,q);
            backend::clear(dx);
            return static_cast<unsigned>(std::get<0>(S(*owner,r,dx)));
        }
        Solver S(owner,q);
        backend::clear(dx);
        return static_cast<unsigned>(std::get<0>(S(*owner,r,dx)));
    }

    template<bool CG,class I>
    static result run(const matrix &A, const std::vector<double> &b,
            std::vector<double> &x, const params &p) {
        const ptrdiff_t n = A.nrows;
        const bool reorder=CG ? p.color_block!=0 : !shared_setup<double>(p);
        const auto perm = reorder ? order(A,p.color_block) : std::vector<ptrdiff_t>();
        std::vector<I> inverse(reorder ? n : 0);
        auto owner=std::make_shared<backend::crs<double,I,ptrdiff_t>>();
        auto &H=*owner;
        H.set_size(n,n);
        H.ptr[0] = 0;
        for(ptrdiff_t i = 0; i < n; ++i) {
            const ptrdiff_t k = reorder ? perm[i] : i;
            if (reorder) inverse[k] = static_cast<I>(i);
            H.ptr[i+1] = H.ptr[i] + A.ptr[k+1] - A.ptr[k];
        }
        H.set_nonzeros(A.nnz);
        backend::numa_vector<double> f(n,false), r(n,false), dx(n,false), y(n,false);
        int unsorted=0;
        // First touch CSR storage and work vectors on the owning threads.
#pragma omp parallel for schedule(static) reduction(|:unsorted)
        for(ptrdiff_t i = 0; i < n; ++i) {
            const ptrdiff_t k = reorder ? perm[i] : i;
            f[i] = r[i] = b[k];
            y[i] = dx[i] = 0;
            ptrdiff_t z = H.ptr[i];
            for(ptrdiff_t j = A.ptr[k]; j < A.ptr[k+1]; ++j, ++z) {
                H.col[z] = reorder ? inverse[A.col[j]] : static_cast<I>(A.col[j]);
                H.val[z] = A.val[j];
                if (!reorder && j>A.ptr[k] && A.col[j]<A.col[j-1]) unsorted=1;
            }
        }
        if (reorder || unsorted) backend::sort_rows(H);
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
                out.iterations = correction<false,float>(owner,r,dx,p,probe,p.tol);
                backend::copy(dx,y);
                out.residual = check();
                if (probe<budget && out.residual>p.tol && out.residual<p.mixed_progress) {
                    out.iterations+=correction<false,float>(owner,r,dx,p,budget-probe,p.tol/out.residual);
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
        params final_params=p;
        // Reserve half of a long solve for a full-estimate correction.
        // Never accept a candidate on the recursive residual alone.
        if (!CG && shared_setup<double>(p) && p.serial_damping_iters == -1 && p.maxiter >= 200) {
            const unsigned trial=p.maxiter/2;
            try {
                out.iterations=correction<false,double>(owner,r,dx,p,trial,(std::min)(0.5,p.tol));
                backend::copy(dx,y);
                out.residual=check();
            } catch (const std::runtime_error&) {
                out.iterations=trial;
                out.residual=1;
            }
            if (!(out.residual < 1)) {
                backend::clear(y);
                for (ptrdiff_t i=0;i<n;++i) r[i]=f[i]/scale;
                out.residual=1;
            }
            out.fallback=out.residual>p.tol;
            final_params.serial_damping_iters=12;
        }
        if (out.residual > p.tol) {
            out.iterations += correction<CG,double>(owner,r,dx,final_params,p.maxiter-out.iterations,
                    (std::min)(0.5,p.tol/out.residual));
            backend::axpby(1.,dx,1.,y);
            out.residual = check();
        }
        x.resize(n);
#pragma omp parallel for schedule(static)
        for(ptrdiff_t i = 0; i < n; ++i) x[reorder ? perm[i] : i] = scale*y[i];
        return out;
    }
};

} // namespace solver
} // namespace amgcl
#endif
