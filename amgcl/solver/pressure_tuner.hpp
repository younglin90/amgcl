#ifndef AMGCL_SOLVER_PRESSURE_TUNER_HPP
#define AMGCL_SOLVER_PRESSURE_TUNER_HPP

#include <amgcl/amg.hpp>
#include <amgcl/coarsening/pressure_aggregation.hpp>
#include <amgcl/relaxation/spai0.hpp>
#include <amgcl/relaxation/ilu0.hpp>
#include <amgcl/solver/fgmres.hpp>
#include <amgcl/solver/detail/scaled_norm.hpp>
#include <chrono>
#include <limits>
#include <string>

namespace amgcl { namespace solver {

namespace detail {
// Each hierarchy fixes the smoother and its per-level work before FGMRES.
template<class Backend>
struct pressure_smoother {
    using diagonal = relaxation::spai0<Backend>;
    using factor = relaxation::ilu0<Backend>;
    struct params {
        bool ilu = false;
        size_t extra_below = 0;
        std::shared_ptr<bool> enable_extra;
    };
    std::shared_ptr<diagonal> d;
    std::shared_ptr<factor> f;
    bool extra;
    std::shared_ptr<bool> enable_extra;

    template<class M>
    pressure_smoother(const M &A, const params &p, const typename Backend::params &bp)
        : extra(A.nnz < p.extra_below), enable_extra(p.enable_extra)
    {
        if (p.ilu) {
            typename factor::params q;
            q.damping_iters=12;
            q.adaptive_damping=true;
            f=std::make_shared<factor>(A,q,bp);
        } else {
            d=std::make_shared<diagonal>(A,typename diagonal::params(),bp);
        }
    }

    template<class... Args> void apply_pre_zero(Args&... args) const {
        if(f) f->apply_pre_zero(args...); else d->apply_pre_zero(args...);
        if(extra && (!enable_extra || *enable_extra)) sweep(args...);
    }
    template<class... Args> void apply_pre(Args&... args) const {
        sweep(args...);
        if(extra && (!enable_extra || *enable_extra)) sweep(args...);
    }
    template<class... Args> void apply_post(Args&... args) const {
        if(f) f->apply_post(args...); else d->apply_post(args...);
        if(extra && (!enable_extra || *enable_extra)) sweep(args...);
    }
    size_t bytes() const {return f ? f->bytes() : d->bytes();}
private:
    template<class... Args> void sweep(Args&... args) const {
        if(f) f->apply_pre(args...); else d->apply_pre(args...);
    }
};
}

/// Measured candidate selection for repeated real SPD pressure solves.
/// Each distinct eligible candidate solves the same pilot from
/// zero. Total calibration cost includes all candidates, including rejects.
struct pressure_tuner {
    using B = backend::builtin<double>;
    using matrix = B::matrix;
    using C = coarsening::pressure_aggregation<B>;
    using hierarchy = amg<B, coarsening::pressure_aggregation, detail::pressure_smoother>;
    using outer = fgmres<B>;
    using clock = std::chrono::steady_clock;
    struct choice {
        cycle_kind::type cycle;
        unsigned sweeps, coarse_enough;
        bool direct;
        float drop;
        bool ilu;
        bool extra_coarse;
        // Relative coarse residual allowing K to stop after one correction.
        double correction_tolerance = 0.25;
        choice(cycle_kind::type c, unsigned s, unsigned n, bool direct, float drop,
                bool ilu=false, bool extra=false)
            : cycle(c), sweeps(s), coarse_enough(n), direct(direct), drop(drop),
              ilu(ilu), extra_coarse(extra) {}
        choice() : choice(cycle_kind::standard,1,64,true,0) {}
    };
    struct trial {
        choice config;
        C::statistics stats;
        double setup = 0, solve = 0, complexity = 0;
        double residual = (std::numeric_limits<double>::infinity)();
        size_t iterations = 0;
        std::string rejection;
        bool reused = false;
        bool duplicate = false;
    };
    struct options {
        double max_complexity = 3, tolerance = 1e-8;
        unsigned maxiter = 600, rhs_count = 1, restart = 50;
        std::vector<choice> candidates = {
            {cycle_kind::standard,1,64,true,0},
            {cycle_kind::standard,1,64,true,0.25f},
            {cycle_kind::standard,2,32,false,0.25f},
            {cycle_kind::kappa,1,64,true,0.25f},
            {cycle_kind::krylov,1,64,true,0.25f},
            {cycle_kind::standard,1,500,true,0,true},
            {cycle_kind::standard,1,500,true,0,true,true}
        };
        // Compare adjacent smoothing choices on the same hierarchy.
        bool reuse_smoothing_trials = false;
        // Also permit adjacent V, limited W and K pilots to share setup.
        // Allocate the strongest requested cycle workspace once per group.
        bool reuse_cycle_trials = false;
        // Skip adjacent equivalent threshold trials after a successful pilot.
        bool deduplicate_thresholds = false;
        // Compare the next K tolerance at every actual coarse decision.
        bool deduplicate_corrections = false;
    };

    std::vector<trial> trials;
    size_t best = 0;
    double calibration = 0;

    pressure_tuner(const matrix &A, const std::vector<double> &b, const options &o)
        : tol(o.tolerance)
    {
        const auto start = clock::now();
        precondition(A.nrows > 0 && A.nrows == A.ncols && A.nnz && size_t(A.nrows) == b.size(),
                "invalid pressure system");
        precondition(o.max_complexity >= 1 && std::isfinite(o.max_complexity) &&
                tol > 0 && tol < 1 && o.maxiter && o.rhs_count && o.restart, "invalid tuning limits");
        const double norm = detail::scaled_norm(b);
        precondition(norm > 0 && std::isfinite(norm), "invalid pressure pilot RHS");
        outer::params f;
        f.tol = tol;
        f.M = (std::min)(o.restart,o.maxiter);
        f.maxiter = o.maxiter;
        const bool reuse = o.reuse_smoothing_trials || o.reuse_cycle_trials;
        if (!reuse) solver = std::make_shared<outer>(A.nrows, f);
        double best_cost = (std::numeric_limits<double>::infinity)();
        std::shared_ptr<hierarchy> cached;
        bool skip_next = false;
        for (const choice &c : o.candidates) {
            precondition(c.sweeps && c.coarse_enough && c.drop >= 0 && c.drop < 1,
                    "invalid pressure candidate");
            precondition(c.correction_tolerance >= 0 && c.correction_tolerance <= 1,
                    "invalid K-cycle correction tolerance");
            trials.emplace_back();
            trial &t = trials.back();
            t.config = c;
            if (skip_next) {
                skip_next = false;
                t = trials[trials.size()-2];
                t.config = c;
                t.duplicate = t.reused = true;
                continue;
            }
            if (o.deduplicate_thresholds && trials.size() > 1) {
                const auto &prior = trials[trials.size()-2];
                if (prior.rejection.empty() && equivalent_threshold(prior,c,A.nrows)) {
                    // Preserve the measured score for reporting. An equivalent
                    // pilot cannot beat the earlier trial under the strict tie rule.
                    t = prior;
                    t.config = c;
                    t.duplicate = true;
                    t.reused = true;
                    cached.reset(); // The next group may need a different cycle workspace.
                    continue;
                }
            }
            const trial *prev = trials.size() > 1 && reuse ?
                &trials[trials.size()-2] : nullptr;
            if (!prev || !same_hierarchy(c, prev->config, o.reuse_cycle_trials)) {
                cached.reset();
            } else if (prev->complexity > o.max_complexity) {
                t.reused = true;
                t.stats = prev->stats;
                t.complexity = prev->complexity;
                t.rejection = prev->rejection;
                continue;
            }
            clock::time_point begin;
            try {
                auto candidate = cached;
                if (candidate) {
                    // Score both pilots with the same standalone setup cost.
                    t.reused = true;
                    t.setup = prev->setup;
                    t.stats = prev->stats;
                    configure(*candidate,c);
                } else {
                    hierarchy::params p;
                    p.coarsening.drop = c.drop;
                    p.coarsening.estimate_spectral_radius = c.ilu;
                    p.relax.ilu = c.ilu;
                    p.relax.extra_below = (c.extra_coarse || reuse) ? A.nnz/2 : 0;
                    if (reuse)
                        p.relax.enable_extra = std::make_shared<bool>(c.extra_coarse);
                    p.coarsening.trace = std::make_shared<C::statistics>();
                    p.npre = p.npost = c.sweeps;
                    p.coarse_enough = c.coarse_enough;
                    p.direct_coarse = c.direct;
                    p.cycle.type = c.cycle;
                    p.cycle.tol = c.correction_tolerance;
                    if (o.reuse_cycle_trials) {
                        // V starts with kappa=1 and skips the second correction.
                        // Limited W and K use identical level masks. Only K
                        // needs the three additional vectors on enabled levels.
                        for (size_t j = trials.size(); j < o.candidates.size(); ++j) {
                            const choice &next = o.candidates[j];
                            if (!same_hierarchy(c, next, true)) break;
                            if (next.cycle == cycle_kind::krylov) {
                                p.cycle.type = cycle_kind::krylov;
                                break;
                            }
                            if (next.cycle == cycle_kind::kappa &&
                                    p.cycle.type == cycle_kind::standard)
                                p.cycle.type = cycle_kind::kappa;
                        }
                    }
                    p.allow_rebuild = false;
                    begin = clock::now();
                    candidate = std::make_shared<hierarchy>(A,p);
                    t.setup = seconds(begin);
                    t.stats = *p.coarsening.trace;
                    if (o.reuse_cycle_trials) configure(*candidate,c);
                }
                t.complexity = 1 + double(t.stats.coarse_nnz) / A.nnz;
                if (t.complexity > o.max_complexity) {
                    t.rejection = "operator complexity";
                    continue;
                }
                if (reuse) cached = candidate;
                // A search rejected on complexity needs no Krylov basis.
                if (!solver) solver = std::make_shared<outer>(A.nrows, f);
                std::vector<double> x(A.nrows,0);
                auto &probe = candidate->prm.cycle.probe;
                if (o.deduplicate_corrections && trials.size() < o.candidates.size()) {
                    const auto &next = o.candidates[trials.size()];
                    if (c.cycle == cycle_kind::krylov && next.cycle == c.cycle &&
                            same_hierarchy(c,next,true) && c.sweeps == next.sweeps &&
                            c.extra_coarse == next.extra_coarse &&
                            c.correction_tolerance != next.correction_tolerance)
                        probe = std::make_shared<cycle_params::correction_probe>(
                                next.correction_tolerance);
                }
                begin = clock::now();
                t.iterations = std::get<0>((*solver)(A,*candidate,b,x));
                t.solve = seconds(begin);
                const bool matched = probe && probe->equivalent;
                probe.reset();
                t.residual = residual(A,b,x,norm);
                if (!(t.residual <= tol)) {
                    t.rejection = "true residual";
                    continue;
                }
                // Only a verified pilot can stand in for its neighbor.
                skip_next = matched;
                const double cost = t.setup + o.rhs_count * t.solve;
                if (cost < best_cost) {
                    best_cost = cost;
                    best = trials.size() - 1;
                    selected.swap(candidate);
                }
            } catch (const std::runtime_error &e) {
                cached.reset();
                t.rejection = e.what();
            }
        }
        precondition(bool(selected), "no pressure hierarchy met all tuning limits");
        // The last pilot on this hierarchy may have lost or failed.
        if (reuse) configure(*selected,trials[best].config);
        calibration = seconds(start);
    }

    /// Reuse the winning hierarchy for another RHS of the same system.
    /// Do not overwrite x when the verification fails.
    double solve(const std::vector<double> &b, std::vector<double> &x) const {
        unsigned iterations = 0;
        return solve_with_iterations(b, x, iterations);
    }

    /// Includes residual-correction steps in the reported iteration count.
    double solve_with_iterations(const std::vector<double> &b, std::vector<double> &x,
            unsigned &iterations) const {
        const auto &A = selected->system_matrix();
        precondition(b.size() == size_t(A.nrows), "invalid pressure RHS size");
        const double norm = detail::scaled_norm(b);
        precondition(std::isfinite(norm), "invalid pressure RHS norm");
        std::vector<double> y(b.size(), 0);
        const unsigned budget = solver->prm.maxiter;
        unsigned used = 0;
        double rel = 0;
        if (norm) {
            auto f = solver->prm;
            // Reserve a restart for a freshly formed residual. A second RHS
            // may excite modes that were absent from the calibration vector.
            const unsigned reserve = budget > 2*f.M ? f.M : 0;
            solver->prm.maxiter = budget - reserve;
            try {
                used = std::get<0>((*solver)(A,*selected,b,y));
            } catch (...) {
                solver->prm.maxiter = budget;
                throw;
            }
            solver->prm.maxiter = budget;
            std::vector<double> r(b.size());
            backend::residual(b,A,y,r);
            rel = detail::scaled_norm(r)/norm;
            if (std::isfinite(rel) && rel > tol && used < budget) {
                f.maxiter = budget - used;
                f.M = (std::min)(f.M, f.maxiter);
                f.tol = (std::min)(0.5, 0.5*tol/rel);
                std::vector<double> dx(b.size(), 0);
                outer correction(b.size(),f);
                used += std::get<0>(correction(A,*selected,r,dx));
                backend::axpby(1.,dx,1.,y);
                rel = residual(A,b,y,norm);
            }
        }
        if (!(rel <= tol))
            throw std::runtime_error("selected hierarchy failed true residual check after " +
                    std::to_string(used) + " iterations, residual/tolerance=" + std::to_string(rel/tol));
        iterations = used;
        x.swap(y);
        return rel;
    }

private:
    static bool equivalent_threshold(const trial &previous, const choice &b, size_t n) {
        const auto &a = previous.config;
        if (a.coarse_enough == b.coarse_enough || a.direct != b.direct ||
                a.correction_tolerance != b.correction_tolerance ||
                a.cycle != b.cycle || a.drop != b.drop || a.ilu != b.ilu ||
                a.sweeps != b.sweeps || a.extra_coarse != b.extra_coarse) return false;
        // A truncated hierarchy may not have reached the requested threshold.
        // Reject that case, including an early stop on a diagonal system.
        const auto &s = previous.stats;
        const size_t last = s.levels == 1 ? n : s.last_rows;
        return last && last <= a.coarse_enough && last <= b.coarse_enough &&
            (!s.min_fine_rows || b.coarse_enough < s.min_fine_rows);
    }

    static bool same_hierarchy(const choice &a, const choice &b, bool cycles) {
        return (cycles || (a.cycle == b.cycle &&
                    a.correction_tolerance == b.correction_tolerance)) &&
            a.coarse_enough == b.coarse_enough &&
            a.direct == b.direct && a.drop == b.drop && a.ilu == b.ilu;
    }
    static void configure(hierarchy &h, const choice &c) {
        h.prm.cycle.probe.reset();
        h.prm.cycle.type = c.cycle;
        h.prm.cycle.tol = c.correction_tolerance;
        h.prm.npre = h.prm.npost = c.sweeps;
        *h.prm.relax.enable_extra = c.extra_coarse;
    }

    double tol;
    std::shared_ptr<hierarchy> selected;
    std::shared_ptr<outer> solver;
    static double seconds(clock::time_point start) {
        return std::chrono::duration<double>(clock::now() - start).count();
    }
    static double residual(const matrix &A, const std::vector<double> &b,
            const std::vector<double> &x, double norm) {
        std::vector<double> r(b.size());
        backend::residual(b,A,x,r);
        return detail::scaled_norm(r) / norm;
    }
};

}}
#endif
