#include <amgcl/solver/pressure_tuner.hpp>
#include <cmath>
#include <iostream>

// Compare filtered transfers to the generic row-lumping path.
template<class Real>
bool check_filter() {
    using Backend=amgcl::backend::builtin<Real>;
    using Matrix=typename Backend::matrix;
    using Coarsening=amgcl::coarsening::pressure_aggregation<Backend>;
    const ptrdiff_t n=257;
    std::vector<ptrdiff_t> ptr{0},col;
    std::vector<Real> val;
    for (ptrdiff_t i=0;i<n;++i) {
        auto add=[&](ptrdiff_t j,Real a) {col.push_back(j);val.push_back(a);};
        if (i>0) add(i-1,-1);
        add(i,3);
        if (i+1<n) add(i+1,-1);
        ptr.push_back(col.size());
    }
    Matrix A(n,n,ptr,col,val);
    Coarsening full;
    auto P=std::get<0>(full.transfer_operators(A));
    std::vector<ptrdiff_t> anchor(n,-1);
    for (ptrdiff_t i=0;i<n;++i) {
        Real peak=0;
        for (auto j=P->ptr[i];j<P->ptr[i+1];++j)
            if (std::abs(P->val[j])>peak) {
                peak=std::abs(P->val[j]);
                anchor[i]=P->col[j];
            }
    }
    for (float tol : {0.0f,0.01f,0.25f,0.5f}) {
        auto expected=amgcl::coarsening::detail::drop_small(*P,tol,
            [&](ptrdiff_t i,ptrdiff_t j) {return anchor[i]==j;},true);
        typename Coarsening::params opt;
        opt.drop=tol;
        opt.trace=std::make_shared<typename Coarsening::statistics>();
        Coarsening filter(opt);
        auto q=std::get<0>(filter.transfer_operators(A));
        if (q->nnz!=expected->nnz || q->nnz+opt.trace->dropped!=P->nnz ||
                opt.trace->transfer_nnz!=2*q->nnz ||
                !std::equal(q->ptr,q->ptr+n+1,expected->ptr) ||
                !std::equal(q->col,q->col+q->nnz,expected->col) ||
                !std::equal(q->val,q->val+q->nnz,expected->val)) return false;
    }
    return true;
}

int main() {
    if (!check_filter<float>() || !check_filter<double>()) return 24;
    using tune = amgcl::solver::pressure_tuner;
    using M = tune::matrix;
    const int side = 32, N = side*side;
    std::vector<ptrdiff_t> p{0}, c;
    std::vector<double> v, b(N), x(N), r(N);
    for(int i = 0; i < N; ++i) {
        auto add = [&](int j, double a) { c.push_back(j); v.push_back(a); };
        if (i >= side) add(i-side,-1);
        if (i%side) add(i-1,-1);
        add(i,4);
        if (i%side != side-1) add(i+1,-1);
        if (i+side < N) add(i+side,-1);
        p.push_back(c.size());
        x[i] = 1 + std::sin(0.013*i);
    }
    M A(N,N,p,c,v);
    amgcl::backend::spmv(1.,A,x,0.,b);

    tune::C::params q;
    tune::C dense(q);
    q.drop = 0.25f;
    tune::C sparse(q);
    auto P = std::get<0>(dense.transfer_operators(A));
    auto pair = sparse.transfer_operators(A);
    auto Q = std::get<0>(pair), R = std::get<1>(pair);
    if (Q->nnz >= P->nnz || R->nnz != Q->nnz) return 1;
    for (int i = 0; i < N; ++i) {
        double s = 0;
        for (auto j = P->ptr[i]; j < P->ptr[i+1]; ++j) s += P->val[j];
        for (auto j = Q->ptr[i]; j < Q->ptr[i+1]; ++j) {
            s -= Q->val[j];
            auto k = Q->col[j];
            bool found = false;
            for (auto t = R->ptr[k]; t < R->ptr[k+1]; ++t)
                if (R->col[t] == i && R->val[t] == Q->val[j]) found = true;
            if (!found) return 2;
        }
        if (!(std::abs(s) < 1e-12)) return 3;
    }

    tune::options o;
    o.rhs_count = 10;
    o.candidates.back().coarse_enough = 32;
    tune T(A,b,o);
    auto score = [&](const tune::trial &t) {return t.setup + o.rhs_count*t.solve;};
    for (const auto &t : T.trials) {
        std::cout << t.config.cycle << " " << t.config.sweeps << " " << t.config.direct
                  << " " << t.config.drop << " " << t.stats.levels
                  << " " << t.stats.transfer_nnz << " " << t.stats.dropped
                  << " " << t.complexity << " " << t.iterations << " " << t.residual
                  << " " << t.setup << " " << t.solve << " " << t.rejection << std::endl;
        if (!t.rejection.empty() || !(t.residual <= o.tolerance) || t.stats.levels < 2 ||
                score(t) < score(T.trials[T.best])) return 4;
    }
    std::fill(b.begin(),b.end(),1.);
    const double rel = T.solve(b,x);
    amgcl::backend::residual(b,A,x,r);
    const double true_rel = std::sqrt(amgcl::backend::inner_product(r,r) / N);
    std::cout << "best " << T.best << " calibration " << T.calibration
              << " second rhs " << true_rel << std::endl;
    if (!(rel <= o.tolerance && true_rel <= o.tolerance)) return 5;

    // A denser pair is rejected once. A changed transfer has to be
    // built separately and is admissible exactly at its own ceiling.
    auto shared = o;
    shared.reuse_smoothing_trials = true;
    auto a = o.candidates[0], d = o.candidates[1];
    auto heavier = d;
    heavier.extra_coarse = true;
    heavier.sweeps = 3;
    shared.max_complexity = T.trials[1].complexity;
    if (!(T.trials[0].complexity > shared.max_complexity)) return 8;
    shared.candidates = {a, a, d, heavier};
    tune limited(A,b,shared);
    const auto &checks = limited.trials;
    if (checks[0].rejection != "operator complexity" || checks[0].reused ||
            !checks[1].reused || checks[1].rejection != checks[0].rejection ||
            checks[1].setup || checks[1].solve || checks[1].iterations ||
            checks[0].complexity != checks[1].complexity ||
            checks[2].reused || !checks[3].reused ||
            checks[2].setup != checks[3].setup ||
            !checks[2].rejection.empty() || !checks[3].rejection.empty()) return 9;
    for (size_t k : {2u,3u}) {
        auto only = o;
        only.candidates = {checks[k].config};
        tune fresh(A,b,only);
        if (fresh.trials[0].iterations != checks[k].iterations ||
                std::abs(fresh.trials[0].residual - checks[k].residual) > 1e-12) return 10;
        if (limited.best == k) {
            std::vector<double> y, z;
            limited.solve(b,y);
            fresh.solve(b,z);
            for (int i=0;i<N;++i)
                if (!(std::abs(y[i]-z[i]) < 1e-11)) return 11;
        }
    }

    // A cutoff can vary between the final row count (inclusive)
    // and the smallest finer level (exclusive) without changing the solve.
    const auto lo=T.trials[0].stats.last_rows;
    const auto hi=T.trials[0].stats.min_fine_rows;
    if (!lo || lo>=hi || hi>size_t(N)) return 14;
    auto unique=o;
    unique.deduplicate_thresholds=true;
    auto exact=a, edge=a, above=a;
    exact.coarse_enough=lo;
    edge.coarse_enough=hi-1;
    above.coarse_enough=hi;
    unique.candidates={exact,edge,above};
    tune bounded(A,b,unique);
    if (bounded.trials[0].duplicate || !bounded.trials[1].duplicate ||
            bounded.trials[2].duplicate || bounded.trials[1].config.coarse_enough!=hi-1 ||
            bounded.trials[0].iterations!=bounded.trials[1].iterations ||
            bounded.trials[0].residual!=bounded.trials[1].residual) return 15;
    auto unfiltered=unique;
    unfiltered.deduplicate_thresholds=false;
    tune check(A,b,unfiltered);
    if (check.trials[1].duplicate ||
            check.trials[1].iterations!=bounded.trials[1].iterations ||
            !(std::abs(check.trials[1].residual-bounded.trials[1].residual)<1e-12)) return 16;
    for (int change=0;change<6;++change) {
        auto alt=edge;
        switch (change) {
            case 0: alt.direct=false; break;
            case 1: alt.sweeps=2; break;
            case 2: alt.extra_coarse=true; break;
            case 3: alt.ilu=true; break;
            case 4: alt.cycle=amgcl::cycle_kind::kappa; break;
            case 5: alt.drop=0.25f; break;
        }
        unique.candidates={exact,alt};
        tune distinct(A,b,unique);
        if (distinct.trials[1].duplicate) return 17;
    }

    // The fine matrix itself can be the coarse system. Restore a
    // genuinely different cutoff below it, even after chained skips.
    auto flat=a;
    flat.direct=false;
    flat.coarse_enough=N;
    auto larger=flat, largest=flat, lower=flat;
    larger.coarse_enough=N+1;
    largest.coarse_enough=N+2;
    lower.coarse_enough=N-1;
    auto tiny=unique;
    tiny.maxiter=1000;
    tiny.candidates={flat,larger,largest,lower};
    tune single_level(A,b,tiny);
    if (single_level.trials[0].stats.levels!=1 ||
            !single_level.trials[1].duplicate || !single_level.trials[2].duplicate ||
            single_level.trials[3].duplicate) return 18;


    auto mixed=unique;
    mixed.reuse_cycle_trials=true;
    auto krylov=edge;
    krylov.cycle=amgcl::cycle_kind::krylov;
    mixed.candidates={exact,edge,krylov};
    tune regroup(A,b,mixed);
    if (!regroup.trials[1].duplicate || regroup.trials[2].reused ||
            !regroup.trials[2].rejection.empty()) return 19;

    // A V-first group must initialize the limited-W mask and K vectors
    // before its first pilot. Reverse order checks that V ignores both.
    auto w=d, k=d;
    w.cycle=amgcl::cycle_kind::kappa;
    k.cycle=amgcl::cycle_kind::krylov;
    for (bool direct : {true,false}) {
        d.direct=w.direct=k.direct=direct;
        auto group=o;
        group.candidates={d,w,k,w,d};
        auto other=d;
        other.direct=!direct;
        group.candidates.push_back(other);
        group.reuse_smoothing_trials=true;
        tune separate(A,b,group);
        group.reuse_smoothing_trials=false;
        group.reuse_cycle_trials=true;
        tune combined(A,b,group);
        for (size_t j=0;j<group.candidates.size();++j) {
            const auto &before=separate.trials[j], &after=combined.trials[j];
            if (before.reused || after.reused!=(j>0 && j<5) ||
                    !after.rejection.empty() || !before.rejection.empty() ||
                    before.iterations!=after.iterations ||
                    !(std::abs(before.residual-after.residual)<1e-12) ||
                    before.complexity!=after.complexity ||
                    (after.reused && after.setup!=combined.trials[0].setup)) return 12;
        }
        auto single=o;
        single.candidates={group.candidates[combined.best]};
        tune fresh(A,b,single);
        std::vector<double> y,z,g=b;
        for(int j=0;j<N;++j) g[j]+=0.1*std::sin(0.021*j);
        combined.solve(g,y);
        fresh.solve(g,z);
        for(int j=0;j<N;++j)
            if (!(std::abs(y[j]-z[j])<1e-10)) return 13;
    }
    // Changing correction accuracy changes the solve, not the transfers.
    auto strict=k, loose=k;
    strict.correction_tolerance=0;
    loose.correction_tolerance=1;
    auto corrections=o;
    corrections.candidates={strict,k,loose};
    tune isolated(A,b,corrections);
    corrections.reuse_cycle_trials=true;
    tune joint(A,b,corrections);
    bool changed=false;
    for (size_t i=0;i<3;++i) {
        const auto &x=isolated.trials[i], &y=joint.trials[i];
        if (x.reused || (i>0)!=y.reused || !x.rejection.empty() || !y.rejection.empty() ||
                x.iterations!=y.iterations || !(std::abs(x.residual-y.residual)<1e-12))
            return 20;
        changed |= x.iterations!=isolated.trials[0].iterations ||
            std::abs(x.residual-isolated.trials[0].residual)>1e-12;
    }
    if (!changed) return 21;
    corrections.candidates={joint.trials[joint.best].config};
    corrections.reuse_cycle_trials=false;
    tune winning(A,b,corrections);
    std::vector<double> expected,actual,g2=b;
    for (int i=0;i<N;++i) g2[i]+=0.2*std::sin(0.05*i);
    winning.solve(g2,expected);
    joint.solve(g2,actual);
    for (int i=0;i<N;++i)
        if (!(std::abs(expected[i]-actual[i])<1e-10)) return 22;
    // Probe equivalence in both directions. A real change in an inner
    // branch has to run independently even if the outer counts coincide.
    auto near=k;
    near.correction_tolerance=std::nextafter(k.correction_tolerance,1.0);
    for (bool sharing : {false,true}) {
        auto probes=o;
        probes.reuse_cycle_trials=sharing;
        probes.deduplicate_corrections=true;
        probes.candidates={k,near,strict,loose,near,k};
        tune measured(A,b,probes);
        for (size_t i=0; i<6; ++i) {
            const auto &tr=measured.trials[i];
            if (!tr.rejection.empty() || tr.duplicate!=(i==1 || i==5)) return 25;
            if (tr.duplicate && (tr.residual!=measured.trials[i-1].residual ||
                        tr.iterations!=measured.trials[i-1].iterations ||
                        tr.solve!=measured.trials[i-1].solve || measured.best==i)) return 26;
        }
        probes.candidates={measured.trials[measured.best].config};
        tune original(A,b,probes);
        unsigned steps1=0,steps2=0;
        original.solve_with_iterations(g2,expected,steps1);
        measured.solve_with_iterations(g2,actual,steps2);
        if (!steps1 || steps1!=steps2) return 27;
        for (int i=0;i<N;++i)
            if (!(std::abs(expected[i]-actual[i])<1e-10)) return 28;
        measured.solve_with_iterations(std::vector<double>(N,0.),actual,steps2);
        if (steps2) return 29;
        auto altered=near;
        altered.sweeps++;
        probes.candidates={k,altered};
        tune guard(A,b,probes);
        if (guard.trials[1].duplicate) return 30;
    }
    corrections.candidates.front().correction_tolerance=-0.1;
    try { tune invalid(A,b,corrections); return 23; }
    catch (const std::runtime_error&) {}

    o.max_complexity = 1;
    try { tune invalid(A,b,o); return 6; }
    catch (const std::runtime_error&) {}
    std::fill(b.begin(),b.end(),0.);
    if (T.solve(b,x) != 0 || amgcl::backend::inner_product(x,x) != 0) return 7;
}
