#include <amgcl/solver/pressure_tuner.hpp>
#include <cmath>
#include <iostream>

int main() {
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

    o.max_complexity = 1;
    try { tune invalid(A,b,o); return 6; }
    catch (const std::runtime_error&) {}
    std::fill(b.begin(),b.end(),0.);
    if (T.solve(b,x) != 0 || amgcl::backend::inner_product(x,x) != 0) return 7;
}
