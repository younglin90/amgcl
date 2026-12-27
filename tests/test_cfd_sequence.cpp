#include <amgcl/solver/cfd_session.hpp>
#include <chrono>
#include <string>
#include <cmath>
#include <iostream>
#include <stdexcept>

using Session = amgcl::solver::cfd_session<>;
using Matrix = amgcl::solver::pressure::matrix;
using Vector = std::vector<double>;

static void check(bool ok) {
    if (!ok) throw std::runtime_error("CFD sequence regression");
}

static Matrix make_matrix(int n) {
    std::vector<ptrdiff_t> p{0}, c;
    Vector a;
    for (int i = 0; i < n; ++i) {
        if (i) { c.push_back(i-1); a.push_back(-1); }
        c.push_back(i); a.push_back(3);
        if (i+1 < n) { c.push_back(i+1); a.push_back(-1); }
        p.push_back(c.size());
    }
    return Matrix(n,n,p,c,a);
}

static unsigned solve(Session &s, const Matrix &a, const Vector &expected, Vector &x) {
    Vector b(a.nrows), r(a.nrows);
    amgcl::backend::spmv(1.,a,expected,0.,b);
    auto answer = s.solve(b,x);
    amgcl::backend::residual(b,a,x,r);
    const double rel = amgcl::solver::detail::scaled_norm(r) /
        amgcl::solver::detail::scaled_norm(b);
    check(answer.converged && rel <= 1e-8);
    return answer.iterations;
}

// Keep all three directions across operator updates without intervening solves.
static void repeated_refresh(bool scale) {
    auto a = make_matrix(1024);
    Session::params p;
    p.history = 3;
    p.retain_history = true;
    p.reuse_threshold = .005;
    p.equilibrate = scale;
    Session s(a,p);
    Vector expected(a.nrows), combination(a.nrows,0), x;
    for (int k=1; k<=3; ++k) {
        for (size_t i=0; i<expected.size(); ++i)
            expected[i] = 1 + std::sin(.013*k*i);
        check(solve(s,a,expected,x) > 0);
        for (size_t i=0; i<x.size(); ++i) combination[i] += k*x[i];
    }
    const double diag = a.val[0];
    for (int k=0; k<60; ++k) {
        a.val[0] = diag*(1 + .0001*(k%5+1));
        check(s.set_matrix(a) == Session::lagged);
    }
    check(solve(s,a,combination,x) == 0);
}

static void sequence(bool scale) {
    auto a = make_matrix(1024);
    Session::params p;
    p.history = 3;
    p.retain_history = true;
    p.reuse_threshold = .005;
    p.partial_rows = 2;
    p.equilibrate = scale;
    Session s(a,p);
    Vector expected(a.nrows), x;
    for (size_t i=0; i<expected.size(); ++i) expected[i] = 1 + std::sin(.03*i);
    check(solve(s,a,expected,x) > 0);
    expected = x;
    a.val[0] += .012;
    check(s.set_matrix(a) == Session::lagged);
    check(s.set_matrix(a) == Session::reused);
    check(solve(s,a,expected,x) == 0);

    expected[42] += .03;
    check(solve(s,a,expected,x) > 0);
    expected = x;

    // Two sub-threshold changes exceed the lag budget cumulatively.
    a.val[0] += .012;
    check(s.set_matrix(a) == Session::partial);
    check(solve(s,a,expected,x) == 0);
    a.val[a.ptr[5]+1] += .04;
    check(s.set_matrix(a) == Session::partial);
    expected[90] += .05;
    check(solve(s,a,expected,x) > 0);
    a.val[a.ptr[17]+1] += .04;
    check(s.set_matrix(a) == Session::rebuilt);
    check(solve(s,a,expected,x) == 0);

    a.val[0] *= 2;
    check(s.set_matrix(a) == Session::reset);
    check(solve(s,a,expected,x) > 0);
    // Explicit structural change forces a reset even if values are small.
    a.col[1] = 2;
    check(s.set_matrix(a) == Session::reset);
}

// One original hierarchy and four coefficient updates. Time the entire
// series, including session construction and independent residual checks.
static void compare(bool policy) {
    auto a = make_matrix(1024);
    Session::params p;
    p.history=3;
    if (policy) {
        p.reuse_threshold=.005;
        p.partial_rows=2;
        p.retain_history=true;
    }
    Vector expected(a.nrows), x;
    for (size_t i=0; i<expected.size(); ++i) expected[i]=1+std::sin(.03*i);
    using clock=std::chrono::steady_clock;
    auto started=clock::now();
    Session s(a,p);
    unsigned iterations=solve(s,a,expected,x);
    for (int step=0; step<4; ++step) {
        a.val[0]+=.012;
        s.set_matrix(a);
        if (step%2) expected[42]+=.01;
        iterations+=solve(s,a,expected,x);
    }
    std::cout << (policy ? "sequence" : "default") << " " << iterations
              << " " << std::chrono::duration<double>(clock::now()-started).count()
              << " " << s.bytes() << "\n";
}

int main(int argc, char **argv) {
    if (argc==2 && std::string(argv[1])=="--timing") {
        for (bool policy : {false,true,true,false}) compare(policy);
        return 0;
    }
    repeated_refresh(false);
    repeated_refresh(true);
    sequence(false);
    sequence(true);
    auto small = make_matrix(32);
    Session::params p;
    p.partial_rows = 2;
    Session direct(small,p);
    small.val[0] += .05;
    check(direct.set_matrix(small) == Session::rebuilt);
    p.reuse_threshold = p.rebuild_threshold + 1;
    bool caught = false;
    try { Session invalid(small,p); } catch (const std::runtime_error&) { caught=true; }
    check(caught);
    std::cout << "PASS\n";
}
