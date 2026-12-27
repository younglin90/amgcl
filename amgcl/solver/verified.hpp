#ifndef AMGCL_SOLVER_VERIFIED_HPP
#define AMGCL_SOLVER_VERIFIED_HPP
#include <amgcl/solver/detail/scaled_norm.hpp>
#include <tuple>
#include <vector>

namespace amgcl { namespace solver {

// Host double, zero initial guess. A callable solve(rhs,x) can bind any
// iterative method and preconditioner. Its internal residual is diagnostic.
struct verified_result {
    size_t iterations;
    double reported, residual;
    bool converged;
};

template<class Matrix, class Solve>
verified_result verified_solve(const Matrix &A, Solve &&solve,
        const std::vector<double> &b, std::vector<double> &x,
        double tol=1e-8, double abstol=0) {
    precondition(&b!=&x && backend::rows(A)==b.size() && backend::cols(A)==b.size()
        && tol>0 && tol<1 && abstol>=0 && std::isfinite(abstol),"invalid verified solve");
    double norm=detail::scaled_norm(b);
    precondition(std::isfinite(norm),"nonfinite RHS norm");
    x.assign(b.size(),0);
    if (!norm) return {0,0,0,true};
    double scale=detail::rhs_scale(norm);
    std::vector<double> work(b);
    if (scale!=1) for (double &v:work) v/=scale;
    verified_result ans{};
    std::tie(ans.iterations,ans.reported)=solve(work,x);
    precondition(x.size()==b.size(),"invalid solution length");
    if (scale!=1) for (double &v:x) v*=scale;
    backend::residual(b,A,x,work);
    double error=detail::scaled_norm(work);
    ans.residual=error/norm;
    ans.converged=std::isfinite(error) && (error<=abstol || ans.residual<=tol);
    return ans;
}
}}
#endif
