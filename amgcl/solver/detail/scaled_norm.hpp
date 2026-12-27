#ifndef AMGCL_SOLVER_DETAIL_SCALED_NORM_HPP
#define AMGCL_SOLVER_DETAIL_SCALED_NORM_HPP
#include <algorithm>
#include <cmath>
#include <limits>
#include <amgcl/backend/builtin.hpp>

namespace amgcl { namespace solver { namespace detail {

// Fast path for ordinary real host data. Recompute on exceptional magnitudes,
// including partial underflow of the dot product.
template<class Vec>
double scaled_norm(const Vec &x) {
    double s=backend::inner_product(x,x);
    if (s>1e-280 && std::isfinite(s)) return std::sqrt(s);
    double scale=0;
    for (size_t i=0;i<x.size();++i) {
        if (!std::isfinite(x[i])) return (std::numeric_limits<double>::infinity)();
        scale=(std::max)(scale,std::abs(double(x[i])));
    }
    if (!scale) return 0;
    double sum=0;
    for (size_t i=0;i<x.size();++i) {
        double t=x[i]/scale;
        sum+=t*t;
    }
    return scale*std::sqrt(sum);
}

inline double rhs_scale(double norm) {
    return norm && (norm<1e-12 || norm>1e60) ? norm : 1;
}
}}}
#endif
