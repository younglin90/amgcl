#ifndef TESTS_THERMAL_PROBLEM_HPP
#define TESTS_THERMAL_PROBLEM_HPP

// Coupled system with the pressure, the temperature and the saturation in each
// of the cells, for the tests of the CPTR preconditioners.
#include <cmath>
#include <cstddef>
#include <tuple>
#include <vector>

typedef std::tuple<ptrdiff_t, std::vector<ptrdiff_t>, std::vector<ptrdiff_t>, std::vector<double>> Tuple;

// Pressure, temperature and saturation on m x m grid. The first two
// have diffusion (the second one with the given coefficient), the saturation
// is advected, and everything is coupled. The extra rows are coupled to the pressure.
inline Tuple thermal(int m, double conductivity, int extra = 0, double scale = 1) {
    const ptrdiff_t n = 3 * m * m + extra;
    std::vector<ptrdiff_t> ptr(1, 0), col;
    std::vector<double> val;
    auto add = [&](ptrdiff_t c, double v) { col.push_back(c); val.push_back(v); };

    for(int j = 0; j < m; ++j) {
        for(int i = 0; i < m; ++i) {
            const ptrdiff_t c = j * m + i;
            const ptrdiff_t nbr[] = {j ? c - m : -1, i ? c - 1 : -1, i + 1 < m ? c + 1 : -1, j + 1 < m ? c + m : -1};
            // Upwind weights of a flow from the corner.
            const double up[] = {1.0, 0.6, 0.0, 0.0};
            const double s = 0.5 + 0.4 * std::sin(0.3 * i) * std::cos(0.2 * j);

            for(int r = 0; r < 3; ++r) {
                double dia[3] = {0, 0, 0};
                // Coefficients of the derivatives with respect to p, T, s
                auto row = [&](int k, double v[3]) {
                    v[0] = v[1] = v[2] = 0;
                    if (r == 0) { v[0] = 1;       v[1] = 0.1 * up[k];                v[2] = 0.3 * up[k]; }
                    if (r == 1) { v[0] = 0.5;     v[1] = conductivity + 0.5 * up[k]; v[2] = 0.2 * up[k]; }
                    if (r == 2) { v[0] = 0.6 * s; v[1] = 0.05 * up[k];               v[2] = scale * up[k]; }
                };
                for(int k = 0; k < 4; ++k) {
                    double v[3];
                    row(k, v);
                    for(int q = 0; q < 3; ++q) dia[q] += v[q];
                }
                dia[r] += r == 0 ? 1e-3 : r == 1 ? 1e-2 : 0.3;

                for(int k = 0; k < 2; ++k)
                    if (nbr[k] >= 0) { double v[3]; row(k, v); for(int q = 0; q < 3; ++q) add(3 * nbr[k] + q, -v[q]); }
                for(int q = 0; q < 3; ++q) add(3 * c + q, dia[q]);
                for(int k = 2; k < 4; ++k)
                    if (nbr[k] >= 0) { double v[3]; row(k, v); for(int q = 0; q < 3; ++q) add(3 * nbr[k] + q, -v[q]); }
                if (r == 0 && c < extra) add(3 * m * m + c, -0.1);
                ptr.push_back(col.size());
            }
        }
    }
    for(int e = 0; e < extra; ++e) {
        add(3 * e, -0.1);
        add(3 * m * m + e, 1);
        ptr.push_back(col.size());
    }
    return Tuple(n, ptr, col, val);
}

inline double residual(const Tuple &A, const std::vector<double> &f, const std::vector<double> &x) {
    double r2 = 0, f2 = 0;
    for(size_t i = 0; i < f.size(); ++i) {
        double r = f[i];
        for(ptrdiff_t j = std::get<1>(A)[i]; j < std::get<1>(A)[i+1]; ++j)
            r -= std::get<3>(A)[j] * x[std::get<2>(A)[j]];
        r2 += r * r;
        f2 += f[i] * f[i];
    }
    return std::sqrt(r2 / f2);
}

inline std::vector<double> rhs(const Tuple &A) {
    std::vector<double> f(std::get<0>(A));
    for(size_t i = 0; i < f.size(); ++i) f[i] = std::sin(0.1 * i);
    return f;
}

#endif
