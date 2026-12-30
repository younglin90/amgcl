#ifndef TESTS_CONVECTION_PROBLEM_HPP
#define TESTS_CONVECTION_PROBLEM_HPP

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

#include <amgcl/backend/builtin.hpp>

// Recirculating flow in a cube, upwind differences, the cell Peclet number pe.
inline amgcl::backend::crs<double> convection(ptrdiff_t n, double pe) {
    std::vector<ptrdiff_t> ptr(1, 0), col;
    std::vector<double> val;
    const double h = 2.0 / (n + 1);

    for(ptrdiff_t k = 0, id = 0; k < n; ++k)
        for(ptrdiff_t j = 0; j < n; ++j)
            for(ptrdiff_t i = 0; i < n; ++i, ++id) {
                const double x = (i+1)*h - 1, y = (j+1)*h - 1, z = (k+1)*h - 1;
                const double v[] = {
                    pe * y * (1 - x*x),
                    pe * (-x * (1 - y*y) + 0.5 * z * (1 - y*y)),
                    pe * -0.5 * y * (1 - z*z)
                };
                const ptrdiff_t pos[] = {i, j, k}, stride[] = {1, n, n*n};

                double dia = 0;
                for(int a = 0; a < 3; ++a) dia += 2 + std::abs(v[a]);

                auto add = [&](ptrdiff_t c, double a) { col.push_back(c); val.push_back(a / (1 + pe)); };
                for(int a = 3; a-- > 0; )
                    if (pos[a] > 0) add(id - stride[a], -1 - std::max(v[a], 0.0));
                add(id, dia);
                for(int a = 0; a < 3; ++a)
                    if (pos[a] + 1 < n) add(id + stride[a], -1 + std::min(v[a], 0.0));
                ptr.push_back(col.size());
            }

    const size_t rows = ptr.size() - 1;
    return amgcl::backend::crs<double>(rows, rows, ptr, col, val);
}

#endif
