#ifndef TESTS_CONVECTION_DIFFUSION_HPP
#define TESTS_CONVECTION_DIFFUSION_HPP

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

// Convection-diffusion problem in a unit cube, first order upwind scheme.
// The matrix is nonsymmetric; peclet is the cell Peclet number. The velocity is
// either constant and not aligned with the grid, or recirculating.
inline ptrdiff_t convection_diffusion(
        ptrdiff_t n, double peclet, bool recirculating,
        std::vector<ptrdiff_t> &ptr,
        std::vector<ptrdiff_t> &col,
        std::vector<double>    &val
        )
{
    const double h = 2.0 / (n + 1);
    const double d = 1 / (1 + peclet), c = peclet / (1 + peclet);

    ptr.assign(1, 0);
    col.clear();
    val.clear();

    for(ptrdiff_t k = 0, idx = 0; k < n; ++k) {
        for(ptrdiff_t j = 0; j < n; ++j) {
            for(ptrdiff_t i = 0; i < n; ++i, ++idx) {
                double v[] = {1, -0.7, 0.4};

                if (recirculating) {
                    const double x = (i + 1) * h - 1, y = (j + 1) * h - 1, z = (k + 1) * h - 1;
                    v[0] = y * (1 - x * x);
                    v[1] = -x * (1 - y * y) + 0.5 * z * (1 - y * y);
                    v[2] = -0.5 * y * (1 - z * z);
                }

                double dia = 0, lower[3], upper[3];
                for(int m = 0; m < 3; ++m) {
                    lower[m] = -d - c * std::max(v[m], 0.0);
                    upper[m] = -d + c * std::min(v[m], 0.0);
                    dia += 2 * d + c * std::abs(v[m]);
                }

                auto add = [&](bool inside, ptrdiff_t shift, double a) {
                    if (!inside) return;
                    col.push_back(idx + shift);
                    val.push_back(a);
                };

                add(k > 0,     -n * n, lower[2]);
                add(j > 0,     -n,     lower[1]);
                add(i > 0,     -1,     lower[0]);
                add(true,       0,     dia);
                add(i + 1 < n,  1,     upper[0]);
                add(j + 1 < n,  n,     upper[1]);
                add(k + 1 < n,  n * n, upper[2]);

                ptr.push_back(col.size());
            }
        }
    }

    return n * n * n;
}

#endif
