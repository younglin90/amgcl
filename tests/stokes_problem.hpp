#ifndef TESTS_STOKES_PROBLEM_HPP
#define TESTS_STOKES_PROBLEM_HPP

#include <cmath>
#include <complex>
#include <cstddef>
#include <map>
#include <tuple>
#include <vector>

template <class T>
struct problem {
    size_t n;
    size_t nu; // the rest of the unknowns is pressure
    std::vector<ptrdiff_t> ptr, col;
    std::vector<T> val, rhs;

    std::tuple<size_t, std::vector<ptrdiff_t>, std::vector<ptrdiff_t>, std::vector<T>>
    matrix() const { return std::make_tuple(n, ptr, col, val); }

    double residual(const std::vector<T> &x) const {
        double r2 = 0, f2 = 0;
        for(size_t i = 0; i < n; ++i) {
            T r = rhs[i];
            for(ptrdiff_t j = ptr[i]; j < ptr[i+1]; ++j)
                r -= val[j] * x[col[j]];
            r2 += std::norm(r);
            f2 += std::norm(rhs[i]);
        }
        return std::sqrt(r2 / f2);
    }
};

// Stokes problem in a channel with an outflow boundary, marker-and-cell
// scheme on m x m grid. The pressure block is empty (nothing is stored there),
// unless the pressure stabilization is enabled with stab > 0. The velocity mass
// matrix is added with the weight of mass (reciprocal of a time step).
inline problem<double> stokes(int m, double stab = 0, double mass = 0) {
    const double h = 1.0 / m;
    const int nx = m * m, nu = nx + m * (m - 1), n = nu + m * m;

    auto U = [=](int i, int j) { return i >= 1 && i <= m && j >= 0 && j < m ? m * j + i - 1 : -1; };
    auto V = [=](int i, int j) { return i >= 0 && i < m && j >= 1 && j < m ? nx + m * (j - 1) + i : -1; };
    auto P = [=](int i, int j) { return i >= 0 && i < m && j >= 0 && j < m ? nu + m * j + i : -1; };

    std::vector<std::map<int, double>> row(n);
    problem<double> p;
    p.n = n;
    p.nu = nu;
    p.rhs.resize(n);

    auto add = [&](int i, int j, double v) { if (j >= 0) row[i][j] += v; };
    auto grad = [&](int i, int j, double v) {
        if (j >= 0) {
            row[i][j] = v;
            row[j][i] = v;
        }
    };

    for(int j = 0; j < m; ++j) {
        for(int i = 1; i <= m; ++i) {
            int c = U(i, j);
            double s = i == m ? 0.5 : 1; // half of a cell at the outflow

            add(c, c, (i == m ? 1 : 2) + s * mass * h * h);
            add(c, U(i-1, j), -1);
            add(c, U(i+1, j), -1);
            for(int d = -1; d <= 1; d += 2) {
                int k = U(i, j + d);
                add(c, c, k < 0 ? 2 * s : s);
                add(c, k, -s);
            }
            grad(c, P(i-1, j), -h);
            grad(c, P(i, j), h);
            p.rhs[c] = s * h * h * (1 + std::sin(7 * i * h + 3 * j * h));
        }
    }

    for(int j = 1; j < m; ++j) {
        for(int i = 0; i < m; ++i) {
            int c = V(i, j);
            add(c, c, 2 + (i == 0 ? 2 : 1) + (i + 1 == m ? 0 : 1) + mass * h * h);
            add(c, V(i, j-1), -1);
            add(c, V(i, j+1), -1);
            add(c, V(i-1, j), -1);
            add(c, V(i+1, j), -1);
            grad(c, P(i, j-1), -h);
            grad(c, P(i, j), h);
            p.rhs[c] = h * h * std::cos(5 * i * h);
        }
    }

    for(int j = 0; j < m; ++j) {
        for(int i = 0; i < m; ++i) {
            int c = P(i, j);
            p.rhs[c] = 0.1 * h * h * std::sin(3 * i * h) * std::cos(4 * j * h);

            if (stab > 0) {
                const int nbr[] = {P(i-1, j), P(i+1, j), P(i, j-1), P(i, j+1)};
                for(int k : nbr) {
                    if (k < 0) continue;
                    add(c, c, -stab * h * h);
                    add(c, k,  stab * h * h);
                }
            }
        }
    }

    p.ptr.push_back(0);
    for(const auto &r : row) {
        for(const auto &e : r) {
            p.col.push_back(e.first);
            p.val.push_back(e.second);
        }
        p.ptr.push_back(p.col.size());
    }

    return p;
}

#endif
