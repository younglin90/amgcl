#ifndef TESTS_RESERVOIR_PROBLEM_HPP
#define TESTS_RESERVOIR_PROBLEM_HPP

#include <cmath>
#include <cstddef>
#include <tuple>
#include <vector>

#include <amgcl/detail/sort_row.hpp>

typedef std::tuple<ptrdiff_t, std::vector<ptrdiff_t>, std::vector<ptrdiff_t>, std::vector<double>> strip;

struct crs_problem {
    std::vector<ptrdiff_t> ptr, col;
    std::vector<double>    val;

    crs_problem() : ptr(1, 0) {}

    void add(ptrdiff_t c, double v) { col.push_back(c); val.push_back(v); }
    void end_row() { ptr.push_back(col.size()); }
    ptrdiff_t rows() const { return ptr.size() - 1; }

    strip part(ptrdiff_t beg, ptrdiff_t end) const {
        std::vector<ptrdiff_t> p;
        for(ptrdiff_t i = beg; i <= end; ++i) p.push_back(ptr[i] - ptr[beg]);
        return std::make_tuple(end - beg, p,
                std::vector<ptrdiff_t>(col.begin() + ptr[beg], col.begin() + ptr[end]),
                std::vector<double>(val.begin() + ptr[beg], val.begin() + ptr[end]));
    }
};

// Pressure (elliptic) and two transported unknowns in each of the m x m
// cells. Optionally each block of cells is followed by a well row coupled to
// some of the pressures; part[i] is the first cell of the process i. The values
// of the nonzeros depend on the change, and the pattern does not.
inline crs_problem reservoir(ptrdiff_t m, const std::vector<ptrdiff_t> &part, bool wells, std::vector<ptrdiff_t> &dom, double change = 0) {
    const ptrdiff_t n = m * m;
    const int np = static_cast<int>(part.size()) - 1;

    std::vector<ptrdiff_t> shift(n);
    dom.assign(1, 0);
    for(int p = 0; p < np; ++p) {
        for(ptrdiff_t c = part[p]; c < part[p+1]; ++c) shift[c] = 3 * c + (wells ? p : 0);
        dom.push_back(3 * part[p+1] + (wells ? p + 1 : 0));
    }

    crs_problem A;
    for(int p = 0; p < np; ++p) {
        for(ptrdiff_t c = part[p]; c < part[p+1]; ++c) {
            const ptrdiff_t i = c % m, j = c / m;
            const ptrdiff_t nbr[4] = {j > 0 ? c - m : -1, i > 0 ? c - 1 : -1, i + 1 < m ? c + 1 : -1, j + 1 < m ? c + m : -1};
            const bool well = wells && c == (part[p] + part[p+1]) / 2;

            for(int k = 0; k < 3; ++k) {
                auto off = [&](int d) {
                    if (nbr[d] < 0) return;
                    const double t = k == 0 ? -1.0 : -0.2 * k;
                    A.add(shift[nbr[d]], t * (1 + 0.1 * std::sin(1.0 * c * d + change)));
                    if (k > 0 && d < 2) A.add(shift[nbr[d]] + k, -0.5 * k);
                };
                off(0); off(1);
                for(int l = 0; l < 3; ++l)
                    A.add(shift[c] + l, k == l ? (k == 0 ? 4.8 : 2.0 + k + change) : (k == 0 ? 0.1 * l : (l == 0 ? 0.9 * k - 0.3 * change : 0.05)));
                if (well) A.add(dom[p+1] - 1, k == 0 ? -0.5 : 0.1);
                off(2); off(3);
                A.end_row();
            }
        }
        if (wells) {
            A.add(shift[(part[p] + part[p+1]) / 2], -0.5);
            A.add(dom[p+1] - 1, 2.0);
            A.end_row();
        }
    }

    // Sort the rows.
    for(ptrdiff_t i = 0; i < A.rows(); ++i)
        amgcl::detail::sort_row(&A.col[A.ptr[i]], &A.val[A.ptr[i]], static_cast<int>(A.ptr[i+1] - A.ptr[i]));
    return A;
}

#endif
