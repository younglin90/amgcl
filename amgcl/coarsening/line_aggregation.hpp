#ifndef AMGCL_COARSENING_LINE_AGGREGATION_HPP
#define AMGCL_COARSENING_LINE_AGGREGATION_HPP

/*
The MIT License

Copyright (c) 2012-2022 Denis Demidov <dennis.demidov@gmail.com>

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in
all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT.  IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
*/

/**
 * \file   amgcl/coarsening/line_aggregation.hpp
 * \brief  Smoothed aggregation with coarsening along the lines of strong connections.
 */

#include <memory>
#include <tuple>
#include <vector>

#include <amgcl/backend/builtin.hpp>
#include <amgcl/coarsening/detail/galerkin.hpp>
#include <amgcl/coarsening/detail/lines.hpp>
#include <amgcl/coarsening/smoothed_aggregation.hpp>
#include <amgcl/util.hpp>

namespace amgcl {
namespace coarsening {

/// Smoothed aggregation with coarsening along the lines of strong connections.
/**
 * When the cells of a mesh are strongly stretched, smoothed aggregation makes
 * several levels that only get coarser in the direction of the strong
 * connections, by a factor of three each time. Those are expensive, and take many
 * iterations. Here this is done at once on the finest level:
 *
 *  - The variables are joined into lines along the strongest connections (see
 *    detail::matrix_lines).
 *  - Each of the lines is split into segments. A segment grows until the
 *    connection between the adjacent segments gets as weak as the connections
 *    with the neighbor lines. With the resistance R = sum(1 / link) and the
 *    conductance C = sum(side) over the segment this means R C <= ratio, so the
 *    segments get longer where the cells are flatter.
 *  - A segment is an aggregate, and the interpolation is linear with respect to
 *    the resistance between the centers of the segments. There are at most two
 *    elements per row of the prolongation.
 *  - The variables outside of the lines are aggregated as usual.
 *
 * The coarse problem is nearly isotropic then, and the smoothed aggregation is
 * used for the rest of the levels. This has to be used together with
 * relaxation::line, which solves the problem along the lines. The result is the
 * same as that of smoothed_aggregation when there are no lines in the matrix.
 *
 * The line relaxation with semi-coarsening is well known for structured grids.
 * The rule for the length of the segments, which allows to use it with a matrix
 * and in a single step, was made for this implementation.
 *
 * \ingroup coarsening
 */
template <class Backend>
struct line_aggregation : public smoothed_aggregation<Backend> {
    typedef smoothed_aggregation<Backend> Base;
    typedef typename Base::Aggregates     Aggregates;

    /// Coarsening parameters
    struct params : Base::params {
        /// How much stronger the connections in a line are than the others.
        /** Should be the same as relaxation::line::params::strength. */
        float strength;

        /// Largest R C product for a segment. The segments are longer for larger values.
        float ratio;

        /// Number of the finest levels where the lines are looked for.
        unsigned line_levels;

        /// The smallest part of the variables that have to be in the lines.
        /** Otherwise the level is coarsened with smoothed aggregation. */
        float min_part;

        params() : strength(2), ratio(3), line_levels(1), min_part(0.05f) {}

#ifndef AMGCL_NO_BOOST
        params(const boost::property_tree::ptree &p)
            : Base::params(base_params(p)),
              AMGCL_PARAMS_IMPORT_VALUE(p, strength),
              AMGCL_PARAMS_IMPORT_VALUE(p, ratio),
              AMGCL_PARAMS_IMPORT_VALUE(p, line_levels),
              AMGCL_PARAMS_IMPORT_VALUE(p, min_part)
        {}

        void get(boost::property_tree::ptree &p, const std::string &path) const {
            Base::params::get(p, path);
            AMGCL_PARAMS_EXPORT_VALUE(p, path, strength);
            AMGCL_PARAMS_EXPORT_VALUE(p, path, ratio);
            AMGCL_PARAMS_EXPORT_VALUE(p, path, line_levels);
            AMGCL_PARAMS_EXPORT_VALUE(p, path, min_part);
        }

        private:
            static boost::property_tree::ptree base_params(boost::property_tree::ptree p) {
                for(const char *name : {"strength", "ratio", "line_levels", "min_part"}) p.erase(name);
                return p;
            }
#endif
    };

    params line_prm;

    line_aggregation(const params &prm = params()) : Base(prm), line_prm(prm) {}

    /// \copydoc amgcl::coarsening::aggregation::transfer_operators
    template <class Matrix>
    std::tuple< std::shared_ptr<Matrix>, std::shared_ptr<Matrix> >
    transfer_operators(const Matrix &A) {
        auto &prm = this->prm;

        // The near nullspace components and the systems with scalar values are
        // left to the smoothed aggregation.
        if (line_prm.line_levels && !prm.nullspace.cols && prm.aggr.block_size == 1) {
            --line_prm.line_levels;

            AMGCL_TIC("lines");
            detail::matrix_lines lines(A, line_prm.strength);
            AMGCL_TOC("lines");

            if (!lines.idx.empty() && lines.idx.size() >= line_prm.min_part * backend::rows(A)) {
                auto P = prolongation(A, lines);
                return std::make_tuple(P, transpose(*P));
            }
        }

        return Base::transfer_operators(A);
    }

    private:
        // Interpolation for a variable from one or two segments. The first one is
        // the segment of the variable. The second column is equal to -2 - i for
        // the aggregate of the variable i.
        struct weights {
            ptrdiff_t col[2];
            float     val[2];
        };

    public:
        /// Prolongation from the segments of the lines and the aggregates of the other variables.
        template <class Matrix>
        std::shared_ptr<Matrix> prolongation(const Matrix &A, const detail::matrix_lines &lines) {
            typedef typename backend::value_type<Matrix>::type value_type;
            typedef typename backend::col_type<Matrix>::type col_type;
            typedef typename math::scalar_of<value_type>::type scalar_type;

            auto &prm = this->prm;
            const ptrdiff_t n = backend::rows(A);

            AMGCL_TIC("aggregates");
            auto in_line = std::make_shared< std::vector<char> >(n, 0);
            std::vector<weights> w(lines.idx.size());
            const ptrdiff_t segments = split(lines, w, *in_line);

            // The rest of the variables are aggregated around the segments.
            typename Aggregates::params aprm = prm.aggr;
            aprm.exclude = in_line;

            std::vector<char>      strong;
            std::vector<ptrdiff_t> id(n, -1);
            ptrdiff_t count = segments;

            if (!all_of(*in_line)) {
                try {
                    Aggregates aggr(A, aprm, 0);
                    strong.swap(aggr.strong_connection);
#pragma omp parallel for
                    for(ptrdiff_t i = 0; i < n; ++i)
                        if (aggr.id[i] >= 0) id[i] = segments + aggr.id[i];
                    count += aggr.count;
                } catch(error::empty_level) {
                    // Those are isolated, there is nothing to interpolate.
                }
            }

            // Position in the lines.
            std::vector<ptrdiff_t> pos(n, -1);
#pragma omp parallel for
            for(ptrdiff_t k = 0; k < static_cast<ptrdiff_t>(lines.idx.size()); ++k) {
                const ptrdiff_t i = lines.idx[k];
                if (!(*in_line)[i]) continue;
                pos[i] = k;
                id[i]  = w[k].col[0];
            }

            if (!strong.empty()) count = join_segments(A, strong, pos, segments, count, id);

            // The aggregates next to the ends of the lines are known now.
#pragma omp parallel for
            for(ptrdiff_t k = 0; k < static_cast<ptrdiff_t>(w.size()); ++k) {
                ptrdiff_t &c = w[k].col[1];
                if (c > -2) continue;
                c = id[-2 - c];
                if (c < 0) w[k].val[0] = 1;
            }

            prm.aggr.region.reset();
            prm.aggr.eps_strong *= 0.5;
            AMGCL_TOC("aggregates");

            AMGCL_TIC("interpolation");
            const scalar_type omega = prm.relax * static_cast<scalar_type>(2.0/3);
            const value_type  one   = math::identity<value_type>();

            auto P = std::make_shared<Matrix>();
            P->set_size(n, count);

            backend::assemble_rows(*P,
                    [&](ptrdiff_t i) -> ptrdiff_t {
                        if (pos[i] >= 0) return w[pos[i]].col[1] < 0 ? 1 : 2;
                        return strong.empty() ? 0 : A.ptr[i+1] - A.ptr[i];
                    },
                    [&](ptrdiff_t i, backend::row_accumulator<col_type, value_type> &row) {
                        if (pos[i] >= 0) {
                            const weights &v = w[pos[i]];
                            for(int k = 0; k < 2; ++k)
                                if (v.col[k] >= 0) row.add(v.col[k], static_cast<value_type>(static_cast<scalar_type>(v.val[k]) * one));
                            return;
                        }

                        if (strong.empty()) return;

                        // Same as in the smoothed aggregation.
                        value_type dia = math::zero<value_type>();
                        for(ptrdiff_t j = A.ptr[i], e = A.ptr[i+1]; j < e; ++j)
                            if (static_cast<ptrdiff_t>(A.col[j]) == i || !strong[j]) dia += A.val[j];

                        if (!math::is_zero(dia)) dia = -omega * math::inverse(dia);

                        for(ptrdiff_t j = A.ptr[i], e = A.ptr[i+1]; j < e; ++j) {
                            const ptrdiff_t c = A.col[j];
                            if ((c != i && !strong[j]) || id[c] < 0) continue;

                            row.add(id[c], c == i
                                    ? static_cast<value_type>(static_cast<scalar_type>(1 - omega) * one)
                                    : static_cast<value_type>(dia * A.val[j]));
                        }
                    });
            AMGCL_TOC("interpolation");

            return P;
        }

    private:
        // The variables that are only connected with the segments join those,
        // instead of making an aggregate each. Returns the new number of aggregates.
        template <class Matrix>
        static ptrdiff_t join_segments(const Matrix &A, const std::vector<char> &strong,
                const std::vector<ptrdiff_t> &pos, ptrdiff_t segments, ptrdiff_t count,
                std::vector<ptrdiff_t> &id)
        {
            const ptrdiff_t n = backend::rows(A);
            ptrdiff_t joined = 0;

#pragma omp parallel for reduction(+:joined)
            for(ptrdiff_t i = 0; i < n; ++i) {
                if (pos[i] >= 0 || id[i] < 0) continue;

                ptrdiff_t segment = -1;
                float largest = 0;

                for(ptrdiff_t j = A.ptr[i], e = A.ptr[i+1]; j < e; ++j) {
                    const ptrdiff_t c = A.col[j];
                    if (c == i) continue;
                    if (pos[c] >= 0) {
                        const float v = static_cast<float>(math::norm(A.val[j]));
                        if (v > largest) {
                            largest = v;
                            segment = id[c];
                        }
                    } else if (strong[j]) {
                        segment = -1;
                        break;
                    }
                }

                if (segment >= 0) {
                    id[i] = segment;
                    ++joined;
                }
            }

            if (!joined) return count;

            // Some of the aggregates are empty now.
            std::vector<ptrdiff_t> number(count - segments, 0);
            for(ptrdiff_t i = 0; i < n; ++i)
                if (id[i] >= segments) number[id[i] - segments] = 1;
            count = segments;
            for(ptrdiff_t &k : number) k = k ? count++ : -1;

#pragma omp parallel for
            for(ptrdiff_t i = 0; i < n; ++i)
                if (id[i] >= segments) id[i] = number[id[i] - segments];

            return count;
        }

        static bool all_of(const std::vector<char> &v) {
            for(char c : v) if (!c) return false;
            return true;
        }

        // Splits the lines into segments, returns the number of those.
        ptrdiff_t split(const detail::matrix_lines &lines,
                std::vector<weights> &w, std::vector<char> &in_line) const
        {
            const ptrdiff_t m = lines.count();
            std::vector<ptrdiff_t> first(m + 1, 0);

#pragma omp parallel for schedule(static)
            for(ptrdiff_t l = 0; l < m; ++l)
                first[l + 1] = split_line(lines, l, w, in_line);

            for(ptrdiff_t l = 0; l < m; ++l) first[l + 1] += first[l];

#pragma omp parallel for schedule(static)
            for(ptrdiff_t l = 0; l < m; ++l)
                for(ptrdiff_t i = lines.ptr[l]; i < lines.ptr[l+1]; ++i)
                    for(int k = 0; k < 2; ++k)
                        if (w[i].col[k] >= 0) w[i].col[k] += first[l];

            return first[m];
        }

        // Linear interpolation between the variables p and q of a line. The
        // variables starting with m belong to the aggregate cq, and the rest
        // belong to cp. The link is used in place of the unknown one, when either
        // p or q is outside of the line.
        static void interpolate(const detail::matrix_lines &lines, std::vector<weights> &w,
                ptrdiff_t p, ptrdiff_t q, float link, ptrdiff_t m, ptrdiff_t cp, ptrdiff_t cq)
        {
            auto resistance = [&](ptrdiff_t i) {
                const bool out = (i == p && cp < -1) || (i + 1 == q && cq < -1);
                return 1.0 / (out ? link : lines.link[i]);
            };

            double total = 0, r = 0;
            for(ptrdiff_t i = p; i < q; ++i) total += resistance(i);

            for(ptrdiff_t i = p + 1; i < q; ++i) {
                r += resistance(i - 1);
                const float f = static_cast<float>(r / total);
                const bool  second = i >= m;
                w[i].col[0] = second ? cq : cp;
                w[i].col[1] = second ? cp : cq;
                w[i].val[0] = second ? f : 1 - f;
                w[i].val[1] = second ? 1 - f : f;
            }
        }

        ptrdiff_t split_line(const detail::matrix_lines &lines, ptrdiff_t l,
                std::vector<weights> &w, std::vector<char> &in_line) const
        {
            const ptrdiff_t end = lines.ptr[l+1];

            ptrdiff_t count = 0;

            // The center and the number of the previous segment.
            ptrdiff_t center = -1;

            for(ptrdiff_t a = lines.ptr[l], b; a < end; a = b) {
                double R = 0, C = lines.side[a];

                for(b = a + 1; b < end; ++b) {
                    const double r = R + 1.0 / lines.link[b-1];
                    const double c = C + lines.side[b];
                    if (r * c > line_prm.ratio) break;
                    R = r;
                    C = c;
                }

                if (b == a + 1) {
                    // Too weak for a segment.
                    w[a].col[0] = w[a].col[1] = -1;
                    center = -1;
                    continue;
                }

                const ptrdiff_t c = (a + b - 1) / 2;

                for(ptrdiff_t i = a; i < b; ++i) {
                    w[i].col[0] = count;
                    w[i].col[1] = -1;
                    w[i].val[0] = 1;
                    in_line[lines.idx[i]] = 1;
                }

                // Interpolation between the centers.
                if (center >= 0)
                    interpolate(lines, w, center, c, 0, a, count - 1, count);

                // There is a jump at the end of the line. The value changes over
                // the segment, and not over the last connection.
                const ptrdiff_t *outer = &lines.outer[2 * l];
                const float     *olink = &lines.outer_link[2 * l];

                if (a == lines.ptr[l] && outer[0] >= 0)
                    interpolate(lines, w, a - 1, c, olink[0], a, -2 - outer[0], count);
                if (b == end && outer[1] >= 0)
                    interpolate(lines, w, c, b, olink[1], b, count, -2 - outer[1]);

                center = c;
                ++count;
            }

            return count;
        }
};

} // namespace coarsening
} // namespace amgcl

#endif
