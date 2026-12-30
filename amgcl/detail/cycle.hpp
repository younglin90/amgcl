#ifndef AMGCL_DETAIL_CYCLE_HPP
#define AMGCL_DETAIL_CYCLE_HPP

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
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
THE SOFTWARE.
*/

/**
 * \file   amgcl/detail/cycle.hpp
 * \brief  Kinds of the multigrid cycle shared by amgcl::amg and mpi::amg.
 */

#include <cctype>
#include <complex>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include <amgcl/backend/interface.hpp>
#include <amgcl/backend/fused.hpp>
#include <amgcl/solver/detail/inner_products.hpp>
#include <amgcl/util.hpp>
#include <amgcl/value_type/interface.hpp>

namespace amgcl {

/// Kinds of the multigrid cycle.
namespace cycle_kind {

enum type {
    standard,   ///< Each level visit is repeated params::ncycle times.
    kappa,      ///< The coarse problem is solved twice on some of the levels.
    krylov      ///< Same as kappa, with Krylov acceleration of the two solves.
};

inline std::ostream& operator<<(std::ostream &os, type c) {
    switch (c) {
        case standard:
            return os << "standard";
        case kappa:
            return os << "kappa";
        case krylov:
            return os << "krylov";
        default:
            return os << "???";
    }
}

inline std::istream& operator>>(std::istream &in, type &c) {
    std::string val;
    in >> val;

    if (val == "standard")
        c = standard;
    else if (val == "kappa")
        c = kappa;
    else if (val == "krylov")
        c = krylov;
    else
        throw std::invalid_argument("Invalid cycle type. Valid choices are: "
                "standard, kappa, krylov.");

    return in;
}

} // namespace cycle_kind

/// Number of relaxation sweeps on each of the levels.
/**
 * The value `i` is used on the level `i` (zero is the finest one), and the last
 * value is used on the rest of the levels. So a single number means the same
 * number of sweeps everywhere, and {1, 2} means a single sweep on the finest
 * level and two sweeps on the coarser ones. The text form is a list of numbers
 * separated with commas: npre=1,2.
 */
class level_sweeps {
    public:
        level_sweeps(unsigned n = 1) : n(1, n) {}

        level_sweeps(std::initializer_list<unsigned> list) : n(list) {
            precondition(!n.empty(), "The number of sweeps is not set");
        }

        /// The number of sweeps on the given level.
        unsigned operator[](size_t level) const {
            return level < n.size() ? n[level] : n.back();
        }

        bool operator==(const level_sweeps &other) const { return n == other.n; }
        bool operator!=(const level_sweeps &other) const { return n != other.n; }

        friend std::ostream& operator<<(std::ostream &os, const level_sweeps &s) {
            for(size_t i = 0; i < s.n.size(); ++i) os << (i ? "," : "") << s.n[i];
            return os;
        }

        friend std::istream& operator>>(std::istream &in, level_sweeps &s) {
            std::vector<unsigned> n;
            do {
                // Negative numbers are silently converted by the stream.
                unsigned v;
                if (!std::isdigit((in >> std::ws).peek()) || !(in >> v)) {
                    in.setstate(std::ios::failbit);
                    return in;
                }
                n.push_back(v);
            } while(!in.eof() && in.peek() == ',' && in.get());
            s.n.swap(n);
            return in;
        }

    private:
        std::vector<unsigned> n;
};

/// Parameters of the multigrid cycle.
struct cycle_params {
    typedef cycle_params params;

    /// The kind of the cycle.
    /**
     * With cycle_kind::standard the shape of the cycle is defined by the ncycle
     * parameter of the AMG, and the rest of the parameters have no effect. The
     * other kinds need ncycle = 1.
     */
    cycle_kind::type type;

    /// Defines how often the coarse levels are visited.
    /**
     * The coarse problem is solved with a cycle that has the same value of
     * kappa. If kappa > 1, that is followed by another one with the value of
     * kappa - 1. So 1 stands for the V-cycle, 2 for the F-cycle, and values that
     * are not less than the number of levels for the W-cycle.
     *
     * Zero stands for the W-cycle with limited cost: the second solve is skipped
     * on the levels where the work per cycle would exceed the work on the finest
     * level multiplied by 2 * 0.75^i, where i is the number of the level. So the
     * slow coarsening does not make the cycle too expensive.
     *
     * O. Avnat, I. Yavneh, On the recursive structure of multigrid cycles,
     * SIAM J. Sci. Comput. (2022).
     */
    unsigned kappa;

    /// Skip the second solve when the first one is accurate enough.
    /**
     * This is the relative residual of the coarse problem. Only used with
     * cycle_kind::krylov.
     */
    double tol;

    /// Use the Galerkin projection instead of the residual minimization.
    /**
     * The projection is the same as in the conjugate gradients method, but is
     * usually better for the nonsymmetric problems as well. Only used with
     * cycle_kind::krylov.
     */
    bool galerkin;

    // Optional calibration probe. Only observes the actual branch taken.
    struct correction_probe {
        double tolerance;
        bool equivalent = true;
        explicit correction_probe(double t) : tolerance(t) {}
    };
    std::shared_ptr<correction_probe> probe;

    cycle_params()
        : type(cycle_kind::standard), kappa(0), tol(0.25), galerkin(true) {}

#ifndef AMGCL_NO_BOOST
    cycle_params(const boost::property_tree::ptree &p)
        : AMGCL_PARAMS_IMPORT_VALUE(p, type),
          AMGCL_PARAMS_IMPORT_VALUE(p, kappa),
          AMGCL_PARAMS_IMPORT_VALUE(p, tol),
          AMGCL_PARAMS_IMPORT_VALUE(p, galerkin)
    {
        check_params(p, {"type", "kappa", "tol", "galerkin"});
    }

    void get(boost::property_tree::ptree &p, const std::string &path) const {
        AMGCL_PARAMS_EXPORT_VALUE(p, path, type);
        AMGCL_PARAMS_EXPORT_VALUE(p, path, kappa);
        AMGCL_PARAMS_EXPORT_VALUE(p, path, tol);
        AMGCL_PARAMS_EXPORT_VALUE(p, path, galerkin);
    }
#endif

    /// The value of kappa for the finest level.
    unsigned start() const {
        if (type == cycle_kind::standard) return 1;
        return kappa ? kappa : std::numeric_limits<unsigned>::max();
    }
};

namespace detail {

/// Data required for the second solve on a coarse level.
template <class Vector>
struct cycle_workspace {
    /// Whether the second solve is allowed.
    bool enabled;

    /// Vectors used by the Krylov acceleration.
    std::shared_ptr<Vector> c, v, w;

    cycle_workspace() : enabled(false) {}

    template <class Backend>
    void init(size_t n, const typename Backend::params &bprm) {
        c = Backend::create_vector(n, bprm);
        v = Backend::create_vector(n, bprm);
        w = Backend::create_vector(n, bprm);
    }

    size_t bytes() const {
        return c ? backend::bytes(*c) + backend::bytes(*v) + backend::bytes(*w) : 0;
    }
};

template <class T>
T real_part(const T &v) { return v; }

template <class T>
T real_part(const std::complex<T> &v) { return v.real(); }

/// Selects the levels where the coarse problem is solved twice.
/** The number of unknowns on a level is provided by size(level). */
template <class Backend, class Levels, class Size>
void init_cycle(const cycle_params &prm, Levels &levels,
        const typename Backend::params &bprm, const Size &size)
{
    if (prm.type == cycle_kind::standard || prm.kappa == 1 || levels.empty()) return;

    double limit  = 2 * static_cast<double>(levels.front().nonzeros());
    double visits = 1;

    for(auto &lvl : levels) {
        if (&lvl == &levels.front()) continue;

        limit *= 0.75;

        // The direct solver does not need the second step.
        lvl.twice.enabled = !lvl.solve &&
            (prm.kappa || 2 * visits * static_cast<double>(lvl.nonzeros()) <= limit);

        if (!lvl.twice.enabled) continue;

        visits *= 2;
        if (prm.type == cycle_kind::krylov)
            lvl.twice.template init<Backend>(size(lvl), bprm);
    }
}

/// Two steps of a flexible Krylov method for A x = r with zero initial guess.
/**
 * The search directions are provided by solve(r, x, step). The approximate
 * solution either minimizes the residual (as GCR does), or makes it orthogonal
 * to the search directions (as CG does). The second step is not made when the
 * residual norm is reduced by prm.tol after the first one. There is one global
 * reduction per step. The right-hand side r is overwritten.
 *
 * Y. Notay, P. Vassilevski, Recursive Krylov-based multigrid cycles, Numer.
 * Linear Algebra Appl. 15 (2008), 473-487.
 */
template <class Matrix, class Vector, class InnerProduct, class Solve>
typename std::enable_if<
    math::static_cols<typename backend::value_type<Vector>::type>::value == 1>::type
krylov_correction(
        const cycle_params &prm, const Matrix &A, Vector &r, Vector &x,
        const cycle_workspace<Vector> &work,
        const InnerProduct &inner_product, const Solve &solve
        )
{
    namespace fused = backend::fused;

    typedef typename backend::value_type<Vector>::type rhs_type;
    typedef typename math::scalar_of<rhs_type>::type scalar_type;
    typedef typename math::inner_product_impl<rhs_type>::return_type coef_type;

    static const coef_type one  = math::identity<coef_type>();
    static const coef_type zero = math::zero<coef_type>();

    Vector &c = *work.c;
    Vector &v = *work.v;
    Vector &w = *work.w;

    // The residual should be orthogonal to t1 and t2.
    const Vector &t1 = prm.galerkin ? x : v;
    const Vector &t2 = prm.galerkin ? c : w;

    solve(r, x, 0);

    // (v, t1), (r, t1), (r, r), (v, v), (r, v)
    coef_type d[5];
    if (prm.galerkin) {
        solver::detail::fuse<coef_type>(inner_product,
                fused::spmv(one, A, x, zero, v),
                fused::dot(d[0], v, t1),
                fused::dot(d[1], r, t1),
                fused::dot(d[2], r, r),
                fused::dot(d[3], v, v),
                fused::dot(d[4], r, v)
                );
    } else {
        solver::detail::fuse<coef_type>(inner_product,
                fused::spmv(one, A, x, zero, v),
                fused::dot(d[0], v, t1),
                fused::dot(d[1], r, t1),
                fused::dot(d[2], r, r)
                );
        d[3] = d[0];
        d[4] = d[1];
    }

    const coef_type rho = d[0];

    // Keep x as is if it is not possible to improve it.
    if (math::is_zero(rho)) return;

    coef_type a = d[1] / rho;

    // Squared norm of the residual r - a * v.
    const scalar_type norm_r = math::norm(d[2]);
    const scalar_type norm_s = norm_r
        + math::norm(a) * math::norm(a) * math::norm(d[3])
        - 2 * real_part(a * math::adjoint(d[4]));

    const bool stop = norm_s <= prm.tol * prm.tol * norm_r;
    if (prm.probe && prm.probe->equivalent) {
        const double alt = prm.probe->tolerance;
        prm.probe->equivalent = stop == (norm_s <= alt * alt * norm_r);
    }
    if (stop) {
        backend::axpby(zero, x, a, x);
        return;
    }

    backend::axpby(-a, v, one, r);

    solve(r, c, 1);

    // (w, t2), (r, t2), (w, t1), (v, t2)
    if (prm.galerkin) {
        solver::detail::fuse<coef_type>(inner_product,
                fused::spmv(one, A, c, zero, w),
                fused::dot(d[0], w, t2),
                fused::dot(d[1], r, t2),
                fused::dot(d[2], w, t1),
                fused::dot(d[3], v, t2)
                );
    } else {
        solver::detail::fuse<coef_type>(inner_product,
                fused::spmv(one, A, c, zero, w),
                fused::dot(d[0], w, t2),
                fused::dot(d[1], r, t2),
                fused::dot(d[2], w, t1)
                );
        d[3] = math::adjoint(d[2]);
    }

    const coef_type s = d[0] - d[2] * d[3] / rho;
    coef_type b = zero;

    // The directions are not linearly dependent.
    if (math::norm(s) > 16 * std::numeric_limits<scalar_type>::epsilon() * math::norm(d[0])) {
        b  = d[1] / s;
        a -= b * d[2] / rho;
    }

    backend::axpby(b, c, a, x);
}

/// The coefficients differ between the right-hand sides, see builtin_multi.
template <class Matrix, class Vector, class InnerProduct, class Solve>
typename std::enable_if<
    (math::static_cols<typename backend::value_type<Vector>::type>::value > 1)>::type
krylov_correction(
        const cycle_params&, const Matrix&, Vector&, Vector&,
        const cycle_workspace<Vector>&, const InnerProduct&, const Solve&
        )
{
    throw std::logic_error("cycle.type=krylov does not support several right-hand sides");
}

} // namespace detail
} // namespace amgcl

#endif
