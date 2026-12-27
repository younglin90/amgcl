#ifndef AMGCL_RELAXATION_FC_JACOBI_HPP
#define AMGCL_RELAXATION_FC_JACOBI_HPP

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
 * \file   amgcl/relaxation/fc_jacobi.hpp
 * \brief  Jacobi relaxation over the fine, and then over the coarse points.
 */

#include <memory>
#include <type_traits>
#include <vector>

#include <amgcl/backend/builtin.hpp>
#include <amgcl/backend/interface.hpp>
#include <amgcl/value_type/interface.hpp>
#include <amgcl/util.hpp>

namespace amgcl {
namespace relaxation {

/// F-F-C Jacobi relaxation.
/**
 * Companion of the reduction-based coarsening (amgcl::coarsening::lair). The
 * coarse correction is accurate at the coarse points (C) there, and the sweeps
 * over the fine points (F) that follow it spread the accuracy to the rest of
 * the unknowns. The method is intended for the post-relaxation, and is usually
 * combined with zero pre-relaxations:
 *
 * \code
 * prm.precond.npre = 0;
 * prm.precond.npost = 1;
 * \endcode
 *
 * The post-relaxation makes f_sweeps Jacobi sweeps over the F-points followed
 * by c_sweeps ones over the C-points. The pre-relaxation does the same in the
 * reverse order.
 *
 * The coarsening should provide the C/F splitting. The levels that are not
 * coarsened, and a standalone preconditioner, use f_sweeps sweeps of the usual
 * Jacobi relaxation.
 *
 * The rows of the C- and F-points are processed separately with the builtin
 * backend. With the rest of the backends each sweep computes the complete
 * residual.
 *
 * \param Backend Backend for temporary structures allocation.
 * \ingroup relaxation
 * \sa T. A. Manteuffel, J. Ruge, B. S. Southworth. Nonsymmetric algebraic
 * multigrid based on local approximate ideal restriction (lAIR). SIAM J. Sci.
 * Comput. 40 (2018), A4105-A4130.
 */
template <class Backend>
struct fc_jacobi {
    typedef typename Backend::value_type               value_type;
    typedef typename Backend::matrix_diagonal          matrix_diagonal;
    typedef typename math::scalar_of<value_type>::type scalar_type;

    /// Relaxation parameters.
    struct params {
        /// Number of sweeps over the F-points.
        unsigned f_sweeps;

        /// Number of sweeps over the C-points.
        unsigned c_sweeps;

        /// Damping factor.
        scalar_type damping;

        params() : f_sweeps(2), c_sweeps(1), damping(1) {}

#ifndef AMGCL_NO_BOOST
        params(const boost::property_tree::ptree &p)
            : AMGCL_PARAMS_IMPORT_VALUE(p, f_sweeps),
              AMGCL_PARAMS_IMPORT_VALUE(p, c_sweeps),
              AMGCL_PARAMS_IMPORT_VALUE(p, damping)
        {
            check_params(p, {"f_sweeps", "c_sweeps", "damping"});
        }

        void get(boost::property_tree::ptree &p, const std::string &path) const {
            AMGCL_PARAMS_EXPORT_VALUE(p, path, f_sweeps);
            AMGCL_PARAMS_EXPORT_VALUE(p, path, c_sweeps);
            AMGCL_PARAMS_EXPORT_VALUE(p, path, damping);
        }
#endif
    } prm;

    /// \copydoc amgcl::relaxation::damped_jacobi::damped_jacobi
    template <class Matrix>
    fc_jacobi(
            const Matrix &A,
            const params &prm,
            const typename Backend::params &bprm
            )
        : prm(prm), host_dia(backend::diagonal(A, true)), dia(Backend::copy_vector(host_dia, bprm))
    { }

    /// Sets the C/F splitting.
    /** Called by the AMG hierarchy as soon as the coarsening is done. */
    void set_splitting(const std::vector<char> *cf, const typename Backend::params &bprm) {
        precondition(cf, "The fc_jacobi relaxation needs a coarsening that "
                "provides the C/F splitting (lair)");

        const ptrdiff_t n = cf->size();
        auto s = std::make_shared<points>();
        for(ptrdiff_t i = 0; i < n; ++i)
            ((*cf)[i] == 'C' ? s->C : s->F).push_back(i);

        init(s, bprm);
    }

    /// Takes the C/F splitting from another instance.
    void copy_splitting(const fc_jacobi &other, const typename Backend::params &bprm) {
        if (other.split) init(other.split, bprm);
    }

    /// \copydoc amgcl::relaxation::damped_jacobi::apply_pre
    template <class Matrix, class VectorRHS, class VectorX, class VectorTMP>
    void apply_pre(
            const Matrix &A, const VectorRHS &rhs, VectorX &x, VectorTMP &tmp
            ) const
    {
        if (!split) return jacobi(A, rhs, x, tmp);
        for(unsigned i = 0; i < prm.c_sweeps; ++i) sweep(false, A, rhs, x, tmp, by_rows());
        for(unsigned i = 0; i < prm.f_sweeps; ++i) sweep(true,  A, rhs, x, tmp, by_rows());
    }

    /// \copydoc amgcl::relaxation::damped_jacobi::apply_post
    template <class Matrix, class VectorRHS, class VectorX, class VectorTMP>
    void apply_post(
            const Matrix &A, const VectorRHS &rhs, VectorX &x, VectorTMP &tmp
            ) const
    {
        if (!split) return jacobi(A, rhs, x, tmp);
        for(unsigned i = 0; i < prm.f_sweeps; ++i) sweep(true,  A, rhs, x, tmp, by_rows());
        for(unsigned i = 0; i < prm.c_sweeps; ++i) sweep(false, A, rhs, x, tmp, by_rows());
    }

    template <class Matrix, class VectorRHS, class VectorX>
    void apply(const Matrix&, const VectorRHS &rhs, VectorX &x) const
    {
        backend::vmul(math::identity<scalar_type>(), *dia, rhs, math::zero<scalar_type>(), x);
    }

    size_t bytes() const {
        size_t b = backend::bytes(*dia);
        if (split) b += (split->F.size() + split->C.size()) * sizeof(ptrdiff_t);
        if (dia_f) b += backend::bytes(*dia_f);
        if (dia_c) b += backend::bytes(*dia_c);
        return b;
    }

    private:
        typedef backend::numa_vector<value_type> host_vector;

        // The rows of the matrix are accessible, and it has the same value
        // type as the diagonal.
        typedef std::is_same<
            typename Backend::matrix,
            typename backend::builtin<
                value_type, typename Backend::col_type, typename Backend::ptr_type
                >::matrix
            > by_rows;

        struct points { std::vector<ptrdiff_t> F, C; };

        std::shared_ptr<const points>    split;
        std::shared_ptr<host_vector>     host_dia;      // Until the splitting is known.
        std::shared_ptr<matrix_diagonal> dia;
        std::shared_ptr<matrix_diagonal> dia_f, dia_c;  // Zero at the points of the other kind.

        void init(std::shared_ptr<const points> s, const typename Backend::params &bprm) {
            split = s;
            create_masks(bprm, by_rows());
            host_dia.reset();
        }

        void create_masks(const typename Backend::params&, std::true_type) {}

        void create_masks(const typename Backend::params &bprm, std::false_type) {
            precondition(host_dia, "fc_jacobi: the C/F splitting is already set");
            dia_f = masked(split->F, bprm);
            dia_c = masked(split->C, bprm);
        }

        std::shared_ptr<matrix_diagonal> masked(
                const std::vector<ptrdiff_t> &idx, const typename Backend::params &bprm) const
        {
            const ptrdiff_t n = host_dia->size(), m = idx.size();
            auto d = std::make_shared<host_vector>(n, false);

#pragma omp parallel for
            for(ptrdiff_t i = 0; i < n; ++i) (*d)[i] = math::zero<value_type>();

#pragma omp parallel for
            for(ptrdiff_t k = 0; k < m; ++k) (*d)[idx[k]] = (*host_dia)[idx[k]];

            return Backend::copy_vector(d, bprm);
        }

        template <class Matrix, class VectorRHS, class VectorX, class VectorTMP>
        void jacobi(const Matrix &A, const VectorRHS &rhs, VectorX &x, VectorTMP &tmp) const {
            for(unsigned i = 0; i < prm.f_sweeps; ++i) {
                backend::residual(rhs, A, x, tmp);
                backend::vmul(prm.damping, *dia, tmp, math::identity<scalar_type>(), x);
            }
        }

        // Generic version.
        template <class Matrix, class VectorRHS, class VectorX, class VectorTMP>
        void sweep(bool fine, const Matrix &A, const VectorRHS &rhs, VectorX &x, VectorTMP &tmp,
                std::false_type) const
        {
            backend::residual(rhs, A, x, tmp);
            backend::vmul(prm.damping, fine ? *dia_f : *dia_c, tmp, math::identity<scalar_type>(), x);
        }

        // Only visits the rows that are updated.
        template <class Matrix, class VectorRHS, class VectorX, class VectorTMP>
        void sweep(bool fine, const Matrix &A, const VectorRHS &rhs, VectorX &x, VectorTMP &tmp,
                std::true_type) const
        {
            typedef std::integral_constant<bool,
                    same_rows<VectorRHS>::value && same_rows<VectorX>::value && same_rows<VectorTMP>::value
                    > same;
            const std::vector<ptrdiff_t> &idx = fine ? split->F : split->C;
            reinterpret_sweep(idx, A, rhs, x, tmp, same());
        }

        template <class Vector>
        struct same_rows : std::integral_constant<bool,
            math::static_rows<typename backend::value_type<Vector>::type>::value ==
            math::static_rows<value_type>::value
            > {};

        template <class Matrix, class VectorRHS, class VectorX, class VectorTMP>
        void reinterpret_sweep(const std::vector<ptrdiff_t> &idx,
                const Matrix &A, const VectorRHS &rhs, VectorX &x, VectorTMP &tmp, std::true_type) const
        {
            sweep_rows(idx, A, rhs, x, tmp);
        }

        // Mixed scalar and block values.
        template <class Matrix, class VectorRHS, class VectorX, class VectorTMP>
        void reinterpret_sweep(const std::vector<ptrdiff_t> &idx,
                const Matrix &A, const VectorRHS &rhs, VectorX &x, VectorTMP &tmp, std::false_type) const
        {
            auto F = backend::reinterpret_as_rhs<value_type>(rhs);
            auto X = backend::reinterpret_as_rhs<value_type>(x);
            auto T = backend::reinterpret_as_rhs<value_type>(tmp);
            sweep_rows(idx, A, F, X, T);
        }

        template <class Matrix, class VectorRHS, class VectorX, class VectorTMP>
        void sweep_rows(const std::vector<ptrdiff_t> &idx,
                const Matrix &A, const VectorRHS &rhs, VectorX &x, VectorTMP &tmp) const
        {
            typedef typename backend::value_type<VectorTMP>::type V;

            const scalar_type one = math::identity<scalar_type>();
            const ptrdiff_t m = idx.size();
            const matrix_diagonal &d = *dia;

#pragma omp parallel
            {
#pragma omp for
                for(ptrdiff_t k = 0; k < m; ++k) {
                    const ptrdiff_t i = idx[k];
                    V sum = math::zero<V>();
                    for(ptrdiff_t j = A.ptr[i], e = A.ptr[i+1]; j < e; ++j)
                        sum += A.val[j] * x[A.col[j]];
                    tmp[k] = rhs[i] - sum;
                }

#pragma omp for
                for(ptrdiff_t k = 0; k < m; ++k) {
                    const ptrdiff_t i = idx[k];
                    x[i] = prm.damping * d[i] * tmp[k] + one * x[i];
                }
            }
        }
};

} // namespace relaxation
} // namespace amgcl

#endif
