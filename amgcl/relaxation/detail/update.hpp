#ifndef AMGCL_RELAXATION_DETAIL_UPDATE_HPP
#define AMGCL_RELAXATION_DETAIL_UPDATE_HPP

/**
 * \file   amgcl/relaxation/detail/update.hpp
 * \brief  Updates a relaxation in place when the hierarchy is rebuilt.
 *
 * A relaxation may provide bool update(A, bprm), which prepares it for the new
 * matrix, or returns false when it has to be created from scratch.
 */

namespace amgcl {
namespace relaxation {
namespace detail {

template <class Relaxation, class Matrix, class BackendParams>
auto update(Relaxation &relax, const Matrix &A, const BackendParams &bprm, int)
    -> decltype(static_cast<bool>(relax.update(A, bprm)))
{
    return relax.update(A, bprm);
}

template <class Relaxation, class Matrix, class BackendParams>
bool update(Relaxation&, const Matrix&, const BackendParams&, long) { return false; }

/// Returns false if the relaxation should be created from scratch.
template <class Relaxation, class Matrix, class BackendParams>
bool update(Relaxation &relax, const Matrix &A, const BackendParams &bprm) {
    return update(relax, A, bprm, 0);
}

} // namespace detail
} // namespace relaxation
} // namespace amgcl

#endif
