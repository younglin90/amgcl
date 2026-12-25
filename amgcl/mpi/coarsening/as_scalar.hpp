#ifndef AMGCL_MPI_COARSENING_AS_SCALAR_HPP
#define AMGCL_MPI_COARSENING_AS_SCALAR_HPP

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
 * \file   amgcl/mpi/coarsening/as_scalar.hpp
 * \brief  Scalar coarsening for distributed block-valued matrices.
 */

#include <algorithm>
#include <memory>
#include <tuple>
#include <type_traits>

#include <amgcl/adapter/block_matrix.hpp>
#include <amgcl/backend/builtin.hpp>
#include <amgcl/value_type/interface.hpp>
#include <amgcl/coarsening/detail/galerkin.hpp>
#include <amgcl/mpi/util.hpp>
#include <amgcl/mpi/distributed_matrix.hpp>
#include <amgcl/mpi/coarsening/detail/galerkin.hpp>

namespace amgcl {
namespace mpi {
namespace coarsening {

/// Applies a scalar coarsening to a distributed block-valued matrix.
/**
 * Takes a block matrix as input, converts it to the scalar format, applies the
 * base coarsening, and converts the results back to the block format. This
 * allows to use the near null-space vectors with the block-valued backends.
 */
template <template <class> class Coarsening>
struct as_scalar {
    template <class Backend>
    struct type {
        typedef typename Backend::value_type              Block;
        typedef typename math::element_of<Block>::type    Scalar;
        typedef backend::builtin<Scalar>                  BaseBackend;
        typedef Coarsening<BaseBackend>                   Base;
        typedef distributed_matrix<Backend>               matrix;
        typedef typename Base::params                     params;

        static const int block_rows = math::static_rows<Block>::value;

        static_assert(block_rows > 1, "The matrix is already scalar");
        static_assert(block_rows == math::static_cols<Block>::value, "The blocks should be square");

        Base base;

        type(const params &prm = params()) : base(prm) {}

        std::tuple< std::shared_ptr<matrix>, std::shared_ptr<matrix> >
        transfer_operators(const matrix &B) {
            distributed_matrix<BaseBackend> A(B.comm(),
                    adapter::unblock_matrix(*B.local()),
                    adapter::unblock_matrix(*B.remote())
                    );

            auto T = base.transfer_operators(A);

            B.comm().check(std::get<0>(T)->loc_cols() % block_rows == 0,
                    "Number of the coarse unknowns is not divisible by the block size");

            return std::make_tuple(to_block(*std::get<0>(T)), to_block(*std::get<1>(T)));
        }

        std::shared_ptr<matrix>
        coarse_operator(const matrix &A, const matrix &P, const matrix &R) const {
            return amgcl::coarsening::detail::galerkin(A, P, R);
        }

        /// Same as above, but reuses the sparsity patterns saved in the workspace.
        std::shared_ptr<matrix>
        coarse_operator(const matrix &A, const matrix &P, const matrix &R,
                detail::galerkin_workspace<Backend> &w) const
        {
            return w(A, P, R);
        }

        /// Block size of the base coarsening in terms of the block matrix rows.
        friend unsigned block_size(const type &c) {
            return std::max<unsigned>(1, block_size(c.base) / block_rows);
        }

        friend amgcl::coarsening::nullspace_params* near_nullspace(type &c) {
            return near_nullspace(c.base);
        }

        private:
            static std::shared_ptr<matrix> to_block(distributed_matrix<BaseBackend> &A) {
                typedef backend::crs<Block> build_matrix;

                sort_rows(A);
                // Not used by the remote part, but should be divisible by the block size.
                A.remote()->ncols = 0;

                return std::make_shared<matrix>(A.comm(),
                        std::make_shared<build_matrix>(adapter::block_matrix<Block>(*A.local())),
                        std::make_shared<build_matrix>(adapter::block_matrix<Block>(*A.remote()))
                        );
            }
    };
};

} // namespace coarsening
} // namespace mpi
} // namespace amgcl

#endif
