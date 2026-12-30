#ifndef AMGCL_BACKEND_INTERFACE_HPP
#define AMGCL_BACKEND_INTERFACE_HPP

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
 * \file   amgcl/backend/interface.hpp
 * \author Denis Demidov <dennis.demidov@gmail.com>
 * \brief  Backend interface required for AMG.
 */

#include <memory>
#include <cmath>

#include <type_traits>

#include <amgcl/value_type/interface.hpp>
#include <amgcl/util.hpp>

namespace amgcl {

/// Provided backends.
namespace backend {

/**
 * \defgroup backends Provided backends
 * \brief Backends implemented in AMGCL.
 *
 * A backend in AMGCL is a class that defines matrix and vector types together
 * with several operations on them, such as creation, matrix-vector products,
 * vector sums, inner products etc.  The AMG hierarchy is moved to the
 * specified backend upon construction. The solution phase then uses types and
 * operations defined in the backend. This enables transparent acceleration of
 * the solution phase with OpenMP, OpenCL, CUDA, or any other technologies.
 */

/**
 * \defgroup backend_interface Backend interface
 * \brief Backend interface specification.
 *
 * One has to specify these templates in order to define a new backend.
 */

/** \addtogroup backend_interface
 * @{
 */

/// Metafunction that checks if two backends are compatible.
/**
 * That is, a solver in SBackend may be used together with a preconditioner in PBackend.
 */
template <class SBackend, class PBackend>
struct backends_compatible : std::is_same<SBackend, PBackend> {};

/// Metafunction that returns value type of a matrix or a vector type.
template <class T, class Enable = void>
struct value_type {
    typedef typename T::value_type type;
};

/// Metafunction that returns the type of an element of a vector.
/**
 * This is what the matrices of the backend are multiplied by. Depends on the
 * type of the matrix elements, unless the backend is specialized for several
 * right-hand sides.
 */
template <class Backend, class Enable = void>
struct rhs_of {
    typedef typename math::rhs_of<typename Backend::value_type>::type type;
};

/// Metafunction that returns column type of a matrix.
template <class T, class Enable = void>
struct col_type {
    typedef typename T::col_type type;
};

/// Metafunction that returns pointer type of a matrix.
template <class T, class Enable = void>
struct ptr_type {
    typedef typename T::ptr_type type;
};

/// Implementation for function returning the number of rows in a matrix.
/** \note Used in rows() */
template <class Matrix, class Enable = void>
struct rows_impl {
    static size_t get(const Matrix &A) {
        return A.rows();
    }
};

/// Implementation for function returning the number of columns in a matrix.
/** \note Used in cols() */
template <class Matrix, class Enable = void>
struct cols_impl {
    static size_t get(const Matrix &A) {
        return A.cols();
    }
};

/// Implementation for function returning number of bytes allocated for a matrix/vector.
/** \note Used in bytes() */
template <class T, class Enable = void>
struct bytes_impl {

    // Use bytes() method when available.
    template <class U>
    static auto get_impl(const U &t, int) -> decltype(t.bytes()) {
        return t.bytes();
    }

    // Fallback to zero.
    template <class U>
    static size_t get_impl(const U&, ...) {
        return 0;
    }

    static size_t get(const T &t) {
        return get_impl(t, 0);
    }
};

/// Implementation for the update of the values of a matrix in place.
/** \note Used in update_values() */
template <class Matrix, class Enable = void>
struct update_values_impl {
    template <class Source>
    static bool apply(Matrix&, const Source&) { return false; }
};

template <class Matrix, class Enable = void>
struct ptr_data_impl {
    typedef typename Matrix::PTR_DATA_NOT_IMPLEMENTED type;
};

template <class Matrix, class Enable = void>
struct col_data_impl {
    typedef typename Matrix::COL_DATA_NOT_IMPLEMENTED type;
};

template <class Matrix, class Enable = void>
struct val_data_impl {
    typedef typename Matrix::VAL_DATA_NOT_IMPLEMENTED type;
};

/// Implementation for function returning the number of nonzeros in a matrix.
/** \note Used in nonzeros() */
template <class Matrix, class Enable = void>
struct nonzeros_impl {
    static size_t get(const Matrix &A) {
        return A.nonzeros();
    }
};

/// Implementation for function returning the number of nonzeros in a matrix row.
/** \note Used in row_nonzeros() */
template <class Matrix, class Enable = void>
struct row_nonzeros_impl {
    typedef typename Matrix::ROW_NONZEROS_NOT_IMPLEMENTED type;
};

/// Metafunction returning the row iterator type for a matrix type.
/**
 * \note This only has to be implemented in the backend if support for serial
 * smoothers (Gauss-Seidel or ILU0) is required.
 */
template <class Matrix, class Enable = void>
struct row_iterator {
    typedef typename Matrix::row_iterator type;
};

/// Implementation for function returning row iterator for a matrix.
/**
 * \note This only has to be implemented in the backend if support for serial
 * smoothers (Gauss-Seidel or ILU0) is required.
 * \note Used in row_begin()
 */
template <class Matrix, class Enable = void>
struct row_begin_impl {
    static typename row_iterator<Matrix>::type
    get(const Matrix &A, size_t row) {
        return A.row_begin(row);
    }
};

/// Implementation for matrix-vector product.
/** \note Used in spmv() */
template <class Alpha, class Matrix, class Vector1, class Beta, class Vector2, class Enable = void>
struct spmv_impl {
    typedef typename Matrix::SPMV_NOT_IMPLEMENTED type;
};

/// Implementation for residual error compuatation.
/** \note Used in residual() */
template <class Matrix, class Vector1, class Vector2, class Vector3, class Enable = void>
struct residual_impl {
    typedef typename Matrix::RESIDUAL_NOT_IMPLEMENTED type;
};

/// Implementation for zeroing out a vector.
/** \note Used in clear() */
template <class Vector, class Enable = void>
struct clear_impl {
    typedef typename Vector::CLEAR_NOT_IMPLEMENTED type;
};

/// Implementation for vector copy.
/** \note Used in copy() */
template <class Vector1, class Vector2, class Enable = void>
struct copy_impl {
    typedef typename Vector1::COPY_NOT_IMPLEMENTED type;
};

/// Implementation for inner product.
/** \note Used in inner_product() */
template <class Vector1, class Vector2, class Enable = void>
struct inner_product_impl {
    typedef typename Vector1::INNER_PRODUCT_NOT_IMPLEMENTED type;
};

/// Implementation for linear combination of two vectors.
/** \note Used in axpby() */
template <class A, class Vector1, class B, class Vector2, class Enable = void>
struct axpby_impl {
    typedef typename Vector1::AXPBY_NOT_IMPLEMENTED type;
};

/// Implementation for linear combination of three vectors.
/** \note Used in axpbypcz() */
template <class A, class Vector1, class B, class Vector2, class C, class Vector3, class Enable = void>
struct axpbypcz_impl {
    typedef typename Vector1::AXPBYPCZ_NOT_IMPLEMENTED type;
};

/// Implementation for element-wize vector product.
/** \note Used in vmul() */
template <class Alpha, class Vector1, class Vector2, class Beta, class Vector3, class Enable = void>
struct vmul_impl {
    typedef typename Vector1::VMUL_NOT_IMPLEMENTED type;
};

/// Reinterpret the vector to be compatible with the matrix value type
template <class MatrixValue, class Vector, bool IsConst, class Enable = void>
struct reinterpret_as_rhs_impl {
    typedef typename MatrixValue::REINTERPRET_AS_RHS_NOT_IMPLEMENTED type;
};

/** @} */

/// Returns the number of rows in a matrix.
template <class Matrix>
size_t rows(const Matrix &matrix) {
    return rows_impl<Matrix>::get(matrix);
}

/// Returns the number of columns in a matrix.
template <class Matrix>
size_t cols(const Matrix &matrix) {
    return cols_impl<Matrix>::get(matrix);
}

/// Returns number of bytes allocated for the container (matrix / vector)
template <class T>
size_t bytes(const T &t) {
    return bytes_impl<T>::get(t);
}

template <class Matrix>
typename ptr_data_impl<Matrix>::type
ptr_data(const Matrix &matrix) {
    return ptr_data_impl<Matrix>::get(matrix);
}

template <class Matrix>
typename col_data_impl<Matrix>::type
col_data(const Matrix &matrix) {
    return col_data_impl<Matrix>::get(matrix);
}

template <class Matrix>
typename val_data_impl<Matrix>::type
val_data(const Matrix &matrix) {
    return val_data_impl<Matrix>::get(matrix);
}

/// Returns the number of nonzeros in a matrix.
template <class Matrix>
size_t nonzeros(const Matrix &matrix) {
    return nonzeros_impl<Matrix>::get(matrix);
}

/// Returns row iterator for a matrix.
template <class Matrix>
typename row_iterator<Matrix>::type
row_begin(const Matrix &matrix, size_t row) {
    return row_begin_impl<Matrix>::get(matrix, row);
}

/// Replaces the values of a backend matrix with those of the matrix B.
/**
 * Returns false when the backend is not able to do that, or when the sparsity
 * patterns differ. The values of A are not usable in the latter case.
 */
template <class Matrix, class Source>
bool update_values(Matrix &A, const Source &B) {
    return update_values_impl<Matrix>::apply(A, B);
}

/// Returns number of nonzeros in a matrix row.
template <class Matrix>
size_t row_nonzeros(const Matrix &A, size_t row) {
    return row_nonzeros_impl<Matrix>::get(A, row);
}

/// Performs matrix-vector product.
/**
 * \f[y = \alpha A x + \beta y.\f]
 */
template <class Alpha, class Matrix, class Vector1, class Beta, class Vector2>
void spmv(
        Alpha alpha,
        const Matrix &A,
        const Vector1 &x,
        Beta beta,
        Vector2 &y)
{
    AMGCL_TIC("spmv");
    spmv_impl<Alpha, Matrix, Vector1, Beta, Vector2>::apply(alpha, A, x, beta, y);
    AMGCL_TOC("spmv");
}

/// Computes residual error.
/**
 * \f[r = rhs - Ax.\f]
 */
template <class Matrix, class Vector1, class Vector2, class Vector3>
void residual(const Vector1 &rhs, const Matrix &A, const Vector2 &x, Vector3 &r)
{
    AMGCL_TIC("residual");
    residual_impl<Matrix, Vector1, Vector2, Vector3>::apply(rhs, A, x, r);
    AMGCL_TOC("residual");
}

/// Zeros out a vector.
template <class Vector>
void clear(Vector &x)
{
    AMGCL_TIC("clear");
    clear_impl<Vector>::apply(x);
    AMGCL_TOC("clear");
}

/// Vector copy.
template <class Vector1, class Vector2>
void copy(const Vector1 &x, Vector2 &y)
{
    AMGCL_TIC("copy");
    copy_impl<Vector1, Vector2>::apply(x, y);
    AMGCL_TOC("copy");
}

/// Computes inner product of two vectors.
template <class Vector1, class Vector2>
typename math::inner_product_impl<
    typename value_type<Vector1>::type
    >::return_type
inner_product(const Vector1 &x, const Vector2 &y)
{
    typedef typename math::inner_product_impl<
        typename value_type<Vector1>::type
        >::return_type result_type;

    AMGCL_TIC("inner_product");
    result_type p = inner_product_impl<Vector1, Vector2>::get(x, y);
    AMGCL_TOC("inner_product");

    return p;
}

/// Computes linear combination of two vectors.
/**
 * \f[y = ax + by.\f]
 */
template <class A, class Vector1, class B, class Vector2>
void axpby(A a, Vector1 const &x, B b, Vector2 &y) {
    AMGCL_TIC("axpby");
    axpby_impl<A, Vector1, B, Vector2>::apply(a, x, b, y);
    AMGCL_TOC("axpby");
}

/// Computes linear combination of three vectors.
/**
 * \f[z = ax + by + cz.\f]
 */
template <class A, class Vector1, class B, class Vector2, class C, class Vector3>
void axpbypcz(A a, Vector1 const &x, B b, Vector2 const &y, C c, Vector3 &z) {
    AMGCL_TIC("axpbypcz");
    axpbypcz_impl<A, Vector1, B, Vector2, C, Vector3>::apply(a, x, b, y, c, z);
    AMGCL_TOC("axpbypcz");
}

/// Computes element-wize vector product.
/**
 * \f[z = \alpha xy + \beta z.\f]
 */
template <class Alpha, class Vector1, class Vector2, class Beta, class Vector3>
void vmul(Alpha alpha, const Vector1 &x, const Vector2 &y, Beta beta, Vector3 &z)
{
    AMGCL_TIC("vmul");
    vmul_impl<Alpha, Vector1, Vector2, Beta, Vector3>::apply(alpha, x, y, beta, z);
    AMGCL_TOC("vmul");
}

/// Reinterpret the vector to be compatible with the matrix value type
template <class MatrixValue, class Vector>
typename reinterpret_as_rhs_impl<
    MatrixValue,
    typename std::decay<Vector>::type,
    std::is_const<typename std::remove_reference<Vector>::type>::value
    >::return_type
reinterpret_as_rhs(Vector &&x) {
    return reinterpret_as_rhs_impl<
        MatrixValue,
        typename std::decay<Vector>::type,
        std::is_const<typename std::remove_reference<Vector>::type>::value
        >::get(std::forward<Vector>(x));
}

/// Are the matrices rounded when those are copied to the backend?
/**
 * The matrix stored by a preconditioner is then not suitable for the iterative
 * solver.
 */
template <class Backend, class Enable = void>
struct approximate_matrix : std::false_type {};

/// Is the relaxation supported by the backend?
template <class Backend, template <class> class Relaxation, class Enable = void>
struct relaxation_is_supported : std::true_type {};

/// Is the coarsening supported by the backend?
template <class Backend, template <class> class Coarsening, class Enable = void>
struct coarsening_is_supported : std::true_type {};

/// Implementation of lin_comb() for the vectors of the given types.
/** May be specialized by a backend that is able to update y in fewer passes. */
template <class Column, class Vec, class Enable = void>
struct lin_comb_impl {
    template <class Coefs, class Vecs, class Coef>
    static void apply(size_t n, const Coefs &c, const Vecs &v, const Coef &alpha, Vec &y) {
        axpby(c[0], *v[0], alpha, y);
        size_t i = 1;
        for(; i + 1 < n; i += 2)
            axpbypcz(c[i], *v[i], c[i+1], *v[i+1], math::identity<Coef>(), y);

        for(; i < n; ++i)
            axpby(c[i], *v[i], math::identity<Coef>(), y);
    }
};

/// Linear combination of vectors
/**
 * \f[ y = \sum_j c_j v_j + alpha * y \f]
 */
template <class Coefs, class Vecs, class Coef, class Vec>
void lin_comb(size_t n, const Coefs &c, const Vecs &v, const Coef &alpha, Vec &y) {
    typedef typename std::decay<decltype(*v[0])>::type Column;
    lin_comb_impl<Column, Vec>::apply(n, c, v, alpha, y);
}

/// Implementation of project() for the vectors of the given types.
/** May be specialized by a backend that is able to find several products at once. */
template <class Column, class Vec, class T, class Enable = void>
struct project_impl {
    template <class Vecs>
    static void apply(const Vec &x, size_t n, const Vecs &v, T *c, bool norm) {
        for(size_t k = 0; k < n; ++k) c[k] = inner_product(x, *v[k]);
        if (norm) c[n] = inner_product(x, x);
    }
};

/// Inner products of a vector with several others.
/**
 * c[k] = (x, *v[k]) for 0 <= k < n, and also c[n] = (x, x) when norm is set.
 */
template <class Vec, class Vecs, class T>
void project(const Vec &x, size_t n, const Vecs &v, T *c, bool norm = false) {
    typedef typename std::decay<decltype(*v[0])>::type Column;
    project_impl<Column, Vec, T>::apply(x, n, v, c, norm);
}

/// Raw pointer to the device memory held by a vector.
/**
 * Specialized for the backends with vectors that may be passed to a GPU-aware
 * MPI library as contiguous arrays.
 */
template <class Vector, class Enable = void>
struct device_pointer : std::false_type {};

} // namespace backend
} // namespace amgcl


#endif
