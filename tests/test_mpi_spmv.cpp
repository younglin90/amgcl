// Products with a distributed matrix, compared with those done by each of the
// processes for the complete matrix.
#include <algorithm>
#include <complex>
#include <iostream>
#include <memory>
#include <string>
#include <tuple>
#include <vector>

#include <amgcl/backend/builtin.hpp>
#include <amgcl/backend/builtin_hybrid.hpp>
#include <amgcl/backend/builtin_sell.hpp>
#include <amgcl/value_type/complex.hpp>
#include <amgcl/value_type/static_matrix.hpp>
#include <amgcl/adapter/crs_tuple.hpp>
#include <amgcl/mpi/util.hpp>
#include <amgcl/mpi/distributed_matrix.hpp>

static int errors = 0;

// Small integers, so that the results are exact.
template <class T> struct entry {
    static T get(int i) { return static_cast<T>(i % 7 - 3); }
};

template <class T> struct entry< std::complex<T> > {
    static std::complex<T> get(int i) { return std::complex<T>(i % 7 - 3, i % 5 - 2); }
};

template <class T, int N, int M> struct entry< amgcl::static_matrix<T, N, M> > {
    static amgcl::static_matrix<T, N, M> get(int i) {
        amgcl::static_matrix<T, N, M> m;
        for(int k = 0; k < N * M; ++k) m(k) = (i + 3 * k) % 7 - 3;
        return m;
    }
};

void check(amgcl::mpi::communicator world, const std::string &name, double error) {
    error = world.reduce(MPI_MAX, error);
    if (error != 0) {
        ++errors;
        if (world.rank == 0) std::cout << name << ": " << error << std::endl;
    }
}

// Splits the blocks of the matrix into scalars.
template <int B>
void unblock(std::vector<ptrdiff_t> &ptr, std::vector<ptrdiff_t> &col,
        std::vector< amgcl::static_matrix<double, B, B> > &val, std::vector<double> &v)
{
    std::vector<ptrdiff_t> p(1, 0), c;
    for(size_t i = 0; i + 1 < ptr.size(); ++i) {
        for(int k = 0; k < B; ++k) {
            for(ptrdiff_t j = ptr[i]; j < ptr[i+1]; ++j) {
                for(int l = 0; l < B; ++l) {
                    c.push_back(col[j] * B + l);
                    v.push_back(val[j](k, l));
                }
            }
            p.push_back(c.size());
        }
    }
    ptr.swap(p);
    col.swap(c);
}

template <class T>
void unblock(std::vector<ptrdiff_t>&, std::vector<ptrdiff_t>&, std::vector<T> &val, std::vector<T> &v) {
    v.swap(val);
}

// T is the type of the matrix values, V is the type of the vector elements.
// Each row has the diagonal, and every step-th row has values far away from it.
template <class T, class V, class Backend = amgcl::backend::builtin<T> >
void test(amgcl::mpi::communicator world, const std::string &name, ptrdiff_t N, ptrdiff_t step)
{
    typedef typename amgcl::math::rhs_of<T>::type rhs_type;

    // Number of the vector elements per matrix row.
    const ptrdiff_t B = sizeof(rhs_type) / sizeof(V);

    std::vector<ptrdiff_t> ptr(1, 0), col;
    std::vector<T> val;
    for(ptrdiff_t i = 0; i < N; ++i) {
        for(ptrdiff_t j = 0; j < N; ++j) {
            if (i == j || (i % step == 0 && (i + j) % 11 == 0)) {
                col.push_back(j);
                val.push_back(entry<T>::get(i + 2 * j));
            }
        }
        ptr.push_back(col.size());
    }

    const ptrdiff_t beg = N * world.rank / world.size;
    const ptrdiff_t end = N * (world.rank + 1) / world.size;
    const ptrdiff_t n   = end - beg;

    std::vector<ptrdiff_t> p(n + 1);
    for(ptrdiff_t i = 0; i <= n; ++i) p[i] = ptr[beg + i] - ptr[beg];
    std::vector<ptrdiff_t> c(col.begin() + ptr[beg], col.begin() + ptr[end]);
    std::vector<T>         b(val.begin() + ptr[beg], val.begin() + ptr[end]);

    // The hybrid backend takes a scalar matrix.
    std::vector<typename Backend::value_type> v;
    unblock(p, c, b, v);
    const ptrdiff_t m = p.size() - 1;

    amgcl::mpi::distributed_matrix<Backend> A(world, std::tie(m, p, c, v));
    A.move_to_backend();

    std::vector<V> X(N * B), Y(N * B);
    for(ptrdiff_t i = 0; i < N * B; ++i) {
        X[i] = entry<V>::get(i);
        Y[i] = entry<V>::get(3 * i + 1);
    }
    const rhs_type *gx = reinterpret_cast<const rhs_type*>(X.data());
    const rhs_type *gy = reinterpret_cast<const rhs_type*>(Y.data());

    const std::vector<V> x(X.begin() + beg * B, X.begin() + end * B);
    const std::vector<V> f(Y.begin() + beg * B, Y.begin() + end * B);
    std::vector<V> y(f), r(n * B);

    amgcl::backend::spmv(2.0, A, x, 3.0, y);
    amgcl::backend::residual(f, A, x, r);

    const rhs_type *ly = reinterpret_cast<const rhs_type*>(y.data());
    const rhs_type *lr = reinterpret_cast<const rhs_type*>(r.data());

    double ey = 0, er = 0;
    for(ptrdiff_t i = 0; i < n; ++i) {
        rhs_type s = amgcl::math::zero<rhs_type>();
        for(ptrdiff_t j = ptr[beg + i]; j < ptr[beg + i + 1]; ++j) s += val[j] * gx[col[j]];

        rhs_type dy = 2.0 * s + 3.0 * gy[beg + i] - ly[i];
        rhs_type dr = gy[beg + i] - s - lr[i];
        ey = std::max<double>(ey, amgcl::math::norm(dy));
        er = std::max<double>(er, amgcl::math::norm(dr));
    }

    check(world, name + ", spmv",     ey);
    check(world, name + ", residual", er);
}

typedef amgcl::backend::builtin<double>        DBackend;
typedef amgcl::mpi::distributed_matrix<DBackend> DMatrix;
typedef DMatrix::build_matrix                  build_matrix;

// Rectangular matrix without any symmetry in its pattern.
std::shared_ptr<DMatrix> rectangular(amgcl::mpi::communicator world, ptrdiff_t N, ptrdiff_t M, ptrdiff_t step) {
    const ptrdiff_t beg = N * world.rank / world.size;
    const ptrdiff_t end = N * (world.rank + 1) / world.size;
    const ptrdiff_t m   = M * (world.rank + 1) / world.size - M * world.rank / world.size;

    std::vector<ptrdiff_t> ptr(1, 0), col;
    std::vector<double> val;
    for(ptrdiff_t i = beg; i < end; ++i) {
        for(ptrdiff_t j = 0; j < M; ++j) {
            if (i % M == j || (i % step == 0 && (i + 2 * j) % 11 == 0)) {
                col.push_back(j);
                val.push_back(1 + (i + 2 * j) % 5);
            }
        }
        ptr.push_back(col.size());
    }
    const ptrdiff_t n = end - beg;
    return std::make_shared<DMatrix>(world, std::tie(n, ptr, col, val), m);
}

bool same(const build_matrix &A, const build_matrix &B) {
    return A.nrows == B.nrows && A.ncols == B.ncols && A.nnz == B.nnz
        && std::equal(A.ptr, A.ptr + A.nrows + 1, B.ptr)
        && std::equal(A.col, A.col + A.nnz, B.col)
        && std::equal(A.val, A.val + A.nnz, B.val);
}

bool same(const DMatrix &A, const DMatrix &B) {
    const auto &a = A.cpat();
    const auto &b = B.cpat();

    return same(*A.local(), *B.local()) && same(*A.remote(), *B.remote())
        && A.glob_rows() == B.glob_rows() && A.glob_cols() == B.glob_cols()
        && A.glob_nonzeros() == B.glob_nonzeros()
        && *A.row_partition() == *B.row_partition()
        && *A.col_partition() == *B.col_partition()
        && a.remote_columns() == b.remote_columns()
        && a.send.nbr == b.send.nbr && a.send.ptr == b.send.ptr && a.send.col == b.send.col
        && a.recv.nbr == b.recv.nbr && a.recv.ptr == b.recv.ptr;
}

// The communication patterns that are set up without the collective operations
// should not differ from those that are.
void test_patterns(amgcl::mpi::communicator world, const std::string &name, ptrdiff_t n, ptrdiff_t step) {
    auto rebuilt = [&](const DMatrix &A) {
        return DMatrix(world,
                std::make_shared<build_matrix>(*A.local()),
                std::make_shared<build_matrix>(*A.remote()));
    };

    auto A = rectangular(world, n, n, step);
    auto P = rectangular(world, n, n / 2, step + 1);
    auto R = transpose(*P);

    ptrdiff_t nnz = world.reduce(MPI_SUM, P->loc_nonzeros());

    check(world, name + ", nonzeros",  P->glob_nonzeros() != nnz);
    check(world, name + ", transpose", !same(*R, rebuilt(*R)));

    auto C = product(*R, *A, *P);
    auto D = product(*R, *product(*A, *P));

    check(world, name + ", product",        !same(*D, rebuilt(*D)));
    check(world, name + ", triple product", !same(*C, *D));

    // The values are integer, so there are no rounding errors.
    std::vector<double> x(P->loc_cols()), px(P->loc_rows()), apx(A->loc_rows()), y(R->loc_rows()), z(y);
    for(size_t i = 0; i < x.size(); ++i) x[i] = 1 + (3 * (P->loc_col_shift() + i)) % 7;

    for(auto &M : {A, P, R, C}) M->move_to_backend();

    amgcl::backend::spmv(1.0, *P, x,   0.0, px);
    amgcl::backend::spmv(1.0, *A, px,  0.0, apx);
    amgcl::backend::spmv(1.0, *R, apx, 0.0, y);
    amgcl::backend::spmv(1.0, *C, x,   0.0, z);
    check(world, name + ", product values", y != z);
}

int main(int argc, char *argv[]) {
    amgcl::mpi::init mpi(&argc, &argv);
    amgcl::mpi::communicator world(MPI_COMM_WORLD);

    typedef amgcl::static_matrix<double, 2, 2> block;
    typedef amgcl::static_matrix<double, 2, 1> block_rhs;

    // The remote part has values in all, in some, or in none of the rows.
    for(ptrdiff_t step : {1, 2, 9, 1000}) {
        for(ptrdiff_t n : {2, 40, 301}) {
            const std::string s = ", " + std::to_string(n) + " rows, step " + std::to_string(step);

            test<double, double>(world, "double" + s, n, step);
            test<std::complex<double>, std::complex<double> >(world, "complex" + s, n, step);
            test<block, block_rhs>(world, "blocks" + s, n, step);
            test<block, double, amgcl::backend::builtin_hybrid<block> >(world, "hybrid" + s, n, step);
            test<double, double, amgcl::backend::builtin_sell<double> >(world, "sell" + s, n, step);
            test<double, double, amgcl::backend::builtin_sell_bf16<double> >(world, "sell bf16" + s, n, step);
            test<block, block_rhs, amgcl::backend::builtin_sell<block> >(world, "sell blocks" + s, n, step);
            test_patterns(world, "patterns" + s, n, step);
        }
    }

    int glob = world.reduce(MPI_SUM, errors);
    if (world.rank == 0) std::cout << (glob ? "FAILED" : "OK") << std::endl;
    return glob ? 1 : 0;
}
