#include <amgcl/mpi/cuda_staging.hpp>
#include <amgcl/adapter/crs_tuple.hpp>
#include <iostream>
#include <string>

// A ring tests bidirectional traffic. A single directed edge leaves rank 0
// receive-only, rank 1 send-only and any additional ranks without neighbors.
template<class T>
void check_halo(amgcl::mpi::communicator world, cusparseHandle_t h, bool ring) {
    using B = amgcl::backend::cuda<T>;
    const ptrdiff_t n = 2;
    const int next = (world.rank + 1) % world.size;
    const bool remote = world.size > 1 && (ring || world.rank == 0);
    std::vector<ptrdiff_t> ptr{0}, col;
    std::vector<T> val;
    for (int i = 0; i < n; ++i) {
        col.push_back(world.rank * n + i);
        val.push_back(3);
        if (remote) {
            // Reuse one ghost value in both local rows.
            col.push_back(next * n + 1);
            val.push_back(-1);
        }
        ptr.push_back(col.size());
    }
    amgcl::mpi::distributed_matrix<B> A(world, std::tie(n, ptr, col, val));
    A.move_to_backend(typename B::params(h));
    typename B::vector x(n), y(n);
    for (int step = 0; step < 5; ++step) {
        const T beta = step % 2 ? T(1) : T(0);
        for (int i = 0; i < n; ++i) {
            x[i] = T(step + world.rank * n + i);
            y[i] = T(2 - i);
        }
        amgcl::backend::spmv(T(2), A, x, beta, y);
        bool ok = true;
        for (int i = 0; i < n; ++i) {
            const T ghost = remote ? T(step + next * n + 1) : T(0);
            const T expected = 2 * (3 * T(step + world.rank * n + i) - ghost)
                + beta * T(2 - i);
            ok = ok && T(y[i]) == expected;
        }
        world.check(ok, "wrong CUDA halo result");
    }
}

int main(int argc, char **argv) {
    namespace mpi = amgcl::mpi;
    mpi::init init(&argc, &argv);
    mpi::communicator world(MPI_COMM_WORLD);
    const bool require_direct = argc == 2 && std::string(argv[1]) == "--require-direct";
    if (argc != 1 && !require_direct) return 2;
    const int gpu = mpi::bind_cuda_device(world);
    bool direct = false;
#ifdef AMGCL_GPU_AWARE_MPI
    direct = mpi::detail::direct_halo_supported();
#endif
    const int all_direct = world.reduce(MPI_MIN, int(direct));
    if (!world.rank) std::cout << "device halo " << all_direct << std::endl;
    if (require_direct && (!all_direct || world.size < 2)) {
        if (!world.rank) std::cerr << "Direct halo requires device MPI on at least two ranks\n";
        return 2;
    }

    cusparseHandle_t h;
    if (cusparseCreate(&h) != CUSPARSE_STATUS_SUCCESS) return 1;
    for (bool ring : {true, false}) {
        check_halo<double>(world, h, ring);
        check_halo<float>(world, h, ring);
    }
    std::cout << "rank " << world.rank << " gpu " << gpu << " PASS" << std::endl;
    return cusparseDestroy(h) != CUSPARSE_STATUS_SUCCESS;
}
