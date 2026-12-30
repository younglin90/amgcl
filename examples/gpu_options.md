# Measuring the GPU options

The opt-in features described in [GPU_EXPERIMENT.md](../GPU_EXPERIMENT.md) were
only checked on a simulated GPU, where the timings mean nothing. These commands
measure them on a real one. Needs CUDA 12.1 or later, Boost and CMake.

```sh
cmake -S . -B build-gpu -DCMAKE_BUILD_TYPE=Release -DAMGCL_BUILD_EXAMPLES=ON -DCUDA_TARGET_ARCH=native
cmake --build build-gpu -j --target gpu_options gpu_options_async

for run in "128 0" "128 10" "128 10000"; do
    ./build-gpu/examples/gpu_options       $run
    ./build-gpu/examples/gpu_options_async $run
done | tee gpu_options.txt

# With your own system in the MatrixMarket format:
./build-gpu/examples/gpu_options_async A.mtx
```

The arguments are the grid size, the cell Peclet number (0 is the Poisson
problem), and the number of runs (3 by default). The hierarchy of a 128^3 grid
takes up to 1 GB, and the setup on the device needs more for the intermediate
results. The last column only counts the matrices and vectors that are used by
the solution. The setup and rebuild columns include the copy of the system matrix
to the device.

| Compare | Shows the effect of |
|---|---|
| gpu_options with gpu_options_async | AMGCL_GPU_ASYNC_OPS, AMGCL_GPU_FUSED_OPS, AMGCL_GPU_CACHE_DESCRIPTORS |
| `spai0` with `spai0, SELL` and `spai0, SELL16` | sliced ELLPACK, then 16-bit values |
| `spai0` with `spai0, dense coarse` | coarse level without transfers |
| `ilu0` with `ilu0, reuse analysis`, rebuild | reused cuSPARSE analysis |
| `ilu0` with `ilu0, 4 Jacobi sweeps` and `dilu` | no level scheduling |
| `all on device` with the rest | everything together, with the setup on the device |

An option is worth using when the solve (or rebuild) column gets smaller while
the residual stays below 1e-8 or so. Take the total time into account when the
matrix changes on every step.
