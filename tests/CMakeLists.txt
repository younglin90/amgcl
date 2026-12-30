#----------------------------------------------------------------------------
# Test coverage
#----------------------------------------------------------------------------
option(AMGCL_TEST_COVERAGE "Analyze test coverage with gcov/lcov" OFF)

if(AMGCL_TEST_COVERAGE)
    target_compile_options(amgcl INTERFACE --coverage)
    target_link_libraries(amgcl INTERFACE --coverage)

    # Resets coverage statistics
    add_custom_target(coverage_reset
        COMMAND lcov --zerocounters --directory .
        COMMAND lcov --capture --initial --directory . --base-directory "${CMAKE_SOURCE_DIR}/amgcl" --no-external --output-file coverage.info
        VERBATIM
        )

    # Converts accumulated coverage statistics into coverage/index.html
    # Run `make tests` after `make coverage_reset` and before `make coverage`.
    add_custom_target(coverage
        COMMAND lcov --directory . --base-directory "${CMAKE_SOURCE_DIR}/amgcl" --no-external --capture --output-file coverage.info
        COMMAND lcov --remove coverage.info '/usr*' -o coverage.info
        COMMAND genhtml coverage.info --output-directory coverage
        VERBATIM
        )
endif()

#----------------------------------------------------------------------------
# The tests
#----------------------------------------------------------------------------
add_library(amgcl_test INTERFACE)

if (NOT Boost_USE_STATIC_LIBS)
    target_compile_definitions(amgcl_test INTERFACE BOOST_TEST_DYN_LINK)
endif ()

target_include_directories(amgcl_test INTERFACE ${Boost_INCLUDE_DIRS})
target_link_libraries(amgcl_test INTERFACE
    amgcl
    ${Boost_SYSTEM_LIBRARY}
    ${Boost_UNIT_TEST_FRAMEWORK_LIBRARY}
    )

function(add_amgcl_test TEST_NAME TEST_SOURCE)
    add_executable(${TEST_NAME} ${TEST_SOURCE})
    target_link_libraries(${TEST_NAME} amgcl_test)
    add_test(${TEST_NAME} ${TEST_NAME})
endfunction()

add_amgcl_test(test_skyline_lu        test_skyline_lu.cpp)
add_amgcl_test(test_complex_erf       test_complex_erf.cpp)
add_amgcl_test(test_qr                test_qr.cpp)
add_amgcl_test(test_solver_builtin    test_solver_builtin.cpp)
add_amgcl_test(test_solver_complex    test_solver_complex.cpp)
add_amgcl_test(test_solver_block_crs  test_solver_block_crs.cpp)
add_amgcl_test(test_solver_sell       test_solver_sell.cpp)
add_amgcl_test(test_solver_ns_builtin test_solver_ns_builtin.cpp)
add_amgcl_test(test_minres            test_minres.cpp)
add_amgcl_test(test_multilevel_ilu   test_multilevel_ilu.cpp)
add_amgcl_test(test_io                test_io.cpp)
add_amgcl_test(test_rebuild           test_rebuild.cpp)
add_amgcl_test(test_online_solver     test_online_solver.cpp)
add_amgcl_test(test_lair              test_lair.cpp)
add_amgcl_test(test_classical         test_classical.cpp)
add_amgcl_test(test_cycle             test_cycle.cpp)
add_amgcl_test(test_pressure_transform test_pressure_transform.cpp)
add_amgcl_test(test_compact           test_compact.cpp)
add_amgcl_test(test_chebyshev         test_chebyshev.cpp)
add_amgcl_test(test_fsai              test_fsai.cpp)
add_amgcl_test(test_line              test_line.cpp)
add_amgcl_test(test_spai0             test_spai0.cpp)
add_amgcl_test(test_temporal_blocking test_temporal_blocking.cpp)
foreach(name block_gcr oseen verified_runtime)
    if(name STREQUAL "verified_runtime" AND NOT Boost_FOUND)
        continue()
    endif()
    add_executable(test_${name} test_${name}.cpp)
    target_link_libraries(test_${name} amgcl)
    add_test(NAME test_${name} COMMAND test_${name})
    set_tests_properties(test_${name} PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=4;OMP_WAIT_POLICY=PASSIVE")
endforeach()
add_executable(test_host_paths test_host_paths.cpp)
target_link_libraries(test_host_paths amgcl)
add_test(NAME test_host_paths COMMAND test_host_paths)
set_tests_properties(test_host_paths PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=4")
add_executable(pressure_tune EXCLUDE_FROM_ALL pressure_tune.cpp)
target_link_libraries(pressure_tune amgcl)
foreach(name reuse_kernels host_batch coupled_flow pressure_tuner pivot_floor)
    add_executable(test_${name} test_${name}.cpp)
    target_link_libraries(test_${name} amgcl)
    add_test(NAME test_${name} COMMAND test_${name})
    set_tests_properties(test_${name} PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=2")
endforeach()
add_executable(test_cfd_sequence test_cfd_sequence.cpp)
target_link_libraries(test_cfd_sequence amgcl)
add_test(NAME test_cfd_sequence COMMAND test_cfd_sequence)
set_tests_properties(test_cfd_sequence PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=2")
add_executable(test_cfd_session test_cfd_session.cpp)
target_link_libraries(test_cfd_session amgcl)
add_test(NAME test_cfd_session COMMAND test_cfd_session)
set_tests_properties(test_cfd_session PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=2")
add_executable(test_local_index test_local_index.cpp)
target_link_libraries(test_local_index amgcl)
add_test(NAME test_local_index COMMAND test_local_index)
set_tests_properties(test_local_index PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=2")
add_executable(pressure_density pressure_density.cpp)
target_link_libraries(pressure_density amgcl)
add_test(NAME test_pressure_density_refresh COMMAND pressure_density 64 12 0 0)
add_test(NAME test_pressure_density_history COMMAND pressure_density 64 12 0.02 3)
set_tests_properties(test_pressure_density_refresh test_pressure_density_history
    PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=1")

add_executable(pressure_vortex pressure_vortex.cpp)
target_link_libraries(pressure_vortex amgcl)
add_test(NAME test_pressure_vortex_cold COMMAND pressure_vortex 64 8 0)
add_test(NAME test_pressure_vortex_history COMMAND pressure_vortex 64 8 3)
set_tests_properties(test_pressure_vortex_cold test_pressure_vortex_history
    PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=1")

add_executable(cfd_matrix_sequence EXCLUDE_FROM_ALL cfd_matrix_sequence.cpp)
target_link_libraries(cfd_matrix_sequence amgcl)
option(AMGCL_TEST_UMFPACK "Test the optional SuiteSparse UMFPACK adapter" OFF)
if (AMGCL_TEST_UMFPACK)
    find_path(AMGCL_UMFPACK_INCLUDE umfpack.h PATH_SUFFIXES suitesparse)
    find_library(AMGCL_UMFPACK_LIBRARY umfpack)
    if (NOT AMGCL_UMFPACK_INCLUDE OR NOT AMGCL_UMFPACK_LIBRARY)
        message(FATAL_ERROR "AMGCL_TEST_UMFPACK requires umfpack.h and libumfpack")
    endif()
    add_executable(test_umfpack test_umfpack.cpp)
    target_include_directories(test_umfpack PRIVATE ${AMGCL_UMFPACK_INCLUDE})
    target_link_libraries(test_umfpack amgcl ${AMGCL_UMFPACK_LIBRARY})
    add_test(NAME test_umfpack COMMAND test_umfpack)
    set_tests_properties(test_umfpack PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=1")
endif()

add_executable(test_pressure_order test_pressure_order.cpp)
target_link_libraries(test_pressure_order amgcl)
add_test(NAME test_pressure_order COMMAND test_pressure_order)
add_executable(pressure_modes EXCLUDE_FROM_ALL pressure_modes.cpp)
target_link_libraries(pressure_modes amgcl)
add_executable(test_pressure test_pressure.cpp)
target_link_libraries(test_pressure amgcl)
add_test(NAME test_pressure COMMAND test_pressure)
set_tests_properties(test_pressure PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=2")
add_test(NAME test_pressure_serial COMMAND test_pressure)
set_tests_properties(test_pressure_serial PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=1")
add_amgcl_test(test_quality_aggregates test_quality_aggregates.cpp)
add_amgcl_test(test_performance_paths test_performance_paths.cpp)
add_amgcl_test(test_numa_vector      test_numa_vector.cpp)
add_amgcl_test(test_fused             test_fused.cpp)
add_amgcl_test(test_sell              test_sell.cpp)
add_amgcl_test(test_pointwise_aggregates test_pointwise_aggregates.cpp)
add_amgcl_test(test_parallel_aggregates test_parallel_aggregates.cpp)
add_amgcl_test(test_symmetrized_strength test_symmetrized_strength.cpp)
add_amgcl_test(test_ilu0_setup        test_ilu0_setup.cpp)
add_amgcl_test(test_ilu0_sweep        test_ilu0_sweep.cpp)
add_amgcl_test(test_level_solver      test_level_solver.cpp)
add_amgcl_test(test_step_schedule     test_step_schedule.cpp)
add_amgcl_test(test_complex_krylov    test_complex_krylov.cpp)
add_amgcl_test(test_sketched_gmres    test_sketched_gmres.cpp)
add_amgcl_test(test_preconditioners   test_preconditioners.cpp)
add_amgcl_test(test_sparse_products   test_sparse_products.cpp)
add_amgcl_test(test_smoothed_aggr_emin test_smoothed_aggr_emin.cpp)
add_amgcl_test(test_initial_guess     test_initial_guess.cpp)
add_amgcl_test(test_verified_solver   test_verified_solver.cpp)
add_amgcl_test(test_multi_rhs         test_multi_rhs.cpp)
add_amgcl_test(test_cptr              test_cptr.cpp)
add_amgcl_test(test_split_unknowns    test_split_unknowns.cpp)
add_amgcl_test(test_coupled_rebuild   test_coupled_rebuild.cpp)
add_amgcl_test(test_adaptive_solver   test_adaptive_solver.cpp)

# The macro is defined for these targets only; all other tests use the default path.
add_amgcl_test(test_deterministic_reductions test_deterministic_reductions.cpp)
target_compile_definitions(test_deterministic_reductions PRIVATE AMGCL_DETERMINISTIC_REDUCTIONS)
add_amgcl_test(test_deterministic_ilu0 test_ilu0_setup.cpp)
target_compile_definitions(test_deterministic_ilu0 PRIVATE AMGCL_DETERMINISTIC_REDUCTIONS)

add_amgcl_test(test_static_matrix test_static_matrix.cpp)
target_compile_options(test_static_matrix PRIVATE
    $<$<CXX_COMPILER_ID:GNU>:-std=c++0x>
    $<$<CXX_COMPILER_ID:Clang>:-std=c++0x>
    )

if (TARGET blaze_target)
    add_amgcl_test(test_solver_blaze test_solver_blaze.cpp)
    target_link_libraries(test_solver_blaze blaze_target)
endif()

if (TARGET eigen_target)
    add_executable(test_recycled_gmres test_recycled_gmres.cpp)
    target_link_libraries(test_recycled_gmres amgcl eigen_target)
    add_test(NAME test_recycled_gmres COMMAND test_recycled_gmres)
    set_tests_properties(test_recycled_gmres PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=2")
    add_amgcl_test(test_eigen_solver    test_eigen_solver.cpp)
    add_amgcl_test(test_solver_eigen    test_solver_eigen.cpp)
    add_amgcl_test(test_solver_ns_eigen test_solver_ns_eigen.cpp)

    target_link_libraries(test_eigen_solver eigen_target)
    target_link_libraries(test_solver_eigen eigen_target)
    target_link_libraries(test_solver_ns_eigen eigen_target)
endif()

if (TARGET mpi_target)
    add_executable(mpi_pressure_repartition EXCLUDE_FROM_ALL mpi_pressure_repartition.cpp)
    target_link_libraries(mpi_pressure_repartition amgcl mpi_target)
    add_executable(mpi_pressure_modes EXCLUDE_FROM_ALL mpi_pressure_modes.cpp)
    target_link_libraries(mpi_pressure_modes amgcl mpi_target)
    add_executable(mpi_pressure_profile EXCLUDE_FROM_ALL mpi_pressure_modes.cpp
        ../examples/mpi_level_profile_pmpi.cpp)
    target_link_libraries(mpi_pressure_profile amgcl mpi_target)
    target_compile_definitions(mpi_pressure_profile PRIVATE AMGCL_MPI_LEVEL_PROFILE)
    add_executable(mpi_transport mpi_transport.cpp)
    target_link_libraries(mpi_transport amgcl mpi_target)
    add_executable(mpi_transport_shared EXCLUDE_FROM_ALL mpi_transport.cpp)
    target_link_libraries(mpi_transport_shared amgcl mpi_target)
    target_compile_definitions(mpi_transport_shared PRIVATE AMGCL_MPI_SHARED_HALO AMGCL_BENCH_SHARED_HALO)
    foreach(width 32 64)
        add_test(NAME mpi_transport_${width} COMMAND ${MPIEXEC_EXECUTABLE}
            ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS} $<TARGET_FILE:mpi_transport>
            ${MPIEXEC_POSTFLAGS} 32 24 16 ${width})
        set_tests_properties(mpi_transport_${width} PROPERTIES PROCESSORS 2
            ENVIRONMENT "OMP_NUM_THREADS=1")
    endforeach()
    foreach(name schur coupled_rebuild pressure_transform cptr adaptive_solver pressure_shift level_profile pipelined_bicgstab cost_merge distributed_ilu communication schwarz shared_halo)
        add_executable(test_mpi_${name} test_mpi_${name}.cpp)
        target_link_libraries(test_mpi_${name} amgcl mpi_target)
        if (name STREQUAL "level_profile")
            target_compile_definitions(test_mpi_level_profile PRIVATE AMGCL_MPI_LEVEL_PROFILE)
        endif()
        foreach(np 1 2 4)
            add_test(NAME test_mpi_${name}_np${np}
                COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${np}
                    ${MPIEXEC_PREFLAGS} $<TARGET_FILE:test_mpi_${name}> ${MPIEXEC_POSTFLAGS}
                )
            # Let Open MPI (4 and 5) start more processes than there are cores.
            set_tests_properties(test_mpi_${name}_np${np} PROPERTIES
                PROCESSORS ${np}
                ENVIRONMENT "OMP_NUM_THREADS=1;OMPI_MCA_rmaps_base_oversubscribe=1;PRTE_MCA_rmaps_default_mapping_policy=:oversubscribe"
                )
        endforeach()
    endforeach()
endif()

if (TARGET viennacl_target)
    add_amgcl_test(test_solver_viennacl  test_solver_viennacl.cpp)
    target_link_libraries(test_solver_viennacl viennacl_target)
endif()

if (TARGET VexCL::OpenCL)
    add_amgcl_test(test_solver_vexcl  test_solver_vexcl.cpp)
    target_link_libraries(test_solver_vexcl VexCL::OpenCL)
endif()

# These tests need a GPU at run time.
if (TARGET cuda_target)
    function(add_cuda_test TEST_NAME TEST_SOURCE)
        configure_file(
            ${CMAKE_CURRENT_SOURCE_DIR}/${TEST_SOURCE}.cpp
            ${CMAKE_CURRENT_BINARY_DIR}/${TEST_NAME}.cu
            COPYONLY
            )
        add_amgcl_test(${TEST_NAME} ${CMAKE_CURRENT_BINARY_DIR}/${TEST_NAME}.cu)
        target_include_directories(${TEST_NAME} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
        target_compile_definitions(${TEST_NAME} PRIVATE SOLVER_BACKEND_CUDA)
        target_link_libraries(${TEST_NAME} cuda_target)
    endfunction()

    add_cuda_test(test_solver_cuda       test_solver_gpu)
    add_cuda_test(test_device_setup_cuda test_device_setup)
    add_cuda_test(test_device_sell_cuda  test_device_sell)
    add_cuda_test(test_multicolor_cuda   test_multicolor)
    add_cuda_test(test_device_dense_cuda test_device_dense)
    add_cuda_test(test_cuda_rebuild      test_cuda_rebuild)
    add_cuda_test(test_lair_cuda         test_gpu_lair)
    add_cuda_test(test_coupled_cuda      test_gpu_coupled)
    add_cuda_test(test_reuse_cuda        test_gpu_reuse)

    # Count the calls to the CUDA runtime, see gpu_counters.hpp.
    function(add_gpu_counters TEST_NAME)
        target_compile_definitions(${TEST_NAME} PRIVATE AMGCL_TEST_GPU_COUNTERS)
        foreach(f cudaStreamSynchronize cudaDeviceSynchronize cudaMalloc cudaMemcpy
                cudaMemcpyAsync cudaLaunchKernel __cudaLaunchKernel)
            target_link_libraries(${TEST_NAME} "-Wl,--wrap=${f}")
        endforeach()
    endfunction()

    # The same test without and with the asynchronous kernels.
    foreach(v sync async)
        add_cuda_test(test_gpu_${v}_cuda test_gpu_async)
        add_gpu_counters(test_gpu_${v}_cuda)
    endforeach()
    add_gpu_counters(test_multicolor_cuda)
    add_gpu_counters(test_device_dense_cuda)
    add_gpu_counters(test_cuda_rebuild)
    add_gpu_counters(test_lair_cuda)
    add_gpu_counters(test_coupled_cuda)
    add_gpu_counters(test_reuse_cuda)
    target_compile_definitions(test_cuda_rebuild PRIVATE AMGCL_TEST_CUSPARSE_COUNTERS)
    foreach(f cusparseSpSV_analysis cusparseDcsrilu02_analysis cusparseScsrilu02_analysis)
        target_link_libraries(test_cuda_rebuild "-Wl,--wrap=${f}")
    endforeach()
    target_compile_definitions(test_gpu_async_cuda PRIVATE
        AMGCL_GPU_CACHE_DESCRIPTORS AMGCL_GPU_FUSED_OPS AMGCL_GPU_ASYNC_OPS)

    if (TARGET mpi_target AND AMGCL_TEST_MPI_CUDA)
        if(AMGCL_TEST_GPU_AWARE_MPI)
            add_executable(test_cuda_direct_halo test_mpi_cuda_staging.cu)
            target_link_libraries(test_cuda_direct_halo amgcl cuda_target mpi_target)
            target_compile_definitions(test_cuda_direct_halo PRIVATE AMGCL_GPU_AWARE_MPI AMGCL_CUDA_ASYNC_HALO)
            add_test(NAME test_cuda_direct_halo COMMAND ${MPIEXEC_EXECUTABLE}
                ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS}
                $<TARGET_FILE:test_cuda_direct_halo> ${MPIEXEC_POSTFLAGS} --require-direct)
        endif()
        add_executable(test_mpi_cuda_staging test_mpi_cuda_staging.cu)
        target_link_libraries(test_mpi_cuda_staging amgcl cuda_target mpi_target)
        add_test(NAME test_mpi_cuda_staging COMMAND ${MPIEXEC_EXECUTABLE}
            ${MPIEXEC_NUMPROC_FLAG} 2 ${MPIEXEC_PREFLAGS}
            $<TARGET_FILE:test_mpi_cuda_staging> ${MPIEXEC_POSTFLAGS})
    endif()
    if(CUDAToolkit_VERSION VERSION_GREATER_EQUAL "11.0")
        add_executable(cuda_pressure_modes EXCLUDE_FROM_ALL cuda_pressure_modes.cu)
        target_link_libraries(cuda_pressure_modes amgcl cuda_target)
        foreach(name grid_cg cuda_ilu_device)
            add_executable(test_${name} test_${name}.cu)
            target_link_libraries(test_${name} amgcl cuda_target)
            add_test(NAME test_${name} COMMAND test_${name})
        endforeach()
        add_executable(test_small_cg test_small_cg.cu)
        target_link_libraries(test_small_cg amgcl cuda_target)
        add_test(NAME test_small_cg COMMAND test_small_cg)
        add_executable(test_cuda_coarse test_cuda_coarse.cu)
        target_link_libraries(test_cuda_coarse amgcl cuda_target)
        add_test(NAME test_cuda_coarse COMMAND test_cuda_coarse)
        add_executable(test_cuda_polynomial test_cuda_polynomial.cu)
        target_link_libraries(test_cuda_polynomial amgcl cuda_target)
        add_test(NAME test_cuda_polynomial COMMAND test_cuda_polynomial)
    endif()
    add_executable(test_cuda_batch test_cuda_batch.cu)
    target_link_libraries(test_cuda_batch amgcl cuda_target)
    target_compile_definitions(test_cuda_batch PRIVATE AMGCL_GPU_CACHE_DESCRIPTORS AMGCL_GPU_FUSED_OPS)
    add_test(NAME test_cuda_batch COMMAND test_cuda_batch)

    find_package(cudss QUIET)
    if (TARGET cudss)
        target_compile_definitions(test_solver_cuda PRIVATE AMGCL_TEST_CUDSS)
        target_link_libraries(test_solver_cuda cudss)
    endif()
endif()

if (TARGET hip_target)
    function(add_hip_test TEST_NAME TEST_SOURCE)
        configure_file(
            ${CMAKE_CURRENT_SOURCE_DIR}/${TEST_SOURCE}.cpp
            ${CMAKE_CURRENT_BINARY_DIR}/${TEST_NAME}.hip
            COPYONLY
            )
        set_source_files_properties(
            ${CMAKE_CURRENT_BINARY_DIR}/${TEST_NAME}.hip PROPERTIES LANGUAGE HIP)
        add_amgcl_test(${TEST_NAME} ${CMAKE_CURRENT_BINARY_DIR}/${TEST_NAME}.hip)
        target_include_directories(${TEST_NAME} PRIVATE ${CMAKE_CURRENT_SOURCE_DIR})
        target_compile_definitions(${TEST_NAME} PRIVATE SOLVER_BACKEND_HIP)
        target_link_libraries(${TEST_NAME} hip_target)
    endfunction()

    add_hip_test(test_solver_hip       test_solver_gpu)
    add_hip_test(test_device_setup_hip test_device_setup)
    add_hip_test(test_device_sell_hip  test_device_sell)
    add_hip_test(test_multicolor_hip   test_multicolor)
    add_hip_test(test_device_dense_hip test_device_dense)
    add_hip_test(test_gpu_async_hip    test_gpu_async)
    add_hip_test(test_lair_hip         test_gpu_lair)
    add_hip_test(test_coupled_hip      test_gpu_coupled)
    add_hip_test(test_reuse_hip        test_gpu_reuse)
    target_compile_definitions(test_gpu_async_hip PRIVATE
        AMGCL_GPU_CACHE_DESCRIPTORS AMGCL_GPU_FUSED_OPS AMGCL_GPU_ASYNC_OPS)
endif()

if (AMGCL_HAVE_PYTHON AND NOT WIN32)
    configure_file(
        ${CMAKE_CURRENT_SOURCE_DIR}/test_pyamgcl.py
        ${CMAKE_CURRENT_BINARY_DIR}/test_pyamgcl.py
        COPYONLY
        )
    add_test(test_pyamgcl test_pyamgcl.py)
    set_tests_properties(test_pyamgcl
        PROPERTIES ENVIRONMENT "PYTHONPATH=${CMAKE_CURRENT_BINARY_DIR}/..")
endif()

if (TARGET mpi_target)
    # Let Open MPI (4 and 5) start more processes than there are cores.
    # The variables are ignored by the other MPI implementations.
    set(mpi_test_env
        "OMP_NUM_THREADS=1"
        "OMPI_MCA_rmaps_base_oversubscribe=1"
        "PRTE_MCA_rmaps_default_mapping_policy=:oversubscribe"
        )
    foreach(name spmv rebuild krylov merge partitioned pipeline cycle coarsening components direct preconditioners initial_guess multi_rhs online_solver relaxation line)
        add_executable(test_mpi_${name} test_mpi_${name}.cpp)
        target_link_libraries(test_mpi_${name} amgcl mpi_target)
        set(sizes 1 3)
        if (name STREQUAL "coarsening")
            set(sizes 1 2 3 4)
        endif()
        foreach(np ${sizes})
            add_test(NAME test_mpi_${name}_np${np}
                COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${np}
                    ${MPIEXEC_PREFLAGS} $<TARGET_FILE:test_mpi_${name}> ${MPIEXEC_POSTFLAGS}
                )
            set_tests_properties(test_mpi_${name}_np${np} PROPERTIES
                PROCESSORS ${np}
                ENVIRONMENT "${mpi_test_env}"
                )
        endforeach()
    endforeach()
    # Several threads in each of the processes. Open MPI may bind a process to a
    # single core by default.
    foreach(name rebuild krylov cycle coarsening relaxation)
        add_test(NAME test_mpi_${name}_np2_omp2
            COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2
                ${MPIEXEC_PREFLAGS} $<TARGET_FILE:test_mpi_${name}> ${MPIEXEC_POSTFLAGS}
            )
        set_tests_properties(test_mpi_${name}_np2_omp2 PROPERTIES
            PROCESSORS 4
            ENVIRONMENT "OMP_NUM_THREADS=2;OMPI_MCA_rmaps_base_oversubscribe=1;OMPI_MCA_hwloc_base_binding_policy=none;PRTE_MCA_rmaps_default_mapping_policy=:oversubscribe;PRTE_MCA_hwloc_default_binding_policy=none"
            )
    endforeach()
    if (TARGET eigen_target)
        foreach(name components direct)
            target_link_libraries(test_mpi_${name} eigen_target)
            target_compile_definitions(test_mpi_${name} PRIVATE AMGCL_HAVE_EIGEN)
        endforeach()
    endif()
    if (TARGET pastix_target)
        target_link_libraries(test_mpi_direct pastix_target)
    endif()
endif()
