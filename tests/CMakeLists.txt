# Individual test executables for faster compilation
add_executable(ftk2_test_zero_crossing test_zero_crossing.cpp)
target_link_libraries(ftk2_test_zero_crossing PRIVATE ftk2)
add_test(NAME test_zero_crossing COMMAND ftk2_test_zero_crossing)

add_executable(ftk2_test_mesh test_mesh.cpp)
target_link_libraries(ftk2_test_mesh PRIVATE ftk2)
add_test(NAME test_mesh COMMAND ftk2_test_mesh)

add_executable(ftk2_test_engine test_engine.cpp)
target_link_libraries(ftk2_test_engine PRIVATE ftk2)
add_test(NAME test_engine COMMAND ftk2_test_engine)

add_executable(ftk2_test_sos test_sos.cpp)
target_link_libraries(ftk2_test_sos PRIVATE ftk2)
add_test(NAME test_sos COMMAND ftk2_test_sos)

if(CMAKE_CUDA_COMPILER)
    add_executable(ftk2_test_parity test_parity.cu)
    target_link_libraries(ftk2_test_parity PRIVATE ftk2)
    add_test(NAME test_parity COMMAND ftk2_test_parity)
endif()

add_executable(ftk2_test_examples test_examples.cpp)
target_link_libraries(ftk2_test_examples PRIVATE ftk2)
add_test(NAME test_examples COMMAND ftk2_test_examples WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})

add_executable(ftk2_test_unstructured test_unstructured.cpp)
target_link_libraries(ftk2_test_unstructured PRIVATE ftk2)
add_test(NAME test_unstructured COMMAND ftk2_test_unstructured WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})

add_executable(ftk2_test_unstructured_cuda test_unstructured_gradient_cuda.cpp)
target_link_libraries(ftk2_test_unstructured_cuda PRIVATE ftk2)
add_test(NAME test_unstructured_cuda COMMAND ftk2_test_unstructured_cuda WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})

add_executable(ftk2_test_3d_cp test_3d_cp.cpp)
target_link_libraries(ftk2_test_3d_cp PRIVATE ftk2)
add_test(NAME test_3d_cp COMMAND ftk2_test_3d_cp)

add_executable(ftk2_test_exactpv test_exactpv.cpp)
target_link_libraries(ftk2_test_exactpv PRIVATE ftk2)
add_test(NAME test_exactpv COMMAND ftk2_test_exactpv)

add_executable(ftk2_test_pv_primitives test_pv_primitives.cpp)
target_link_libraries(ftk2_test_pv_primitives PRIVATE ftk2)
add_test(NAME test_pv_primitives COMMAND ftk2_test_pv_primitives)

add_executable(ftk2_test_pv_2d_primitives test_pv_2d_primitives.cpp)
target_link_libraries(ftk2_test_pv_2d_primitives PRIVATE ftk2)
add_test(NAME test_pv_2d_primitives COMMAND ftk2_test_pv_2d_primitives)

add_executable(ftk2_test_hardening test_hardening.cpp)
target_link_libraries(ftk2_test_hardening PRIVATE ftk2)
add_test(NAME test_hardening COMMAND ftk2_test_hardening)

add_executable(ftk2_test_parity_stress test_parity_stress.cpp)
target_link_libraries(ftk2_test_parity_stress PRIVATE ftk2)
add_test(NAME test_parity_stress COMMAND ftk2_test_parity_stress)

add_executable(ftk2_test_output_writer test_output_writer.cpp)
target_link_libraries(ftk2_test_output_writer PRIVATE ftk2_high_level ftk2)
add_test(NAME test_output_writer COMMAND ftk2_test_output_writer WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})

add_executable(ftk2_test_streaming_parity test_streaming_parity.cpp)
target_link_libraries(ftk2_test_streaming_parity PRIVATE ftk2 ftk2_high_level)
add_test(NAME test_streaming_parity COMMAND ftk2_test_streaming_parity WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})

add_executable(ftk2_test_critical_line test_critical_line.cpp)
target_link_libraries(ftk2_test_critical_line PRIVATE ftk2)
add_test(NAME test_critical_line COMMAND ftk2_test_critical_line WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})

add_executable(ftk2_test_distributed test_distributed.cpp)
target_link_libraries(ftk2_test_distributed PRIVATE ftk2)
add_test(NAME test_distributed COMMAND ftk2_test_distributed)

add_executable(ftk2_test_particle_tracer test_particle_tracer.cpp)
target_link_libraries(ftk2_test_particle_tracer PRIVATE ftk2_particle ftk2_high_level ftk2)
add_test(NAME test_particle_tracer COMMAND ftk2_test_particle_tracer WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})

add_executable(ftk2_test_deformed_tet_generator test_deformed_tet_generator.cpp)
target_link_libraries(ftk2_test_deformed_tet_generator PRIVATE ftk2)
add_test(NAME test_deformed_tet_generator COMMAND ftk2_test_deformed_tet_generator WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})

add_executable(ftk2_test_deforming_golden test_deforming_golden.cpp)
target_link_libraries(ftk2_test_deforming_golden PRIVATE ftk2)
add_test(NAME test_deforming_golden COMMAND ftk2_test_deforming_golden WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})

add_executable(ftk2_test_deforming_unstructured test_deforming_unstructured.cpp)
target_link_libraries(ftk2_test_deforming_unstructured PRIVATE ftk2)
add_test(NAME test_deforming_unstructured COMMAND ftk2_test_deforming_unstructured WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})

add_executable(ftk2_test_stable_fff test_stable_fff.cpp)
target_link_libraries(ftk2_test_stable_fff PRIVATE ftk2_particle ftk2_high_level ftk2)
add_test(NAME test_stable_fff COMMAND ftk2_test_stable_fff WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})

add_executable(ftk2_test_fff_validation test_fff_validation.cpp)
target_link_libraries(ftk2_test_fff_validation PRIVATE ftk2_particle ftk2_high_level ftk2)
add_test(NAME test_fff_validation COMMAND ftk2_test_fff_validation WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})

add_executable(ftk2_test_fff_comprehensive test_fff_comprehensive.cpp)
target_link_libraries(ftk2_test_fff_comprehensive PRIVATE ftk2_particle ftk2_high_level ftk2)
add_test(NAME test_fff_comprehensive COMMAND ftk2_test_fff_comprehensive WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})

add_executable(ftk2_test_fixed_point_migration test_fixed_point_migration.cpp)
target_link_libraries(ftk2_test_fixed_point_migration PRIVATE ftk2)
add_test(NAME test_fixed_point_migration COMMAND ftk2_test_fixed_point_migration)

add_executable(ftk2_test_unstructured_gpu_extrusion test_unstructured_gpu_extrusion.cpp)
target_link_libraries(ftk2_test_unstructured_gpu_extrusion PRIVATE ftk2)
add_test(NAME test_unstructured_gpu_extrusion COMMAND ftk2_test_unstructured_gpu_extrusion WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})

add_executable(ftk2_test_odd_t test_odd_t.cpp)
target_link_libraries(ftk2_test_odd_t PRIVATE ftk2)
add_test(NAME test_odd_t COMMAND ftk2_test_odd_t)

add_executable(ftk2_test_distributed_streaming test_distributed_streaming.cpp)
target_link_libraries(ftk2_test_distributed_streaming PRIVATE ftk2 ftk2_high_level)
add_test(NAME test_distributed_streaming COMMAND ftk2_test_distributed_streaming)

# 48M W7-X weak-scale nightly + odd-T distributed regression gate (P31)
add_executable(ftk2_test_distributed_48M test_distributed_48M.cpp)
target_link_libraries(ftk2_test_distributed_48M PRIVATE ftk2 ftk2_high_level)
add_test(NAME test_distributed_48M COMMAND ftk2_test_distributed_48M)
set_tests_properties(test_distributed_48M PROPERTIES
  LABELS "nightly;distributed;weak-scale;odd-T"
  TIMEOUT 600
)
# MPI nightly variant (when MPI enabled, ctest will launch via mpirun wrapper in CI)
if(FTK_ENABLE_MPI AND MPI_FOUND)
  add_test(NAME test_distributed_48M_mpi2 COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2 $<TARGET_FILE:ftk2_test_distributed_48M>)
  set_tests_properties(test_distributed_48M_mpi2 PROPERTIES
    LABELS "nightly;distributed;weak-scale;odd-T;mpi"
    TIMEOUT 600
    ENVIRONMENT "FTK_NIGHTLY=1;OMPI_MCA_btl=self,vader;OMPI_MCA_oob_tcp_if_include=lo"
  )
endif()

# ── CoDATA correctness verify: 1e-12 bitwise gate (docs/CORRECTNESS_GATE.md §4) ──
# Verifies GM-POP vs CoDATA max_err < 1e-12 (double) / 1e-6 (float); pure-CPU
# so it runs in every CI job without GPU.  GPU path is covered by
# bench_codata_gpu_verify in nightly (see correctness.yml `codata-verify` job).
add_executable(ftk2_test_codata_verify test_codata_verify.cpp)
target_link_libraries(ftk2_test_codata_verify PRIVATE ftk2)
add_test(NAME test_codata_verify COMMAND ftk2_test_codata_verify)
set_tests_properties(test_codata_verify PROPERTIES
  LABELS "core;correctness;codata-verify"
  TIMEOUT 60
)

# Odd-T regression gate: distributed wrapper that hard-fails on odd T (CLAUDE.md)
# Reuse test_odd_t but add nightly label for distributed variant
set_tests_properties(test_odd_t PROPERTIES LABELS "core;odd-T;correctness")
add_test(NAME test_odd_t_distributed COMMAND ftk2_test_odd_t)
set_tests_properties(test_odd_t_distributed PROPERTIES
  LABELS "nightly;distributed;odd-T"
  TIMEOUT 300
  ENVIRONMENT "FTK_ODD_T_DISTRIBUTED=1"
)
