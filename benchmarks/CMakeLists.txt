option(FTK_ENABLE_BENCHMARKS "Build M6 benchmark executables (bench_deforming_*, bench_fff_*)" OFF)

if(FTK_ENABLE_BENCHMARKS)
  # Require C++17 and existing ftk2 target; no float-topology: benchmarks only
  # exercise integer-topology generator + float-geometry predicates already in lib.
  if(NOT TARGET ftk2)
    message(WARNING "FTK_ENABLE_BENCHMARKS=ON but ftk2 target not found; skipping benchmarks")
    return()
  endif()

  # Deforming throughput: 20x20/40x40/80x80 identity+sheared vs CGF 2025 Table 1
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/bench_deforming_throughput.cpp")
    add_executable(bench_deforming_throughput bench_deforming_throughput.cpp)
    target_link_libraries(bench_deforming_throughput PRIVATE ftk2)
    target_include_directories(bench_deforming_throughput PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}/../include")
    set_target_properties(bench_deforming_throughput PROPERTIES CXX_STANDARD 17)
    message(STATUS "Benchmark bench_deforming_throughput enabled")
  endif()

  # FFF scaling: 32^3x8 / 64^3x8 stable_fff vs Engine (docs)
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/bench_fff_scaling.cpp")
    add_executable(bench_fff_scaling bench_fff_scaling.cpp)
    target_link_libraries(bench_fff_scaling PRIVATE ftk2)
    target_include_directories(bench_fff_scaling PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}/../include")
    set_target_properties(bench_fff_scaling PROPERTIES CXX_STANDARD 17)
    message(STATUS "Benchmark bench_fff_scaling enabled")
  endif()

  # CoDATA roofline: POP vs CoDATA intensity/speedup (arXiv:2612.18765)
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/roofline_codata.cpp")
    add_executable(roofline_codata roofline_codata.cpp)
    target_link_libraries(roofline_codata PRIVATE ftk2_particle ftk2)
    target_include_directories(roofline_codata PRIVATE
      "${CMAKE_CURRENT_SOURCE_DIR}/../include")
    set_target_properties(roofline_codata PROPERTIES CXX_STANDARD 17)
    message(STATUS "Benchmark roofline_codata enabled")
  endif()

  # Future benchmarks (placeholders, gated same way):
  # - bench_gpu_speedup.cpp (regular 128^3x100 CPU vs CUDA)
  # - bench_mpi_weak_scaling.cpp (64^3 per rank P=1..16)
  # - bench_streaming_memory.cpp (ITER 57k*16 / W7-X 48M streaming vs bulk)
  # Add them here when implemented; keep integer-geometry only, no float topology.
endif()
