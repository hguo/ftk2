cmake_minimum_required(VERSION 3.20)
project(FTK2 VERSION 0.1.0 LANGUAGES C CXX)

# ── C++ standard ──────────────────────────────────────────────────────────
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
add_compile_options(-Wno-deprecated-declarations -Wno-error=deprecated-declarations)

if(APPLE)
  add_compile_definitions(_LIBCPP_DISABLE_AVAILABILITY=1)
endif()

# ── ccache (compilation firewall accelerator) ─────────────────────────────
find_program(CCACHE_PROGRAM ccache)
if(CCACHE_PROGRAM)
  set(CMAKE_C_COMPILER_LAUNCHER "${CCACHE_PROGRAM}" CACHE STRING "ccache launcher for C")
  set(CMAKE_CXX_COMPILER_LAUNCHER "${CCACHE_PROGRAM}" CACHE STRING "ccache launcher for C++")
  set(CMAKE_CUDA_COMPILER_LAUNCHER "${CCACHE_PROGRAM}" CACHE STRING "ccache launcher for CUDA")
  message(STATUS "ccache enabled: ${CCACHE_PROGRAM}")
else()
  message(STATUS "ccache not found -- incremental builds will be slower")
endif()

# ── IPO / LTO (interprocedural optimization) ──────────────────────────────
include(CheckIPOSupported)
check_ipo_supported(RESULT _ipo_supported OUTPUT _ipo_error)
if(_ipo_supported)
  set(CMAKE_INTERPROCEDURAL_OPTIMIZATION_RELEASE ON CACHE BOOL "IPO/LTO in Release")
  message(STATUS "IPO/LTO supported and enabled for Release")
else()
  message(STATUS "IPO/LTO not supported: ${_ipo_error}")
endif()

# ── Developer convenience: FTK2_PREFIX_PATH ───────────────────────────────
if(DEFINED ENV{FTK2_PREFIX_PATH})
  string(REGEX REPLACE ";" ":" _sep ":" "${ENV{FTK2_PREFIX_PATH}}")
  string(REPLACE ":" ";" _prefix_list "${_sep}")
  foreach(_p ${_prefix_list})
    if(EXISTS "${_p}" AND NOT "${_p}" IN_LIST CMAKE_PREFIX_PATH)
      list(APPEND CMAKE_PREFIX_PATH "${_p}")
    endif()
  endforeach()
endif()

if(DEFINED ENV{MPI_ROOT} AND NOT "$ENV{PATH}" MATCHES "mpich")
  set(ENV{PATH} "$ENV{MPI_ROOT}/bin:$ENV{PATH}")
  set(MPI_HOME "$ENV{MPI_ROOT}" CACHE PATH "MPI home")
  set(MPI_ROOT "$ENV{MPI_ROOT}" CACHE PATH "MPI root")
endif()

# ── CUDA (optional, modernized) ───────────────────────────────────────────
option(FTK_ENABLE_CUDA "Enable CUDA acceleration" ON)
if(FTK_ENABLE_CUDA)
  include(CheckLanguage)
  check_language(CUDA)
  if(CMAKE_CUDA_COMPILER)
    enable_language(CUDA)
    find_package(CUDAToolkit QUIET)
    set(CMAKE_CUDA_STANDARD 20)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
      set(CMAKE_CUDA_ARCHITECTURES "70;80;90" CACHE STRING "CUDA architectures")
    endif()
    add_compile_definitions(FTK_HAVE_CUDA=1)
    message(STATUS "CUDA enabled: ${CMAKE_CUDA_COMPILER} archs=${CMAKE_CUDA_ARCHITECTURES}")
  else()
    message(STATUS "CUDA not found -- building CPU-only")
  endif()
endif()

# ── ndarray via FetchContent (modernized) ─────────────────────────────────
include(FetchContent)
option(FTK_FETCH_NDARRAY "Fetch ndarray via FetchContent if not found" ON)
set(FTK_NDARRAY_GIT_REPOSITORY "https://github.com/hguo/ndarray.git" CACHE STRING "ndarray git repository")
set(FTK_NDARRAY_GIT_TAG "main" CACHE STRING "ndarray git tag/branch")

find_package(ndarray QUIET)
if(NOT ndarray_FOUND)
  if(FTK_FETCH_NDARRAY)
    message(STATUS "ndarray not found locally -- fetching via FetchContent from ${FTK_NDARRAY_GIT_REPOSITORY}@${FTK_NDARRAY_GIT_TAG}")
    FetchContent_Declare(
      ndarray
      GIT_REPOSITORY ${FTK_NDARRAY_GIT_REPOSITORY}
      GIT_TAG        ${FTK_NDARRAY_GIT_TAG}
    )
    FetchContent_MakeAvailable(ndarray)
  else()
    message(FATAL_ERROR "ndarray not found. Install it or set FTK_FETCH_NDARRAY=ON, or specify ndarray_DIR / CMAKE_PREFIX_PATH")
  endif()
else()
  message(STATUS "ndarray found: ${ndarray_DIR}")
endif()

# ── OpenMP ────────────────────────────────────────────────────────────────
if(APPLE)
  find_package(OpenMP QUIET)
  if(NOT OpenMP_FOUND)
    find_package(OpenMP REQUIRED)
  endif()
else()
  find_package(OpenMP REQUIRED)
endif()

find_package(yaml-cpp REQUIRED)

# ── MPI (modernized) ──────────────────────────────────────────────────────
option(FTK_ENABLE_MPI "Enable distributed-parallel CCL via MPI" OFF)
if(FTK_ENABLE_MPI)
  find_package(MPI REQUIRED)
  message(STATUS "FTK_ENABLE_MPI=ON -- MPI found: ${MPI_CXX_COMPILER} version ${MPI_CXX_VERSION}")
endif()

# ── FTK2 core library (compilation firewall) ──────────────────────────────
set(FTK2_CORE_SRCS
  src/core/mesh.cpp
  src/core/engine_cpu.cpp
  src/core/engine_streaming.cpp
  src/core/engine_instantiations.cpp
)
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/core/deformed_tet_generator.cpp")
  list(APPEND FTK2_CORE_SRCS src/core/deformed_tet_generator.cpp)
endif()
# CUDA source added only when CUDA is enabled (keeps CPU builds free of nvcc)
if(CMAKE_CUDA_COMPILER)
  list(APPEND FTK2_CORE_SRCS src/core/engine_cuda.cu)
endif()

add_library(ftk2 STATIC ${FTK2_CORE_SRCS})
target_include_directories(ftk2 PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>
)
target_link_libraries(ftk2 PUBLIC ndarray::ndarray OpenMP::OpenMP_CXX yaml-cpp::yaml-cpp)
if(FTK_ENABLE_MPI AND MPI_FOUND)
  target_link_libraries(ftk2 PUBLIC MPI::MPI_CXX)
  target_compile_definitions(ftk2 PUBLIC FTK_HAVE_MPI=1 NDARRAY_HAVE_MPI=1)
endif()

# Per-target IPO override (respects global CMAKE_INTERPROCEDURAL_OPTIMIZATION_RELEASE)
set_target_properties(ftk2 PROPERTIES
  CXX_STANDARD 20
  CXX_STANDARD_REQUIRED ON
  CXX_EXTENSIONS OFF
)

# Numeric kernels (CUDA-accelerated unstructured gradient, etc.)
add_subdirectory(src/numeric)

# IO library (Layer 1.5)
add_subdirectory(src/io)

# Particle tracer library (M4: Stable FFF / particles)
add_subdirectory(src/particle)

# High-level API (Layer 2)
add_subdirectory(src/high_level)

# Benchmarks (M6, optional)
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/benchmarks/CMakeLists.txt")
  add_subdirectory(benchmarks)
endif()

# Tests
enable_testing()
add_subdirectory(tests)

# Examples / ParaView / Python (python ON by default for ecosystem, ParaView opt-in)
option(FTK_ENABLE_EXAMPLES "Build examples" OFF)
option(FTK_ENABLE_PARAVIEW "Build ParaView/VTK filters" OFF)
option(FTK_ENABLE_PYTHON "Build Python bindings (ON by default, fetches pybind11 if needed)" ON)
option(FTK_FETCH_PYBIND11 "Fetch pybind11 via FetchContent if not found" ON)
set(FTK_PYBIND11_GIT_REPOSITORY "https://github.com/pybind/pybind11.git" CACHE STRING "pybind11 git repository")
set(FTK_PYBIND11_GIT_TAG "v2.12.0" CACHE STRING "pybind11 git tag")
if(FTK_ENABLE_EXAMPLES AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/examples/CMakeLists.txt")
  add_subdirectory(examples)
endif()
if(FTK_ENABLE_PARAVIEW AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/paraview/CMakeLists.txt")
  add_subdirectory(paraview)
endif()
if(FTK_ENABLE_PYTHON AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/python/CMakeLists.txt")
  add_subdirectory(python)
endif()

# ── Install + export (modern CMake package) ───────────────────────────────
include(GNUInstallDirs)
include(CMakePackageConfigHelpers)

install(TARGETS ftk2
  EXPORT ftk2Targets
  LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
  ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
  RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
  INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
)
install(DIRECTORY include/ftk2
  DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
  FILES_MATCHING PATTERN "*.hpp" PATTERN "*.hh"
)

# Generate and install package config
write_basic_package_version_file(
  "${CMAKE_CURRENT_BINARY_DIR}/ftk2ConfigVersion.cmake"
  VERSION ${PROJECT_VERSION}
  COMPATIBILITY SameMajorVersion
)
configure_package_config_file(
  "${CMAKE_CURRENT_SOURCE_DIR}/cmake/ftk2Config.cmake.in"
  "${CMAKE_CURRENT_BINARY_DIR}/ftk2Config.cmake"
  INSTALL_DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/ftk2
)
install(FILES
  "${CMAKE_CURRENT_BINARY_DIR}/ftk2Config.cmake"
  "${CMAKE_CURRENT_BINARY_DIR}/ftk2ConfigVersion.cmake"
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/ftk2
)
install(EXPORT ftk2Targets
  FILE ftk2Targets.cmake
  NAMESPACE ftk2::
  DESTINATION ${CMAKE_INSTALL_LIBDIR}/cmake/ftk2
)
