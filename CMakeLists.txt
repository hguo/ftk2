cmake_minimum_required(VERSION 3.15)
project(FTK2 VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
add_compile_options(-Wno-deprecated-declarations -Wno-error=deprecated-declarations)

# Workaround for newer Apple SDK libc++ availability issues
if(APPLE)
  add_compile_definitions(_LIBCPP_DISABLE_AVAILABILITY=1)
endif()

# Developer convenience: augment prefix path from FTK2_PREFIX_PATH env var
# (separate entries by ':' or ';'). Example:
#   export FTK2_PREFIX_PATH="/opt/local;/usr/local;/opt/homebrew"
if(DEFINED ENV{FTK2_PREFIX_PATH})
  string(REGEX REPLACE ";" ":" _sep ":" "${ENV{FTK2_PREFIX_PATH}}")
  string(REPLACE ":" ";" _prefix_list "${_sep}")
  foreach(_p ${_prefix_list})
    if(EXISTS "${_p}" AND NOT "${_p}" IN_LIST CMAKE_PREFIX_PATH)
      list(APPEND CMAKE_PREFIX_PATH "${_p}")
    endif()
  endforeach()
endif()

# Ensure MPICH is found for ndarray's MPI dep: augment PATH and set hints
if(DEFINED ENV{MPI_ROOT} AND NOT "$ENV{PATH}" MATCHES "mpich")
  set(ENV{PATH} "$ENV{MPI_ROOT}/bin:$ENV{PATH}")
  set(MPI_HOME "$ENV{MPI_ROOT}" CACHE PATH "MPI home")
  set(MPI_ROOT "$ENV{MPI_ROOT}" CACHE PATH "MPI root")
endif()

include(CheckLanguage)
check_language(CUDA)
if(CMAKE_CUDA_COMPILER)
    enable_language(CUDA)
    find_package(CUDAToolkit)
    set(CMAKE_CUDA_STANDARD 20)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    add_definitions(-DFTK_HAVE_CUDA=1)
endif()

# Find ndarray (use -Dndarray_DIR=... or -DCMAKE_PREFIX_PATH=... to specify the path)
# Consumers needing PNetCDF headers: set PNETCDF_INCLUDE_DIRS / PKG_CONFIG_EXECUTABLE
# before configuring, e.g. via -DPNETCDF_INCLUDE_DIRS=/path/to/pnetcdf/include.
find_package(ndarray REQUIRED)
# OpenMP on AppleClang needs llvm libomp
if(APPLE)
  find_package(OpenMP QUIET)
  if(NOT OpenMP_FOUND)
    find_package(OpenMP REQUIRED)
  endif()
else()
  find_package(OpenMP REQUIRED)
endif()
find_package(yaml-cpp REQUIRED)

# Python bindings need PIC for shared module linking against static libs
option(FTK_ENABLE_PYTHON "Build Python bindings" OFF)
if(FTK_ENABLE_PYTHON)
  set(CMAKE_POSITION_INDEPENDENT_CODE ON)
endif()

# MPI / distributed support (Milestone 3, arXiv:2003.02351)
option(FTK_ENABLE_MPI "Enable distributed-parallel CCL via MPI" OFF)
if(FTK_ENABLE_MPI)
    find_package(MPI REQUIRED)
    if(MPI_FOUND)
        message(STATUS "FTK_ENABLE_MPI=ON -- MPI found: ${MPI_CXX_COMPILER}")
    endif()
endif()

# FTK2 library - include deforming generator when present (M4, integrate-deforming)
set(FTK2_CORE_SRCS src/core/mesh.cpp)
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/src/core/deformed_tet_generator.cpp")
  list(APPEND FTK2_CORE_SRCS src/core/deformed_tet_generator.cpp)
endif()
add_library(ftk2 STATIC ${FTK2_CORE_SRCS})
target_include_directories(ftk2 PUBLIC 
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)
target_link_libraries(ftk2 PUBLIC ndarray::ndarray OpenMP::OpenMP_CXX yaml-cpp::yaml-cpp)
if(FTK_ENABLE_MPI AND MPI_FOUND)
    target_link_libraries(ftk2 PUBLIC MPI::MPI_CXX)
    target_compile_definitions(ftk2 PUBLIC FTK_HAVE_MPI=1)
endif()

# Numeric kernels (CUDA-accelerated unstructured gradient, etc.)
add_subdirectory(src/numeric)

# IO library (Layer 1.5) - feature complex output writers
add_subdirectory(src/io)

# Particle tracer library (M4: Stable FFF / particles)
add_subdirectory(src/particle)

# High-level API (Layer 2)
add_subdirectory(src/high_level)

# Benchmarks (M6, optional; enabled with -DFTK_ENABLE_BENCHMARKS=ON)
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/benchmarks/CMakeLists.txt")
  add_subdirectory(benchmarks)
endif()

# Tests
enable_testing()
add_subdirectory(tests)

# Examples / ParaView / Python are optional and disabled by default for CI parity
# Enable manually: cmake -DFTK_ENABLE_EXAMPLES=ON -DFTK_ENABLE_PARAVIEW=ON -DFTK_ENABLE_PYTHON=ON
# ParaView plugin validation: cmake -DParaView_DIR=/path/to/paraview -DFTK_ENABLE_PARAVIEW=ON -DFTK_ENABLE_PARAVIEW_PLUGIN=ON
option(FTK_ENABLE_EXAMPLES "Build examples" OFF)
option(FTK_ENABLE_PARAVIEW "Build ParaView/VTK filters" OFF)
option(FTK_ENABLE_PARAVIEW_PLUGIN "Validate ParaView plugin configures (requires ParaView_DIR)" OFF)
if(FTK_ENABLE_EXAMPLES AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/examples/CMakeLists.txt")
  add_subdirectory(examples)
endif()
if(FTK_ENABLE_PARAVIEW AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/paraview/CMakeLists.txt")
  add_subdirectory(paraview)
endif()
if(FTK_ENABLE_PYTHON AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/python/CMakeLists.txt")
  add_subdirectory(python)
endif()
