cmake_minimum_required(VERSION 3.15)
project(FTK2 VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
add_compile_options(-Wno-deprecated-declarations -Wno-error=deprecated-declarations)

# Workaround for newer Apple SDK libc++ availability issues
if(APPLE)
  add_compile_definitions(_LIBCPP_DISABLE_AVAILABILITY=1)
endif()

# Developer convenience: augment prefix path with known local installs
# NOTE: ndarray-ftk2-dev (built from ftk2-integration branch with VTK zero-copy
# + stream hardening) takes precedence over the released 0.0.3 when present.
foreach(_p
    "/Users/guo.2154/local/ndarray-ftk2-dev"
    "/Users/guo.2154/local/llvm-17.0.1"
    "/Users/guo.2154/local/mpich-5.0.0"
    "/Users/guo.2154/local/yaml-cpp-0.8.0"
    "/Users/guo.2154/local/hdf5-1.14.6-mpich-5.0.0"
    "/Users/guo.2154/local/hdf5-1.14.6"
    "/Users/guo.2154/local/netcdf-c-4.9.3-pnetcdf-1.14.1-hdf5-1.14.6-mpich-5.0.0"
    "/Users/guo.2154/local/vtk-9.4.2"
    "/Users/guo.2154/local/ndarray-0.0.3-netcdf-c-4.9.3-pnetcdf-1.14.1-hdf5-1.14.6-mpich-5.0.0"
    "/Users/guo.2154/local/pnetcdf-1.14.1"
)
  if(EXISTS "${_p}" AND NOT "${_p}" IN_LIST CMAKE_PREFIX_PATH)
    list(APPEND CMAKE_PREFIX_PATH "${_p}")
  endif()
endforeach()
# Ensure MPICH is found for ndarray's MPI dep: augment PATH and set hints
if(EXISTS "/Users/guo.2154/local/mpich-5.0.0/bin/mpiexec")
  if(NOT "$ENV{PATH}" MATCHES "mpich-5.0.0")
    set(ENV{PATH} "/Users/guo.2154/local/mpich-5.0.0/bin:$ENV{PATH}")
  endif()
  set(MPI_HOME "/Users/guo.2154/local/mpich-5.0.0" CACHE PATH "MPI home")
  set(MPI_ROOT "/Users/guo.2154/local/mpich-5.0.0" CACHE PATH "MPI root")
endif()

include(CheckLanguage)
check_language(CUDA)
if(CMAKE_CUDA_COMPILER)
    enable_language(CUDA)
    find_package(CUDAToolkit)
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    add_definitions(-DFTK_HAVE_CUDA=1)
endif()

# Find ndarray (use -Dndarray_DIR=... or -DCMAKE_PREFIX_PATH=... to specify the path)
find_package(ndarray REQUIRED)
# OpenMP on AppleClang needs llvm libomp
if(APPLE)
  find_package(OpenMP QUIET)
  if(NOT OpenMP_FOUND)
    if(EXISTS "/Users/guo.2154/local/llvm-17.0.1/lib/libomp.dylib")
      set(OpenMP_C_FLAGS "-Xclang -fopenmp -I/Users/guo.2154/local/llvm-17.0.1/include" CACHE STRING "OpenMP C flags")
      set(OpenMP_CXX_FLAGS "-Xclang -fopenmp -I/Users/guo.2154/local/llvm-17.0.1/include" CACHE STRING "OpenMP CXX flags")
      set(OpenMP_C_LIB_NAMES "omp" CACHE STRING "OpenMP C lib names")
      set(OpenMP_CXX_LIB_NAMES "omp" CACHE STRING "OpenMP CXX lib names")
      set(OpenMP_omp_LIBRARY "/Users/guo.2154/local/llvm-17.0.1/lib/libomp.dylib" CACHE FILEPATH "OpenMP omp library")
      find_package(OpenMP REQUIRED)
    else()
      find_package(OpenMP REQUIRED)
    endif()
  endif()
else()
  find_package(OpenMP REQUIRED)
endif()
find_package(yaml-cpp REQUIRED)

# MPI / distributed support (Milestone 3, arXiv:2003.02351)
option(FTK_ENABLE_MPI "Enable distributed-parallel CCL via MPI" OFF)
if(FTK_ENABLE_MPI)
    find_package(MPI REQUIRED)
    if(MPI_FOUND)
        message(STATUS "FTK_ENABLE_MPI=ON -- MPI found: ${MPI_CXX_COMPILER}")
    endif()
endif()

# FTK2 library
add_library(ftk2 STATIC
    src/core/mesh.cpp
)
target_include_directories(ftk2 PUBLIC 
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)
target_link_libraries(ftk2 PUBLIC ndarray::ndarray OpenMP::OpenMP_CXX yaml-cpp::yaml-cpp)
if(FTK_ENABLE_MPI AND MPI_FOUND)
    target_link_libraries(ftk2 PUBLIC MPI::MPI_CXX)
    target_compile_definitions(ftk2 PUBLIC FTK_HAVE_MPI=1)
endif()

# High-level API (Layer 2)
add_subdirectory(src/high_level)

# Tests
enable_testing()
add_subdirectory(tests)

# Examples / ParaView / Python are optional and disabled by default for CI parity
# Enable manually: cmake -DFTK_ENABLE_EXAMPLES=ON -DFTK_ENABLE_PARAVIEW=ON -DFTK_ENABLE_PYTHON=ON
option(FTK_ENABLE_EXAMPLES "Build examples" OFF)
option(FTK_ENABLE_PARAVIEW "Build ParaView/VTK filters" OFF)
option(FTK_ENABLE_PYTHON "Build Python bindings" OFF)
if(FTK_ENABLE_EXAMPLES AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/examples/CMakeLists.txt")
  add_subdirectory(examples)
endif()
if(FTK_ENABLE_PARAVIEW AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/paraview/CMakeLists.txt")
  add_subdirectory(paraview)
endif()
if(FTK_ENABLE_PYTHON AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/python/CMakeLists.txt")
  add_subdirectory(python)
endif()
