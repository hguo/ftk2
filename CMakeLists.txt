cmake_minimum_required(VERSION 3.15)
project(FTK2 VERSION 0.1.0 LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
add_compile_options(-Wno-deprecated-declarations -Wno-error=deprecated-declarations)

# Workaround for newer Apple SDK libc++ availability issues
if(APPLE)
  add_compile_definitions(_LIBCPP_DISABLE_AVAILABILITY=1)
endif()

include(CheckLanguage)
check_language(CUDA)
if(CMAKE_CUDA_COMPILER)
    enable_language(CUDA)
    find_package (CUDAToolkit)
    set(CMAKE_CUDA_STANDARD 17)
    set(CMAKE_CUDA_STANDARD_REQUIRED ON)
    add_definitions(-DFTK_HAVE_CUDA=1)
endif()

# Find ndarray (use -Dndarray_DIR=... or -DCMAKE_PREFIX_PATH=... to specify the path)
find_package(ndarray REQUIRED)
find_package(OpenMP REQUIRED)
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

# Examples
add_subdirectory(examples)
