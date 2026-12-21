# Python bindings for FTK2 - gated on pybind11 availability
# Usage:
#   Option 1: system pybind11 via find_package
#     cmake -Dpybind11_DIR=/path/to/pybind11/share/cmake/pybind11 ..
#   Option 2: pip-installed pybind11
#     pip install pybind11
#     cmake -DPython3_EXECUTABLE=$(which python3) ..
#   Option 3: vendored pybind11 submodule (not required)

# Respect -Dpybind11_DIR if provided
if(DEFINED pybind11_DIR AND NOT pybind11_DIR STREQUAL "")
    list(APPEND CMAKE_PREFIX_PATH "${pybind11_DIR}")
    # Also try parent of pybind11_DIR (share/cmake -> share)
    get_filename_component(_pyprefix "${pybind11_DIR}" DIRECTORY)
    list(APPEND CMAKE_PREFIX_PATH "${_pyprefix}")
endif()

# Try to find pybind11 quietly; if not found, skip python bindings
find_package(pybind11 QUIET CONFIG)

if(NOT pybind11_FOUND)
    # Fallback: try via pip's cmake dir (use python3 from PATH or Python3_EXECUTABLE)
    if(DEFINED Python3_EXECUTABLE)
        set(_py_cmd "${Python3_EXECUTABLE}")
    else()
        set(_py_cmd "python3")
    endif()
    execute_process(
        COMMAND ${_py_cmd} -c "import pybind11; print(pybind11.get_cmake_dir())"
        OUTPUT_VARIABLE _pybind11_cmake_dir
        OUTPUT_STRIP_TRAILING_WHITESPACE
        ERROR_QUIET
    )
    if(_pybind11_cmake_dir)
        list(APPEND CMAKE_PREFIX_PATH "${_pybind11_cmake_dir}")
        find_package(pybind11 QUIET CONFIG)
    endif()
endif()

if(NOT pybind11_FOUND)
    message(STATUS "pybind11 not found - skipping Python bindings (PyFTK2)")
    message(STATUS "  To enable: pip install pybind11  or  -Dpybind11_DIR=<path>")
    return()
endif()

message(STATUS "pybind11 found (v${pybind11_VERSION}) - building PyFTK2 bindings")

pybind11_add_module(_ftk2
    src/bindings.cpp
)

target_link_libraries(_ftk2 PRIVATE ftk2 ftk2_high_level)
target_include_directories(_ftk2 PRIVATE
    ${CMAKE_SOURCE_DIR}/include
)

# Require C++17
target_compile_features(_ftk2 PRIVATE cxx_std_17)

# Install the extension next to python/ftk2 package
# When building via pip (pyproject.toml), scikit-build will handle placement;
# for plain cmake, install to python/ftk2/
install(TARGETS _ftk2
    DESTINATION python/ftk2
)
install(FILES ftk2/__init__.py
    DESTINATION python/ftk2
)

# Helpful status
message(STATUS "  Python bindings will be installed to: ${CMAKE_INSTALL_PREFIX}/python/ftk2")
