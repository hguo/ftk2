# Python bindings for FTK2 - pybind11 via FetchContent (ON by default)
# FTK_ENABLE_PYTHON=ON by default (ecosystem). Disable with -DFTK_ENABLE_PYTHON=OFF.
# pybind11 resolution order:
#   1) system find_package(pybind11 CONFIG)
#   2) pip's cmake dir (python -m pybind11 --cmakedir)
#   3) FetchContent fetch from FTK_PYBIND11_GIT_REPOSITORY@v2.12.0 (if FTK_FETCH_PYBIND11=ON)
# To force system only: -DFTK_FETCH_PYBIND11=OFF

# Respect -Dpybind11_DIR if provided
if(DEFINED pybind11_DIR AND NOT pybind11_DIR STREQUAL "")
    list(APPEND CMAKE_PREFIX_PATH "${pybind11_DIR}")
    get_filename_component(_pyprefix "${pybind11_DIR}" DIRECTORY)
    list(APPEND CMAKE_PREFIX_PATH "${_pyprefix}")
endif()

# 1) Try system config
find_package(pybind11 QUIET CONFIG)

# 2) Fallback: pip's cmake dir
if(NOT pybind11_FOUND)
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
        if(pybind11_FOUND)
            message(STATUS "pybind11 found via pip at ${_pybind11_cmake_dir} (v${pybind11_VERSION})")
        endif()
    endif()
endif()

# 3) Fallback: FetchContent (enables python ON by default without manual install)
if(NOT pybind11_FOUND)
    if(FTK_FETCH_PYBIND11)
        message(STATUS "pybind11 not found locally -- fetching via FetchContent ${FTK_PYBIND11_GIT_REPOSITORY}@${FTK_PYBIND11_GIT_TAG}")
        include(FetchContent)
        FetchContent_Declare(
            pybind11
            GIT_REPOSITORY ${FTK_PYBIND11_GIT_REPOSITORY}
            GIT_TAG        ${FTK_PYBIND11_GIT_TAG}
        )
        FetchContent_MakeAvailable(pybind11)
        message(STATUS "pybind11 fetched (v${pybind11_VERSION}) -- building PyFTK2 bindings")
    else()
        message(STATUS "pybind11 not found - skipping Python bindings (PyFTK2)")
        message(STATUS "  To enable: pip install pybind11  or  -Dpybind11_DIR=<path>  or  -DFTK_FETCH_PYBIND11=ON")
        return()
    endif()
else()
    message(STATUS "pybind11 found (v${pybind11_VERSION}) - building PyFTK2 bindings")
endif()

pybind11_add_module(_ftk2
    src/bindings.cpp
)

target_link_libraries(_ftk2 PRIVATE ftk2 ftk2_high_level)
target_include_directories(_ftk2 PRIVATE
    ${CMAKE_SOURCE_DIR}/include
)

target_compile_features(_ftk2 PRIVATE cxx_std_17)

# ── Install: extension + pure-Python package + examples ────────────────
install(TARGETS _ftk2
    DESTINATION python/ftk2
)
# Install all pure-Python sources (including new BatchMlerp / distributed streaming helpers)
install(DIRECTORY ftk2/
    DESTINATION python/ftk2
    FILES_MATCHING PATTERN "*.py"
)
# Install tutorial-adjacent examples (codata_demo.py etc.)
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/examples/codata_demo.py")
    install(FILES examples/codata_demo.py
        DESTINATION python/examples
    )
    install(DIRECTORY examples/
        DESTINATION python/examples
        FILES_MATCHING PATTERN "*.py" PATTERN "*.ipynb"
    )
endif()

message(STATUS "  Python bindings will be installed to: ${CMAKE_INSTALL_PREFIX}/python/ftk2")
message(STATUS "  Python examples will be installed to: ${CMAKE_INSTALL_PREFIX}/python/examples")
message(STATUS "  Disable with: cmake -DFTK_ENABLE_PYTHON=OFF")

# ── pytest integration (ctest) ─────────────────────────────────────────
find_package(Python3 COMPONENTS Interpreter QUIET)
if(Python3_FOUND)
    # Discover pytest; CTest runs `python -m pytest python/tests -v` from source dir.
    # This test always runs (no native extension required) — fallback mode tested.
    add_test(NAME test_python_pytest
        COMMAND ${Python3_EXECUTABLE} -m pytest ${CMAKE_CURRENT_SOURCE_DIR}/tests -v
        WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}
    )
    set_tests_properties(test_python_pytest PROPERTIES
        LABELS "python;ecosystem"
        TIMEOUT 60
    )
endif()
