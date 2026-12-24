# FTK2 ParaView / VTK filter module
#
# Two build modes:
#   1) ParaView plugin  — when ParaView is found (ParaView_DIR set).
#      Produces a loadable .so via paraview_add_plugin().
#   2) Standalone VTK   — when only VTK is found.
#      Produces static library ftk2_vtk_filters + optional test.
# If neither is found, this directory is a no-op.
#
# SDK validation:
#   -DParaView_DIR=/path/to/paraview/lib/cmake/paraview-5.11 \
#   -DFTK_ENABLE_PARAVIEW=ON -DFTK_ENABLE_PARAVIEW_PLUGIN=ON
# will verify paraview_add_plugin exists and the plugin configures.
# CI documents this in docs/PARAVIEW_INTEGRATION.md.

cmake_minimum_required(VERSION 3.15)

# ---------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------
option(FTK_ENABLE_PARAVIEW_PLUGIN "Validate ParaView plugin configures (requires ParaView_DIR)" OFF)

# ---------------------------------------------------------------------------
# Dependencies — all optional / QUIET so the main project never fails
# unless FTK_ENABLE_PARAVIEW_PLUGIN is ON (then ParaView is required).
# ---------------------------------------------------------------------------
find_package(VTK QUIET COMPONENTS
  CommonCore CommonDataModel CommonExecutionModel
  FiltersCore FiltersGeneral
  IOXML
)

# ParaView is optional; gate plugin build on it. When FTK_ENABLE_PARAVIEW_PLUGIN
# is ON we require it to validate the SDK.
if(FTK_ENABLE_PARAVIEW_PLUGIN)
  find_package(ParaView REQUIRED)
  if(NOT ParaView_FOUND)
    message(FATAL_ERROR "FTK_ENABLE_PARAVIEW_PLUGIN=ON but ParaView not found. Set -DParaView_DIR=/path/to/paraview/lib/cmake/paraview-5.x")
  endif()
  if(NOT COMMAND paraview_add_plugin)
    message(FATAL_ERROR "ParaView found but paraview_add_plugin() not available — check ParaView SDK install (requires ParaView 5.10+ with plugin support)")
  endif()
  message(STATUS "ParaView SDK validation: paraview_add_plugin available (ParaView ${ParaView_VERSION}) — FTK_ENABLE_PARAVIEW_PLUGIN=ON")
else()
  find_package(ParaView QUIET)
endif()

# We need the FTK2 core headers + ndarray.  If this file is included via
# the top-level add_subdirectory(), those are already available.  When built
# standalone (ctest of paraview/ alone) we try to locate them.
if(NOT TARGET ftk2)
  find_package(ftk2 QUIET)
  find_package(ndarray QUIET)
endif()

# ---------------------------------------------------------------------------
# Case 1: ParaView plugin
# ---------------------------------------------------------------------------
if(ParaView_FOUND)
  message(STATUS "ParaView found (${ParaView_VERSION}) — building FTK2 ParaView plugin")

  if(NOT COMMAND paraview_add_plugin)
    message(WARNING "ParaView found but paraview_add_plugin() missing — falling back to standalone VTK filters")
  else()

  # ParaView plugins require a VTK module to hold the filter classes.
  if(NOT PARAVIEW_USE_QT)
    # Ensure we have a GUI-less build fallback
  endif()

  # Create a VTK module for the filters (required by paraview_add_plugin)
  vtk_module_add_module(FTK2VTKFilters
    SOURCES
      vtkFTK2CriticalPointFilter.cxx
      vtkFTK2LevelSetFilter.cxx
    HEADERS
      vtkFTK2CriticalPointFilter.h
      vtkFTK2LevelSetFilter.h
  )
  vtk_module_link(FTK2VTKFilters
    PUBLIC
      VTK::CommonCore
      VTK::CommonDataModel
      VTK::CommonExecutionModel
      VTK::FiltersCore
  )

  if(TARGET ftk2)
    vtk_module_link(FTK2VTKFilters PUBLIC ftk2)
  endif()
  if(TARGET ndarray::ndarray)
    vtk_module_link(FTK2VTKFilters PUBLIC ndarray::ndarray)
  endif()

  target_include_directories(FTK2VTKFilters PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/../include>
  )

  paraview_add_plugin(FTK2ParaViewPlugin
    VERSION "0.1.0"
    UI_INTERFACES
    SOURCES
      vtkFTK2CriticalPointFilter.cxx
      vtkFTK2LevelSetFilter.cxx
    SERVER_MANAGER_XML FTK2Filters.xml
    MODULES FTK2VTKFilters
    MODULE_FILES "${CMAKE_CURRENT_SOURCE_DIR}/vtk.module"
  )

  # vtk.module descriptor for the plugin's VTK module
  if(NOT EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/vtk.module")
    file(WRITE "${CMAKE_CURRENT_SOURCE_DIR}/vtk.module"
      "NAME\n  FTK2VTKFilters\n"
      "LIBRARY_NAME\n  ftk2vtkfilters\n"
    )
  endif()

  # Smoke: ensure plugin target was created
  if(TARGET FTK2ParaViewPlugin)
    message(STATUS "ParaView plugin target FTK2ParaViewPlugin configured successfully")
    if(FTK_ENABLE_PARAVIEW_PLUGIN)
      add_test(NAME test_paraview_plugin_configures
        COMMAND ${CMAKE_COMMAND} -E echo "ParaView plugin FTK2ParaViewPlugin configured (ParaView ${ParaView_VERSION})")
      set_tests_properties(test_paraview_plugin_configures PROPERTIES
        LABELS "paraview;plugin")
    endif()
  endif()

  endif() # COMMAND paraview_add_plugin

# ---------------------------------------------------------------------------
# Case 2: Standalone VTK filters (no ParaView, but VTK available)
# ---------------------------------------------------------------------------
elseif(VTK_FOUND)
  message(STATUS "VTK found (${VTK_VERSION}) — building standalone FTK2 VTK filters")

  add_library(ftk2_vtk_filters STATIC
    vtkFTK2CriticalPointFilter.cxx
    vtkFTK2LevelSetFilter.cxx
  )

  target_include_directories(ftk2_vtk_filters PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/../include>
    $<INSTALL_INTERFACE:include>
  )

  target_link_libraries(ftk2_vtk_filters PUBLIC
    VTK::CommonCore
    VTK::CommonDataModel
    VTK::CommonExecutionModel
    VTK::FiltersCore
    VTK::FiltersGeneral
    VTK::IOXML
  )

  if(TARGET ftk2)
    target_link_libraries(ftk2_vtk_filters PUBLIC ftk2)
  endif()
  if(TARGET ndarray::ndarray)
    target_link_libraries(ftk2_vtk_filters PUBLIC ndarray::ndarray)
  endif()

  target_compile_features(ftk2_vtk_filters PUBLIC cxx_std_17)

  # Optional smoke test (built whenever standalone VTK filters are enabled)
  if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/test_filters.cpp")
    add_executable(test_ftk2_vtk_filters test_filters.cpp)
    target_link_libraries(test_ftk2_vtk_filters PRIVATE ftk2_vtk_filters)
    add_test(NAME test_ftk2_vtk_filters COMMAND test_ftk2_vtk_filters)
  endif()

  if(FTK_ENABLE_PARAVIEW_PLUGIN)
    message(WARNING "FTK_ENABLE_PARAVIEW_PLUGIN=ON but ParaView not found — only standalone VTK filters built. Set ParaView_DIR to validate plugin.")
  endif()

else()
  message(STATUS "Neither ParaView nor VTK found — skipping FTK2 ParaView/VTK filters")
  if(FTK_ENABLE_PARAVIEW_PLUGIN)
    message(FATAL_ERROR "FTK_ENABLE_PARAVIEW_PLUGIN=ON but neither ParaView nor VTK found")
  endif()
endif()
