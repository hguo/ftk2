# FTK2 IO library

add_library(ftk2_io STATIC
    feature_writer.cpp
)

target_include_directories(ftk2_io PUBLIC
    $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)

# Optional HDF5 support
find_package(HDF5 QUIET)
if(HDF5_FOUND)
    message(STATUS "HDF5 found - enabling HDF5 output in IO library")
    target_compile_definitions(ftk2_io PUBLIC FTK_HAVE_HDF5=1)
    target_link_libraries(ftk2_io PUBLIC HDF5::HDF5)
endif()

# Optional NetCDF support
find_package(NetCDF QUIET)
if(NetCDF_FOUND)
    message(STATUS "NetCDF found - enabling NetCDF output in IO library")
    target_compile_definitions(ftk2_io PUBLIC FTK_HAVE_NETCDF=1)
    if(TARGET NetCDF::NetCDF)
        target_link_libraries(ftk2_io PUBLIC NetCDF::NetCDF)
    else()
        target_link_libraries(ftk2_io PUBLIC ${NetCDF_LIBRARIES})
    endif()
endif()

target_link_libraries(ftk2_io PUBLIC
    ndarray::ndarray
    yaml-cpp::yaml-cpp
)

target_compile_features(ftk2_io PUBLIC cxx_std_17)

# Installation
install(TARGETS ftk2_io
    EXPORT ftk2Targets
    LIBRARY DESTINATION lib
    ARCHIVE DESTINATION lib
    RUNTIME DESTINATION bin
)

# Install headers
install(DIRECTORY ${PROJECT_SOURCE_DIR}/include/ftk2/io
    DESTINATION include/ftk2
    FILES_MATCHING PATTERN "*.hpp"
)
