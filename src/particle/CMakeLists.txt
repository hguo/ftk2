# FTK2 Particle Tracer library (M4: Stable FFF / particles + CoDATA GPU)

add_library(ftk2_particle STATIC
    particle_tracer.cpp
    codata_tracer.cpp
)

target_include_directories(ftk2_particle PUBLIC
    $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>
)

target_link_libraries(ftk2_particle PUBLIC
    ndarray::ndarray
    ftk2
)

target_compile_features(ftk2_particle PUBLIC cxx_std_17)

# CoDATA GPU kernel — compiled by nvcc only when CUDA is available
if(CMAKE_CUDA_COMPILER)
    target_sources(ftk2_particle PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/codata_particle_cuda.cu
    )
    set_source_files_properties(${CMAKE_CURRENT_SOURCE_DIR}/codata_particle_cuda.cu
        PROPERTIES LANGUAGE CUDA)
endif()

# Installation
install(TARGETS ftk2_particle
    EXPORT ftk2Targets
    LIBRARY DESTINATION lib
    ARCHIVE DESTINATION lib
    RUNTIME DESTINATION bin
)

# Install headers
install(DIRECTORY ${PROJECT_SOURCE_DIR}/include/ftk2/particle
    DESTINATION include/ftk2
    FILES_MATCHING PATTERN "*.hpp"
)
