# src/numeric - numeric kernels (CUDA accelerated, compiled by nvcc only when CUDA is found).
if(CMAKE_CUDA_COMPILER)
    target_sources(ftk2 PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/unstructured_gradient_cuda.cu
        ${CMAKE_CURRENT_SOURCE_DIR}/unstructured_gpu_extrusion.cu)
endif()
