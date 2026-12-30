# src/numeric - numeric kernels (CUDA accelerated, compiled by nvcc only when CUDA is found).
if(CMAKE_CUDA_COMPILER)
    target_sources(ftk2 PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/unstructured_gradient_cuda.cu)
    # unstructured_gpu_extrusion.cu excluded in gpu-portable: engine.hpp CUDA path
    # broken on base codata-new3; will be re-enabled after engine.hpp Kokkos port.
    # See docs/GPU_PORTABLE_ROADMAP.md §3 — split pipeline fixes this.
endif()
