# src/numeric - numeric kernels (CUDA accelerated, compiled by nvcc only when CUDA is found).
#
# The unstructured least-squares gradient CUDA implementation lives here.
# It is added to the ftk2 library only when a CUDA compiler is available;
# otherwise the header's CPU fallback is used and non-CUDA builds are unaffected.
if(CMAKE_CUDA_COMPILER)
    target_sources(ftk2 PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/unstructured_gradient_cuda.cu)
endif()
