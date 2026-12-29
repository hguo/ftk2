// engine_cuda.cu -- CUDA execution of SimplicialEngine.
// Contains: execute_cuda*, execute_cuda_streaming* for regular/unstructured/extruded.
// Part of the compilation firewall: compiled only when CUDA is available.
// Explicit instantiations centralized in engine_instantiations.cpp.

#include <ftk2/core/engine_fwd.hpp>
#include <ftk2/core/detail/engine_cuda_impl.hpp>
