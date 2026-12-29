#pragma once
// engine.hpp -- Backward-compatible shim for SimplicialEngine.
// New code should include engine_fwd.hpp directly for faster compilation
// (compilation firewall via extern template). This header retains the
// full inline definitions for API compatibility with existing TUs.

#include <ftk2/core/engine_fwd.hpp>
#include <ftk2/core/detail/engine_cpu_impl.hpp>
#include <ftk2/core/detail/engine_streaming_impl.hpp>

// CUDA impl is only needed when compiling with nvcc; regular C++ TUs
// don't need it (and shouldn't include cuda_runtime.h).
#if FTK_HAVE_CUDA && defined(__CUDACC__)
#include <ftk2/core/detail/engine_cuda_impl.hpp>
#endif
