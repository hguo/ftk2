// engine_streaming.cpp -- Streaming execution of SimplicialEngine.
// Contains: execute_stream (2-timestep sliding window).
// Part of the compilation firewall: compiled separately for
// incremental build benefits (touching streaming logic does not
// recompile CPU core). Explicit instantiations centralized in
// engine_instantiations.cpp.

#include <ftk2/core/engine_fwd.hpp>
#include <ftk2/core/detail/engine_streaming_impl.hpp>
