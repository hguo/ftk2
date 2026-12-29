// engine_cpu.cpp -- CPU core of SimplicialEngine (compilation firewall TU).
// Contains: feed, execute, get_complex, extract_*, marching_*, helpers.
// Compiled as a separate object for ccache/incremental benefits.
// Explicit instantiations are centralized in engine_instantiations.cpp
// to avoid ODR duplicates.

#include <ftk2/core/engine_fwd.hpp>
#include <ftk2/core/detail/engine_cpu_impl.hpp>
