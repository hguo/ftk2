// engine_instantiations.cpp -- Centralized explicit instantiations for SimplicialEngine.
// This TU pulls in ALL method definitions and emits the 12 hot combos
// (float/double x 6 predicates: CP2, CP3, Contour, Fiber, ExactPV, CriticalLine).
// It is the single definition site for these symbols; lib consumers link here.
//
// The firewall split (engine_fwd.hpp + extern template) ensures consumer TUs
// do not implicitly instantiate these combos.

#include <ftk2/core/engine_fwd.hpp>
#include <ftk2/core/detail/engine_cpu_impl.hpp>
#include <ftk2/core/detail/engine_streaming_impl.hpp>
#if FTK_HAVE_CUDA && defined(__CUDACC__)
#include <ftk2/core/detail/engine_cuda_impl.hpp>
#endif

namespace ftk2 {

// CP2 — 2D critical points
template class SimplicialEngine<float,  CriticalPointPredicate<2, float>>;
template class SimplicialEngine<double, CriticalPointPredicate<2, double>>;
// CP3 — 3D critical points
template class SimplicialEngine<float,  CriticalPointPredicate<3, float>>;
template class SimplicialEngine<double, CriticalPointPredicate<3, double>>;
// Contour (m=1)
template class SimplicialEngine<float,  ContourPredicate<float>>;
template class SimplicialEngine<double, ContourPredicate<double>>;
// Fiber (m=2)
template class SimplicialEngine<float,  FiberPredicate<float>>;
template class SimplicialEngine<double, FiberPredicate<double>>;
// ExactPV (m=2, 6-component exact predicate)
template class SimplicialEngine<float,  ExactPVPredicate<float>>;
template class SimplicialEngine<double, ExactPVPredicate<double>>;
// CriticalLine (m=2)
template class SimplicialEngine<float,  CriticalLinePredicate<float>>;
template class SimplicialEngine<double, CriticalLinePredicate<double>>;

} // namespace ftk2
