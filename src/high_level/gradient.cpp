#include <ftk2/high_level/gradient.hpp>

// Header-only implementation; this TU ensures the header compiles standalone.
namespace ftk2 {
// Explicit instantiations for common types
template ftk::ndarray<float> compute_gradient_2d<float>(const ftk::ndarray<float>&, const std::vector<double>&);
template ftk::ndarray<double> compute_gradient_2d<double>(const ftk::ndarray<double>&, const std::vector<double>&);
template ftk::ndarray<float> compute_gradient_3d<float>(const ftk::ndarray<float>&, const std::vector<double>&);
template ftk::ndarray<double> compute_gradient_3d<double>(const ftk::ndarray<double>&, const std::vector<double>&);
template ftk::ndarray<float> compute_gradient<float>(const ftk::ndarray<float>&, const std::vector<double>&);
template ftk::ndarray<double> compute_gradient<double>(const ftk::ndarray<double>&, const std::vector<double>&);
} // namespace ftk2
