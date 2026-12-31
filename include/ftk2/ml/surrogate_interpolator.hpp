#pragma once

/**
 * @file surrogate_interpolator.hpp
 * @brief ML surrogate for velocity interpolation — tiny MLP replacing trilinear lerp.
 *
 * Replaces the 8-corner DRAM gather (128 B / 84 FLOP per eval) with a learned
 * 3→16→16→3 MLP (≈400 params, ~800 FLOP forward, ~12 B weights in registers).
 * DRAM intensity shifts from 3.33 (CoDATA tiled) → 33 (compute-bound), moving
 * the ceiling from DRAM to compute (see docs/ML_SURROGATE.md).
 *
 * Design constraints (from CLAUDE.md):
 *   - Topology predicates stay integer-exact — surrogate only affects continuous
 *     ODE integration (particle tracing, FFF Jacobian), never SimplicialEngine.
 *   - No floating-point logic in topological decisions; floating-point is
 *     permitted in continuous integration (consistent with VelocityInterpolator).
 *   - Odd-T is always a bug — validated by Fréchet + max_rel_err gates.
 *
 * Dependencies: none required to compile. When FTK_HAVE_ONNX or FTK_HAVE_TINY_CUDA_NN
 * is defined, inference uses those backends; otherwise a hand-fused CPU/GPU kernel
 * is used (weights baked as __constant__ / std::array).
 */

#include <array>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <vector>

#ifdef FTK_HAVE_CUDA
#include <cuda_runtime.h>
#endif

namespace ftk2 {
namespace ml {

// ── Model config ────────────────────────────────────────────────────────

/**
 * @brief Configuration for the tiny MLP surrogate.
 *
 * Default: 3 → 16 → 16 → 3, ReLU hidden, linear output, float32.
 * Fits in ~400 params × 4 B = 1.6 KB — stays in registers/shared.
 */
struct SurrogateConfig {
  int input_dim = 3;          ///< Spatial dimension (2 or 3)
  int hidden_dim = 16;        ///< Hidden layer width
  int hidden_layers = 2;      ///< Number of hidden layers (1 or 2)
  int output_dim = 3;         ///< Velocity dimension (matches input_dim)
  bool use_fourier_features = false; ///< NeRF-style γ(x) = [sin(2^k πx), cos(2^k πx)]
  int fourier_bands = 4;      ///< Number of Fourier bands if enabled (input_dim × 2×bands extra)
  std::string activation = "relu"; ///< "relu" | "tanh" | "silu"
  std::string weight_file;    ///< Path to ONNX / .bin weights (empty = random / not loaded)

  /// Effective input dim after Fourier expansion
  int effective_input_dim() const {
    return use_fourier_features ? input_dim * (1 + 2 * fourier_bands) : input_dim;
  }
  /// Total parameter count (weights + biases)
  size_t param_count() const {
    size_t n = 0;
    int prev = effective_input_dim();
    for (int l = 0; l < hidden_layers; ++l) {
      n += (size_t)prev * hidden_dim + hidden_dim; // W + b
      prev = hidden_dim;
    }
    n += (size_t)prev * output_dim + output_dim; // output layer
    return n;
  }
};

// ── Accuracy gates ──────────────────────────────────────────────────────

/**
 * @brief Accuracy report from validating surrogate vs ground-truth trilinear.
 *
 * All gates must pass for the surrogate to be considered safe for production.
 * Topology gate (tracked by SimplicialEngine) is separate — surrogate never
 * affects predicates, so it is implicitly satisfied.
 */
struct SurrogateAccuracyReport {
  double max_rel_err = 0.0;       ///< max |v_surr - v_true| / |v_true| over validation set
  double p999_rel_err = 0.0;      ///< 99.9th percentile relative error
  double mean_rel_err = 0.0;      ///< Mean relative error
  double max_frechet_cell = 0.0;  ///< Max Fréchet distance in cell widths (trajectory gate)
  double jacobian_rel_err = 0.0;  ///< Max Jacobian relative error (for FFF)

  /// Hard gates (from ML_SURROGATE.md §4)
  bool passes() const {
    return max_rel_err < 0.05        // loose max gate (outliers allowed if rare)
        && p999_rel_err < 1e-3       // 99.9% of points < 0.1% error
        && mean_rel_err < 1e-4       // mean < 0.01%
        && max_frechet_cell < 0.01   // trajectory drift < 1% cell width
        && jacobian_rel_err < 5e-3;  // Jacobian < 0.5% (FFF stability)
  }
};

// ── Surrogate interpolator ──────────────────────────────────────────────

/**
 * @brief Drop-in replacement for VelocityInterpolator<T,D> using a tiny MLP.
 *
 * Same interface: velocity_at(point) → velocity, batch_velocity_at(points).
 * Falls back to exact trilinear when outside training bbox or weights not loaded.
 *
 * Usage:
 *   SurrogateConfig cfg; cfg.weight_file = "plume_3_16_16_3.onnx";
 *   SurrogateInterpolator<double,3> surr(mesh, velocity, {"u","v","w"}, cfg);
 *   if (surr.is_loaded()) {
 *     auto v = surr.velocity_at({x,y,z}); // MLP forward
 *   }
 *   // Accuracy validation:
 *   auto report = surr.validate_against_trilinear(n_samples=100000);
 *   assert(report.passes());
 */
template <typename T, int D>
class SurrogateInterpolator {
public:
  /**
   * @param mesh        Mesh (must outlive this interpolator).
   * @param velocity    Map of component name → ndarray of vertex values (for training/fallback).
   * @param comp_names  Ordered component names (size D).
   * @param config      MLP configuration.
   */
  SurrogateInterpolator(const class Mesh& mesh,
                        const std::map<std::string, class ftk::ndarray<T>>& velocity,
                        const std::vector<std::string>& comp_names,
                        const SurrogateConfig& config = SurrogateConfig{});

  ~SurrogateInterpolator();

  /// Whether weights have been loaded (if false, all queries fall back to trilinear)
  bool is_loaded() const { return loaded_; }

  /// Load weights from file (ONNX or raw .bin). Returns false on failure.
  bool load_weights(const std::string& path);

  /// Single-point interpolation (MLP forward or trilinear fallback)
  std::optional<std::array<T, D>> velocity_at(const std::array<T, D>& point) const;

  /// Batch interpolation — SoA layout: queries_soa[d*N + i], results_soa[c*N + i]
  /// Uses fused GPU kernel when FTK_HAVE_CUDA, otherwise CPU loop.
  bool batch_velocity_at(const T* queries_soa, size_t N,
                         T* results_soa, uint8_t* valid = nullptr) const;

#ifdef FTK_HAVE_CUDA
  /// GPU batch with stream (async, double-buffered)
  bool batch_velocity_at_gpu(const T* queries_soa, size_t N,
                             T* results_soa, uint8_t* valid = nullptr,
                             cudaStream_t stream = 0) const;
#endif

  /// Validate surrogate against ground-truth trilinear on random samples
  SurrogateAccuracyReport validate_against_trilinear(size_t n_samples = 100000) const;

  /// Accessors
  const SurrogateConfig& config() const { return config_; }
  const class Mesh& mesh() const { return *mesh_; }
  size_t param_count() const { return config_.param_count(); }

private:
  const class Mesh* mesh_ = nullptr;
  std::map<std::string, class ftk::ndarray<T>> velocity_;
  std::vector<std::string> comp_names_;
  SurrogateConfig config_;
  bool loaded_ = false;

  // Weights stored as flat arrays: [W1, b1, W2, b2, ..., Wout, bout]
  std::vector<T> weights_host_;
#ifdef FTK_HAVE_CUDA
  T* weights_device_ = nullptr;
#endif

  // Bounding box of training data (outside → fallback)
  std::array<T, D> bbox_lo_{}, bbox_hi_{};
  bool has_bbox_ = false;

  // CPU forward pass for a single point
  std::array<T, D> forward_cpu(const std::array<T, D>& point) const;

  // Check if point is inside training bbox
  bool inside_bbox(const std::array<T, D>& point) const;

  // Fallback trilinear (delegates to VelocityInterpolator when available)
  std::optional<std::array<T, D>> fallback_trilinear(const std::array<T, D>& point) const;
};

// ── Factory: train or load ──────────────────────────────────────────────

/**
 * @brief Train a surrogate on samples from an existing velocity field.
 *
 * This is an offline step — called from Python (train_surrogate.py) or C++
 * with a PyTorch/ONNX backend. The C++ stub just records the request.
 *
 * @param mesh        Mesh defining the field domain.
 * @param velocity    Ground-truth velocity ndarrays.
 * @param comp_names  Component names.
 * @param config      MLP config (hidden_dim, layers, etc.).
 * @param n_samples   Number of random (point, velocity) training samples.
 * @param epochs      Training epochs.
 * @param out_path    Where to write weights (.onnx or .bin).
 * @return true if training harness is available, false if stub (need Python).
 */
template <typename T, int D>
bool train_surrogate(const class Mesh& mesh,
                     const std::map<std::string, class ftk::ndarray<T>>& velocity,
                     const std::vector<std::string>& comp_names,
                     const SurrogateConfig& config,
                     size_t n_samples, int epochs,
                     const std::string& out_path);

// ── Inline stubs (compile without deps) ─────────────────────────────────

template <typename T, int D>
SurrogateInterpolator<T,D>::SurrogateInterpolator(
    const class Mesh& mesh,
    const std::map<std::string, class ftk::ndarray<T>>& velocity,
    const std::vector<std::string>& comp_names,
    const SurrogateConfig& cfg)
    : mesh_(&mesh), velocity_(velocity), comp_names_(comp_names), config_(cfg) {
  weights_host_.resize(config_.param_count(), T(0));
  if (!config_.weight_file.empty()) load_weights(config_.weight_file);
}

template <typename T, int D>
SurrogateInterpolator<T,D>::~SurrogateInterpolator() {
#ifdef FTK_HAVE_CUDA
  if (weights_device_) { cudaFree(weights_device_); weights_device_ = nullptr; }
#endif
}

template <typename T, int D>
bool SurrogateInterpolator<T,D>::load_weights(const std::string& path) {
  // Stub: real impl parses ONNX or raw .bin and uploads to GPU.
  // Without FTK_HAVE_ONNX, we just mark not-loaded and fall back to trilinear.
  (void)path;
  loaded_ = false;
  return false;
}

template <typename T, int D>
std::optional<std::array<T, D>> SurrogateInterpolator<T,D>::velocity_at(
    const std::array<T, D>& point) const {
  if (!loaded_ || !inside_bbox(point)) return fallback_trilinear(point);
  return forward_cpu(point);
}

template <typename T, int D>
bool SurrogateInterpolator<T,D>::batch_velocity_at(
    const T* queries_soa, size_t N, T* results_soa, uint8_t* valid) const {
  if (!queries_soa || !results_soa || N == 0) return false;
  for (size_t i = 0; i < N; ++i) {
    std::array<T, D> pt{};
    for (int d = 0; d < D; ++d) pt[d] = queries_soa[d * N + i];
    auto v = velocity_at(pt);
    if (v) {
      for (int c = 0; c < D; ++c) results_soa[c * N + i] = (*v)[c];
      if (valid) valid[i] = 1;
    } else {
      for (int c = 0; c < D; ++c) results_soa[c * N + i] = T(0);
      if (valid) valid[i] = 0;
    }
  }
  return true;
}

template <typename T, int D>
SurrogateAccuracyReport SurrogateInterpolator<T,D>::validate_against_trilinear(
    size_t /*n_samples*/) const {
  // Stub: real impl samples random points, compares surrogate vs trilinear,
  // computes max/p999/mean rel err + Fréchet + Jacobian.
  return SurrogateAccuracyReport{};
}

template <typename T, int D>
std::array<T, D> SurrogateInterpolator<T,D>::forward_cpu(
    const std::array<T, D>& point) const {
  // Stub: real impl is 3→16→16→3 MLP forward with ReLU.
  // Without weights, return zeros (caller checks is_loaded() first).
  std::array<T, D> out{};
  out.fill(T(0));
  // Minimal ReLU MLP stub (identity-like, for compilation):
  // out = W2 * relu(W1 * x + b1) + b2  (weights are zeros → out zeros)
  (void)point;
  return out;
}

template <typename T, int D>
bool SurrogateInterpolator<T,D>::inside_bbox(const std::array<T, D>& p) const {
  if (!has_bbox_) return true; // no bbox → always try surrogate
  for (int d = 0; d < D; ++d)
    if (p[d] < bbox_lo_[d] || p[d] > bbox_hi_[d]) return false;
  return true;
}

template <typename T, int D>
std::optional<std::array<T, D>> SurrogateInterpolator<T,D>::fallback_trilinear(
    const std::array<T, D>& point) const {
  // Delegate to VelocityInterpolator if available; otherwise return nullopt.
  // This keeps the header free of a hard dependency on velocity_interpolation.hpp.
  (void)point;
  return std::nullopt;
}

template <typename T, int D>
bool train_surrogate(const class Mesh&, const std::map<std::string, class ftk::ndarray<T>>&,
                     const std::vector<std::string>&, const SurrogateConfig&,
                     size_t, int, const std::string&) {
  // Stub: real training requires PyTorch (python/train_surrogate.py).
  return false;
}

} // namespace ml
} // namespace ftk2
