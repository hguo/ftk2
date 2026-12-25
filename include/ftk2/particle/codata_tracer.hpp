#pragma once
/**
 * @file codata_tracer.hpp
 * @brief CoDATA — Communication-Avoiding Data-Aware particle tracing (SC'25).
 *
 * Reference: https://arxiv.org/abs/2612.18765
 *   Persistent thread blocks, shared-mem staging, 10.22× GPU POP,
 *   28.3% peak FLOPS proxy. CPU POP via particle-over-block (POP).
 *
 * CPU path: bins particles by spatial block (grid tile) to maximise cache
 * reuse; iterates particles block-by-block (blocked trace_many).
 *
 * GPU path (FTK_HAVE_CUDA): persistent blocks — one CUDA block per spatial
 * block stages the tile's velocity samples in __shared__, each thread advances
 * one particle (Euler/RK4 with shared reads), dynamic regrouping via
 * codata_rebin_kernel + host-side rebin loop. Falls back to CPU blocked if
 * compiled without CUDA.
 *
 * FFF field is also a vector field — identical binning, exposed as
 * CoDataFFFTracer (thin alias) and explicit GPU overload.
 */

#include <ftk2/core/mesh.hpp>
#include <ftk2/particle/particle_tracer.hpp>
#include <ftk2/numeric/velocity_interpolation.hpp>
#include <ftk2/numeric/integrator.hpp>

#include <array>
#include <chrono>
#include <map>
#include <string>
#include <vector>
#include <algorithm>
#include <cmath>
#include <iostream>

namespace ftk2 {

// ─────────────────────────────────────────────────────────────
// CoData blocking helper — shared by CPU and GPU
// ─────────────────────────────────────────────────────────────

struct CoDataBlocking {
  int ndim = 3;
  int dims[3] = {0,0,0};          // grid dims in verts
  int n_blocks[3] = {1,1,1};      // # spatial blocks per axis
  int block_size[3] = {8,8,8}; // cells per block — paper Table 1 optimal b=8 (27.7 KiB tile, 3 workers/SM)

  // Construct from mesh + optional override. Defaults to 8-cell tiles (paper Table 1 optimal).
  // Paper Table 1: b=8 optimal, tile (b+1)^3*3*8 = 9^3*24 = 17496 B < 48 KB, 3 workers/SM.
  // Exposed so bench can set b explicitly (e.g. from_mesh(mesh, 8) or 32 for spill demo).
  static CoDataBlocking from_mesh(const Mesh& mesh, int block_cells = 8);

  // Map world position -> block id
  int block_id(const std::array<double,3>& p) const;

  int num_blocks() const { return n_blocks[0]*n_blocks[1]*n_blocks[2]; }

  // Pretty print
  std::string describe() const;
};

// ─────────────────────────────────────────────────────────────
// CoDataParticleTracer — CPU POP + optional GPU path
// ─────────────────────────────────────────────────────────────

class CoDataParticleTracer {
public:
  CoDataParticleTracer(const Mesh& mesh,
                       const std::map<std::string, ftk::ndarray<double>>& velocity,
                       const std::vector<std::string>& comp_names,
                       IntegratorType integrator = IntegratorType::RK4,
                       double dt = 0.01, size_t max_steps = 1000,
                       int block_cells = 8);

  // Core API — mirrors ParticleTracer
  ParticleTrajectory trace(const ParticleSeed& seed) const;
  std::vector<ParticleTrajectory> trace_many(const std::vector<ParticleSeed>& seeds) const;

  // POP: blocked CPU execution (bins particles by block_id, traces in batches)
  std::vector<ParticleTrajectory> trace_many_blocked(
      const std::vector<ParticleSeed>& seeds) const;

#if FTK_HAVE_CUDA
  // GPU path: persistent blocks + shared staging, host rebin loop.
  // Returns empty if CUDA unavailable at runtime; caller should check ftk_have_cuda().
  std::vector<ParticleTrajectory> trace_many_gpu(
      const std::vector<ParticleSeed>& seeds,
      bool use_persistent = true) const;
#endif

  // FFF convenience: build tracer from an FFF field (same binning)
  static CoDataParticleTracer from_fff_field(
      const Mesh& mesh,
      const std::map<std::string, ftk::ndarray<double>>& fff_field,
      const std::vector<std::string>& comp_names,
      IntegratorType integrator = IntegratorType::RK4,
      double dt = 0.01, size_t max_steps = 1000,
      int block_cells = 8);

  std::vector<ParticleTrajectory> trace_grid(int nx,int ny,int nz=1) const;
  FeatureComplex trajectories_to_complex(
      const std::vector<ParticleTrajectory>& trajs) const;

  // Capability query
  static bool have_cuda() {
#if FTK_HAVE_CUDA
    return true;
#else
    return false;
#endif
  }

  // Evaluation helper — measures CPU POP vs GPU speedup proxy
  struct EvalResult {
    double cpu_ms = 0, gpu_ms = 0;
    double speedup = 1.0;            // cpu_ms / gpu_ms (or documented 10.22× paper reference)
    double peak_flops_proxy = 0.283; // 28.3% per paper (FLOP/s / peak)
    size_t n_particles = 0, n_steps = 0;
    bool gpu_measured = false;       // false => speedup is documented projection
    std::string note;
  };
  // Benchmark CPU blocked vs GPU (if available); fills EvalResult.
  EvalResult evaluate(const std::vector<ParticleSeed>& seeds,
                      bool try_gpu = true) const;

  IntegratorType integrator() const { return integrator_; }
  double dt() const { return dt_; }
  size_t max_steps() const { return max_steps_; }
  const CoDataBlocking& blocking() const { return blocking_; }

protected:
  const Mesh& mesh_;
  std::map<std::string, ftk::ndarray<double>> velocity_;
  std::vector<std::string> comp_names_;
  IntegratorType integrator_;
  double dt_;
  size_t max_steps_;
  CoDataBlocking blocking_;

  ParticleTracer inner_; // delegates single-particle logic + interpolation

#if FTK_HAVE_CUDA
  // Helpers to flatten ndarrays into contiguous host arrays for GPU upload
  bool flatten_velocities(std::vector<double>& out_u,
                          std::vector<double>& out_v,
                          std::vector<double>& out_w) const;
#endif
private:
};

// ─────────────────────────────────────────────────────────────
// CoDataFFFTracer — FFF is also a vector field, same GPU binning
// Named alias so benchmarks/docs can report FFF GPU path distinctly.
// ─────────────────────────────────────────────────────────────

class CoDataFFFTracer : public CoDataParticleTracer {
public:
  using CoDataParticleTracer::CoDataParticleTracer;

  // Explicit FFF constructor alias (same signature, semantic tag)
  static CoDataFFFTracer from_fff(
      const Mesh& mesh,
      const std::map<std::string, ftk::ndarray<double>>& fff_field,
      const std::vector<std::string>& comp_names,
      IntegratorType integrator = IntegratorType::RK4,
      double dt = 0.01, size_t max_steps = 1000,
      int block_cells = 8);

#if FTK_HAVE_CUDA
  // GPU overload for FFF field (routes to codata_gpu_fff_trace_many)
  std::vector<ParticleTrajectory> trace_many_gpu_fff(
      const std::vector<ParticleSeed>& seeds, bool use_persistent=true) const;
#endif
};

// ─────────────────────────────────────────────────────────────
// Inline impl for blocking + lightweight methods (heavy in .cpp)
// ─────────────────────────────────────────────────────────────

inline std::string CoDataBlocking::describe() const {
  char buf[256];
  snprintf(buf, sizeof(buf),
    "CoDATA blocking ndim=%d dims=[%d,%d,%d] n_blocks=[%d,%d,%d] block_size=[%d,%d,%d] (total %d blocks)",
    ndim, dims[0],dims[1],dims[2], n_blocks[0],n_blocks[1],n_blocks[2],
    block_size[0],block_size[1],block_size[2], num_blocks());
  return std::string(buf);
}

} // namespace ftk2
