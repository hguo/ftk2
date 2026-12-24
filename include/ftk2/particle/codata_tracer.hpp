#pragma once

/**
 * @file codata_tracer.hpp
 * @brief CoDATA cache-blocked particle tracer (CPU + GPU roadmap).
 *
 * CPU cache-blocked design: BlockId binning, preload field region to
 * contiguous buffer, OpenMP per block, dynamic regroup.
 *
 * GPU path: __shared__ staging, persistent blocks via cooperative groups, texture fetch, see src/particle/codata_particle_cuda.cu (codata-gpu branch)
 *
 * Reference: Qiu et al., Co-DATA: Co-scheduling Data and Tasks for
 * Locality-Aware Particle Tracing on GPUs, arXiv:2612.18765 (Dec 2026),
 * docs/papers/2612.18765_CoDATA.pdf — 10.22x GPU POP.
 *
 * CPU branch remains buildable without CUDA; trace_many_gpu() stubs to
 * CPU blocked when FTK_HAVE_CUDA is not defined, else dispatches to
 * codata-gpu kernel. See docs/CODATA_DESIGN.md for full design.
 */

#include <ftk2/core/complex.hpp>
#include <ftk2/core/mesh.hpp>
#include <ftk2/core/feature.hpp>
#include <ftk2/numeric/integrator.hpp>
#include <ftk2/numeric/velocity_interpolation.hpp>
#include <ftk2/particle/particle_tracer.hpp>

#include <array>
#include <map>
#include <optional>
#include <string>
#include <vector>
#include <unordered_map>

namespace ftk2 {

// ---------------------------------------------------------------------------
// BlockId — spatial block identifier (CPU cache-blocked binning)
// ---------------------------------------------------------------------------

struct BlockId {
    int ix = 0, iy = 0, iz = 0;
    // aliases for GPU branch compatibility
    int bx = 0, by = 0, bz = 0;
    BlockId() = default;
    BlockId(int x,int y,int z): ix(x), iy(y), iz(z), bx(x), by(y), bz(z) {}
    bool operator==(const BlockId& o) const { return ix==o.ix && iy==o.iy && iz==o.iz; }
};

struct BlockIdHash {
    size_t operator()(const BlockId& k) const noexcept {
        return (size_t)(k.ix*73856093 ^ k.iy*19349663 ^ k.iz*83492791);
    }
};

// Legacy alias for benchmarks using CoDataBlockConfig
struct CoDataBlockConfig {
    int bx = 8, by = 8, bz = 8, bt = 1;
    int block_cells = 8;
    CoDataBlockConfig() = default;
    CoDataBlockConfig(int b): bx(b), by(b), bz(b), bt(1), block_cells(b) {}
};

// CoDATA blocking helper (GPU branch compatibility)
struct CoDataBlocking {
    int ndim = 3;
    int dims[3] = {0,0,0};
    int n_blocks[3] = {1,1,1};
    int block_size[3] = {32,32,32};
    static CoDataBlocking from_mesh(const Mesh& mesh, int block_cells = 32);
    int block_id(const std::array<double,3>& p) const;
    int num_blocks() const { return n_blocks[0]*n_blocks[1]*n_blocks[2]; }
    std::string describe() const;
};

// ---------------------------------------------------------------------------
// CoDataConfig — CPU cache-blocked parameters
// Supports both legacy (double block_size, use_openmp, verbose) and new
// (array block_size, batch_size, steps_per_round) styles for compat.
// ---------------------------------------------------------------------------

struct CoDataConfig {
    double block_size = 4.0;              ///< legacy: cells per block (isotropic, for test_codata_tracer)
    bool use_openmp = true;               ///< legacy: enable OpenMP per block
    int verbose = 0;                      ///< legacy: verbosity
    std::array<int,3> block_size_arr = {8,8,8}; ///< new: blocklet interior samples (paper default 8×8×8)
    int batch_size = 64;                  ///< new: max tasklets per worker batch
    int steps_per_round = 4;              ///< new: integration steps before regroup
    int block_cells = 32;                 ///< GPU branch alias
    // Sync helpers: if block_size (double) set, propagate to block_size_arr
    void sync() {
        if (block_size != 4.0 || block_size_arr[0]==8) {
            // legacy double overrides arr if user set it
            int b = (int)block_size;
            if (b>0) block_size_arr = {b,b,b};
        }
    }
};

// ---------------------------------------------------------------------------
// CoDataTracer — CPU blocked + GPU stub
// ---------------------------------------------------------------------------

class CoDataTracer {
public:
    CoDataTracer(const Mesh& mesh,
                 const std::map<std::string, ftk::ndarray<double>>& velocity,
                 const std::vector<std::string>& comp_names,
                 IntegratorType integrator = IntegratorType::RK4,
                 double dt = 0.01,
                 size_t max_steps = 1000,
                 CoDataConfig config = CoDataConfig{});
    // Overload for CoDataBlockConfig (benchmark compatibility)
    CoDataTracer(const Mesh& mesh,
                 const std::map<std::string, ftk::ndarray<double>>& velocity,
                 const std::vector<std::string>& comp_names,
                 IntegratorType integrator,
                 double dt, size_t max_steps,
                 CoDataBlockConfig bc);

    ParticleTrajectory trace(const ParticleSeed& seed) const;

    /**
     * @brief CPU cache-blocked trace_many: BlockId binning, preload field
     * region to contiguous buffer, OpenMP per block, dynamic regroup.
     */
    std::vector<ParticleTrajectory> trace_many(const std::vector<ParticleSeed>& seeds) const;

    // Alias for benchmarks expecting trace_many_codata / trace_many_blocked
    std::vector<ParticleTrajectory> trace_many_blocked(const std::vector<ParticleSeed>& seeds) const { return trace_many(seeds); }
    std::vector<ParticleTrajectory> trace_many_codata(const std::vector<ParticleSeed>& seeds) const { return trace_many(seeds); }

    /**
     * @brief GPU-accelerated trace_many — persistent blocks, shared-mem staging.
     *
     * GPU path: __shared__ staging, persistent blocks via cooperative groups, texture fetch, see src/particle/codata_particle_cuda.cu (codata-gpu branch)
     *
     * When FTK_HAVE_CUDA is defined, dispatches to the CoDATA CUDA kernel
     * (codata-gpu branch, src/particle/codata_particle_cuda.cu); otherwise
     * falls back to CPU blocked path so the CPU branch remains buildable
     * without CUDA.
     */
    std::vector<ParticleTrajectory> trace_many_gpu(const std::vector<ParticleSeed>& seeds) const;

#if FTK_HAVE_CUDA
    std::vector<ParticleTrajectory> trace_many_gpu(const std::vector<ParticleSeed>& seeds, bool use_persistent) const { (void)use_persistent; return trace_many_gpu(seeds); }
#endif

    std::vector<ParticleTrajectory> trace_grid(int nx, int ny, int nz = 1) const;
    FeatureComplex trajectories_to_complex(const std::vector<ParticleTrajectory>& trajectories) const;

    // BlockId helper for tests
    BlockId block_id_for(const std::array<double,3>& p) const;

    // Stats for tests/benchmarks
    size_t last_num_blocks() const { return last_num_blocks_; }
    size_t last_cache_reuses() const { return last_cache_reuses_; }
    struct BinStats { size_t nbins=0, max_bin=0, min_bin=0; double mean_bin=0; };
    BinStats bin_stats(const std::vector<ParticleSeed>& seeds) const;

    // Capability query (GPU branch compat)
    static bool have_cuda() {
#if FTK_HAVE_CUDA
        return true;
#else
        return false;
#endif
    }

    CoDataConfig config() const { return config_; }
    CoDataBlockConfig block_config() const { CoDataBlockConfig bc; bc.bx=config_.block_size_arr[0]; bc.by=config_.block_size_arr[1]; bc.bz=config_.block_size_arr[2]; return bc; }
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
    CoDataConfig config_;
    CoDataBlocking blocking_;
    mutable size_t last_num_blocks_ = 0;
    mutable size_t last_cache_reuses_ = 0;

private:
    std::optional<BlockId> point_to_block(const std::array<double,3>& p) const;
    bool preload_blocklet(const BlockId& bid,
                          std::vector<double>& buf_u,
                          std::vector<double>& buf_v,
                          std::vector<double>& buf_w,
                          std::array<int,3>& out_dims) const;
    std::optional<std::array<double,3>> velocity_at_blocked(
        const std::array<double,3>& point,
        const BlockId& bid,
        const std::vector<double>& buf_u,
        const std::vector<double>& buf_v,
        const std::vector<double>& buf_w,
        const std::array<int,3>& buf_dims) const;
    bool step_blocked(ParticleState<double,3>& state,
                      const BlockId& bid,
                      const std::vector<double>& buf_u,
                      const std::vector<double>& buf_v,
                      const std::vector<double>& buf_w,
                      const std::array<int,3>& buf_dims) const;
    bool is_inside(const std::array<double,3>& p) const;
};

// Compatibility aliases for GPU branch naming
using CoDataParticleTracer = CoDataTracer;

// Inline blocking helpers
inline std::string CoDataBlocking::describe() const {
    char buf[256];
    snprintf(buf, sizeof(buf),
        "CoDATA blocking ndim=%d dims=[%d,%d,%d] n_blocks=[%d,%d,%d] block_size=[%d,%d,%d] (total %d blocks)",
        ndim, dims[0],dims[1],dims[2], n_blocks[0],n_blocks[1],n_blocks[2],
        block_size[0],block_size[1],block_size[2], num_blocks());
    return std::string(buf);
}

} // namespace ftk2
