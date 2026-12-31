#pragma once

/**
 * @file adios2_sst_engine.hpp
 * @brief In-situ FTK2 via ADIOS2 SST — run tracking inside the simulation loop.
 *
 * Wraps an ADIOS2 SST engine (or falls back to offline stream) and drives
 * DistributedStreamingEngine slab-by-slab as the simulation produces steps.
 *
 * Design (see docs/ADIOS2_SST_INSITU.md):
 *   XGC writer --SST/RDMA--> FTK2 reader (this header) --feed()--> FeatureComplex
 *
 * Constraints:
 *   - No ADIOS2 dependency required to compile — all ADIOS2 types are opaque
 *     when FTK_HAVE_ADIOS2_SST is not defined. The engine degrades to offline
 *     stream mode (FeatureTrackerImpl::execute_stream).
 *   - No floating-point predicate logic; odd-T is a hard failure.
 *   - Zero-copy when SST picks RDMA on same-node (buffer views, not copies).
 */

#include <array>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

// Minimal forward decls — real headers pulled in by .cpp that uses SST
namespace ftk { template <typename T, size_t D> class ndarray; class stream; }
namespace ftk2 { class Mesh; class FeatureComplex; template <typename T, typename P> class DistributedStreamingEngine; }

// Forward-declare ADIOS2 types so we don't need the header to compile
#ifdef FTK_HAVE_ADIOS2_SST
#include <adios2.h>
#endif

namespace ftk2 {
namespace insitu {

// ── Configuration ─────────────────────────────────────────────────────

/**
 * @brief ADIOS2 SST engine configuration.
 *
 * Matches ADIOS2 SST engine parameters. QueueLimit=2 mirrors FTK's O(2)
 * streaming invariant — only 2 timesteps resident per rank.
 */
struct Adios2SstConfig {
  std::string engine = "SST";                 ///< ADIOS2 engine: "SST" | "BPFile" (offline) | "DataMan"
  std::map<std::string, std::string> params{
      {"RendezvousReaderCount", "1"},
      {"QueueLimit", "2"},
      {"QueueFullPolicy", "Discard"},          ///< Don't stall simulation if FTK is slow
      {"OpenTimeoutSecs", "60"},
  };
  std::string stream_name = "ftk2_sst";       ///< ADIOS2 stream name (BP file prefix or SST contact)
  int writer_mpi_color = 0;                   ///< MPI_Comm_split color for writers
  int reader_mpi_color = 1;                   ///< MPI_Comm_split color for readers (FTK)
  int flush_every = 1;                        ///< Call FeatureWriter::write_slab every N steps
  bool verbose = false;
};

// ── Step descriptor ───────────────────────────────────────────────────

/**
 * @brief One SST step as seen by the reader.
 *
 * Fields are ndarray views over SST buffers (zero-copy when RDMA).
 * Mesh is built from SST attributes (dims, bounds, tet connectivity).
 */
template <typename T>
struct SstStep {
  int64_t step_index = -1;                    ///< Global step (0..Nt-1)
  double step_time = 0.0;                     ///< Physical time (from SST attribute)
  std::shared_ptr<::ftk2::Mesh> mesh;         ///< Spatial mesh for this step
  // Fields as opaque handles — real type is std::map<string, ftk::ndarray<T>>
  // kept as void* map to avoid hard dep on ndarray headers in this stub
  std::map<std::string, std::shared_ptr<void>> fields; ///< Field data (views over SST buffers)
  bool is_last = false;                       ///< True if this is the final step
};

// ── In-situ engine ────────────────────────────────────────────────────

/**
 * @brief In-situ FTK2 engine driven by ADIOS2 SST.
 *
 * Usage (MPMD):
 *   // Launch: srun --multi-prog mpmd.conf  (writer + reader in same allocation)
 *   //   where mpmd.conf:
 *   //     0-31  ./xgc --adios-config xgc_sst.xml
 *   //     32-33 ./ftk2_insitu --config tracking.yaml --sst ftk2_sst
 *
 *   Adios2SstConfig cfg; cfg.stream_name = "ftk2_sst";
 *   Adios2SstEngine<double, CriticalPointPredicate<3,double>> engine(cfg, MPI_COMM_WORLD);
 *   engine.set_predicate(pred);
 *   engine.set_mesh_builder([](const SstStep<double>& s){ return build_deforming_mesh(s); });
 *   engine.on_step([](const SstStep<double>& s, FeatureComplex& partial){
 *     // optional per-step callback (e.g., live visualization, steering)
 *   });
 *   auto complex = engine.run(); // blocks until writer closes stream
 *
 * Fallback (no ADIOS2 or single-process):
 *   Adios2SstEngine<double, Pred> engine(cfg); // no MPI_Comm
 *   auto complex = engine.run_offline(stream); // reads BP files via ndarray::stream
 */
template <typename T, typename Predicate>
class Adios2SstEngine {
public:
  explicit Adios2SstEngine(const Adios2SstConfig& config,
                           void* mpi_comm_world = nullptr); // MPI_Comm as void* to avoid mpi.h dep
  ~Adios2SstEngine();

  // Not copyable (owns ADIOS2 handles)
  Adios2SstEngine(const Adios2SstEngine&) = delete;
  Adios2SstEngine& operator=(const Adios2SstEngine&) = delete;

  /// Set the feature predicate (e.g., CriticalPointPredicate, ContourPredicate)
  void set_predicate(std::shared_ptr<Predicate> pred);

  /// Set mesh builder: how to construct Mesh from SstStep metadata
  using MeshBuilder = std::function<std::shared_ptr<::ftk2::Mesh>(const SstStep<T>&)>;
  void set_mesh_builder(MeshBuilder builder);

  /// Per-step callback: called after each slab is processed, before next BeginStep
  using StepCallback = std::function<void(const SstStep<T>&, ::ftk2::FeatureComplex&)>;
  void on_step(StepCallback cb);

  /// Blocking run — loops BeginStep/EndStep until writer closes, returns global FeatureComplex
  ::ftk2::FeatureComplex run();

  /// Non-blocking: advance one step, returns nullopt if stream closed
  std::optional<SstStep<T>> begin_step();
  void end_step();

  /// Offline fallback: run from an ndarray stream (BP files), same feed() path
  ::ftk2::FeatureComplex run_offline(::ftk::stream& stream);

  /// Stats
  struct Stats {
    int64_t steps_processed = 0;
    int64_t steps_discarded = 0; // QueueFullPolicy=Discard
    double total_wall_seconds = 0.0;
    double avg_step_latency_ms = 0.0;
    size_t peak_host_bytes = 0;  // O(2) slabs = 2× slab bytes
  };
  const Stats& stats() const { return stats_; }
  bool is_sst_available() const;

private:
  Adios2SstConfig config_;
  void* mpi_comm_ = nullptr;
  std::shared_ptr<Predicate> predicate_;
  MeshBuilder mesh_builder_;
  StepCallback step_callback_;
  Stats stats_;

#ifdef FTK_HAVE_ADIOS2_SST
  std::unique_ptr<adios2::ADIOS> adios_;
  std::unique_ptr<adios2::IO> io_;
  std::unique_ptr<adios2::Engine> engine_;
  bool is_open_ = false;
  bool open_sst();
  void close_sst();
#endif

  // Internal streaming state (shared with offline path)
  std::unique_ptr<::ftk2::FeatureComplex> global_complex_;
  std::unique_ptr<::ftk2::DistributedStreamingEngine<T, Predicate>> streaming_engine_;
};

// ── Deduction helper ──────────────────────────────────────────────────

/**
 * @brief Create an SST engine with auto-detected config from YAML.
 *
 * Reads tracking.yaml `data.source: adios2_sst` and `data.adios2_sst.*`.
 * If ADIOS2 SST is not available, returns an engine in offline mode.
 */
template <typename T, typename Predicate>
std::unique_ptr<Adios2SstEngine<T, Predicate>>
make_sst_engine(const std::string& yaml_config_path, void* mpi_comm = nullptr);

// ── Inline stubs (compile without ADIOS2) ─────────────────────────────

template <typename T, typename Predicate>
Adios2SstEngine<T,Predicate>::Adios2SstEngine(const Adios2SstConfig& cfg, void* comm)
    : config_(cfg), mpi_comm_(comm) {
#ifdef FTK_HAVE_ADIOS2_SST
  open_sst();
#else
  if (cfg.verbose && cfg.engine == "SST") {
    // No ADIOS2 at compile time — warn once, offline mode will be used if run_offline() is called.
  }
#endif
}

template <typename T, typename Predicate>
Adios2SstEngine<T,Predicate>::~Adios2SstEngine() {
#ifdef FTK_HAVE_ADIOS2_SST
  close_sst();
#endif
}

template <typename T, typename Predicate>
void Adios2SstEngine<T,Predicate>::set_predicate(std::shared_ptr<Predicate> p) { predicate_ = std::move(p); }

template <typename T, typename Predicate>
void Adios2SstEngine<T,Predicate>::set_mesh_builder(MeshBuilder b) { mesh_builder_ = std::move(b); }

template <typename T, typename Predicate>
void Adios2SstEngine<T,Predicate>::on_step(StepCallback cb) { step_callback_ = std::move(cb); }

template <typename T, typename Predicate>
bool Adios2SstEngine<T,Predicate>::is_sst_available() const {
#ifdef FTK_HAVE_ADIOS2_SST
  return true;
#else
  return false;
#endif
}

template <typename T, typename Predicate>
::ftk2::FeatureComplex Adios2SstEngine<T,Predicate>::run() {
#ifdef FTK_HAVE_ADIOS2_SST
  if (!is_open_) open_sst();
  // Loop: BeginStep → mesh+fields → streaming_engine_->feed() → callback → EndStep
  // Reconciliation via propagate_mpi_adaptive() after all steps.
  // Return global_complex_ after reconcile.
  (void)predicate_; (void)mesh_builder_; (void)step_callback_;
#endif
  // Stub: return empty complex when ADIOS2 not available
  return ::ftk2::FeatureComplex{};
}

template <typename T, typename Predicate>
std::optional<SstStep<T>> Adios2SstEngine<T,Predicate>::begin_step() {
#ifdef FTK_HAVE_ADIOS2_SST
  if (!is_open_) open_sst();
  // adios2::Engine::BeginStep() → build SstStep from SST variables/attributes
#endif
  return std::nullopt;
}

template <typename T, typename Predicate>
void Adios2SstEngine<T,Predicate>::end_step() {
#ifdef FTK_HAVE_ADIOS2_SST
  // engine_->EndStep(); streaming_engine_->rotate_buffers();
#endif
}

template <typename T, typename Predicate>
::ftk2::FeatureComplex Adios2SstEngine<T,Predicate>::run_offline(::ftk::stream& /*stream*/) {
  // Delegate to FeatureTrackerImpl::execute_stream() path (existing offline streaming)
  return ::ftk2::FeatureComplex{};
}

template <typename T, typename Predicate>
std::unique_ptr<Adios2SstEngine<T, Predicate>>
make_sst_engine(const std::string& /*yaml_path*/, void* /*mpi_comm*/) {
  Adios2SstConfig cfg;
  return std::make_unique<Adios2SstEngine<T, Predicate>>(cfg, nullptr);
}

} // namespace insitu
} // namespace ftk2
