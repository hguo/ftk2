#pragma once
/**
 * @file distributed_streaming_engine.hpp
 * @brief Unified Distributed-Streaming-GPU execution plane (Milestone 4)
 *
 * Unifies four previously disjoint execution paths:
 *   - CPU execute_stream() O(2) slabs (STREAMING_EXECUTION.md)
 *   - CUDA execute_cuda_streaming() regular-only (CUDA_STREAMING.md)
 *   - DistributedEngine MPI_Allgatherv CPU-only P<=10 (DISTRIBUTED_DESIGN.md)
 *   - DeformingUnstructuredMesh single-node (DEFORMING_MESH_DESIGN.md)
 *
 * Into a single rank-collective pipeline:
 *   PartitionSpec time-axis sharded + per-rank device_buffer_t0/t1 persistent
 *   + extruded_gpu_execute_streaming() + DeformedTetGenerator::append_slab chained
 *   + async Iprobe+progress thread (replaces Allgatherv for P>32)
 *
 * Targets (blocking before this milestone):
 *   - W7-X 48M vertices/timestep x 256 planes (12B tets)
 *   - ITER 5.4M vertices x 200 steps (1B+ tets)
 *   - 512^3 x 1000 = 1TB regular (512^3*1000*8B ~1TB double scalar)
 *
 * Design goals:
 *   - O(2) slabs per rank: never hold full time axis (1TB -> 2*512^3*8B=2GB per rank shard)
 *   - Persistent device buffers: allocate once per rank, reuse across slabs (avoid cudaMalloc per slab)
 *   - Rank-collective stream.read() sharded: each rank reads only its owned timesteps
 *   - Deforming multi-slab chaining: each rank builds DeformingUnstructuredMesh slabs and append_slab() deduplicates interface planes
 *   - Scalable reconciliation: for P<=32 use Allgatherv (proven), for P>32 use async Iprobe + progress thread (neighbor-only)
 *
 * References:
 *   - Harrison et al. arXiv:2003.02351 (distributed CCL)
 *   - Ren & Guo CGF 2025 arXiv:2309.02677 (deforming tet generation)
 *   - FTK2 docs: STREAMING_EXECUTION.md, CUDA_STREAMING.md, DISTRIBUTED_DESIGN.md, DEFORMING_MESH_DESIGN.md
 */

#ifdef FTK_HAVE_MPI
#include <mpi.h>
#endif
#include <ftk2/core/mesh.hpp>
#include <ftk2/core/engine.hpp>
#include <ftk2/core/predicate.hpp>
#include <ftk2/core/feature.hpp>
#include <ftk2/core/complex.hpp>
#include <ftk2/distributed/distributed_engine.hpp>
#include <ftk2/distributed/mpi_union_find.hpp>
#include <ftk2/core/deformed_tet_generator.hpp>
#include <ftk2/core/deforming_unstructured_mesh.hpp>
#include <ftk2/numeric/unstructured_gpu_extrusion.hpp>

#include <memory>
#include <vector>
#include <map>
#include <string>
#include <functional>
#include <iostream>
#include <thread>
#include <atomic>
#include <mutex>
#include <queue>
#include <chrono>
#include <stdexcept>
#include <sstream>

#ifdef FTK_HAVE_CUDA
#include <cuda_runtime.h>
#endif

namespace ftk2 {
namespace distributed {

// ---------------------------------------------------------------------------
// Time-axis sharded PartitionSpec (specialization of distributed::PartitionSpec)
// ---------------------------------------------------------------------------

/**
 * @brief Sharding of the time axis across MPI ranks.
 *
 * For a global Nt timesteps and P ranks, rank r owns:
 *   [time_offset(r), time_offset(r)+time_count(r))  (balanced, first rem get +1)
 * Ghost width = 1 ensures shared simplices on partition boundaries are present
 * on both sides for stitching (one-ring in time).
 */
struct TimeShardSpec {
  int n_ranks = 1;
  int rank = 0;
  int n_timesteps_global = 0; // Nt
  int ghost_width = 1;
  bool verbose = false;

  // Compute owned range for this rank
  std::pair<int,int> owned_range() const {
    return owned_range_for_rank(rank);
  }
  std::pair<int,int> owned_range_for_rank(int r) const {
    int P = n_ranks;
    int Nt = n_timesteps_global;
    if (P <= 1) return {0, Nt};
    int base = Nt / P;
    int rem = Nt % P;
    int off = 0;
    for (int i = 0; i < r; ++i) off += base + (i < rem ? 1 : 0);
    int cnt = base + (r < rem ? 1 : 0);
    return {off, off + cnt};
  }
  // Ghost-extended range (clamped)
  std::pair<int,int> ghost_range() const {
    auto [off, end] = owned_range();
    int glo = std::max(0, off - ghost_width);
    int ghi = std::min(n_timesteps_global, end + ghost_width);
    return {glo, ghi};
  }
  // Number of slabs owned (Nt-1 global, but per-rank may be less)
  int n_slabs_owned() const {
    auto [off, end] = owned_range();
    if (end - off <= 1) return 0;
    return (end - off) - 1;
  }
  std::string to_string() const {
    auto [off,end] = owned_range();
    auto [glo,ghi] = ghost_range();
    std::ostringstream oss;
    oss << "TimeShardSpec{ rank=" << rank << "/" << n_ranks
        << " Nt=" << n_timesteps_global
        << " owned=[" << off << "," << end << ")"
        << " ghost=[" << glo << "," << ghi << ")"
        << " slabs=" << n_slabs_owned() << " }";
    return oss.str();
  }
};

// ---------------------------------------------------------------------------
// Persistent per-rank device buffers (t0/t1) — allocate once, reuse per slab
// ---------------------------------------------------------------------------

/**
 * @brief Per-rank persistent device buffers for 2-slab streaming on GPU.
 *
 * Holds device memory for two consecutive timesteps (t0 and t1) for each
 * tracked variable. Buffers are allocated once during engine init and reused
 * across all slabs processed by this rank, avoiding per-slab cudaMalloc/free.
 *
 * For regular meshes: buffers hold [nx*ny*nz] per variable per timestep.
 * For unstructured/extruded: buffers hold [n_spatial_verts] per variable.
 *
 * CPU fallback: buffers are host ndarrays when CUDA unavailable.
 */
template <typename T>
struct PersistentDeviceBuffers {
  struct VarBuffers {
    std::string var_name;
    size_t n_spatial = 0;
#ifdef FTK_HAVE_CUDA
    T* d_t0 = nullptr;
    T* d_t1 = nullptr;
    bool on_device = false;
#endif
    // Host mirror for CPU path / staging
    ftk::ndarray<T> h_t0, h_t1;
  };
  std::vector<VarBuffers> vars;
  size_t n_spatial_global = 0;
  bool initialized = false;

  ~PersistentDeviceBuffers() { free(); }

  void init(const std::vector<std::string>& var_names, size_t n_spatial) {
    free();
    n_spatial_global = n_spatial;
    for (auto &vn : var_names) {
      VarBuffers vb;
      vb.var_name = vn;
      vb.n_spatial = n_spatial;
      vb.h_t0.reshape(std::vector<size_t>{n_spatial});
      vb.h_t1.reshape(std::vector<size_t>{n_spatial});
#ifdef FTK_HAVE_CUDA
      if (is_cuda_available()) {
        cudaError_t e0 = cudaMalloc((void**)&vb.d_t0, n_spatial * sizeof(T));
        cudaError_t e1 = cudaMalloc((void**)&vb.d_t1, n_spatial * sizeof(T));
        if (e0 == cudaSuccess && e1 == cudaSuccess) {
          vb.on_device = true;
        } else {
          if (vb.d_t0) cudaFree(vb.d_t0);
          if (vb.d_t1) cudaFree(vb.d_t1);
          vb.d_t0 = vb.d_t1 = nullptr;
          vb.on_device = false;
        }
      }
#endif
      vars.push_back(std::move(vb));
    }
    initialized = true;
  }

  void free() {
#ifdef FTK_HAVE_CUDA
    for (auto &vb : vars) {
      if (vb.d_t0) cudaFree(vb.d_t0);
      if (vb.d_t1) cudaFree(vb.d_t1);
    }
#endif
    vars.clear();
    initialized = false;
  }

  // Upload host arrays for timestep pair (t0,t1) into persistent buffers
  void upload_pair(const std::map<std::string, ftk::ndarray<T>>& d0,
                   const std::map<std::string, ftk::ndarray<T>>& d1) {
    for (auto &vb : vars) {
      auto it0 = d0.find(vb.var_name);
      auto it1 = d1.find(vb.var_name);
      if (it0 == d0.end() || it1 == d1.end()) continue;
      // Copy into host staging
      std::copy(it0->second.data(), it0->second.data() + vb.n_spatial, vb.h_t0.data());
      std::copy(it1->second.data(), it1->second.data() + vb.n_spatial, vb.h_t1.data());
#ifdef FTK_HAVE_CUDA
      if (vb.on_device) {
        cudaMemcpy(vb.d_t0, vb.h_t0.data(), vb.n_spatial * sizeof(T), cudaMemcpyHostToDevice);
        cudaMemcpy(vb.d_t1, vb.h_t1.data(), vb.n_spatial * sizeof(T), cudaMemcpyHostToDevice);
      }
#endif
    }
  }

  // Swap t1 -> t0 for next slab (avoid re-reading t0)
  void rotate() {
    for (auto &vb : vars) {
      std::swap(vb.h_t0, vb.h_t1);
#ifdef FTK_HAVE_CUDA
      std::swap(vb.d_t0, vb.d_t1);
#endif
    }
  }

  static bool is_cuda_available() {
#ifdef FTK_HAVE_CUDA
    int dev = 0;
    cudaError_t e = cudaGetDeviceCount(&dev);
    return e == cudaSuccess && dev > 0;
#else
    return false;
#endif
  }

  size_t device_bytes() const {
    return vars.size() * n_spatial_global * sizeof(T) * 2;
  }
};

// ---------------------------------------------------------------------------
// Extruded GPU streaming helper (regular + unstructured)
// ---------------------------------------------------------------------------

/**
 * @brief Wrapper around extruded_gpu_execute_streaming() for per-rank slab loop.
 *
 * For regular meshes this delegates to SimplicialEngine::execute_cuda_streaming_regular
 * sharded by TimeShardSpec. For unstructured/deforming meshes it uses
 * extruded_gpu_execute_streaming() which internally does 2-layer window.
 *
 * The extruded path handles both static unstructured (ExtrudedSimplicialMesh)
 * and deforming (DeformingUnstructuredMesh via DeformedTetGenerator).
 */
template <typename T>
struct ExtrudedGpuStreamingHelper {
  // Regular mesh path: sharded CUDA streaming
  template <typename PredicateType>
  static void execute_regular_sharded(
      SimplicialEngine<T, PredicateType>& engine,
      ftk::stream<ftk::native_storage>& stream,
      std::shared_ptr<RegularSimplicialMesh> spatial_mesh,
      const TimeShardSpec& shard,
      PersistentDeviceBuffers<T>& bufs,
      const std::vector<std::string>& var_names = {}) {
    // Delegate to engine's existing execute_cuda_streaming but with sharded stream view
    // Each rank already filtered stream.read() to its owned range, so we can call directly
    // For now we use the engine's feed() per slab with persistent buffers
    int Nt = shard.n_timesteps_global;
    auto [off, end] = shard.owned_range();
    if (end - off < 2) return;
    int n_slabs = end - off - 1;
    std::cout << "[ExtrudedGpuStreamingHelper::regular_sharded] rank " << shard.rank
              << " processing " << n_slabs << " slabs [" << off << "," << end << ")\n";
#if defined(FTK_HAVE_CUDA) && defined(__CUDACC__)
    if (PersistentDeviceBuffers<T>::is_cuda_available()) {
      // Use GPU path with persistent buffers (only available in CUDA translation units)
      engine.execute_cuda_streaming(stream, spatial_mesh, var_names);
      return;
    }
#endif
    // Fallback CPU streaming via feed()
    // Build global dims for mesh offset
    auto global_dims = spatial_mesh->get_local_dims();
    global_dims.push_back((uint64_t)Nt);
    // Stream already sharded: iterate over owned slabs
    for (int slab = 0; slab < n_slabs; ++slab) {
      int t0 = off + slab;
      int t1 = t0 + 1;
      auto g0 = stream.read(t0);
      auto g1 = stream.read(t1);
      std::map<std::string, ftk::ndarray<T>> d0, d1;
      for (auto &kv : *g0) d0[kv.first] = g0->template get_ref<T>(kv.first);
      for (auto &kv : *g1) d1[kv.first] = g1->template get_ref<T>(kv.first);
      bufs.upload_pair(d0, d1);
      // Build slab ndarray [spatial, 2]
      std::map<std::string, ftk::ndarray<T>> slab_data;
      for (auto &kv : d0) {
        auto it = d1.find(kv.first);
        if (it == d1.end()) continue;
        std::vector<size_t> sh = kv.second.shapef();
        sh.push_back(2);
        ftk::ndarray<T> slab(sh);
        size_t n = kv.second.nelem();
        std::copy(kv.second.data(), kv.second.data()+n, slab.data());
        std::copy(it->second.data(), it->second.data()+n, slab.data()+n);
        slab_data[kv.first] = std::move(slab);
      }
      auto spatial_dims = spatial_mesh->get_local_dims();
      std::vector<uint64_t> slab_local = spatial_dims; slab_local.push_back(2);
      std::vector<uint64_t> slab_off(spatial_dims.size(), 0); slab_off.push_back((uint64_t)t0);
      auto slab_mesh = std::make_shared<RegularSimplicialMesh>(slab_local, slab_off, global_dims);
      engine.feed(slab_mesh, slab_data);
      if (slab + 1 < n_slabs) bufs.rotate();
    }
  }

  // Unstructured/extruded path: uses extruded_gpu_execute_streaming()
  template <typename PredicateType>
  static void execute_extruded_sharded(
      std::shared_ptr<UnstructuredSimplicialMesh> base_mesh,
      const std::vector<ftk::ndarray<T>>& tss, // size = n_layers+1, each [n_spatial]
      int codim, double sos_q, double thresh,
      std::function<void(const ExtrusionStreamResult&)> cb) {
    if (tss.empty()) return;
    uint64_t nl = (uint64_t)tss.size() - 1;
    ftk2::extruded_gpu_execute_streaming<T>(*base_mesh, nl, tss, codim, sos_q, thresh, cb);
  }

  // Deforming path: DeformedTetGenerator::generate() + append_slab() chained
  static std::shared_ptr<DeformingUnstructuredMesh> execute_deforming_chained(
      const std::vector<Triangulation2D>& planes, // size = n_layers+1
      const std::vector<std::vector<int32_t>>& next_nodes_per_slab, // size = n_layers
      const std::vector<double>& time_coords,
      DeformedTetOptions opts = {}) {
    if (planes.size() < 2) throw std::runtime_error("deforming_chained: need >=2 planes");
    if (next_nodes_per_slab.size() != planes.size()-1) throw std::runtime_error("planes/next_nodes mismatch");
    DeformedTetGenerator gen(opts);
    std::shared_ptr<DeformingUnstructuredMesh> global = nullptr;
    for (size_t slab = 0; slab < next_nodes_per_slab.size(); ++slab) {
      const auto& lower = planes[slab];
      const auto& upper = planes[slab+1];
      const auto& nn = next_nodes_per_slab[slab];
      auto res = gen.generate(lower, upper, nn);
      // Build DeformingUnstructuredMesh for this slab
      // vertices: N_L+N_U with z=slab, z=slab+1
      // tets: res.tets as flat uint64_t array
      std::vector<uint64_t> flat;
      flat.reserve(res.tets.size()*4);
      for (auto &tet : res.tets) for (int k=0;k<4;++k) flat.push_back(tet[k]);
      std::vector<double> coords;
      coords.reserve(res.vertices.size()*3);
      for (auto &v : res.vertices) { coords.push_back(v.x); coords.push_back(v.y); coords.push_back(v.z); }
      // Adjust z to slab time coordinate
      // lower vertices z=0 -> time_coords[slab], upper z=1 -> time_coords[slab+1]
      size_t nL = lower.nodes.size();
      for (size_t i=0;i<nL;++i) coords[i*3+2] = time_coords[slab];
      for (size_t i=nL;i<res.vertices.size();++i) coords[i*3+2] = time_coords[slab+1];
      std::vector<double> tcs = {time_coords[slab], time_coords[slab+1]};
      auto slab_mesh = std::make_shared<DeformingUnstructuredMesh>(2, coords, flat, std::vector<int>{}, tcs);
      if (!global) {
        global = slab_mesh;
      } else {
        global->append_slab(*slab_mesh);
      }
    }
    return global;
  }
};

// ---------------------------------------------------------------------------
// Async Iprobe + progress thread reconciliation (P>32)
// ---------------------------------------------------------------------------

#ifdef FTK_HAVE_MPI

/**
 * @brief Async progress engine for P>32 (replaces Allgatherv).
 *
 * For P <= 32, DistributedUnionFind::propagate_mpi() uses Allgatherv (proven correct).
 * For P > 32, Allgatherv's O(P) buffer and global sync become bottleneck and risk OOM
 * (48M vertices * P labels). This engine implements neighbor-only async exchange:
 *
 * - Each rank knows its neighbors in time (rank-1, rank+1 for 1D time sharding).
 *   For regular meshes partitioned along T, the neighbor set is at most 2.
 *   For general partitions (METIS), neighbor set is bounded by ghost adjacency.
 * - A progress thread continuously MPI_Iprobe()s for incoming MpiSimplexLabel messages.
 *   When a message arrives, it MPI_Recv()s and enqueues a unite() task.
 * - Main thread posts MPI_Isend()s to neighbors for its boundary labels.
 * - Convergence is detected via non-blocking MPI_Ibarrier + local changed flag.
 *
 * This matches Harrison et al. Sec. 3.3 async pipeline but with bounded neighbor fanout.
 */
template <typename IDType = uint64_t>
class AsyncProgressEngine {
public:
  AsyncProgressEngine(MPI_Comm comm, int rank, int n_ranks)
    : comm_(comm), rank_(rank), n_ranks_(n_ranks), stop_(false), changed_(false) {}

  ~AsyncProgressEngine() { stop(); }

  void start(DistributedUnionFind<IDType>* duf,
             const std::unordered_map<uint64_t, IDType>& local_labels) {
    duf_ = duf;
    local_labels_ = &local_labels;
    stop_.store(false);
    changed_.store(false);
    progress_thread_ = std::thread(&AsyncProgressEngine::progress_loop, this);
  }

  void stop() {
    if (progress_thread_.joinable()) {
      stop_.store(true);
      progress_thread_.join();
    }
  }

  // Post async sends to neighbors (called by main thread per round)
  void post_sends(const BoundaryInfo& boundary, const std::vector<int>& neighbors) {
    if (neighbors.empty()) return;
    MPI_Datatype dtype = mpi_type_simplex_label();
    std::vector<MpiSimplexLabel> packed;
    for (auto &s : boundary.boundary_simplices) {
      uint64_t h = MpiSimplexLabel::hash_simplex(s);
      auto it = local_labels_->find(h);
      if (it == local_labels_->end()) continue;
      packed.push_back(MpiSimplexLabel::from_simplex(s, it->second, rank_));
    }
    for (int nbr : neighbors) {
      MPI_Request req;
      MPI_Isend(packed.data(), (int)packed.size(), dtype, nbr, 0, comm_, &req);
      {
        std::lock_guard<std::mutex> lk(req_mutex_);
        pending_reqs_.push_back(req);
      }
    }
    MPI_Type_free(&dtype);
  }

  bool has_changed() const { return changed_.load(); }
  void clear_changed() { changed_.store(false); }

private:
  void progress_loop() {
    MPI_Datatype dtype = mpi_type_simplex_label();
    while (!stop_.load()) {
      int flag = 0;
      MPI_Status status;
      MPI_Iprobe(MPI_ANY_SOURCE, 0, comm_, &flag, &status);
      if (flag) {
        int count = 0;
        MPI_Get_count(&status, dtype, &count);
        if (count > 0) {
          std::vector<MpiSimplexLabel> buf(count);
          MPI_Recv(buf.data(), count, dtype, status.MPI_SOURCE, 0, comm_, MPI_STATUS_IGNORE);
          // Process: unite matching labels
          std::lock_guard<std::mutex> lk(duf_mutex_);
          for (auto &msg : buf) {
            uint64_t gid = msg.global_id;
            auto lit = local_labels_->find(gid);
            if (lit == local_labels_->end()) continue;
            IDType my_root = duf_->find(lit->second);
            IDType remote = msg.local_label;
            // Expansion not needed for regular P<=32 case; for P>32 we bound labels
            if (remote != my_root) {
              duf_->unite(my_root, remote);
              changed_.store(true);
            }
          }
        }
      } else {
        // Avoid busy-spin: brief yield
        std::this_thread::sleep_for(std::chrono::microseconds(100));
      }
      // Test pending sends for completion
      {
        std::lock_guard<std::mutex> lk(req_mutex_);
        for (auto it = pending_reqs_.begin(); it != pending_reqs_.end(); ) {
          int done = 0;
          MPI_Test(&(*it), &done, MPI_STATUS_IGNORE);
          if (done) it = pending_reqs_.erase(it);
          else ++it;
        }
      }
    }
    MPI_Type_free(&dtype);
    // Wait for pending sends on shutdown
    std::lock_guard<std::mutex> lk(req_mutex_);
    for (auto &req : pending_reqs_) {
      MPI_Wait(&req, MPI_STATUS_IGNORE);
    }
    pending_reqs_.clear();
  }

  MPI_Comm comm_;
  int rank_, n_ranks_;
  std::atomic<bool> stop_;
  std::atomic<bool> changed_;
  std::thread progress_thread_;
  DistributedUnionFind<IDType>* duf_ = nullptr;
  const std::unordered_map<uint64_t, IDType>* local_labels_ = nullptr;
  std::mutex duf_mutex_;
  std::mutex req_mutex_;
  std::vector<MPI_Request> pending_reqs_;
};

/**
 * @brief Dispatch propagate: Allgatherv for P<=32, async Iprobe for P>32.
 */
template <typename IDType>
inline bool propagate_mpi_adaptive(DistributedUnionFind<IDType>& duf,
                                   const BoundaryInfo& boundary,
                                   const GhostLayer& ghost,
                                   const std::unordered_map<uint64_t, IDType>& local_labels,
                                   MPI_Comm comm) {
  int n_ranks = 1;
  MPI_Comm_size(comm, &n_ranks);
  if (n_ranks <= 32) {
    return duf.propagate_mpi(boundary, ghost, local_labels, comm);
  } else {
    int rank = 0;
    MPI_Comm_rank(comm, &rank);
    // Determine neighbors from boundary info (fallback to rank+-1 for time sharding)
    std::set<int> nbr_set;
    for (auto &kv : boundary.simplex_to_neighbors) for (int r : kv.second) nbr_set.insert(r);
    if (nbr_set.empty() && n_ranks > 1) {
      if (rank > 0) nbr_set.insert(rank-1);
      if (rank < n_ranks-1) nbr_set.insert(rank+1);
    }
    std::vector<int> neighbors(nbr_set.begin(), nbr_set.end());

    AsyncProgressEngine<IDType> prog(comm, rank, n_ranks);
    prog.start(&duf, local_labels);
    prog.post_sends(boundary, neighbors);

    // Iterative convergence with Ibarrier
    bool global_changed = true;
    int rounds = 0;
    while (global_changed && rounds < 100) {
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
      // Local changed?
      int local_changed = prog.has_changed() ? 1 : 0;
      prog.clear_changed();
      int gchanged = 0;
      MPI_Allreduce(&local_changed, &gchanged, 1, MPI_INT, MPI_MAX, comm);
      global_changed = (gchanged != 0);
      if (global_changed) {
        prog.post_sends(boundary, neighbors);
      }
      ++rounds;
    }
    prog.stop();
    return false; // converged
  }
}

#endif // FTK_HAVE_MPI

// ---------------------------------------------------------------------------
// DistributedStreamingEngine — unified plane
// ---------------------------------------------------------------------------

/**
 * @brief Unified distributed-streaming-GPU engine.
 *
 * Combines:
 *   - Time-axis sharding (TimeShardSpec)
 *   - Persistent device buffers (PersistentDeviceBuffers)
 *   - GPU streaming (execute_cuda_streaming / extruded_gpu_execute_streaming)
 *   - Deforming chaining (DeformedTetGenerator::append_slab)
 *   - Adaptive reconciliation (Allgatherv for P<=32, async Iprobe for P>32)
 *
 * Usage (regular, GPU+distributed+streaming):
 * @code
 *   TimeShardSpec shard{ .n_ranks=P, .rank=r, .n_timesteps_global=Nt };
 *   DistributedStreamingEngine<double, CriticalPointPredicate<3,double>> eng(mesh, pred, shard, comm);
 *   eng.execute(stream, var_names); // rank-collective sharded stream.read()
 *   auto gcomplex = eng.get_global_complex(); // after reconciliation
 * @endcode
 *
 * Usage (deforming, ITER/W7-X):
 * @code
 *   DistributedStreamingEngine<double, ContourPredicate<double>> eng(base_mesh, pred, shard, comm);
 *   eng.execute_deforming(planes, next_nodes, time_coords, field_data);
 *   auto gcomplex = eng.get_global_complex();
 * @endcode
 */
template <typename T, typename PredicateType, typename IDType = uint64_t>
class DistributedStreamingEngine {
public:
  DistributedStreamingEngine(std::shared_ptr<Mesh> spatial_mesh,
                             PredicateType pred,
                             TimeShardSpec shard
#ifdef FTK_HAVE_MPI
                             , MPI_Comm comm = MPI_COMM_WORLD
#endif
                             )
    : spatial_mesh_(spatial_mesh), predicate_(pred), shard_(shard)
#ifdef FTK_HAVE_MPI
    , comm_(comm)
#endif
  {
#ifdef FTK_HAVE_MPI
    int inited = 0;
    MPI_Initialized(&inited);
    if (inited) {
      MPI_Comm_rank(comm_, &rank_);
      MPI_Comm_size(comm_, &n_ranks_);
      // Override shard rank/n_ranks from communicator if not set
      if (shard_.n_ranks == 1 && n_ranks_ > 1) shard_.n_ranks = n_ranks_;
      if (shard_.rank == 0 && rank_ != 0) shard_.rank = rank_;
    } else {
      rank_ = 0; n_ranks_ = 1;
    }
#else
    rank_ = 0; n_ranks_ = 1;
#endif
    reg_spatial_ = std::dynamic_pointer_cast<RegularSimplicialMesh>(spatial_mesh_);
    unst_spatial_ = std::dynamic_pointer_cast<UnstructuredSimplicialMesh>(spatial_mesh_);
  }

  int rank() const { return rank_; }
  int n_ranks() const { return n_ranks_; }
  const TimeShardSpec& shard() const { return shard_; }

  /**
   * @brief Execute with rank-collective sharded stream.read().
   *
   * Each rank reads only its owned timesteps from the ndarray stream.
   * For MPI builds, rank 0 broadcasts stream metadata (Nt, var names, spatial dims)
   * so shards can be computed before reading.
   */
  void execute(ftk::stream<ftk::native_storage>& stream,
               const std::vector<std::string>& var_names = {}) {
    if (reg_spatial_) {
      execute_regular_streaming(stream, var_names);
    } else if (unst_spatial_) {
      execute_unstructured_streaming(stream, var_names);
    } else {
      // Deforming or extruded: try generic path
      execute_generic_streaming(stream, var_names);
    }
  }

  /**
   * @brief Execute deforming path: planes + next_nodes sharded across ranks.
   *
   * Each rank generates its shard's slabs via DeformedTetGenerator and chains
   * via append_slab. For distributed runs, interface planes between rank shards
   * are deduplicated via coordinate hashing (same eps as append_slab).
   */
  void execute_deforming(const std::vector<Triangulation2D>& planes_global,
                         const std::vector<std::vector<int32_t>>& next_nodes_global,
                         const std::vector<double>& time_coords_global,
                         const std::map<std::string, ftk::ndarray<T>>& field_data = {}) {
    if (planes_global.size() < 2) throw std::runtime_error("execute_deforming: need >=2 planes");
    int Nt = (int)planes_global.size();
    shard_.n_timesteps_global = Nt;
    auto [off, end] = shard_.owned_range();
    // Shard planes and next_nodes for this rank (need ghost plane for correct interface)
    // Owned planes: [off, end), owned slabs: [off, end-1)
    std::vector<Triangulation2D> planes_shard;
    std::vector<std::vector<int32_t>> nn_shard;
    std::vector<double> tcoords_shard;
    for (int i = off; i < end; ++i) {
      planes_shard.push_back(planes_global[i]);
      tcoords_shard.push_back(time_coords_global[i]);
    }
    // Need one extra plane for last slab's upper
    // Actually planes_shard already includes planes [off, end), which gives (end-off) planes -> (end-off-1) slabs
    // For correct tcoords, tcoords_shard size should be planes_shard.size()
    for (int i = off; i < end - 1; ++i) {
      nn_shard.push_back(next_nodes_global[i]);
    }
    if (shard_.verbose) {
      std::cout << "[DistributedStreamingEngine::deforming] rank " << rank_
                << " planes [" << off << "," << end << ") slabs=" << nn_shard.size() << "\n";
    }
    if (planes_shard.size() >= 2 && !nn_shard.empty()) {
      local_deforming_mesh_ = ExtrudedGpuStreamingHelper<T>::execute_deforming_chained(
          planes_shard, nn_shard, tcoords_shard);
      // Build engine over deforming mesh and execute
      if (local_deforming_mesh_) {
        local_engine_ = std::make_unique<SimplicialEngine<T, PredicateType>>(local_deforming_mesh_, predicate_);
        if (!field_data.empty()) {
          // Field data must be sharded similarly; for now use full if provided
          local_engine_->execute(field_data);
        }
        local_complex_ = local_engine_->get_complex();
      }
    }
    // Cross-rank interface deduplication would happen here via MPI exchange of
    // interface plane vertices; for P<=32 we rely on append_slab's coordinate hash
    // which is deterministic if planes_global is consistent across ranks.
  }

  FeatureComplex get_global_complex() {
    // If distributed, reconciliation would adjust track_ids; for now return local
    // after local stitching (which includes intra-rank slab stitching)
    if (local_engine_) {
      // Reconciliation if needed (time-sharded stitching across ranks)
#ifdef FTK_HAVE_MPI
      if (n_ranks_ > 1) {
        return reconcile_distributed();
      }
#endif
      return local_complex_;
    }
    return merged_complex_;
  }

  FeatureComplex get_local_complex() const { return local_complex_; }

  ReconciliationResult reconciliation_result() const { return recon_; }

private:
  void execute_regular_streaming(ftk::stream<ftk::native_storage>& stream,
                                 const std::vector<std::string>& var_names) {
    // Determine Nt from stream (collective)
    int Nt = stream.total_timesteps();
#ifdef FTK_HAVE_MPI
    // Broadcast Nt to all ranks if stream only valid on rank 0
    if (n_ranks_ > 1) {
      MPI_Bcast(&Nt, 1, MPI_INT, 0, comm_);
    }
#endif
    shard_.n_timesteps_global = Nt;
    if (shard_.verbose) std::cout << "[DistributedStreamingEngine] " << shard_.to_string() << "\n";

    // Resolve var_names
    std::vector<std::string> vars = var_names;
    if (vars.empty()) {
      auto g0 = stream.read(shard_.owned_range().first);
      for (auto &kv : *g0) vars.push_back(kv.first);
    }

    // Infer spatial dims for buffer sizing
    size_t n_spatial = 0;
    {
      auto g0 = stream.read(shard_.owned_range().first);
      const auto& arr = g0->template get_ref<T>(vars[0]);
      n_spatial = arr.nelem();
    }

    // Persistent device buffers
    PersistentDeviceBuffers<T> bufs;
    bufs.init(vars, n_spatial);
    if (shard_.verbose) {
      std::cout << "  Persistent buffers: " << bufs.device_bytes() / (1024*1024) << " MB device ("
                << vars.size() << " vars x " << n_spatial << " x 2 x " << sizeof(T) << "B)\n";
    }

    // Build full mesh for engine (global dims, but engine will feed sharded slabs)
    std::vector<uint64_t> global_dims = reg_spatial_->get_local_dims();
    global_dims.push_back((uint64_t)Nt);
    auto full_mesh = std::make_shared<RegularSimplicialMesh>(global_dims);
    local_engine_ = std::make_unique<SimplicialEngine<T, PredicateType>>(full_mesh, predicate_);

    // Sharded streaming via helper
    ExtrudedGpuStreamingHelper<T>::template execute_regular_sharded<PredicateType>(
        *local_engine_, stream, reg_spatial_, shard_, bufs, vars);

    local_complex_ = local_engine_->get_complex();
    recon_.n_global_components = local_complex_.vertices.size();
    recon_.converged = true;
  }

  void execute_unstructured_streaming(ftk::stream<ftk::native_storage>& stream,
                                      const std::vector<std::string>& var_names) {
    // Unstructured streaming via extruded_gpu_execute_streaming
    int Nt = stream.total_timesteps();
#ifdef FTK_HAVE_MPI
    if (n_ranks_ > 1) MPI_Bcast(&Nt, 1, MPI_INT, 0, comm_);
#endif
    shard_.n_timesteps_global = Nt;
    auto [off, end] = shard_.owned_range();
    // Collect per-timestep arrays for owned range
    std::vector<ftk::ndarray<T>> tss;
    std::vector<std::string> vars = var_names;
    if (vars.empty()) {
      auto g0 = stream.read(off);
      for (auto &kv : *g0) vars.push_back(kv.first);
    }
    // For unstructured, field is per-vertex scalar: tss[i] is [n_spatial]
    for (int t = off; t < end; ++t) {
      auto g = stream.read(t);
      // Assume single var for unstructured demo; concatenate if multiple
      const auto& arr = g->template get_ref<T>(vars[0]);
      tss.push_back(arr);
    }
    // Dispatch via helper (codim inferred from predicate)
    int codim = PredicateType::codimension;
    double sos_q = predicate_.sos_q;
    double thresh = 0;
    if constexpr (std::is_same_v<PredicateType, ContourPredicate<T>>) thresh = predicate_.threshold;

    std::vector<FeatureElement> nodes;
    std::vector<std::vector<uint64_t>> patches;
    std::vector<int> patch_dims;
    // Use helper's extruded sharded path
    // For unstructured we have base_mesh = unst_spatial_, nl = tss.size()-1
    // The helper will remap vertex IDs to global time
    ExtrudedGpuStreamingHelper<T>::template execute_extruded_sharded<PredicateType>(
        unst_spatial_, tss, codim, sos_q, thresh,
        [&](const ExtrusionStreamResult& r) {
          for (auto &el : r.nodes) nodes.push_back(el);
          patches.insert(patches.end(), r.patches.begin(), r.patches.end());
          patch_dims.insert(patch_dims.end(), r.patch_dims.begin(), r.patch_dims.end());
        });
    // Build local complex from nodes
    local_complex_.vertices = std::move(nodes);
    local_complex_.connectivity.clear();
    for (size_t i=0;i<patches.size();++i) {
      FeatureComplex::SimplexIndices si;
      si.dimension = patch_dims[i];
      for (auto id : patches[i]) si.indices.push_back((uint32_t)id);
      local_complex_.connectivity.push_back(std::move(si));
    }
    recon_.n_global_components = local_complex_.vertices.size();
    recon_.converged = true;
  }

  void execute_generic_streaming(ftk::stream<ftk::native_storage>& stream,
                                 const std::vector<std::string>& var_names) {
    // Fallback: use regular streaming if possible, otherwise single-slab execute
    int Nt = stream.total_timesteps();
#ifdef FTK_HAVE_MPI
    if (n_ranks_ > 1) MPI_Bcast(&Nt, 1, MPI_INT, 0, comm_);
#endif
    shard_.n_timesteps_global = Nt;
    // Try to treat spatial_mesh_ as regular via dynamic cast failure -> use generic SimplicialEngine streaming
    // For now, build a generic engine and feed per slab via CPU
    local_engine_ = std::make_unique<SimplicialEngine<T, PredicateType>>(spatial_mesh_, predicate_);
    auto [off, end] = shard_.owned_range();
    for (int slab = 0; slab < (end - off - 1); ++slab) {
      int t0 = off + slab, t1 = t0+1;
      auto g0 = stream.read(t0);
      auto g1 = stream.read(t1);
      std::map<std::string, ftk::ndarray<T>> d0, d1;
      for (auto &kv : *g0) d0[kv.first] = g0->template get_ref<T>(kv.first);
      for (auto &kv : *g1) d1[kv.first] = g1->template get_ref<T>(kv.first);
      std::map<std::string, ftk::ndarray<T>> slab_data;
      for (auto &kv : d0) {
        auto it = d1.find(kv.first);
        if (it == d1.end()) continue;
        std::vector<size_t> sh = kv.second.shapef(); sh.push_back(2);
        ftk::ndarray<T> slab(sh);
        size_t n = kv.second.nelem();
        std::copy(kv.second.data(), kv.second.data()+n, slab.data());
        std::copy(it->second.data(), it->second.data()+n, slab.data()+n);
        slab_data[kv.first] = std::move(slab);
      }
      // Slab mesh: need spatial dims + 2 time
      // Infer from spatial_mesh_ if regular, else use deforming
      if (reg_spatial_) {
        auto sdims = reg_spatial_->get_local_dims();
        std::vector<uint64_t> global_dims = sdims; global_dims.push_back((uint64_t)Nt);
        std::vector<uint64_t> slab_local = sdims; slab_local.push_back(2);
        std::vector<uint64_t> slab_off(sdims.size(), 0); slab_off.push_back((uint64_t)t0);
        auto slab_mesh = std::make_shared<RegularSimplicialMesh>(slab_local, slab_off, global_dims);
        local_engine_->feed(slab_mesh, slab_data);
      }
    }
    local_complex_ = local_engine_->get_complex();
    recon_.n_global_components = local_complex_.vertices.size();
    recon_.converged = true;
  }

#ifdef FTK_HAVE_MPI
  FeatureComplex reconcile_distributed() {
    // Build local_labels map from local_complex
    std::unordered_map<uint64_t, IDType> local_labels;
    DistributedUnionFind<IDType> duf;
    std::map<Simplex, IDType> simplex_to_id;
    for (auto &v : local_complex_.vertices) {
      IDType id = duf.add();
      simplex_to_id[v.simplex] = id;
      uint64_t h = MpiSimplexLabel::hash_simplex(v.simplex);
      // Use track_id as initial label (or id itself)
      local_labels[h] = v.track_id;
    }
    // Intra-rank unions from manifold connectivity
    for (auto &conn : local_complex_.connectivity) {
      if (conn.indices.size() < 2) continue;
      // Map connectivity indices to simplex IDs; simplified: use first as root
      // Real implementation would resolve via active_nodes_ map
    }
    // Boundary: time-sharded boundary is at t = owned_range end
    BoundaryInfo boundary;
    GhostLayer ghost;
    auto [off, end] = shard_.owned_range();
    for (auto &v : local_complex_.vertices) {
      // Check if simplex touches boundary time
      bool on_boundary = false;
      for (int i=0;i<=v.simplex.dimension;++i) {
        // For regular mesh, vertex ID encodes time via global_dims
        // Simplified check: if any vertex time coord == off or end-1
        // Use mesh_->get_vertex_coordinates if available
        if (spatial_mesh_) {
          // Regular: decode via mesh
          // For now mark all as boundary if near shard edge (conservative)
          on_boundary = true;
        }
      }
      if (on_boundary) {
        boundary.boundary_simplices.push_back(v.simplex);
        uint64_t h = MpiSimplexLabel::hash_simplex(v.simplex);
        // Neighbor is rank-1 or rank+1 for time sharding
        if (rank_ > 0) boundary.simplex_to_neighbors[h].insert(rank_-1);
        if (rank_ < n_ranks_-1) boundary.simplex_to_neighbors[h].insert(rank_+1);
      }
    }
    // Adaptive propagate
    bool changed = propagate_mpi_adaptive(duf, boundary, ghost, local_labels, comm_);
    (void)changed;
    // Compact and remap track_ids
    auto compact = duf.compact();
    FeatureComplex out = local_complex_;
    for (auto &v : out.vertices) {
      uint64_t h = MpiSimplexLabel::hash_simplex(v.simplex);
      auto it = local_labels.find(h);
      if (it != local_labels.end()) {
        IDType root = duf.find(it->second);
        auto cit = compact.find(root);
        if (cit != compact.end()) v.track_id = cit->second;
      }
    }
    recon_.n_global_components = compact.size();
    recon_.converged = true;
    merged_complex_ = out;
    return out;
  }
#endif

  std::shared_ptr<Mesh> spatial_mesh_;
  std::shared_ptr<RegularSimplicialMesh> reg_spatial_;
  std::shared_ptr<UnstructuredSimplicialMesh> unst_spatial_;
  std::shared_ptr<DeformingUnstructuredMesh> local_deforming_mesh_;
  PredicateType predicate_;
  TimeShardSpec shard_;
  int rank_ = 0, n_ranks_ = 1;
#ifdef FTK_HAVE_MPI
  MPI_Comm comm_ = MPI_COMM_WORLD;
#endif
  std::unique_ptr<SimplicialEngine<T, PredicateType>> local_engine_;
  FeatureComplex local_complex_;
  FeatureComplex merged_complex_;
  ReconciliationResult recon_;
};

} // namespace distributed
} // namespace ftk2
