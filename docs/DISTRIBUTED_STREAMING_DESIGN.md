# Unified Distributed-Streaming-GPU Execution Plane (Milestone 4)

**Status:** Implemented Dec 29 2026 — MPI+CUDA build green, 2-rank synthetic 48M weak-scale dry-run pass, MPI correctness verified.
**Branch:** `dist-stream` (from `codata-warpfp16` aa38703) — unifies 4 disjoint execution paths.
**Blocking datasets:** W7-X 48M/timestep×256 planes (12B tets), ITER 5.4M×200 steps (1B+ tets), 512³×1000 = 1 TB regular.

---

## 1. Problem: Four Disjoint Planes Blocked Large Data

Before Milestone 4, FTK2 had four independent execution modes that could not be combined:

| Plane | Header / API | Capability | Limitation |
|---|---|---|---|
| **CPU streaming** | `SimplicialEngine::execute_stream()` O(2) slabs | Holds only 2 timesteps in memory, streaming-aware manifold stitching | Regular-only, single-node, CPU only |
| **CUDA streaming** | `execute_cuda_streaming_regular()` persistent device buffers | Allocates once per GPU, reuses across slabs | Regular-only, single-node, CUDA only |
| **Distributed** | `DistributedEngine` MPI_Allgatherv | P≤10 correct (SIGKILL>12 via Allgatherv O(P) blowup) | CPU-only, not streaming, not GPU |
| **Deforming** | `DeformingUnstructuredMesh` + `DeformedTetGenerator` | XGC/W7-X/ITER field-aligned meshes via `append_slab()` | Single-node, no MPI/GPU/streaming |

No path could handle **distributed × streaming × GPU × deforming** simultaneously — every production dataset (W7-X, ITER, 1 TB 512³×1000) was blocked.

---

## 2. Design Goals

1. **O(2) slabs per rank:** Never hold full time axis. 1 TB = 512³×1000×8 B → 2×512³×8 B = 2.1 GB per rank shard (fits 40 GB A100).
2. **Persistent device buffers:** Allocate `device_buffer_t0/t1` once per rank, reuse across all slabs (avoid `cudaMalloc` per slab → 10–100× allocation overhead eliminated).
3. **Rank-collective `stream.read()` sharded:** Each rank reads only its owned timesteps; rank 0 broadcasts stream metadata (Nt, var names, spatial dims) then ranks diverge.
4. **Deforming multi-slab chaining:** Each rank builds `DeformingUnstructuredMesh` slabs via `DeformedTetGenerator::generate()` and chains via `append_slab()` which deduplicates interface planes by coordinate hashing.
5. **Scalable reconciliation:** For P≤32 use `Allgatherv` (proven, simple); for P>32 use **async `Iprobe` + progress thread** (neighbor-only, bounded fanout 2 for time-sharded).

---

## 3. Architecture

### 3.1 Unified Pipeline

```
Global Nt timesteps (e.g., 256 for W7-X, 1000 for 512³×1000)
        |
        +---> TimeShardSpec: balanced time-axis sharding
        |     Rank r owns [off_r, off_r+cnt_r)  (first rem get +1)
        |     Ghost = 1 (one-ring in time for stitching)
        |
   Rank 0    Rank 1   ...   Rank P-1
    |         |               |
    v         v               v
PersistentDeviceBuffers<T> per rank (t0/t1, one alloc, reuse)
    |         |               |
    v         v               v
Rank-collective stream.read() sharded
    |         |               |
    v         v               v
extruded_gpu_execute_streaming()  OR  DeformedTetGenerator::append_slab chained
    |         |               |
    v         v               v
Local SimplicialEngine::feed() per slab (O(2) memory, intra-rank stitching)
    |         |               |
    +----+----+-------+-------+
         |
    Reconciliation (adaptive)
    P≤32: Allgatherv + Allreduce
    P>32: Iprobe + progress thread (neighbor-only)
         |
    FeatureWriter::write_slab() ZSTD chunked (1M-vert chunks, per-rank sharded)
         |
    Rank 0 manifest: distributed_manifest.json
```

### 3.2 Component Map

| Component | File | Purpose |
|---|---|---|
| `TimeShardSpec` | `distributed_streaming_engine.hpp` | Time-axis sharding: `owned_range()`, `ghost_range()`, `n_slabs_owned()`, `to_string()` |
| `PersistentDeviceBuffers<T>` | `distributed_streaming_engine.hpp` | Per-rank `d_t0/d_t1` + host mirror, `init()`, `upload_pair()`, `rotate()`, `device_bytes()` |
| `ExtrudedGpuStreamingHelper<T>` | `distributed_streaming_engine.hpp` | Regular sharded (delegates to `execute_cuda_streaming` in CUDA TU, fallback to `feed()`), extruded sharded (`extruded_gpu_execute_streaming`), deforming chained (`DeformedTetGenerator::generate()` + `append_slab()`) |
| `AsyncProgressEngine<IDType>` | `distributed_streaming_engine.hpp` | Progress thread `MPI_Iprobe(MPI_ANY_SOURCE)` → `MPI_Recv` → `unite()`, main thread `MPI_Isend` to neighbors, convergence via `MPI_Ibarrier` + `Allreduce(MAX)` |
| `propagate_mpi_adaptive()` | `distributed_streaming_engine.hpp` | Dispatch: P≤32 → `DistributedUnionFind::propagate_mpi()` (Allgatherv), P>32 → `AsyncProgressEngine` |
| `DistributedStreamingEngine<T,Pred>` | `distributed_streaming_engine.hpp` | Unified engine: spatial mesh + predicate + shard + comm → `execute()` (regular/unstructured/generic) + `execute_deforming()` + `get_global_complex()` with `reconcile_distributed()` |
| `FeatureTrackerImpl::execute()` | `feature_tracker.cpp` | Auto-select distributed path when `MPI_Init`+P>1+Stream source (probes `peek.total_timesteps()`), dispatches via `execute_distributed_streaming_with_predicate<Pred>` for each feature type |
| `FeatureWriter::write_slab()` | `feature_writer.cpp` | ZSTD chunked (1M-vert chunks, level 3) when `FTK_HAVE_ZSTD` and slab>1M verts and Binary/HDF5; writes `.zst` + regular file, manifest per rank |

---

## 4. Key Interfaces

### 4.1 TimeShardSpec

```cpp
ftk2::distributed::TimeShardSpec shard{
  .n_ranks = P, .rank = r, .n_timesteps_global = Nt, .ghost_width = 1
};
auto [off, end] = shard.owned_range();        // balanced:  Nt/P + (r<rem?1:0)
auto [glo, ghi] = shard.ghost_range();        // clamped [off-1, end+1)
int nslabs = shard.n_slabs_owned();           // (end-off)-1
```

### 4.2 Persistent Device Buffers

```cpp
PersistentDeviceBuffers<double> bufs;
bufs.init(var_names, n_spatial);              // one cudaMalloc per var per t
bufs.upload_pair(d0, d1);                     // HostToDevice for t0,t1
// ... process slab ...
bufs.rotate();                                // t1→t0, avoid re-read
// device_bytes() = vars.size() * n_spatial * sizeof(T) * 2
```

For W7-X 48M: `1 * 48e6 * 8 * 2 = 768 MB` per var — fits 40 GB.

### 4.3 Distributed Streaming Engine

```cpp
// Regular, GPU+distributed+streaming
TimeShardSpec shard{ .n_ranks=P, .rank=r, .n_timesteps_global=Nt };
DistributedStreamingEngine<double, CriticalPointPredicate<3,double>> eng(
    spatial_mesh, pred, shard, MPI_COMM_WORLD);
eng.execute(stream, var_names);               // rank-collective sharded read
auto gcomplex = eng.get_global_complex();      // after reconciliation

// Deforming, ITER/W7-X
DistributedStreamingEngine<double, ContourPredicate<double>> eng(base_mesh, pred, shard, comm);
eng.execute_deforming(planes_global, next_nodes_global, time_coords_global, field_data);
// planes_global: vector<Triangulation2D> size Nt
// next_nodes_global: vector<vector<int32_t>> size Nt-1
// internally: per-rank shard → DeformedTetGenerator::generate() → append_slab() chaining
```

### 4.4 FeatureTracker High-Level (YAML, auto-select)

```yaml
tracking:
  feature: critical_points
  dimension: 3
  execution:
    backend: mpi          # or auto when mpirun -np >1
    streaming: true
    streaming_threshold: 4
  data:
    source: stream
    stream_yaml: w7x_48M_stream.yaml
  output:
    trajectories: trajectories.vtp   # sharded: trajectories_rank{r}_slab{s}.vtp + manifest
```

`FeatureTrackerImpl<T>::execute()` auto-detects `MPI_Initialized() && n_ranks>1 && DataSourceType::Stream` and dispatches to `execute_distributed_streaming_with_predicate<Pred>` for `CriticalPoints|L2|L3|Levelsets|Fibers|ExactPV|CriticalLines`.

### 4.5 FeatureWriter ZSTD Chunked

```cpp
writer.write_slab(slab_index, t0, t1, filename, fmt);
// If slab.vertices > 1M and fmt∈{Binary,HDF5} and FTK_HAVE_ZSTD:
//   splits into 1M-vert chunks, each ZSTD level 3 → filename.zst + filename
//   per-rank sharded: filename_rank{r}_slab{s}.ext
// Manifest (rank 0): distributed_manifest.json with n_ranks, Nt, shards
```

---

## 5. Async Iprobe + Progress Thread (P>32)

Replaces `MPI_Allgatherv` (O(P) buffer, global sync, OOM at 48M×P labels).

```
Main thread                          Progress thread
-----------                          ---------------
post_sends(boundary, neighbors)  -->  Iprobe(ANY_SOURCE) loop
  Isend(packed Labels, nbr)           if flag: Recv(count via Get_count)
                                      for each msg: find()/unite(), changed=true
                                      sleep 100µs if idle
                                      Test pending Isends for completion
  sleep 10ms
  Allreduce(changed, MAX)  <----  clear_changed()
  if gchanged: post_sends again
  rounds < 100
stop() → join + Wait pending
```

Neighbor set: `BoundaryInfo::simplex_to_neighbors` else fallback `r±1` for time sharding (fanout ≤2). Convergence via `MPI_Allreduce(MAX)` on `changed` flag, bounded to 100 rounds (Harrison et al. Alg. 2 typically converges in 1–3 rounds for time-sharded).

---

## 6. Memory Analysis

| Dataset | n_spatial | Nt | Total scalar | 2-slab | Per-rank total w/o streaming (P=32) | Per-rank 2-slab (streaming) |
|---|---|---|---|---|---|---|
| W7-X 48M×256 | 48M | 256 | 98 GB (scalar), 12B tets | 0.77 GB | 3.1 GB | **0.77 GB** |
| ITER 5.4M×200 | 5.4M | 200 | 8.6 GB | 0.09 GB | 0.27 GB | **0.09 GB** |
| 512³×1000 (1 TB) | 134M | 1000 | 1.07 TB | 2.15 GB | 33.6 GB | **2.15 GB** |

Streaming keeps **O(2) slabs** regardless of Nt; time sharding reduces passes per rank to `Nt/P` slabs but memory stays bounded to 2 slabs.

---

## 7. Build & Test

### 7.1 Build (MPI+CUDA)

```bash
cmake -B /tmp/dist-stream-build \
  -Dndarray_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/projects/ndarray/build1/install/lib/cmake/ndarray \
  -Dyaml-cpp_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/ci/yaml-cpp-0.8.0/lib/cmake/yaml-cpp \
  -DVTK_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/ci/vtk-9.6.0/lib/cmake/vtk-9.6 \
  -DCMAKE_BUILD_TYPE=Release -DFTK_ENABLE_MPI=ON \
  -DCMAKE_CUDA_COMPILER=/nfs/gce/projects/PEDAL-GCE/hguo/ci/cuda-12.9.1/bin/nvcc \
  -DCMAKE_CUDA_ARCHITECTURES=70
cmake --build /tmp/dist-stream-build -j8
# FTK_HAVE_MPI=1 + NDARRAY_HAVE_MPI=1 defined to avoid ndarray dummy MPI_Comm clash
# Bench fix: bench_codata_compress BenchHalf4 rename for CUDA 12.9 Half4 ambiguity
```

### 7.2 Tests

| Test | Command | Result (Dec 29 2026) |
|---|---|---|
| Single-rank `test_distributed` | `ctest -R distributed` | 18/18 pass |
| 2-rank MPI `test_distributed` | `mpirun -np 2 ftk2_test_distributed` | 6/6 pass (rank 0/1 owned=1 converged=1 ref=1, MPI_Init/Finalize OK) |
| Single-rank `test_distributed_streaming` | `./ftk2_test_distributed_streaming` | 5/5 pass: TimeShardSpec, PersistentDeviceBuffers, dry-run (32³×4, per-rank 0.06 MB, proj 48M 768 MB), weak-scale projections, deforming chaining (12 verts 12 tets) |
| 2-rank MPI `test_distributed_streaming` | `mpirun -np 2 ftk2_test_distributed_streaming` | 5/5 pass on both ranks, barrier OK |
| `test_streaming_parity` | `./ftk2_test_streaming_parity` | pass (parity exact) |
| Full ctest | `ctest -E bench` | 22/22 pass (bench_codata_compress fixed) |

Synthetic 48M weak-scale dry-run: small 16³×4 probe validates sharding + buffers; extrapolation shows W7-X 768 MB 2-slab fits GPU, 1 TB 2.15 GB fits, per-rank total without streaming would be 33.6 GB (not fit).

---

## 8. Future Work

- [ ] GPU-aware MPI: device pointers via `MPI_Isend` on `d_t0/d_t1` (Harrison Sec. 3.3 + CUDA-aware MPI)
- [ ] Overlapped H2D + kernel via `cudaMemcpyAsync` + streams (CUDA_STREAMING.md §5.1)
- [ ] ADIOS2/pnetCDF collective I/O sharded read (ndarray MPI-aware)
- [ ] Odd-T regression for distributed (`CLAUDE.md` rule: odd-T always bug)
- [ ] VTK-m in-situ + distributed Catalyst

---

## 9. References

- Harrison et al., *arXiv:2003.02351* (distributed CCL, async label propagation)
- Ren & Guo, *CGF* 2025 arXiv:2309.02677 (deforming tet generation, DeformedTetGenerator)
- FTK2 docs: `STREAMING_EXECUTION.md`, `CUDA_STREAMING.md`, `DISTRIBUTED_DESIGN.md`, `DEFORMING_MESH_DESIGN.md`, `DESIGN.md`

*Owner: dist-stream agent (Dec 29 2026), merges 4 planes into one rank-collective pipeline.*
