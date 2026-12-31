# In-situ FTK + ADIOS2 SST for ITER Runtime — Design

**Bet 1 deep dive** · companion to `docs/NEXT_RESEARCH.md` §Bet 1 and `include/ftk2/insitu/adios2_sst_engine.hpp`

---

## 1. Why In-situ

| Today (post-hoc) | With SST in-situ |
|------------------|------------------|
| XGC writes 1 TB to Lustre (BP files) → FTK reads 1 TB from Lustre → FeatureComplex | XGC streams 1 TB over SST/RDMA → FTK consumes in DRAM → FeatureComplex |
| Wall time = sim time + I/O (10 s at 100 GB/s) + FTK time + queue wait | Wall time = max(sim time, FTK time) — overlapped |
| Needs 2× allocation (sim + analysis, sequential) | Needs 1× allocation (MPMD, concurrent) |
| Can't steer simulation | Can feed trajectories back to control (ITER disruption) |

The TB-scale plane (`DistributedStreamingEngine`, 48M/1 TB, 2.1 GB/rank) solved **capacity**. SST solves **latency** — the remaining blocker for ITER runtime diagnostics.

## 2. Architecture

### 2.1 MPMD Launch (single allocation, two executables)

```
# mpmd.conf — SLURM multi-prog (works on Perlmutter, Frontier via srun)
# 32 nodes for XGC, 2 nodes for FTK2 (ratio matches 48M/timestep shard)
0-1023  ./xgc --adios-config adios2_sst.xml --field Bfield --steps 200
1024-1087 ./ftk2_insitu --config tracking.yaml --sst xgc_stream --out iter200.vtp

# srun invocation:
srun --multi-prog mpmd.conf
# Both share MPI_COMM_WORLD; FTK2 splits off reader color via MPI_Comm_split
```

`adios2_sst.xml` (SST engine, RDMA preferred, TCP fallback):

```xml
<adios-config>
  <io name="xgc_output">
    <engine type="SST">
      <parameter key="RendezvousReaderCount" value="1"/>
      <parameter key="QueueLimit" value="2"/>
      <parameter key="QueueFullPolicy" value="Discard"/>
      <parameter key="DataTransport" value="RDMA"/>
      <parameter key="OpenTimeoutSecs" value="60"/>
    </engine>
  </io>
</adios-config>
```

`tracking.yaml` (FTK2 side, new `data.source: adios2_sst`):

```yaml
tracking:
  feature: critical_points
  data:
    source: adios2_sst
    adios2_sst:
      stream: xgc_stream
      queue_limit: 2
      flush_every: 1  # write slab every step
  mesh:
    type: deforming_unstructured  # XGC field-aligned
  execution:
    backend: kokkos  # or cuda (Bet 3)
  output:
    format: vtp_zstd  # collective ZSTD (1M-vert chunks)
```

### 2.2 Data Flow

```
XGC writer ranks (P_sim)                FTK2 reader ranks (P_ftk)
┌─────────────────────────┐             ┌──────────────────────────┐
│ for t in 0..Nt-1:       │             │ Adios2SstEngine::run():  │
│   xgc.advance()         │             │   BeginStep() ─┐         │
│   io.Put("Bfield", B)   │──SST/RDMA──▶│   mesh(t,t+1)  │         │
│   io.Put("coords", xyz) │  (ZeroCopy  │   fields(t,t+1)│         │
│   engine.EndStep()      │   if same   │   feed()       │ loop    │
│                         │   node)     │   write_slab() │ Nt-1    │
└─────────────────────────┘             │   EndStep()   ─┘  slabs  │
                                        │   reconcile() (Allgatherv)│
                                        │   return FeatureComplex   │
                                        └──────────────────────────┘
```

Key: FTK2's `feed()` is called with **two consecutive steps** (t, t+1) — exactly the `DistributedStreamingEngine` slab model. SST's `QueueLimit=2` matches FTK's O(2) memory invariant (2 slabs resident).

### 2.3 Zero-Copy

When writer and reader share a node (common in MPMD with `DataTransport=RDMA` or `SHM` on Perlmutter), ADIOS2 SST uses **RDMA / shared-memory** to expose writer buffers directly to reader — no `memcpy`, no Lustre. Fields arrive as `ndarray` views over SST buffers:

```cpp
// Inside Adios2SstEngine::begin_step():
auto var = io_.InquireVariable<double>("Bfield");
engine_.Get(var, field_ptr, adios2::Mode::Sync); // RDMA: field_ptr points to writer DRAM
ftk::ndarray<double> arr = ftk::ndarray<double>::from_ptr(field_ptr, shape, /*view=*/true);
```

When writer/reader are on different nodes, one RDMA hop (same as `MPI_Put`) — still no filesystem.

## 3. FTK Integration

### 3.1 Existing Path (unchanged)

`FeatureTrackerImpl::execute()` already auto-selects distributed streaming when `MPI_Init` + P>1 + `stream` source. The SST engine reuses this — it just replaces `stream.read(t)` with `sst.BeginStep()`:

```cpp
// FeatureTrackerImpl::execute() — existing auto-dispatch (no change):
if (mpi_size > 1 && is_stream_source(config)) {
  return execute_distributed_streaming_with_predicate<Pred>(mesh, pred, stream, comm);
}

// New SST path — same predicate, same mesh, same writer:
Adios2SstEngine<double, Pred> sst_engine(cfg, MPI_COMM_WORLD);
sst_engine.set_predicate(pred);
sst_engine.set_mesh_builder([&](const SstStep<double>& s){ return make_xgc_mesh(s); });
auto complex = sst_engine.run(); // BeginStep → feed → EndStep loop
```

### 3.2 Mesh Builder

XGC meshes are field-aligned, time-varying (deforming). Each SST step carries `coords` (vertex positions at time t). The mesh builder constructs a `DeformingUnstructuredMesh` slab:

```cpp
auto mesh_builder = [](const SstStep<double>& step) -> std::shared_ptr<Mesh> {
  // coords: nverts × 3, connectivity: ntets × 4 (from SST attributes, constant)
  // Build 3D unstructured mesh for this time, then extrude to spacetime slab
  auto mesh3d = std::make_shared<UnstructuredSimplicialMesh>(step.fields.at("coords"), connectivity);
  return mesh3d;
};
// Engine internally does DeformedTetGenerator::generate() + append_slab() for t,t+1
```

For regular ITER grids, the builder is even simpler — dims + bounds → `RegularSimplicialMesh`.

### 3.3 Backpressure

If FTK is slower than XGC (unlikely at 13M tets/s, but possible at 48M/timestep), SST's `QueueFullPolicy=Discard` drops steps rather than stalling the simulation. FTK's `Stats::steps_discarded` records this. For ITER, XGC steps at ~1 s/step, FTK at ~0.3 s/slab (13M tets/s) — FTK keeps up with `QueueLimit=2`.

## 4. Offline Fallback

When `FTK_HAVE_ADIOS2_SST=OFF` or `data.source != adios2_sst`, the engine degrades to BP file streaming — no behavior change for existing users:

```cpp
if (!engine.is_sst_available()) {
  ftk::stream stream("iter_*.bp", ftk::stream_mode::read);
  return engine.run_offline(stream); // same feed() path, BPFile engine
}
```

CI tests use `BPFile` (offline) — no ADIOS2 install needed. SST tests are opt-in (`ctest -R sst --extra-args --sst`).

## 5. Testing Plan

| Test | Mode | What |
|------|------|------|
| `test_adios2_sst_offline` | BPFile (no ADIOS2) | Synthetic 16²×5 woven, stream → feed parity 1915/32 exact |
| `test_adios2_sst_synthetic` | SST (needs ADIOS2) | Same synthetic, but writer→reader via SST on 2 ranks, MPMD |
| `test_adios2_sst_iter_mini` | SST | ITER 57k×16×8 mini, measure per-step latency <2 s, parity vs offline |
| Benchmark | SST | ITER 200-step in-situ, end-to-end wall time vs post-hoc |

## 6. Risks & Mitigations

| Risk | Mitigation |
|------|------------|
| ADIOS2 not installed | Header compiles without it (stub); CMake `find_package(ADIOS2)` optional |
| SST queue stall (FTK slower) | `QueueLimit=2` + `Discard` + fast kernels (13M tets/s); monitor `steps_discarded` |
| MPI intercomm complexity | Use `MPI_COMM_WORLD` split (simple); `MPI_Intercomm` only if separate `mpirun` |
| Lustre vs SST perf comparison | Benchmark both; SST wins on latency (no queue), Lustre wins on throughput if offline is acceptable |

---

*No floating-point predicate logic; odd-T remains hard fail; no ExactPV1 Sturm.*
