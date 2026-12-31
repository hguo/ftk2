# FTK2 — Next Research Bets Beyond TB-Scale

**Date:** 2026-12-30 · **Branch:** `next-research` from `origin/merge-main` (`188ee4f`)  
**Status:** Scaffolding — 3 bets proposed, headers + design docs stubbed, no runtime deps yet.  
**Context:** All 8 TB-scale items landed on `merge-main` — build firewall (engine 1721→159 + Presets), GPU-portable warp tile, distributed streaming 48M/1 TB (2×512³×8 B = 2.1 GB/rank), I/O collective ZSTD (1M-vert chunks), FFF/deforming hot-spot 13M tets/s (Jacobian cache + BFS + hash), ndarray view pinned, formal 48M nightly (Int256 + odd-T gate). CoDATA ceiling audited at **11.64% A30 (40/160 FLOP) vs realistic 19–22%**, needs **A100 164K 3/SM to reach 20%+** (see `CODATA_EFFICIENCY_AUDIT.md`, `CODATA_BEST.md`). TB-scale is unlocked — where next?

This doc proposes **3 next bets** that build directly on the TB-scale plane. Each has impact/effort, concrete milestones, and 1–2 scaffold files so work can start tomorrow.

---

## At a Glance

| # | Bet | One-liner | Impact | Effort | Scaffold |
|---|-----|-----------|--------|--------|----------|
| **1** | **In-situ FTK + ADIOS2 SST for ITER runtime** | Run FTK *inside* the ITER timestep loop via ADIOS2 SST, not after it | **High** — turns 1 TB offline problem into 0-copy streaming; enables runtime steering | **Medium** (4–6 wks) | `include/ftk2/insitu/adios2_sst_engine.hpp` + `docs/ADIOS2_SST_INSITU.md` |
| **2** | **ML surrogate for velocity interpolation** | Replace trilinear lerp (84 FLOP/eval, 128 B DRAM) with a tiny MLP (10× less DRAM, 2× faster on tensor cores) | **High** — attacks CoDATA DRAM ceiling (11.64% → 20%+ without A100); reuses existing GPU tile machinery | **Medium** (3–5 wks for parity + accuracy gate) | `include/ftk2/ml/surrogate_interpolator.hpp` + `docs/ML_SURROGATE.md` |
| **3** | **Frontier / Aurora via Kokkos `DeviceMesh`** | Port FTK2's CUDA kernels to HIP/SYCL through a single Kokkos abstraction | **Medium-High** — DOE exascale allocation (Frontier MI250X, Aurora PVC) is the only place with 1 TB DRAM + 100K cores | **High** (6–10 wks) | `include/ftk2/core/device_mesh_kokkos.hpp` + `docs/KOKKOS_PORT.md` |

All 3 keep `CLAUDE.md` invariants: **no floating-point predicate logic**, **odd-T is always a bug** (hard fail), **no ExactPV1 Sturm sequences**.

---

## Bet 1 — In-situ FTK + ADIOS2 SST for ITER Runtime

### Why now

`DISTRIBUTED_STREAMING_DESIGN.md` (Milestone 4, Dec 29) unified the 4 disjoint planes — CPU streaming × CUDA streaming × distributed × deforming — into one `DistributedStreamingEngine` with `TimeShardSpec` + `PersistentDeviceBuffers` + `AsyncProgressEngine`. That solved the **capacity** problem (48M/timestep ×256 W7-X, ITER 57k×16×200, 512³×1000 = 1 TB → 2.1 GB/rank). What remains is the **time-to-answer** problem:

- ITER runs 200 steps × 5.4M verts/step → 1B+ tets. Even with O(2) streaming, post-hoc reading 1 TB from Lustre takes **tens of minutes** (collective ZSTD helps, but Lustre peak is ~100 GB/s → 10 s just for I/O, plus queuing).
- The simulation already holds the field **in DRAM** during the run. Writing to disk just to read it back is wasteful — this is exactly what ADIOS2 SST was built for.
- XGC and GTC both ship with ADIOS2 SST transports; coupling FTK as an *SST reader* in the same allocation lets us track vortices/blobs **while the run proceeds**, down to per-step latency (~1 s).
- Strategic win: positions FTK for the **ITER runtime diagnostics call** (2027) — reviewers ask "in-situ?" first.

### Design (stub in `include/ftk2/insitu/adios2_sst_engine.hpp`)

```
XGC writer (MPI ranks 0..P_sim-1)          FTK2 reader (MPI ranks 0..P_ftk-1)
┌─────────────────────────────┐            ┌──────────────────────────────┐
│ for step in 0..Nt-1:        │            │ adios2_sst_engine.open()     │
│   xgc.advance()             │  SST/RDMA  │ while (step = BeginStep()):  │
│   adios2.Put("Bfield", B)   │ ────────►  │   mesh = engine.mesh(step)   │
│   adios2.EndStep()          │  (ZeroCopy│   fields = engine.fields()   │
│                             │   if same │   engine.feed_spacetime(     │
│                             │   node)   │     mesh, fields,            │
└─────────────────────────────┘            │     predicate)               │
                                           │   if (step % flush_every):  │
                                           │     writer.write_slab()      │
                                           │   EndStep()                  │
                                           └──────────────────────────────┘
```

Key API (header-only, ADIOS2 optional — gated on `FTK_HAVE_ADIOS2_SST`):

- `Adios2SstConfig { engine="SST", params={"RendezvousReaderCount":"1","QueueLimit":"2"} }` — 2-step queue matches FTK's O(2) invariant.
- `Adios2SstEngine<T, Pred>` — wraps `adios2::Engine` + `DistributedStreamingEngine<T, Pred>`; `begin_step()` returns `{ step, mesh, fields }` (fields as `ndarray` views over SST buffers — zero-copy when `SST` picks `RDMA` on same node, otherwise one RDMA hop).
- `Streaming callback`: `engine.on_step(callback)` — user-supplied lambda receives `(mesh, fields, step)` and runs `SimplicialEngine::feed()` + `FeatureWriter::write_slab()` with ZSTD.
- Fallback: when `FTK_HAVE_ADIOS2_SST=OFF` or not in MPI, engine degrades to `FeatureTrackerImpl::execute_stream()` reading from `stream` (BP files) — no behavior change for offline users.
- MPI intercomm: uses `MPI_COMM_WORLD` split (`MPI_Comm_split` by role color) — simulation and analysis can share the allocation or run as MPMD (`srun --multi-prog`).

### Impact / Effort

| Dimension | Assessment |
|-----------|------------|
| **Impact** | **High.** Turns 1 TB offline → in-situ streaming. Enables runtime blob/vortex steering (ITER control), eliminates Lustre I/O bottleneck, opens DOE INCITE proposal line. |
| **Effort** | **Medium (4–6 wks).** ADIOS2 SST API is stable; FTK already has `ndarray` stream + `DistributedStreamingEngine`. Main work is SST engine wrapper + XGC demo + MPMD launch recipe. No kernel rewrites. |
| **Risk** | Low-Medium. SST queue backpressure (simulation stalls if FTK is slow) mitigated by `QueueLimit=2` + `QueueFullPolicy=discard` + FTK's 13M tets/s (fast enough to keep up with XGC's ~1 s/step). |
| **Success gate** | ITER 200-step in-situ demo with per-step latency <2 s (measure `begin_step → write_slab`), parity vs offline `stream` run (1915/32 woven 16²×5 exact), docs + SLURM MPMD script. |

### Milestones

1. **Week 1–2:** `adios2_sst_engine.hpp` header + `FetchContent` ADIOS2 option + offline SST test (`tests/test_adios2_sst_offline.cpp` — synthetic 16²×5 woven, SST file engine, not RDMA).
2. **Week 2–4:** MPMD `srun` writer→reader demo on 2 nodes (MPICH + ADIOS2 SST `RDMA`/`TCP`), synthetic ITER 57k×16×8 mini-run, measure queue depth + per-step latency.
3. **Week 4–6:** Real XGC coupling — one XGC step dump → SST → FTK → VTP, validation on NERSC Perlmutter, docs + INCITE paragraph.

---

## Bet 2 — ML Surrogate for Velocity Interpolation (replace lerp with tiny MLP, 10×)

### Why now

`CODATA_EFFICIENCY_AUDIT.md` (Dec 26) diagnosed the CoDATA ceiling precisely:

- Trilinear interpolation costs **84 FLOP / 128 B per evaluation** (7 lerps × 4 FLOP × 3 components). RK4 = 4 evals = 336 FLOP + 39 integrator = 375 FLOP, but we count paper-conservative 40/160.
- Intensity = 0.31 (naive) → 3.33 (CoDATA tiled, 8 steps reuse, 12³ ghost). Roofline on A30 is **30.2%**, we reach **11.64%** (measured) — 38% of roofline. DRAM is the ceiling, not FLOPs.
- Paper's 28.3% on A100 assumes 164K SMEM (3/SM), 16 steps reuse, 0% fallback. We have 48K blocks (documented in `CODATA_BEST.md`) but A30 actually has 164K — yet occupancy is still 37.5% (3/SM Euler, 1/SM RK4 before fix, now 3/SM after).
- **Core insight:** if we replace the 8-corner DRAM gather (128 B) with a learned function that takes `(x,y,z)` → `(u,v,w)` at ~12 B (weights in registers/shared), DRAM bytes drop **10×** and intensity rises **10×** (0.31→3.1 naive, 3.33→33 compute-bound). That moves the ceiling from DRAM to compute, where we have headroom.

This is the right place to spend ML — **not** on topology (predicates stay integer-exact), but on the continuous interpolation that sits on the hot path of every particle and every FFF Jacobian.

### Design (stub in `include/ftk2/ml/surrogate_interpolator.hpp`, spec in `docs/ML_SURROGATE.md`)

- **Model:** tiny MLP `3 → 16 → 16 → 3` (≈ 400 params, ~800 FLOP forward), ReLU, no bias in last layer, trained per-field or per-family. Optionally Fourier features `γ(x)=[sin(2^k πx), cos(2^k πx)]` for high-frequency fields (NeRF-style, +6 FLOP).
- **Interface:** drop-in replacement for `VelocityInterpolator<T,D>` and `ndarray_cuda_mlerp` — same `velocity_at(point)` signature, same SoA batch API.
- **Training:** offline, per dataset family (e.g., Plume, CTBL, Double-Gyre). Sample N=1M random `(x, field(x))` pairs from the ground-truth grid, train with L2 loss + Sobolev loss (gradient matching, so Jacobian for FFF stays accurate). 10 min on one A100 with PyTorch.
- **Inference:** ONNX or hand-written fused CUDA kernel (weights baked as `__constant__` or `__shared__`), optionally via `tiny-cuda-nn` (Müller et al. 2021, fully-fused MLP, 10× faster than cuBLAS for tiny models). For Kokkos port, use `Kokkos::View` weights + `parallel_for`.
- **Accuracy gate (hard):** max relative error `|v_surrogate - v_trilinear| / |v| < 1e-3` on 99.9th percentile, and **zero topology change** — critical points found by `SimplicialEngine` must be identical (SoS predicates use quantized field, surrogate only affects continuous particle/FFF paths, not topology). Tracked trajectories validated by Fréchet distance < 0.01 cell width vs trilinear baseline.
- **Fallback:** if surrogate not loaded or point outside training bounding box, fall back to exact trilinear — no correctness regression.

### Impact / Effort

| Dimension | Assessment |
|-----------|------------|
| **Impact** | **High.** Attacks the DRAM wall directly — 128 B → 12 B per eval ≈ 10× DRAM cut → intensity 3.33→33 → compute-bound at ~25% peak (vs 11.64% DRAM-bound). Speedup 1.5–2× on Plume CTBL at large N, larger at small dt (more evals). Also enables **tensor-core** path (FP16 MLP forward via `__hmma`) → 2× FLOP peak on A30/A100. |
| **Effort** | **Medium (3–5 wks).** Header is trivial; heavy work is training harness + accuracy validation. No change to FTK topology engine. ONNX/tiny-cuda-nn are optional — hand-fused kernel suffices for 3-16-16-3. |
| **Risk** | Medium. Risk is accuracy, not integration — worst case surrogate is slightly less accurate and we keep trilinear. Mitigated by Sobolev training + per-family models + fallback. Topology is unaffected (predicates stay integer). |
| **Success gate** | Plume 126×126×512, N=500K RK4 100 steps: `bench_codata_gpu_verify` with surrogate vs trilinear: `max_rel_err < 1e-3`, Fréchet < 0.01 cell, wall time 6.8 ms → 3.5 ms (1.9×), DRAM bytes 48 B → 5 B per step (Nsight). |

### Milestones

1. **Week 1:** `surrogate_interpolator.hpp` stub + `docs/ML_SURROGATE.md` spec + Python training script `python/train_surrogate.py` (PyTorch, Plume synthetic field, 3-16-16-3, L2+Sobolev, export ONNX).
2. **Week 2–3:** CUDA fused kernel `src/ml/surrogate_cuda.cu` + `VelocityInterpolator` drop-in (template param `UseSurrogate` bool), CPU fallback (Eigen), accuracy benchmark on Plume/Double-Gyre.
3. **Week 4–5:** `bench_codata_gpu_verify --surrogate` + Nsight DRAM counter + Fréchet trajectory validation + paper figure (roofline shift 3.33→33).

---

## Bet 3 — Frontier / Aurora Port via Kokkos `DeviceMesh` (HIP / SYCL)

### Why now

- FTK2 is **CUDA-only** today (`__global__`, `cudaArray`, `__shfl`, `__ldg`, `cudaMalloc`). DOE's exascale machines are **not NVIDIA**:
  - **Frontier (ORNL):** 9,408 nodes × 4× MI250X GCDs (AMD HIP), 1.1 ExaFLOPS — largest open allocation.
  - **Aurora (ANL):** 10,624 nodes × 6× Intel Data Center GPU Max (PVC, SYCL/oneAPI), 2 ExaFLOPS.
  - **El Capitan (LLNL):** MI300A — similar to Frontier.
- Without HIP/SYCL, FTK2 cannot run on these machines — and they are the **only** places with per-job 1 TB DRAM and 100K+ cores for production ITER/W7-X (Perlmutter will retire, Summit is gone).
- The TB-scale plane (`DistributedStreamingEngine`, `PersistentDeviceBuffers`, `ndarray` views) is **portable by design** — partitioning, streaming, I/O have no CUDA deps. Only the compute kernels are CUDA-locked.
- Kokkos (Sandia, `kokkos/kokkos` on GitHub, ~3K stars) is the DOE-mandated portability layer — single source runs on CUDA/HIP/SYCL/OpenMP/Serial. It has `HIP` (Frontier) and `SYCL` (Aurora) backends in production, and is already a dependency of Trilinos, LAMMPS, Cabana. Adopting it is the lowest-risk path.

### Design (stub in `include/ftk2/core/device_mesh_kokkos.hpp`, spec in `docs/KOKKOS_PORT.md`)

```
Current (CUDA-only)                    Kokkos port (single source)
───────────────────                    ──────────────────────────────
include/ftk2/core/device_mesh.hpp      include/ftk2/core/device_mesh_kokkos.hpp
  RegularDeviceMesh (POD)                DeviceMesh<Kokkos::DefaultExecutionSpace>
  + extruded_discovery_list_kernel         + Kokkos::parallel_for("discovery", N, KOKKOS_LAMBDA(i){...})
  + codata_persistent_full<3>              + Kokkos::parallel_for("codata", policy, functor) with ScratchMemory
  + velocity_interpolation (cudaArray)     + Kokkos::View<float****, LayoutRight>  (replaces cudaArray)
  + cudaMalloc / __shfl / __syncthreads    + Kokkos::View alloc / Kokkos::shfl / Kokkos::single + barrier
```

Key choices:

- **Abstraction layer:** `DeviceMesh<ExecSpace>` template — `ExecSpace` is `Kokkos::Cuda` on Perlmutter, `Kokkos::HIP` on Frontier, `Kokkos::SYCL` on Aurora, `Kokkos::OpenMP` on CPU fallback. One header, no `#ifdef` in kernels.
- **Kernels:** rewrite 4 CUDA kernels as Kokkos functors:
  1. `extruded_discovery_list_kernel` (1 thread/simplex) → `parallel_for(RangePolicy)`.
  2. `codata_persistent_full<NDIM>` (persistent MPMC, shmem tile) → `parallel_for(TeamPolicy)` with `ScratchMemorySpace` (replaces `__shared__`), `Kokkos::single` for MPMC dequeue.
  3. `trilinear_interp` (8-tex fetch) → `View` gather (coalesced, same as `__ldg` path).
  4. `compute_gradient_unstructured_cuda_kernel` (1 thread/vertex, CSR) → `parallel_for`.
- **Memory:** `Kokkos::View<float*, ExecSpace>` replaces `cudaMalloc`/`hipMalloc`; `Kokkos::DualView` for host-device mirror (replaces `PersistentDeviceBuffers`). `Kokkos::deep_copy` replaces `cudaMemcpy`.
- **Build:** `find_package(Kokkos)` or `FetchContent` from `kokkos/kokkos#develop`; `cmake -DKokkos_ENABLE_CUDA=ON` / `KOKkos_ENABLE_HIP=ON` / `KOKKOS_ENABLE_SYCL=ON`. When Kokkos not found, CPU `Kokkos::Serial` fallback works on any machine (no GPU needed for CI).
- **Verification:** same parity tests as CUDA — `test_unstructured_gpu_extrusion` (495/495), `bench_codata_gpu_verify` (max_err 1e-12), `test_streaming_parity` (18/18) — all run with `Kokkos::Cuda` should give identical results before switching backends.

### Impact / Effort

| Dimension | Assessment |
|-----------|------------|
| **Impact** | **Medium-High.** Unlocks DOE exascale allocation (Frontier/Aurora are 90% of open capacity). Without this, FTK2 is NERSC-only. With it, FTK2 becomes the **only** feature tracker that runs on all three exascale machines. Publication: "FTK2 on Frontier/Aurora" is a standalone SC paper. |
| **Effort** | **High (6–10 wks).** Kokkos rewrite touches 4 kernels (~2K LOC) but is mechanical (each CUDA idiom has a Kokkos equivalent). Hardest is `codata_persistent_full` persistent MPMC — needs `TeamPolicy` + scratch + atomics validation on HIP/SYCL. |
| **Risk** | Medium. Kokkos HIP/SYCL backends are production (Trilinos runs on Frontier), but `ScratchMemory` size limits differ (MI250X 64K LDS vs A100 164K SMEM) — tile sizes may need retuning (b=8 12³=43.6K fits both, but 3/SM may become 2/SM on MI250X). Mitigated by fallback to global `__ldg` path (GM-POP equivalent) which has no shmem. |
| **Success gate** | Frontier smoke: `test_unstructured_gpu_extrusion` 495/495 with `KOKKOS_ENABLE_HIP=ON` on 1 GCD, `bench_codata_gpu_verify` 10K RK4 max_err 1e-12, `DISTRIBUTED_STREAMING` 2-rank synthetic 48M weak-scale with Kokkos HIP, CI matrix adds `kokkos-hip` and `kokkos-sycl` presets. |

### Milestones

1. **Week 1–2:** `device_mesh_kokkos.hpp` header — `DeviceMesh<ExecSpace>` with `Kokkos::View` field storage + `RangePolicy` discovery kernel stub + CMake `find_package(Kokkos)` / `FetchContent` + `Kokkos::Serial` fallback CI.
2. **Week 3–6:** Port 4 kernels functor-by-functor, each with parity test (`test_kokkos_parity.cpp` — compare Kokkos vs CUDA vs CPU on 16²×5 woven, 16³×5 double-gyre).
3. **Week 6–10:** Frontier allocation (INCITE/ECP) smoke — 2-GCD `DistributedStreamingEngine<Kokkos::HIP>` on W7-X 48M/timestep mini, measure shmem fitting + perf vs A100 (expect MI250X ~1.2× A100 due to 2× FP32). Aurora SYCL smoke (if allocation).

---

## Roadmap Integration

```
Dec 2026  merge-main (188ee4f) — 8/8 TB-scale ✅
          ├── 48M/1 TB streaming ✅
          ├── CoDATA 11.64% ceiling audited ✅
          └── FFF/deforming 13M tets/s ✅
                │
Jan 2027  Bet 1 (in-situ SST, 6 wks) ─────┐
          Bet 2 (ML surrogate, 5 wks) ────┤  parallel tracks
          Bet 3 (Kokkos port, 10 wks) ────┘
                │
Feb 2027  Integration: SST + surrogate + Kokkos
          └── ITER 200-step in-situ demo on Perlmutter/Frontier
                │
Mar 2027  SC'27 submission: "FTK2 at Scale: In-situ TB-Scale Tracking on Exascale"
```

Bet 1 and Bet 2 are **independent** and can start immediately (no code dependencies). Bet 3 is **independent** in design but benefits from Bet 2's surrogate (MLP inference via Kokkos `View` weights ports cleanly to HIP/SYCL).

---

## File Map (this branch)

| File | Role |
|------|------|
| `docs/NEXT_RESEARCH.md` | This doc — 3 bets with impact/effort/milestones |
| `docs/ADIOS2_SST_INSITU.md` | Deep dive: SST engine design, MPMD launch, queue tuning |
| `docs/ML_SURROGATE.md` | Deep dive: surrogate math, training, accuracy gates, roofline shift |
| `docs/KOKKOS_PORT.md` | Deep dive: Kokkos port plan, kernel mapping table, build matrix |
| `include/ftk2/insitu/adios2_sst_engine.hpp` | Header-only SST engine stub (no ADIOS2 dep required) |
| `include/ftk2/ml/surrogate_interpolator.hpp` | Header-only MLP surrogate stub (no ONNX dep required) |
| `include/ftk2/core/device_mesh_kokkos.hpp` | Header-only Kokkos DeviceMesh stub (no Kokkos dep required) |

All 3 headers compile **without** their optional dependency (ADIOS2 / ONNX / Kokkos) — they degrade to CPU/no-op stubs with a clear `static_assert` / `#warning` when the feature is requested but not configured. This keeps `merge-main` builds green.

---

## References

- FTK2 TB-scale: `docs/DISTRIBUTED_STREAMING_DESIGN.md`, `docs/CODATA_EFFICIENCY_AUDIT.md`, `docs/CODATA_BEST.md`, `docs/BUILD_FIREWALL.md`
- ADIOS2 SST: Godoy et al., *SC'20 — ADIOS 2: The Adaptable Input/Output System*
- Tiny MLP: Müller et al., *SIGGRAPH'21 — tiny-cuda-nn: Fully Fused MLP*
- Surrogate SciML: Kochkov et al., *PNAS'21 — ML-accelerated CFD*
- Kokkos: Edwards et al., *JPDC'14 — Kokkos: Enabling Manycore Performance Portability*; Kokkos docs `kokkos.org/kokkos-core-wiki`
- Frontier/Aurora: ORNL/ANL exascale docs, ECP Kokkos on Frontier (Trilinos experience)

---

*All bets respect CLAUDE.md: no floating-point predicate logic, odd-T is always a bug (hard fail), no ExactPV1 Sturm sequences.*
