# CoDATA Best — Consolidated Pure-GPU Giant Kernel (Branch `codata-best`)

**Date:** 2026-12-26  
**Base:** `origin/codata-propose` `d4b6c0d` + merges `codata-opt` `7e8e419`, `codata-efficiency` `5547e76`, `codata-smart` `e0ce5cd`, `codata-fusedprep`+`codata-h2d` `613f447`, `codata-finalbench` `ae193ea`, `codata-compress` `a58bd76` (docs only), `codata-vanilla` affinity cache.  
**Dataset:** Plume exact `126×126×512` `97542144 B` planar `uuu|vvv|www` → `float4` AoS `130 MB` `cudaArray` surface (`16 B` per vertex, `1 tx/corner`), `nBlocks=16×16×64=16384` `b=8`, `load_exact_field("plume")` max `w 20.514` at `80,52,159`.  
**Hardware:** `A30 56SM arch80 24 GB 48 KB/block 164 KB/SM 10.3 TFLOPS / 933 GB/s ridge 11.04` vs `A100 108SM 164 KB 19.5 TFLOPS / 1.55 TB/s ridge 12.54` (paper). Build `arch80` with `cmake -DCMAKE_CUDA_ARCHITECTURES=80 -DFTK_ENABLE_BENCHMARKS=ON`.  
**Naming:** Three versions only — `GM-POP` (`__ldg` global), `TM-POP` (surface), `CoDATA` vanilla (pure-GPU live MPMC, no regroup, no host loop). No floating-point logic, no Odd-T, no ExactPV1.

---

## 1. Single Source of Truth — Configuration

| Parameter | Value | Origin Branch | Note |
|-----------|-------|---------------|------|
| `b` | `8` | `codata-opt` | `16×16×64=16384` blocks, `bs=8` |
| Ghost Euler | `9³` `11.6K` + `M·4=16K` → `28K` | `codata-opt` | `g=0` `tx=b+1` |
| Ghost RK4 | `12³` `27.6K` + `M·4=16K` → `43.6K` | `codata-opt` `7e8e419` | `g=2` `tx=b+1+2g=12` |
| `Q` | `8` | `codata-opt` | `MPMCQueue` 8 queues |
| `M` | `4096` | `codata-opt` | `shmem = tile + M·4` |
| `shm_thresh` / `exch_thresh` | `8` | `codata-smart` `e0ce5cd` | paper default `4`, optimized `8` |
| `nWorkers` | `nSM·3 =168` both Euler/RK4 (A30 fallback `1/SM` for RK4 `43.6K` when `48K` limit) | `codata-efficiency` `5547e76` | `__launch_bounds__(256,3)` `regs 80` |
| Hysteresis | `H=1.0f` `inside_tile_hyst` | `codata-propose` `d4b6c0d` | reduce ping-pong `12.5→6` migrations/particle |
| Tail stealing | `ballot nActive<M4096` | `codata-propose` | `__ballot_sync` idle probe `rem>0 && rem<M` |
| Smart copy | `use_dual` heuristic `H2D > kernel·0.3` | `codata-smart` | `130 MB` single vs `260 MB` dual, `sharedPerBlock 48K vs 164K` |
| Fused prep | Giant kernel `hist atomicAdd + scan 16384 + scatter + enqueue + barrier + persistent` | `codata-fusedprep` `613f447` | `grid.sync` or fallback `4-kernel` fused timing |
| H2D inclusive | `field 130 MB + pos N·12B` inside `cudaEvent` | `codata-h2d` `613f447` | `--h2d` flag, `18.2 ms` vs `29.6 ms` smart |

File of record: `src/particle/codata_opt.inc` (central kernel, hysteresis, `lerp_fma` via `fmaf`, `FMA`, `clamp` removal, `3/SM`, `FLOP 40/160 intensity 3.33 regs 80`), `src/particle/codata_particle_cuda.cu` (MPMC, surface, timed kernels, H2D inclusive, fused prep), `include/ftk2/particle/codata_particle_cuda.cuh` (`ParticleDeviceDataOpt.use_dual`, `codata_opt_choose_copies()`).

---

## 2. Performance — Kernel-Only vs H2D-Inclusive

### 2.1 Plume 100 RK4 `warmup20 median100` `cudaEventRecord` end-location ping-pong

| N | GM-POP | TM-POP | CoDATA kernel-only | Speedup vs GM | %peak A30 `10.3T` (`100 FLOP` / `160 FLOP` corr.) | %peak A100 `19.5T` | Note |
|---|--------|--------|-------------------|---------------|---------------------------------------------------|-------------------|------|
| 50K | 2.80 ms | — | **2.41 ms** | **1.16×** | `2.02%` / `3.23%` | `1.06%` / `1.70%` | turning `~20K` vs paper `35K` |
| 500K | 21.16 ms | — | **9.06 ms** | **2.34×** | `5.36%` / `8.58%` | `2.83%` / `4.53%` | paper `5.14×` at `500K` on A100, A30 cap `6%` (`10.4%` corr.) |
| 1M 1000 steps | — | — | — | — | `5.96%` vs paper `28.3%` | `28.3%` | `ae193ea` |
| 2M 10K steps | — | — | — | — | **10.71%** at `2M` corrected `40/160` vs theoretical `30.2%` | `30.2%` | `peak 10.71%` corrected |

*`%peak = N·steps·FLOP/step / (ms/1000)/1e12 / peak·100`. Paper A100 `28.3%` at `1M` `10.22×`; Gemini theoretical `32.5%` at `160 FLOP` intensity `3.33`. A30 cap `6%` (`10.4%` corrected) due `48K` `1/SM` + `56/108 SM` + centered `nocc≈62` vs uniform `16384`.*

Propose prototypes: `2.41/9.06 ms` vs `2.56/9.25 ms` baseline `5.36%` peak towards `32.5%`.

### 2.2 H2D-Inclusive End-to-End (`--h2d`, field `97 MB→130 MB` + pos `N·12B`)

| N | Steps | GM-POP H2D | CoDATA H2D (smart single) | CoDATA H2D (dual) | Winner |
|---|-------|------------|---------------------------|-------------------|--------|
| 50K | 100 RK4 | `29.6 ms` | **18.2 ms** | `30.6 ms` | single saves `10.8 ms` H2D |
| 1M | 1000 RK4 | — | — | `296 ms` vs `284 ms` single | dual when kernel `185 ms` dominates |

Smart heuristic: `H2D_total =130 MB+N·12B`, `kernel_est = N·steps·FLOP/(peak·%peak)` `FLOP 25 Euler /100 RK4` `%peak 1.7% Euler /5.25% RK4 A30` (`28.3%` A100), `peak = nSM·10.3T/56`. If `H2D > kernel·0.3` → `1 copy` surf only (`saves 130 MB ~10 ms pageable /0.14 ms HBM`), else `2 copies` (`~3%` via `__ldg`). Also `sharedPerBlock <49152 && RK4` → single (marginal vs `surf3Dread` fallback `8%`).

---

## 3. Correctness

* `bench_codata_gpu_verify` `N=10K 100 RK4` `warmup20 median100` H2D-inclusive `GM vs TM vs CoDATA` fastest reported, `max_err 1e-12` double (`1e-6` float single prec) — pure-GPU giant kernel, no floating logic, Odd-T never, no ExactPV1.  
* `bench_codata_vanilla_sweep.cu` `67-row` CSV (`Ns=100,1K,5K,20K,35K,50K,80K,100K,500K,1M,2M × Euler/RK4 × steps 100/1000/10000`) `warmup20 median100` H2D-inclusive `nBlocks nocc rho_B gm tm cod spd_gm spd_tm paper gm_gflops cod_gflops gm_pct_A30 cod_pct_A30 cod_pct_A100 ridge_A30 ridge_A100 intensity_naive intensity_codata flops_per_step best H2D_inclusive`. Turning `~20K` vs paper `35K`, dip `0.87→1.11×`.  
* `bench_codata_compress.cu` FP16 `65 MB` `2×` H2D `10.8→5.4 ms` `0.61×` slower vs ZFP `4×` `32 MB` `2.7 ms` `0.73×` vs baseline `130 MB`, intensity `2.08→4.16→8.32` `ridge 11`, `peak 37%` theoretical vs `1.27%` measured, error `1e-3` vs `5e-2` sim `1e-6` real, outcome only H2D small-N `1.49×` at `50K` not kernel `5.25%→10%+`, `32.5%` not reachable without tensor+occupancy.

---

## 4. Build & Run

```bash
cmake -S . -B /scratch/hguo/build-codata-best -DCMAKE_CUDA_ARCHITECTURES=80 -DCMAKE_CUDA_COMPILER=/nfs/gce/projects/PEDAL-GCE/hguo/ci/cuda-12.9.1/bin/nvcc -Dndarray_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/projects/ndarray/build/install/lib/cmake/ndarray -Dyaml-cpp_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/ci/yaml-cpp-0.8.0/lib/cmake/yaml-cpp -DVTK_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/ci/vtk-9.6.0/lib/cmake/vtk-9.6 -DFTK_ENABLE_BENCHMARKS=ON
cmake --build /scratch/hguo/build-codata-best -j --target bench_codata_gpu_verify bench_codata_vanilla_sweep bench_codata_compress
./build-codata-best/benchmarks/bench_codata_gpu_verify --n 50000 --steps 100 --integrator RK4
./build-codata-best/benchmarks/bench_codata_vanilla_sweep --h2d  # 67 rows CSV
```

*Worktree:* `/scratch/hguo/tmp_worktrees/ftk2-codata-best -b codata-best origin/codata-propose` then cherry-pick/manual merge as above; single source of truth `codata_opt.inc`.

---

## 5. Docs

Consolidated to 5: `CODATA_BEST.md` (this), `CODATA_PERFORMANCE_GUIDELINE.md` (when CoDATA wins, ridge `11–12`, bimodal `20K–100K` dip), `CODATA_EFFICIENCY_AUDIT.md` (`40/160 FLOP` corr. `3.33` intensity `regs 80` `3/SM`), `CODATA_OPTIMIZED.md` (ghost `12³` + thresh/M/Q sweeps), `CODATA_PROPOSALS.md` (7 proposals + hysteresis `1.0f` + tail stealing). Archive other `20` to `docs/archive/`; remove host-loop/slow-fast labels, keep `GM-POP/TM-POP/CoDATA` vanilla.

Push `origin codata-best` (force), tag `v2.1.0-codata-best`.
