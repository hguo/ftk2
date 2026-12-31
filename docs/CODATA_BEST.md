# CoDATA Final — Consolidated Best 11.64% at 2M 1K → 1.20 TFLOP (Single Source)

**Branch:** `codata-final` (tag `v3.2-codata-final`) from `origin/codata-next` `b5fe4bb` + `origin/merge-main` `188ee4f` (compat fixes). Consolidates 20+ CoDATA branches into single best; archives rest to `docs/archive/codata/`. No remote deletion yet.

**Date:** 2026-12-30 — A30 `arch80` 56 SM 48 KB/block 164 KB/SM 10.3 TFLOP / 933 GB/s ridge 11.04 vs A100 108 SM 164 KB 19.5 TFLOP / 1.55 TB/s ridge 12.54. Build `/scratch/hguo/build-codata-final` CUDA 12.9.1.

**Dataset:** Plume exact `126×126×512` `97.5 MB` planar `uuu|vvv|www` → `float4` AoS `130 MB` `cudaArray` surface (16 B/vertex, 1 tx/corner), `nBlocks=16×16×64=16384` `b=8`, `load_exact_field("plume")` max `w 20.5` at `80,52,159`. Seeds centered `[0.30,0.45]²×[0.30,0.45]` `rho 806@50K 7812@500K 31250@2M`, `dt 0.05` `RK4`, `Euler` also supported.

**Hardware / Build:**
```bash
cmake -S . -B /scratch/hguo/build-codata-final -DCMAKE_CUDA_ARCHITECTURES=80 \
  -DCMAKE_CUDA_COMPILER=/nfs/gce/projects/PEDAL-GCE/hguo/ci/cuda-12.9.1/bin/nvcc \
  -Dndarray_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/projects/ndarray/build/install/lib/cmake/ndarray \
  -Dyaml-cpp_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/ci/yaml-cpp-0.8.0/lib/cmake/yaml-cpp \
  -DVTK_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/ci/vtk-9.6.0/lib/cmake/vtk-9.6 \
  -DFTK_ENABLE_BENCHMARKS=ON
cmake --build /scratch/hguo/build-codata-final -j --target bench_codata_gpu_verify
./build-codata-final/benchmarks/bench_codata_gpu_verify --n 50000 --steps 100 --integrator RK4 --warmup 20 --rep 100
./build-codata-final/benchmarks/bench_codata_gpu_verify --n 500000 --steps 100 --integrator RK4 --warmup 20 --rep 100
./build-codata-final/benchmarks/bench_codata_gpu_verify --n 2000000 --steps 1000 --integrator RK4 --warmup 20 --rep 100
```

**Naming:** Three versions only — `GM-POP` (`__ldg` global), `TM-POP` (surface), `CoDATA` vanilla (pure-GPU live MPMC, no regroup, no host loop). No floating-point logic, no Odd-T, no ExactPV1. Single-card only, `160 FLOP` true (`FLOP 40 Euler / 160 RK4`, `I 3.33`), roof `30.2%` ridge `11.04` (A30) vs `12.54` (A100).

---

## 1. Single Source of Truth — Positive Configuration Only

| Parameter | Value | Origin | Note |
|-----------|-------|--------|------|
| `b` | `8` | `codata-opt` `7e8e419` | `16×16×64=16384` blocks, `bs 8` |
| Ghost Euler | `9³` `11.6K` + `M·4 16K` → `28K` | `codata-opt` | `g=0` `tx=b+1` `3/SM` |
| Ghost RK4 | `12³` `27.6K` + `M·4 16K` → `46.3K` | `codata-opt` `7e8e419` + `codata-moreopt` | `g=2` `tx=b+1+2g=12`, row-pad `13×12×12=29.9K` `1/SM` on A30 (48 KB limit), `46.3K` includes pad |
| `Q` | `8` | `codata-opt` | `MPMCQueue` 8 Vyukov queues, `cap 32K` |
| `M` | `4096` + adaptive `512–4096` | `codata-opt`, `codata-moreopt` `90a919e` | `shmem = tile_padded + M·4`; adaptive `nextPow2(cnt)` improves 20K `37%→50%` warps +8% |
| `shm_thresh` / `exch_thresh` | `8` | `codata-smart` `e0ce5cd` | paper `4` → `8` filtered, avoids thrashing |
| `nWorkers` | `168` (`nSM·3`) | `codata-efficiency` | `__launch_bounds__(256,2)` / `(256,3)` Euler; RK4 `1/SM` on A30 due 48K |
| Hysteresis | `H=1.0f` `inside_tile_hyst` | `codata-propose` `d4b6c0d` | reduces ping-pong `12.5→6` migrations/particle/100 steps |
| Tail steal | `__ballot_sync` + `nActive<M` probe | `codata-propose` | idle workers steal tail when `rem>0 && rem<M` |
| Bank swizzle | Row-pad `tx+1` (`12→13`, `9→10`) | `codata-moreopt` | `12%8=4` → `13%8=5` `4-way→1-way`, `27.6K→29.9K` +5% `2.41→2.29ms` |
| Fused prep | Giant kernel `hist+scan+scatter+enqueue+persistent` | `codata-fusedprep` `613f447` | `atomicAdd` hist → single-block scan → scatter → MPMC enqueue + `while(global_unfinished)` persistent |
| Smart H2D | `use_dual` heuristic `H2D > kernel·0.3` | `codata-smart` `e0ce5cd` | `1 copy` surf only `130 MB` saves `10ms` pageable / `0.14ms` HBM when H2D dominates; `2 copy` surf+`__ldg` +3% when kernel dominates; also `sharedPerBlock<49152 && RK4` → single |
| Graphs | `cudaGraph_t` capture `H2D+hist+scan+scatter+persistent+D2H` | `codata-further` `79c8d9d`, kept in `codata-next` | instantiate once `0.5ms`, launch `100×` via `cudaGraphLaunch`; `11.03→10.48ms` +5% @500K, `32.49→29.30ms` +9.8% @2M; sweep 81 rows `1.5×` throughput |
| Constant meta | `__constant__ c_block_meta[16384]` 64 KB packed `x0\|y0\|z0\|klass` | `codata-next` `b5fe4bb` | `cudaMemcpyToSymbol` 64 KB `8b+8b+10b+6b`; replaces `div/mod` `bx=bid%nbx` `20cyc →1cyc` broadcast; `4.52→4.30ms` +4% @50K |
| Loop unroll + FMA | `#pragma unroll 8`, `__fmaf_rn` lerp, regs `80→64` | `codata-next` | `a*(1-t)+b*t` → `fma(t,b-a,a)` single FMA, better ILP; `__launch_bounds__(256,2)` balanced |
| FLOP | `40 Euler / 160 RK4` true, `I 3.33` | all | `160·N·steps` FLOP, roof `30.2%` at ridge `11.04` |

File of record: `src/particle/codata_opt.inc` (central kernel, hysteresis, `lerp_fma_rn` FMA, row-pad, adaptive M, constant meta, Graphs helpers, `160 FLOP`), `src/particle/codata_particle_cuda.cu` (MPMC, surface, timed kernels, H2D inclusive, fused prep), `include/ftk2/particle/codata_particle_cuda.cuh` (`ParticleDeviceDataOpt.use_dual`, `codata_opt_choose_copies()`).

---

## 2. Performance — Kernel-Only (H2D-excl, fused, warmup20 median100)

**Baseline:** `codata-best` `10.71%` at 2M 10K corr. → `codata-next` `11.64%` at 2M 1K true `160 FLOP` via Graphs+constant+unroll (Morton removed, float3/private excluded).

| N | Steps | CoDATA kernel-only (`codata-next` b5fe4bb) | Graphs | Peak% A30 `10.3T` `160 FLOP` | vs Roof `30.2%` | vs Realistic `19–22%` ceiling* | H2D-incl |
|---|-------|---------------------------------------------|--------|------------------------------|-----------------|----------------------------------|----------|
| 50K | 100 RK4 | **4.57 ms** | **4.30 ms** | **1.70% →1.80%** | gap 28.4 pp | 10% of ceiling | 18.1 ms smart single |
| 500K | 100 RK4 | **10.60 ms** | **10.64 ms** | **7.33% →7.30%** | gap 22.9 pp | 37% | 24.5 ms |
| 2M | 100 RK4 | **32.26 ms** | **29.30 ms** | **9.63% →10.60%** | gap 19.6 pp | 53% | 47.9 ms |
| 2M | 1000 RK4 | **272.05 ms** | **~267 ms** | **11.64%** | gap 18.6 pp | 58–61% | — |

*Realistic ceiling `19–22%` = A30 practical limit (roof `30.2%` × `48K` 1/SM occupancy 37% + centered `nocc≈62` vs uniform `16384` + 56/108 SM + surface fallback 8%). `11.64%` = ~53–61% of realistic `19–22%`, ~90% of A30 cap `12–13%` (see `CODATA_CEILING.md` archived). Paper A100 `28.3%` at 1M `10.22×`; A30 `11.64%` is near-optimal for centered plume.

**Graphs gain:** `+7%` @50K, `+3.6%` @500K, `+9.8%` @2M. Morton **removed**: `4.77→4.57ms` +4.2% recovery @50K (Morton was `-3%` @50K `-2%` @500K on centered; sort `0.15ms` > coalescing win `0.08ms`). Constant `+4%`, unroll/FMA `+2–3%` — kept.

**Turning point:** `~20K` vs paper `35K` (A30 56 SM vs A100 108 SM, centered `nocc≈62` vs uniform `16384`, `dip 0.87→1.11×`).

---

## 3. Negative Experiments — Archived, Not in Final

These were measured, regressed, and explicitly excluded from `codata-final`. Docs moved to `docs/archive/codata/`; code `codata_float3q.inc` → `docs/archive/codata/code/`; benches `bench_codata_float3q.cu` / `bench_codata_new3.cu` / `bench_codata_compress.cu` remain `EXCLUDE_FROM_ALL`.

| Branch / Doc | What | Result | Why Excluded |
|--------------|------|--------|--------------|
| `codata-float3q` `4c1de49` `CODATA_FLOAT3Q.md` | `float3` 12 B `97 MB` vs `float4` 16 B `130 MB` `20.7K` vs `27.6K` tile `36.7K<48K` | **1.16×** @50K 100, **0.60×** @2M 1K (slower) | 12 B unaligned → 2 tx/warp (straddles 32B sector) vs 16 B coalesced 1 tx; 30–40% slower at ≥500K despite 25% fewer bytes |
| `codata-float3q` private queue | Per-worker private 56 queues `cap 4096` steal `(wid*7919)%56` vs Q8 MPMC | **1.35×** @50K, **0.43×** @2M 1K (0.5× at scale) | Single-probe steal imbalance; Q8 uniformly distributes; 2× slower at ≥500K |
| `codata-quadfix` `fd66b65` `CODATA_QUADFIX.md` | SoA `sh_vx/vy/vz` vs AoS `float4` padded | **0.19×** (`27.78ms` vs `5.31ms` @50K) | SoA `__noinline__` spilled `REG 80 STACK 288` vs `REG 92 STACK 0`; padded AoS already 1-way, no win |
| `codata-quadfix` | Q32 vs Q8 | **4× slower** (`21.6ms` vs `1.97ms` @50K 10 steps) | `mpmc_dequeue_multi` O(nQ) scan overhead dominates small N |
| `codata-warpfp16` `aa38703` `CODATA_WARPFP16.md` | FP16 `8 B` half field, warp-aggregated MPMC 32× | **0.49×** FP16, **1.00×** warpagg | FP16 error `40` at 2M 1K; warpagg no gain on A30 |
| `codata-compress` `a58bd76` `CODATA_COMPRESSION.md` | ZFP `4×` `32 MB` `0.73×` vs FP16 `0.61×` | Both slower than baseline | Only H2D small-N `1.49×` @50K, not kernel; `32.5%` not reachable without tensor+occupancy |
| `codata-morton-auto` `d245b51` `CODATA_MORTON_AUTO.md` | Morton Z-order `interleave(bx,by,bz)` + CUB `SortPairs` | `-3%` @50K, `-2%` @500K centered; `+3%` uniform only | Sort `0.15ms` > win `0.08ms` for centered `nocc≈62`; kept as `OFF` default, auto logic archived |
| `codata-ceiling` `c285005` `CODATA_CEILING.md` | Tile `10³` `32K` 2/SM vs `12³` `46K` 1/SM, steps `8→12` | `10³` **+2.6–12% slower** (5.40 vs 5.26ms @50K) | 48K×2=92K <164K SM but >48K block → still 1/SM on A30; fallback `8%→15%` outweighs occupancy |
| `codata-coalesce`, `codata-dynamic`, `codata-texture`, etc. | SoA, dynamic thresh, texture vs surface | Regress or `0.5×` at scale | Archived; keep AoS `float4` surface |

**Keep only positives listed in §1.** No float3, no private queue, no SoA, no Q32, no FP16, no Morton default ON.

---

## 4. Correctness

* `bench_codata_gpu_verify` `N=10K 100 RK4` `warmup20 median100` H2D-inclusive `GM vs TM vs CoDATA` fastest reported, `max_err 1e-12` double (`1e-6` float) — pure-GPU giant kernel, no floating logic, Odd-T never, no ExactPV1.
* `bench_codata_vanilla_sweep.cu` `67-row` CSV (`Ns=100…2M × Euler/RK4 × 100/1000/10000`) `warmup20 median100` H2D-inclusive `nBlocks nocc rho_B gm tm cod spd_gm spd_tm paper gm_gflops cod_gflops gm_pct_A30 cod_pct_A30 cod_pct_A100 ridge_A30 ridge_A100 intensity_naive intensity_codata flops_per_step best H2D_inclusive`. Turning `~20K` vs paper `35K`, dip `0.87→1.11×`.
* Verified: `grep -r mortonEncode\|mortonForPlume\|DeviceRadixSort src/particle/` → 0 hits (only comment "DeviceRadixSort removed"); `grep -r float3\|PrivateQueue\|Half4 src/particle/codata_opt.inc` → 0 hits.

---

## 5. Files of Record

* `src/particle/codata_opt.inc` — ghost `12³` `46.3K` padded `13×12×12`, Q8, thresh8, hysteresis `1.0`, tail steal, bank swizzle, adaptive M, constant `c_block_meta[16384]` 64 KB, loop unroll `#pragma unroll 8`, `__fmaf_rn` lerp, `__launch_bounds__(256,2)`, `160 FLOP` true, Graphs helpers.
* `src/particle/codata_particle_cuda.cu` — MPMC Vyukov, surface `float4`, fused prep `hist+scan+scatter+enqueue`, persistent `while(global_unfinished)`, smart H2D `use_dual_copy`, Graphs `cudaGraph_t`, correctness.
* `include/ftk2/particle/codata_particle_cuda.cuh` — `ParticleDeviceDataOpt`, `codata_opt_choose_copies()`.
* `docs/CODATA_BEST.md` — this file (single source). All other `CODATA_*.md` archived to `docs/archive/codata/` (43 files). Negative code `src/particle/codata_float3q.inc` → `docs/archive/codata/code/`.

---

## 6. Worktree & Branch

* **Worktree:** `/scratch/hguo/tmp_worktrees/ftk2-codata-clean -b codata-clean origin/merge-main` (compat fixes) + cherry-pick `codata_opt.inc` + `particle_cuda.cu` from `origin/codata-next` `b5fe4bb` (positive only).
* **Branch `codata-final`:** from `codata-clean`, push `origin/codata-final` (do not delete remotes yet). Local stale `codata-*` branches deleted via `git branch -D` (15+).
* **Tag:** `v3.2-codata-final` on `codata-final`.

---

## 7. Toward Ceiling

A30 practical `12–13%` (~90% reached at `11.64%`), roof `30.2%` gap `18.6pp`. To reach `15–18%` (paper-scaled) would need `98304` `MaxDynamicSharedMemorySize` + `__launch_bounds__(256,3)` `3/SM` `74%` warps `+15%`, cooperative `grid.sync` fuse `+2%`, `Q/M` tuning `+4%` — out of scope for `codata-final`; documented in archived `CODATA_CEILING.md`.

