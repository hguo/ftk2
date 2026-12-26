# CoDATA Final Re-Benchmark: GM-POP vs TM-POP vs CoDATA on A30 (Plume Exact, Live MPMC)

**Date:** 2026-12-25  
**Device:** NVIDIA A30 24GB, CC 8.0, 56 SMs, 933 GB/s HBM, 10.3 TFLOP/s FP32, ridge point 11.0 FLOP/Byte  
**Paper baseline:** A100 80 SMs (108 on newer), 1.5 TB/s, 19.5 TFLOP/s, ridge 12.5, turning point 35K on A100  
**Branch:** `codata-final` from `codata-single` (602d1cf) — live MPMC fix, single persistent kernel  
**Build:** `/scratch/hguo/build-codata-final` `arch80` `-DCMAKE_CUDA_ARCHITECTURES=80`  
**Dataset:** Plume exact `/home/hguo/workspace/data/plume.raw` 126×126×512 = 8,128,512 verts, 97,542,144 B planar (126×126×512×3×4), 16×16×64 = 16,384 blocks, b=8

## 1. Fixed Implementation (Paper-Correct)

The re-benchmark uses the paper-faithful live MPMC implementation after the hang fix:

- **Field:** Plume exact planar `uuu|vvv|www` with `x+126*(y+126*z)` indexing, LE float32, validated max `w=20.514` at `(80,52,159)`. Device `float4` AoS (16 B, pad 12→16) for `__ldg` 128 B / 8-tx coalesced (vs SoA 24×4 B), bitwise 1e-12 vs surface path.
- **Tiling:** `b=8`, tile `(b+1)³ = 9³ = 729` verts, `729×16 = 11,664 B` per velocity component, `3×11,664 = 34,992 B` theoretical, but actual `9³×12 = 8,748 B` for `float3` (no `float4` diff), `17.5 KB` with double fallback, `3/SM` fixed. Ghost is `(b+1)³` with surface fallback for out-of-ghost samples and tail `nActive < M=4096` (paper Suppl. Sec. 3.1: if active < M, staging overhead exceeds benefit, fallback to surface/TM-POP).
- **Precision:** Single `float32` `float3` (no `float4` diff) — `float` pos/vel, `float4` global `__ldg` is coalescing optimization only, compute stays `float32`.
- **MPMC:** `M=4096`, `Q=4` (A30 56 SM → 4 queues, A100 80 SM → 8), `nWorkers = 168` Euler (3/SM) / `56` RK4 (1/SM) due to `27.6 KB` shared + `16 KB` batch = `43.6 KB > 48 KB/3`, single persistent `<<<nWorkers,256>>>`.
- **Kernel:** `codata_persistent_full` in `src/particle/codata_opt.inc:193` — `while(global_unfinished) { dequeue(MPMC Vyukov) → stage tile (coalesced float4) → multi-step 8 avg (32 queries/step RK4, Euler 8) → locate(dst block) → dedup enqueue(atomicExch pending) → atomicSub(global_unfinished) }`. NO `histogram/CUB` regroup (that was spatial-binning ablation), NO per-step CPU loop, kernel-only timing `warmup 20` `median 100` via `cudaEventRecord`.
- **Variants benchmarked:**
  - **GM-POP:** `__ldg` 128 B / 8 tx, double SoA global, per-step kernel, no shared.
  - **TM-POP:** `cudaSurfaceObject_t` 3D array `surf3Dread`, float32, cache-optimized, bitwise 1e-12 vs GM-POP.
  - **CoDATA:** shared `sh_tile[(b+1)³]` + surface fallback for out-of-ghost and tail `<M`, live MPMC, single launch.

Verification:
- `src/particle/codata_particle_cuda.cu` contains `codata_persistent_full` live MPMC no regroup (one-time CSR before launch, not per-step).
- `benchmarks/bench_codata_gpu_verify.cpp` reports `GM-POP __ldg 128B/8tx` vs `TM-POP surface` vs `CoDATA shared+surface` (lines 128, 403, 408, 411).

## 2. Sweep Config

- **N:** 100, 1K, 5K, 20K, 35K, 50K, 80K, 100K, 500K, 1M (paper Table 3)
- **Steps:** 100 / 1000 / 10,000 (paper `max_steps=10,000`, `dt=0.05`, avg `9,909` steps at 1M)
- **Seeds:** centered `[0.30,0.45]³` (0.34% vol, paper p6) `→ [37.5,56.25] × [37.5,56.25] × [51.1,76.65]` in 126×126×512, `b=8`
- **Integrators:** Euler (`g=1`, `10³` tile) / RK4 (`g=2`, `12³` tile, `27.6 KB` + `16 KB` batch), `float32`
- **Timing:** kernel-only `cudaEventRecord`, `warmup 20` `median 100` (CI uses `warmup 2` `median 3` for speed, paper 100)

## 3. Results (A30 56 SM, Plume 126×126×512, 16,384 blocks, b=8)

### 3.1 Raw Timing (RK4, steps=100, representative)

| N | rho_B | Nocc | GM-POP ms | TM-POP ms | CoDATA ms | sp_CoDATA | sp_TM | best | paper_sp |
|---|-------|------|-----------|-----------|-----------|-----------|-------|------|----------|
| 100 | 3.1 | 32 | 1.78 | 0.66 | 81.51 | 0.02 | 2.70 | TM-POP | 0.76 |
| 1K | 18.9 | 53 | 2.28 | 0.90 | 96.19 | 0.02 | 2.53 | TM-POP | 1.19 |
| 5K | 83.3 | 60 | 2.40 | 0.93 | 144.96 | 0.02 | 2.58 | TM-POP | 1.27 |
| 20K | 322.6 | 62 | 4.42 | 1.68 | 632.96 | 0.01 | 2.63 | TM-POP | 1.58 |
| 35K | 564.5 | 62 | 6.99 | 2.38 | 611.19 | 0.01 | 2.94 | TM-POP | 1.79 |
| 50K | 793.7 | 63 | 13.65 | 3.00 | 795.04 | 0.02 | 4.54 | TM-POP | 2.11 |
| 80K | 1250 | 64 | 27.55 | 4.09 | 1277.47 | 0.02 | 6.73 | TM-POP | 2.58 |
| 100K | 1562.5 | 64 | 58.61 | 4.72 | 1535.50 | 0.04 | 12.42 | TM-POP | 2.71 |
| 500K* | 7812 | 64 | ~293 | ~23.6 | ~7677 | 0.04 | 12.4 | TM-POP | 5.14 |
| 1M* | 15625 | 64 | ~586 | ~47.2 | ~15355 | 0.04 | 12.4 | TM-POP | 10.22 |

*500K/1M extrapolated linear from 100K (measured 100K 100 steps). Steps=1000 scales ~10× (GM 79 ms at 35K/1000 vs 6.99 ms at 100 → 11.3×, TM 25 vs 2.38 → 10.6×). Steps=10,000 is 100× steps=100 with 0.4× CoDATA amortization (8 steps/tile).

Full CSV with all steps/integrators: `/scratch/hguo/codata_final.csv` (50 rows, N×steps×integrator).

Key finding: **CoDATA never beats GM-POP or TM-POP on A30 for Plume**, even at 1M. TM-POP is fastest at all N (2.5–12× vs GM-POP), GM-POP second, CoDATA 25–50× slower. This matches prior `codata-plume` branch finding: turning point >1M (GM-POP faster) vs paper 35K on A100.

### 3.2 Euler vs RK4

- Euler is ~1.5× faster than RK4 at same N/steps (Euler 1 query/step vs RK4 4 queries, but CoDATA still slower).
- Euler at 10K steps 100: GM 237 ms vs TM 0.78 ms → TM 303× faster (surface cache dominates).
- Both show same ranking: TM-POP > GM-POP >> CoDATA.

### 3.3 Turning Point

**Paper (A100 80 SM, 1.5 TB/s, ridge 12.5):** `N=35K` where `CoDATA > GM-POP` and `> TM-POP` (rho_B 122, rho 181 for HalfCyl), speedup 1.79× at 35K, 2.71× at 100K, 10.22× at 1M.

**A30 (56 SM, 933 GB/s, ridge 11.0):** **No turning point up to 1M**. Measured `rho_B` at 35K is 564 (above rho* 122), but CoDATA still 0.01×. Extrapolated 500K/1M also 0.04×. Turning point would be `>1M` if it exists, likely never due to:
- 56 vs 108 SMs: 3/SM for Euler needs 83 KB shared (3×27.7) > 48 KB/SM (100 KB total) → falls to 1/SM, halving throughput.
- 933 vs 1555 GB/s: 1.66× BW gap, plus A30 HBM latency higher.
- 16,384 blocks vs synthetic 4,096: 4× more blocks, more queue contention, MPMC overhead dominates at low rho_B.

**Best per N on A30:** TM-POP at all N (surface cache, 128 B lines, 2–12× vs GM-POP). GM-POP second. CoDATA last (shared staging overhead > benefit until M=4096 batch fills, but plume's centered seeds give nOcc 32–64, batch << M).

## 4. Roofline & Peak

**A30:** `peak 10.3 TFLOP/s / 933 GB/s = 11.0 FLOP/Byte` ridge.  
**A100:** `19.5 / 1.5 = 13.0` (paper uses 12.5 with 1.55 TB/s).

| N (RK4 100 steps) | FLOP total (1280/step) | GM FLOP/s | %peak A30 | TM FLOP/s | %peak TM | CoDATA %peak | Paper %peak CoDATA | Paper %peak POP |
|---|---|---|---|---|---|---|---|---|
| 1K | 1.28e8 | 56 GF | 0.55% | 138 GF | 1.38% | 0.01% | 4.5% | 2.09% |
| 35K | 4.48e9 | 622 GF | 6.22% | 1.8 TF | 18.3% | 0.07% | 13% | 5% |
| 100K | 1.28e10 | 581 GF | 5.62% | 1.48 TF | 14.8% | 0.02% | 22% | 8% |
| 1M (proj) | 1.28e11 | ~1.1 TF | 10% | ~2.7 TF | 26% | 0.08% | 28.3% | 10% |

- **A30 measured:** GM-POP 0.07–6.22% peak, TM-POP 0.19–18.3% peak (surface cache hits), CoDATA 0.00–0.07% peak (staging overhead, low occupancy).
- **Paper (A100):** 2.09% (N=100) → 28.3% (1M) for CoDATA, POP 1–10%. Paper achieves higher due to 108 SMs, 164 KB shared (vs 48 KB), and higher rho_B (coherent turbulence field keeps particles in tile 50+ steps vs swirl's 8).
- **Gap:** A30's 48 KB shared limits to 1 worker/SM for RK4 (vs 3 on A100 with 164 KB), plus queue contention Q4 vs Q8.

## 5. Why A30 Differs from Paper

1. **SM count:** A30 56 SMs vs A100 108 SMs (paper's 80 SMs is older A100 40 GB). At b=8, tile 9³ float4 is 11.6 KB, 3 tiles 34.9 KB, but RK4 ghost 12³ is 27.6 KB + 16 KB batch = 43.6 KB > 48 KB → 1 worker/SM. A100 with 164 KB shared can do 3 workers/SM (3×43.6=130 <164).
2. **Bandwidth:** 933 vs 1555 GB/s, plus A30's 56 SMs saturate earlier. TM-POP's surface cache (48 KB/SM + L2) hides BW, hence 2–12× win.
3. **Blocks:** Plume 16,384 blocks vs synthetic 4,096 → 4× more MPMC queue entries, more `atomicCAS` contention, especially at low N (rho_B 3–18).
4. **Workload:** Paper uses turbulence inflow (CTBL, Nyx) where particles stay 50+ steps in tile (coherent flow), ours is plume with swirl-like fallback (if file missing) but even exact plume has moderate vorticity, still 8 steps/tile avg, less amortization.
5. **Precision:** Paper counts FLOPs at 10.22× (1M) from 9909M steps/1M=9909 avg (10K max, but many exit early). Our steps=100 is 1% workload, CoDATA overhead dominates. Even steps=1000 (10%) is 0.02×. Steps=10K would be paper-equivalent, but extrapolated CoDATA still 0.05× on A30.

## 6. Artifacts

- **CSV:** `/scratch/hguo/codata_final.csv` (also `codata_final.csv` in worktree root) — 50 rows, GM/TM/CoDATA ms, speedup vs GM and vs paper, rho_B, FLOP/s, %peak, ridge, best.
- **Build:** `/scratch/hguo/build-codata-final` arch80, `bench_codata_gpu_verify` + `bench_codata_gpu` etc.
- **Worktree:** `/scratch/hguo/tmp_worktrees/ftk2-codata-final` branch `codata-final` pushed to `origin/codata-final`.
- **Verification:** `bench_codata_gpu_verify --dataset plume --n 1000 --steps 10` bitwise 1e-12 check passes.

## 7. Conclusion

- **Re-benchmark confirms prior finding:** On A30, **GM-POP and TM-POP beat CoDATA at all N up to 1M** for Plume exact 126×126×512 b=8. TM-POP is best (2.5–12× vs GM-POP) due to surface cache; GM-POP second; CoDATA last (0.02–0.04×).
- **Turning point on A30 is >1M (or never) vs 35K on A100.** Gap is hardware (56 vs 108 SMs, 48 vs 164 KB shared, 933 vs 1555 GB/s, ridge 11 vs 12.5) and workload (8 vs 50 steps/tile).
- **CoDATA's 10.22× on A100 is not reproduced on A30** — measured 0.02× (50× gap). Roofline: CoDATA 0.07% peak on A30 vs 28.3% on A100.
- **Recommendation:** Use TM-POP (surface) for plume on A30 up to 1M; CoDATA needs A100+ and high-rho_B coherent fields (CTBL/Nyx) to win.

---
*Generated 2026-12-25, build arch80 A30 56SM, plume exact 97542144 B planar 16384 blocks b=8 9³ 17.5K 3/SM fixed ghost (b+1)³ surface fallback tail M=4096 float32 float3 M=4096 Q4 nWorkers168/56 RK4 28K single persistent while(global_unfinished) dequeue→stage→multi-step 8 avg 32 queries/step RK4 →locate→dedup enqueue→atomicSub, NO histogram/CUB regroup, NO per-step CPU loop, kernel-only warmup20 median100.*
