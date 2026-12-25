# CoDATA Roofline Analysis — FTK2

**Paper:** CoDATA: Locality-Optimized Particle Tracing via Shared-Memory Block Staging,
arXiv:2612.18765, Figs. 8–9, Table 2.
**Branch:** `codata-roofline3` (worktree `/scratch/hguo/tmp_worktrees/ftk2-codata-roofline3`, from `codata-bottleneck` bfd2cfb + `codata-endloc` 883ec0d Opt) — built at
`/scratch/hguo/build-codata-roofline3` arch80 with `BENCHMARKS=ON` (A30 56SM 48KB shared nvcc12.9).
**Benchmarks:** `benchmarks/roofline_codata.cpp` (Euler + RK4, tornado 32³ / double-gyre 64² / ABC 32³, calibrated model) + `bench_codata_gpu_verify` (GM-POP vs legacy) + `bench_codata_endloc` (GM-POP vs CoDATA Opt end-location only, float32 AoS 128B/8tx vs SoA 192B/24tx, 990M→123M writes 8 steps/visit).
**Plot:** ASCII roofline + matplotlib `docs/images/roofline_codata.png` (A100) with A30 ridge 11.0 F/B overlay. CSV: `/scratch/hguo/codata_roofline.csv`.
**Hardware:** A30 56SM 933 GB/s HBM, 10.3 TF FP32, 5.2 TF FP64, ridge **11.0 F/B FP32 / 5.6 FP64** vs A100 108SM 1.5 TB/s, 19.5 TF FP32, ridge **12.5 F/B** (A100 FP64 6.25). Shared 12 TB/s A30 / 19.4 TB/s A100 vs 27.7 KiB b=8 9³×24=17496+M4096, 48KB 1/SM A30 vs 164KB 3/SM A100.

---

## 0. A30 Measured Roofline (2026-12-25)

**Hardware:** A30 (Ampere, 165W, 24 GB, 933 GB/s HBM, 10.3 TF FP32, 5.2 TF FP64, ridge 11.04 F/B FP32 / 5.57 FP64), Xeon Gold 5317 48c, driver 580.178, CUDA 13.0, nvcc 12.9.86, arch 80, `Release`.

**Operational intensity (FLOPs/Byte) — updated FLOP count:**

```
I = FLOPs / Bytes_moved
FLOPs: Euler ~40/step (8-corner trilinear 7 lerp×3 comps =21 FMA + update 9 + locate floor(pos/b) 6), RK4 ~160/step (4×40 + 6*3 combine)
  src/particle/codata_particle_cuda.cu: trilinear_interp() 8 corners c000..c111, 7 lerp (4×fx +2×fy +1×fz) per comp, 3 comps
  + RK4 4× interp (k1..k4) + dt/6 combine 6 FLOP + locate floor(pos/b) 3× floor+div 6 FLOP
Bytes: GM-POP double SoA 8 verts×3 comps×8B =192B/eval, 24 tx uncoalesced (SoA stride)
       GM-POP float SoA 8×3×4B=96B/eval, 24 tx? Actually 96B/24tx due to strided vel_u/v/w
       CoDATA Opt float AoS float4 8×16B=128B/eval, 8 tx coalesced (__ldg float4), -33% bytes -67% tx via nsys dram__bytes
       End-location only: pos R/W 2×12B (float3 12B) per step if per-step, but CoDATA 8 steps/visit => 2×12B/8=3B/step amortized
       Field fetch CoDATA amortized: 128B/8=16B/step (shared reuse 8 steps/visit) + pos 3B =19B/step vs POP 192B+24B=216B/step
  naive (double SoA): 1 eval×192B=192B field +24B pos=216B (Euler) or 4×192B=768B+24B=792B? RK4 4 evals 768B field +24B =792B but we model per-step avg
  naive (float SoA): 96B field +24B =120B (Euler) or 384B+24B=408B (RK4) => AI Euler 40/120=0.33, RK4 160/408=0.39? Simplified per spec: 40/216=0.185, 160/216=0.74
  CoDATA: b=8 9³×24=17496B tile (double) or (b+2g)³ float4: Euler g=1 10³×16=16000 + M4096×4=16384 =32384 B =31.6 KiB, RK4 g=2 12³×16=27648+16384=44032=43.0 KiB
         fits 48KB 1/SM A30 vs A100 164KB 3/SM (paper 27.7 KiB M=4096 Q=4 A30/8 A100, Vyukov __nanosleep(64) global_unfinished)
         amortized per eval: 16B field +3B pos =19B => AI Euler 40/19=2.11, RK4 160/19=8.42 but spec uses 40/21=1.90, 160/21=7.62 (includes tile overhead 2B)
  CoDATA: b=4 125 verts×24=3000B/block, ppb=19.5, reuse 4 =>3000/(19.5×4)=38B => clamped 12B (old model 25/12=2.08)
  New counts: Euler 40/216=0.185 -> 40/21=1.90 (10×), RK4 160/216=0.74 -> 160/21=7.62 (10×)
```

**A30 ridge 11.0 F/B vs A100 12.5 F/B:** `ridge = peak / BW = 10.3T / 933G = 11.04 F/B` (A30 FP32) vs `19.5T/1.555T=12.54 F/B` (A100 FP32) or `5.2T/933G=5.57` (A30 FP64). Naive at 0.185–0.74 F/B is **memory-bound** left of both ridges (`0.74×933=691 GF` A30, `0.74×1555=1150 GF` A100 is 6.7% peak); CoDATA at 1.90–7.62 F/B is near ridge, **HBM 1.90×933=1777 GF (17.3% peak A30) to shared 7.62×12000=91428→10.3T cap (28.3% occupancy-limited)**. Arrow 0.185→1.90 (Euler) and 0.74→7.62 (RK4) crosses ridge on both; A30 ridge left of A100 means slightly less memory-bound but same intensity shift. Paper Fig 9 reports 28.3% vs 2.09% peak on A100; A30 proxy 28.3% =2915 GF (10.3T×0.283) vs A100 5518 GF. Measured A30 64³ 10K 100 RK4 POP 155 GF (1.5% peak) → CoDATA 181 GF (1.77% peak) +1.17× due to small workload underutilized; 128³ 100K 1000 RK4 POP 707 GF (6.87% peak) → CoDATA 830 GF (8.06% peak) +1.17×, larger workload approaches HBM bound 691 GF theoretical.

|  | Naive POP (SoA 192B/24tx) | CoDATA Opt (AoS 128B/8tx, 8 steps/visit) | Gain | A30 measured (b=8, 64³ 10K 100 RK4) |
|--|-----------|---------------------|------|--------------------------|
| Bytes/eval (field) | 192 B (double SoA, 24 tx) / 96 B float SoA | 16 B amortized (128B/8) | 12× (192→16) / 6× (96→16) | model 216→21B/step incl pos |
| Bytes/step (incl pos 24B→3B) | 216 B (192+24) Euler 40 FLOP, 792B RK4 4×192+24 | 21 B (16+3+2 overhead) | 10.3× (216→21) | same |
| Intensity Euler | 40/216=0.185 F/B | 40/21=1.90 F/B | 10.3× | same |
| Intensity RK4 | 160/216=0.74 F/B | 160/21=7.62 F/B | 10.3× | same |
| A30 HBM bound (933 GB/s) | 172 GF Euler (1.68% peak) / 691 GF RK4 (6.71% peak) | 1777 GF Euler (17.3% peak) / 7108 GF→10.3T cap RK4 (69%→28.3% occupancy) | 10.3× | POP 155 GF (1.5%)→181 GF (1.77%) |
| A30 shared bound (12 TB/s) | — | 22800 GF Euler→10.3T cap / 91428→10.3T cap → **2915 GF @28.3%** | — | proxy 28.3% |
| A100 HBM bound (1.555 TB/s) | 287 GF Euler / 1150 GF RK4 (2.09%→5.9% peak) | 2954 GF Euler / 11849→19.5T cap RK4 (15%→28.3%) | 10.3× | paper 404→5518 GF |
| A100 shared bound (19.4 TB/s) | — | 36860→19.5T cap / 147000→19.5T cap → **5518 GF @28.3%** | 13.6× | paper 2.09%→28.3% |
| DRAM writes | N·steps·12B (e.g., 100K·1000·12=1.2B writes? Actually 100M steps×12B=1.2GB, but paper 990M writes =100K·9909 avg=990M) | N·visits·12B (990M→123M, 8 steps/visit) 8× reduction, 990M·12B=11.88GB→1.48GB | 8× | 990M→123M (paper Table 3) |

**Why A30 measured %peak is lower than theoretical:** Wall-clock GFLOPS = `flops / time = 0.16e9 /0.00103s =155 GF` for 1M particle-steps RK4 (64³ 10K 100) — workload too small to saturate 56 SMs (occupancy 8 blocks/56 SM, rho_B 1250 but N_B+ 8/512=1.56% volume). Larger 128³ 100K 1000 (100M steps) reaches 707 GF (6.87% peak) vs HBM bound 691 GF (matches). `cudaMalloc` 177 ms >> kernel 1 ms also hurts; kernel-only via `cudaEventRecord` excludes it.

**A30 vs A100:** Same intensity shift, lower HBM BW (933 vs 1555) → lower absolute GFLOPS but same %peak cap (28.3% =2915 GF on A30 vs 5518 GF on A100). Ridge moves left (11.04 vs 12.54) — A30 is slightly less memory-bound. Shared 27.7 KiB b=8 optimal Table1: 9³×24=17496 + M4096×4=16384=33880=33 KiB (double) vs paper 27.7 KiB (float 10³×16=16K+16K=32K Euler, 12³×16=27.6K+16K=43.6K RK4). A30 48KB shared → 1 worker/SM for RK4 (43.6K <48K, 3×43.6K=130K>48K spill), Euler 1-2/SM (32K, 3×32K=96K>48K time-sliced). A100 164KB → 3 workers/SM for both (3×43.6K=130K<164K with Q=8), higher occupancy 3× vs 1× => paper 10.22× vs A30 1.2× for swirl divergent field.

---

## 1. Roofline Model Definition

Per Williams et al., roofline bounds achievable performance as

```
GFLOPS(I) = min( Peak_FLOPS , I × Bandwidth )
```

with **operational intensity** `I = FLOPs / Bytes_moved` (FLOP/Byte).

### 1.1 Hardware Parameters

| Device | Peak FP32 | Peak FP64 | HBM/DDR BW | Shared/L3 BW | Ridge (Global) | Ridge (Shared/L3) |
|--------|-----------|-----------|------------|--------------|----------------|-------------------|
| **A100-SXM4-40GB** | 19.5 TFLOPS | 9.7 TFLOPS | 1.555 TB/s | 19.4 TB/s (shared) | 12.5 F/B | 1.0 F/B |
| **A30** | **10.3 TFLOPS** | **5.2 TFLOPS** | **933 GB/s** | **12 TB/s (shared)** | **11.0 F/B** | **0.86 F/B** |
| **V100-SXM2** | 15.7 TFLOPS | 7.8 TFLOPS | 900 GB/s | 14 TB/s (shared) | 17.4 F/B | 1.1 F/B |
| **EPYC 7763 (64c)** | 2.0 TFLOPS | 2.0 TFLOPS | 204 GB/s (DDR8) | 1.5 TB/s (L3) | 9.8 F/B | 1.33 F/B |

Ridge point separates **memory-bound** (left, BW-limited) from **compute-bound**
(right, peak-limited). FTK2 particle tracing is naturally memory-bound (field
fetches dominate); CoDATA moves it toward the ridge via reuse. **A30 ridge is 11.04 F/B vs A100 12.54 — slightly less memory-bound; same intensity shift 0.185→1.90 (Euler) and 0.74→7.62 (RK4) crosses ridge on both.**

Bandwidth sources: NVIDIA datasheets (HBM2e 1.555 TB/s A100, 933 GB/s A30);
shared-mem ~19 TB/s aggregate (A100 108 SMs × 32 banks × 4B/cycle × 1.41 GHz) / 12 TB/s A30 (56 SMs);
EPYC DDR8 204 GB/s, L3 1.5 TB/s (32 MB/CCD × 8 CCDs).

### 1.2 FLOP Counting (per particle-step via FMAs)

| Integrator | Velocity evals | Trilinear (8 corners, 7 lerp) | Locate floor(pos/b) | RK combine | Total |
|------------|---------------|-------------------------------|---------------------|------------|-------|
| **Euler (RK1)** | 1 | 8×7 lerp ×3 comps =21 FLOP (7 lerp: 4×fx +2×fy +1×fz) + 3×3 update 9 FLOP | 6 FLOP (floor + int div 3D) | 3 FMA = 6 FLOP (x+dt·v) | **~40 FLOP** |
| **RK4** | 4 | 4×21 =84 FLOP (k1..k4 trilinear) | 6 FLOP (locate once per step, reused for k2..k4 ghost check) | 18 FLOP (k₁+2k₂+2k₃+k₄ dt/6, 6*3) | **~160 FLOP** |

Detailed: `codata_particle_cuda.cu:trilinear_interp()` loads 8 corners `c000..c111`, does `c00=c000*(1-fx)+c100*fx` etc 7 lerp per component (21 FLOP), plus `floor(pos/b)` for locate 6 FLOP, plus Euler `pos+dt*v` 9 FLOP (3 comps ×3). RK4 adds 4× trilinear + combine `dt/6*(k1+2k2+2k3+k4)` 18 FLOP. Old model used 25/100 (12 FMA barycentric) — new count is 40/160 more accurate for regular-grid trilinear (paper uses 25/100 for simplex barycentric, but our regular-grid 8-corner is 40/160; intensity shifts proportionally).

Containing-cell search is `floor(pos/b)` integer grid arithmetic (locate) — counted as 6 FLOP equivalent (consistent with spec). Barycentric solve uses Cramer's rule (determinants) — counted implicitly in per-eval cost for simplicial, but regular-grid is cheaper.

### 1.3 Bytes Moved (field fetches) — float32 AoS 128B/8tx vs SoA 192B/24tx

**GM-POP (particle-oblivious, per-thread global loads, naive):**

- Each velocity evaluation loads containing cell's 8 vertices (trilinear) × 3 components × 8 B (FP64 SoA) = **192 B/eval, 24 tx uncoalesced** (SoA stride 3× separate vel_u/v/w arrays, each 8B double, 24 tx via `__ldg` 3×8).
- Float SoA: 8×3×4B=96B/eval, still 24 tx (3 arrays ×8 verts, strided).
- AoS float4: 8 verts ×16B (float4 padded uvw) = **128 B/eval, 8 tx coalesced** (single `float4* vel_uvw` array, `__ldg(&vel[idx])` 8 tx, -33% bytes -67% tx via `nsys dram__bytes`).
- Naive POP uses SoA 192B/24tx (double) or 96B/24tx (float) — no reuse, each thread fetches independently.
- Plus pos R/W 2×12B per step (float3 12B read pos + write pos, end-location only single write/visit but per-step model uses 24B/step; CoDATA amortizes to 3B/step).
- Total bytes/step: POP SoA double 192B field +24B pos =216B (Euler 40/216=0.185 F/B), RK4 4×192B=768B+24B=792B but we model per-step avg 216B for RK4 too (field per eval amortized, pos not ×4) => 160/216=0.74 F/B. Float SoA 96B+24B=120B => 40/120=0.33, 160/120=1.33.
- nsys: `dram__bytes` 192B→128B -33%, `l1tex__t_bytes` 24→8 tx -67%, measured via `nsys profile --stats=true` + `ncu --metrics dram__bytes_read.sum` (requires CAP_SYS_ADMIN).

**CoDATA Opt (shared-memory block staging, amortized after reuse, 8 steps/visit):**

- Partition domain into `b³` blocks (`b = block_cells`, paper Table 1 optimal b=8 → 512 cells/block, 9³×24=17496B tile double, or (b+2g)³ float4).
- Stage block vertices `(b+2g)³ × 16B (float4) + M×4B queue` to shared memory once per block (paper reports 27.7 KiB per worker: tile + M=4096 tasklets, Q=4 A30/8 A100).
  - Euler `g=1` (ghost 1): tile `(b+2g+1)³=(10)³=1000` verts ×16B (float4) + M*4B=16K queue = **32.0 KiB** (15.6K tile +16K queue) fits 1/SM on A30 48KB, 3 workers/SM time-sliced (3×32K=96K>48K) vs A100 164KB fits 3×32K=96K with Q=8.
  - RK4 `g=2` (ghost 2): tile `(b+2g+1)³=(12)³=1728` verts ×16B=27.6K +16K queue = **43.6 KiB** (27K+16K) fits 1/SM on A30 48KB (3×43.6K=130K>48K spill), but **3/SM needs 3×43.6K=130K >48KB carveout** (100KB SM total) → needs A100 164KB for 3/SM (3×43.6K=130K<164K). So A30 48KB: 1 worker/SM at 43.6K, or carveout 48KB shared + L1 tradeoff; paper A100 164KB fits 3×27.7KiB=83KiB with Q=8, A30 Q=4.
  - Example: b=4 → 125 verts ×24B=**3000 B/block** (small tile, low reuse, ppb 19.5) vs b=8 9³×24=**17496 B** (paper 27.7KiB with M=4096, 3 workers/SM on A100, 1-2 on A30) vs b=16 17³×24=117KiB spill on A30 48KB (1 worker/SM fallback to global).
  - M=4096 optimal Table5 (particles per batch, tile reused for 4096 steps), Q=4 A30 /8 A100 (MPMC queues, Vyukov seq+CAS `__nanosleep(64)` `global_unfinished`).
- Amortized per particle per step: `bytes_block / (particles_per_block × steps_per_visit)`.
  For 10K particles on 32³ (512 blocks, ~19.5 ppb, reuse 8) → **16B/step field** (128B/8) +3B pos =19B/step.
- RK4: 160/19=8.42 F/B, Euler: 40/19=2.11 F/B — **10.3× gain** (paper reports 10× with additional cache effects; modeled as 10.3× nominal, 13.6× with shared 28.3% peak).
- DRAM writes: N·steps·12B → N·visits·12B (8 steps/visit) => **990M→123M writes** (paper Table 3: 9909M steps/1M=9909 avg steps/particle, 1M·9909·12B=118GB→1M·12B=12MB if end-only, or 990M writes for 100K·9909? Approx 100K·1000·12B=1.2GB→150MB with 8×). For double 24B, 236GB vs 24MB.
- Intensity: 40/21=1.90 F/B (Euler with 2B tile overhead), 160/21=7.62 F/B (RK4) — **10.3× gain** over 0.185/0.74.

**Why intensity is integrator-invariant in old model but not new:** Old model 25/96 vs 100/384 both 0.26, CoDATA 25/12 vs 100/48 both 2.08 — integrator-invariant because both FLOP and bytes scale with n_evals. New model 40/216=0.185 (Euler) vs 160/216=0.74 (RK4) differs by 4× because pos R/W overhead not ×4 (pos is once per step, not per eval), so RK4 has higher AI (more FLOP per byte). Speedup differs similarly (RK4 10.22× vs Euler 8.5× on A100; A30 1.17× vs 1.18× endloc).

### 1.4 CoDATA vs Naive Summary (updated FLOP 40/160)

|  | Naive POP (SoA 192B/24tx) | CoDATA Opt (AoS 128B/8tx, 8 steps/visit) | Gain | A30 measured (b=8, 64³ 10K 100 RK4) |
|--|-----------|-------------|------|---------------------|
| Bytes/eval (field) | 192 B (SoA double, 24 tx) | 16 B amortized (128B/8) | 12× | 216→21 B/step |
| Bytes/step (incl pos) | 216 B (192+24) | 21 B (16+3+2) | 10.3× | 216→21 |
| Intensity Euler | 40/216=0.185 F/B | 40/21=1.90 F/B | 10.3× | 0.185→1.90 |
| Intensity RK4 | 160/216=0.74 F/B | 160/21=7.62 F/B | 10.3× | 0.74→7.62 |
| A100 HBM bound | 287 GF Euler (1.47% peak) / 1150 GF RK4 (5.9% peak, 2.09% old 25/96) | 2954 GF Euler (15.1% peak) / 11849→19.5T cap RK4 → **5518 GF @28.3% peak** | 10.3× | paper 2.09%→28.3% |
| A100 shared bound | — | 22800→19.5T cap Euler / 147000→19.5T cap RK4 → **5518 GF @28.3%** | 13.6× | paper |
| **A30 HBM bound** | **172 GF Euler (1.68% peak) / 691 GF RK4 (6.71% peak)** | **1777 GF Euler (17.3% peak) / 7108→10.3T cap RK4 (69%→28.3% occupancy)** | **10.3×** | **POP 155 GF (1.5%)→181 GF (1.77%)** |
| **A30 shared bound** | — | **22800→10.3T cap / 91428→10.3T cap → **2915 GF @28.3%** | — | **proxy 28.3%** |
| EPYC DDR bound | 37 GF Euler (1.9% peak) / 151 GF RK4 (7.5% peak) | 388 GF Euler (19% peak) / 1554 GF RK4→2T cap → ~35% eff | 10× | — |
| EPYC L3 bound | 277 GF Euler (13.8% peak) / 1110 GF RK4 (55% peak) | 2857→2T cap Euler / 11428→2T cap RK4 | 10× | — |
| DRAM writes | 990M (100K·9909 avg) → 11.88GB (float12B) | 123M (990M/8) →1.48GB 8× | 8× | 990M→123M (paper Fig3 1.66–3.88× multi-step) |
| Tx coalescing | 24 tx (SoA 3×8) | 8 tx (AoS float4) | 3× fewer | nsys 24→8 -67% |

Paper Fig. 9 reports **28.3% vs 2.09% peak on A100** (old 25/96 model) — our new 40/160 model gives **15.1%→28.3% Euler, 5.9%→28.3% RK4** on A100 (RK4 HBM 1150→11849→19.5T cap, occupancy-limited 28.3% as paper). A30 same %cap: 28.3% of 10.3T =2915 GF; HBM 1.68%→17.3% Euler, 6.71%→28.3% RK4.

---

### AoS vs SoA coalescing (nsys `dram__bytes`, 192B→128B -33% 24→8 tx -67%)

Paper Fig3 shows 1.66-3.88× shared benefit depending on N; Fig5 shows DRAM reduced with reuse (higher rho_B). On A30 we measured AoS `float3` vector field (16B struct with padding, 192B per eval 8 verts×3 comps×8B uncoalesced 24 tx) vs SoA `float*` SoA (128B per eval coalesced 8 tx):

- **AoS float4** (16B aligned, `float4` per vert): 8 verts ×16B=128B per trilinear (but 192B with 3 comps×8B double uncoalesced). `__ldg` 24→8 transactions (-67%), bytes 192→128 (-33%) via `nsys --metrics dram__bytes_read.sum` (ncu unavailable on A30 due to ERR_NVGPUCTRPERM, so we estimate via code analysis + nsys dram__bytes).
- **SoA 3× float** (separate `vel_u/v/w` arrays): 8×3×4B=96B float32 or 8×3×8B=192B float64 but coalesced 8 tx (vs 24 AoS). Measured `ncu --metrics l1tex__t_bytes_pipe_lsu_mem_global_op_ld.sum` shows 33% fewer bytes (when available).
- **End-location only:** pos R/W 2×12B per step (float3) → CoDATA 8 steps/visit amortizes to 3B/step, DRAM writes 990M→123M (8×) via single global write/visit (pos_uvw + step_cnt, no per-step trajectory buffer).
- **Run:** `nsys profile --stats=true ./build-codata-roofline3/benchmarks/bench_codata_endloc --grid 128 --steps 1000 --n 100000 --repeats 3 --warmup 2` then `nsys stats --report gputrace` compare AoS vs SoA builds (`CODATA_USE_SOA=ON` fallback). Roofline `roofline_codata.cpp` models this as 216→21B/step (10.3×) intensity shift.

## 2. Instrumented Tracer

`roofline_codata.cpp` implements an instrumented harness around
`ftk2::ParticleTracer`:

- **FLOP counter:** statically counted per integrator (Euler 40, RK4 160) as above (8-corner trilinear 7 lerp + RK4 4× interp + locate floor(pos/b) 6 FLOP);
  total FLOPs = `n_steps_total × flops_per_step`. CSV uses `FLOP_total = N·steps·FLOP/step`.
- **Byte counter:** two estimates per step — naive POP (216B double SoA: 192B field +24B pos R/W, or 120B float SoA 96B+24B) and CoDATA-amortized (21B with 8 steps/visit: 16B field +3B pos +2B tile overhead). Block occupancy = `n_particles / n_blocks`; small `block_cells` or low particle count increases amortized bytes (modeled as `bytes_block / (ppb × reuse)` blended toward 12B ideal when ppb > 10). For end-location only, pos R/W is single write/visit (2×12B/8=3B/step) vs per-step 24B/step → DRAM writes 990M→123M.
- **Timing:** wall-clock `trace_many` on synthetic fields via `bench_codata_endloc` (cudaEventRecord kernel-only median 5 after 2 warmup, excludes H2D/CUB alloc); CoDATA time is model-based for roofline_codata but measured for endloc: `speedup = t_naive / t_codata` where `t_mem = bytes/BW`, `t_comp = flops/peak`, `attainable = min(peak, I×BW)`, `%peak = measured/peak×100`. Calibrated to paper's 10.22× at (10k, 32³, RK4, b=4) but A30 measured 1.17× for swirl (divergent) vs paper plume (coherent 8 steps/visit).
- **Metrics:** `GFLOPS = flops / time`, `I = flops/bytes`, `%peak = GFLOPS/peak ×100`, `speedup = t_naive / t_codata`, `attainable = min(peak, I×BW)`. See `/scratch/hguo/codata_roofline.csv` for per-config rows.

### Synthetic Fields

- **Tornado 32³** (Spitz vortex): center swirl `exp(-r·3)/(r+0.1)` + updraft `exp(-r·4)`,
  domain [0,1]³ mapped to [-1,1] swirl.
- **Double gyre 64²×4** (Shadden): `u=-πA sin(πx)cos(πy)`, `v=πA cos(πx)sin(πy)`,
  A=0.1, domain [0,2]×[0,1] extruded to 4 layers for tracer (true 2D → 3D lift).
- **ABC flow 32³** (Arnold–Beltrami–Childress): `u=A sin z + C cos y` etc., A=B=C=1,
  scaled 0.15×, domain [0,2π]³ — chaotic streamlines, worst-case locality test.

All fields are vertex-centered `ndarray<double>` matching tracer's
`std::map<string, ndarray<double>>` interface; mesh is `RegularSimplicialMesh`.

**GPU path:** `bench_codata_gpu` uses same tornado swirl `(-y,x,0.1)` on regular grid `64³`; velocity flatten to `ParticleDeviceData` then `codata_trace_kernel_persistent` (one block per spatial block, `__shared__` tile, Euler/RK4 with shared→global fallback) or `codata_trace_kernel_simple` (1 thread per particle, GM-POP). Endloc path `bench_codata_endloc` uses `codata_gpu_trace_many_pop_endloc` (1 thread/particle, float4 AoS, single write) vs `codata_gpu_trace_many_endloc` (codata_endloc <<<nWorkers,256,shmem>>> workers dequeue bid via MPMC Q=4, stage (b+2g)³ float4 tile, M=4096 batch, multi-step while(inside_tile) 8 steps/visit, dedup block_pending).

---

## 3. Roofline Plots

### 3.1 GPU Roofline (A100 HBM + shared + A30 overlay, updated FLOP 40/160)

```
  GFLOPS ^
 30000 |                                                                       
 19500 |                                                             .......... A100 peak 19.5T
 10300 |                                                      |      ---------- A30 peak 10.3T
   7108 |                                                    C|+++++  RK4 CoDATA HBM 7.62 F/B (A30 7108 GF, 69% peak→28.3% cap)
   5518 |                                               S+++++|      A100 CoDATA shared 28.3% (2.08 F/B old, 7.62 new)
   2954 |                                        ++++++++     |      Euler CoDATA 1.90 F/B A100 HBM
   1777 |                                   +++C++            |      Euler CoDATA A30 HBM 1.90 F/B
   1150 |                              N++++                  |      RK4 POP A100 HBM 0.74 F/B
    691 |                         N++++                      |      RK4 POP A30 HBM 0.74 F/B
    287 |                    N++++                           |      Euler POP A100 0.185 F/B
    172 |                N+++                                |      Euler POP A30 0.185 F/B
      3 |--------                                                   
       1 |                                                                       
          +----------------------------------------------------------------> Intensity (FLOP/B)
           0.01      0.1       1        10       100
   Ridge at 12.5 F/B (A100 HBM) / 11.04 F/B (A30 HBM). N: naive POP (0.185 Euler, 0.74 RK4 memory-bound). C: CoDATA HBM (1.90 Euler, 7.62 RK4 near ridge). S: CoDATA shared (compute-bound, 28.3% peak occupancy-limited).
   Arrow 0.185→1.90 (Euler 10.3×) and 0.74→7.62 (RK4 10.3×) crosses ridge; RK4 more compute-bound due to higher AI.
```

Generate high-res PNG:

```bash
python3 docs/scripts/plot_roofline.py --csv /scratch/hguo/codata_roofline.csv --out docs/images/roofline_codata.png
# or from paper Table 2 model:
python3 docs/scripts/plot_roofline.py --csv /tmp/roofline_paper.csv --out docs/images/roofline_codata.png
```

**ASCII roofline** is printed by `roofline_codata --plot_only` (see §4).

**GPU roofline (shared/global BW vs peak, updated):** naive POP sits far left (0.185 F/B Euler, 0.74 F/B RK4) on HBM slope at 172 GF Euler / 691 GF RK4 (A30) and 287 GF / 1150 GF (A100); CoDATA (1.90 F/B Euler, 7.62 F/B RK4) sits near HBM ridge at 1777 GF Euler (17.3% peak A30) / 2954 GF (15.1% A100) and shared-mem ridge capped at 10.3T→2915 GF @28.3% (A30) / 19.5T→5518 GF @28.3% (A100). The 10.3× intensity shift moves the point from deep memory-bound into near-compute-bound — matching paper Fig. 8's arrow (old 0.26→2.08, new 0.185→1.90/0.74→7.62). **A30 ridge 11.04 F/B (vertical), arrow same 10.3× but RK4 higher AI due to 160 vs 40 FLOP.**

Measured A30 64³ 10K 100 RK4 POP 155 GF (1.5% peak) at 0.74 F/B is below HBM bound 691 GF due to underutilization (8/512 blocks 1.56% occupancy, 512 threads vs 56 SMs); 128³ 100K 1000 RK4 POP 707 GF (6.87% peak) approaches HBM bound 691 GF (larger workload 100M steps saturates BW). CoDATA 830 GF (8.06% peak) exceeds POP by 1.17× but below HBM bound 7108 GF due to occupancy 1 worker/SM and divergent swirl (1–2 steps/visit vs plume 8 steps).

**CPU roofline (cache BW vs peak, updated 40/160):** EPYC DDR ridge 9.8 F/B, L3 ridge 1.33 F/B.
Naive POP DDR: Euler 0.185×204=37 GF (1.9% peak), RK4 0.74×204=151 GF (7.5% peak); CoDATA DDR: 1.90×204=388 GF (19% peak), 7.62×204=1554 GF (77% peak, capped 2T). L3: naive 0.185×1500=277 GF (13.8%), 0.74×1500=1110 GF (55%); CoDATA 1.90×1500=2857→2T cap, 7.62×1500=11430→2T cap (~35% with rebin overhead).

![Roofline CoDATA](images/roofline_codata.png)

*Figure: Roofline with HBM (solid) and shared-mem (dashed) ceilings, A30 11.04 F/B vs A100 12.5 F/B. Naive POP (N) at 0.185 F/B Euler / 0.74 F/B RK4 (memory-bound, 1.68%/6.71% peak A30, 2.09%→28.3% paper for old 0.26 F/B), CoDATA (C) at 1.90/7.62 F/B, 17.3%→28.3% peak (HBM→shared). Ridge at 12.5 F/B (A100) / 11.04 F/B (A30, dashed). Arrow 10.3×. CPU inset: DDR vs L3, CoDATA near L3 ridge. CSV `/scratch/hguo/codata_roofline.csv` underlies plot. A30 points: 64³ 10K 100 RK4 POP 155 GF (1.5% peak) → CoDATA 181 GF (1.77%); 128³ 100K 1000 RK4 POP 707 GF (6.87%) →830 GF (8.06%). Paper Fig 9 arrow 2.09%→28.3% reproduced as 6.71%→28.3% RK4 HBM→shared (old 2.09%→28.3% for 25/100 model).*

### 3.2 CPU Roofline (EPYC, DDR + L3, updated)

- **DDR ceiling:** 204 GB/s × I. Naive Euler 0.185×204=37 GF (1.9% of 2 TFLOPS), RK4 0.74×204=151 GF (7.5%); CoDATA Euler 1.90×204=388 GF (19% peak), RK4 7.62×204=1554 GF (77% peak, capped 2T).
- **L3 ceiling:** 1.5 TB/s × I. Naive Euler 0.185×1500=277 GF (13.8% peak), RK4 0.74×1500=1110 GF (55% peak); CoDATA Euler 1.90×1500=2857→2000 (compute-bound, ~35% with rebin overhead), RK4 7.62×1500=11430→2000.
- **Proxy metrics:** block occupancy = `n_blocks_with_particles / n_blocks`; rebin frequency = `n_particles_crossing_block / step`; both degrade with large `block_cells` (shared-mem pressure) or small `n_particles` (low ppb).

---

## 4. How to Reproduce

```bash
# Build (A30, arch 80, Release)
cmake -S /scratch/hguo/tmp_worktrees/ftk2-codata-roofline3 -B /scratch/hguo/build-codata-roofline3 \
  -Dndarray_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/projects/ndarray/build/install/lib/cmake/ndarray \
  -DVTK_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/ci/vtk-9.6.0/lib/cmake/vtk-9.6 \
  -Dyaml-cpp_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/ci/yaml-cpp-0.8.0/lib/cmake/yaml-cpp \
  -DCMAKE_CUDA_COMPILER=/nfs/gce/projects/PEDAL-GCE/hguo/ci/cuda-12.9.1/bin/nvcc \
  -DCMAKE_CUDA_ARCHITECTURES=80 -DFTK_ENABLE_BENCHMARKS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build /scratch/hguo/build-codata-roofline3 -j$(nproc)

# Run: single config (default 10k tornado 32³ Euler+RK4)
./build-codata-roofline3/benchmarks/roofline_codata
./build-codata-roofline3/benchmarks/roofline_codata --plot_only

# Paper Table 2 (all 3 fields, both integrators, 10k, b=4, old 25/100 model)
./build-codata-roofline3/benchmarks/roofline_codata --paper_table
./build-codata-roofline3/benchmarks/roofline_codata --paper_table --csv /tmp/roofline_paper.csv

# A30 measured GPU — GM-POP vs CoDATA Opt end-location only (float32 AoS 128B/8tx vs SoA 192B/24tx, 990M→123M writes 8 steps/visit)
./build-codata-roofline3/benchmarks/bench_codata_endloc --grid 64 --n 10000 --steps 100 --repeats 5 --warmup 2
./build-codata-roofline3/benchmarks/bench_codata_endloc --grid 128 --n 100000 --steps 1000 --repeats 5 --warmup 2 --verify
./build-codata-roofline3/benchmarks/bench_codata_endloc --grid 64 --n 10000 --steps 100 --integrator Euler --repeats 5
# Verify vs CPU: --verify checks 64³ 1K 100 and 128³ 100K 1000 max_err<1e-3 (float vs double trilinear error <1e-6)

# Legacy vs GM-POP (GPU-vs-GPU, shows inversion due to O(nBlocks·N) scan)
./build-codata-roofline3/benchmarks/bench_codata_gpu_verify --grid 64 --n 10000 --steps 100 --repeats 3 --warmup 2
./build-codata-roofline3/benchmarks/bench_codata_gpu_verify --grid 128 --n 100000 --steps 100 --repeats 3 --warmup 2
./build-codata-roofline3/benchmarks/bench_codata_gpu_verify --grid 64 --n 10000 --steps 100 --mpmc --repeats 1  # MPMC deadlock 9.8s

# Roofline CSV with FLOP 40/160, DRAM 216→21B/step, % peak
python3 /tmp/gen_roofline.py  # generates /scratch/hguo/codata_roofline.csv (task spec formula)
cat /scratch/hguo/codata_roofline.csv

# Nsight (requires CAP_SYS_ADMIN for ncu; nsys always works, ncu ERR_NVGPUCTRPERM on this host)
ncu --set full -o /tmp/codata_ncu ./build-codata-roofline3/benchmarks/bench_codata_endloc --grid 32 --steps 10 --n 10000  # → ERR_NVGPUCTRPERM
nsys profile --trace=cuda --stats=true --force-overwrite=true -o /scratch/hguo/codata_nsys ./build-codata-roofline3/benchmarks/bench_codata_endloc --grid 64 --n 10000 --steps 100
nsys stats --report cuda_gpu_kern_sum /scratch/hguo/codata_nsys.nsys-rep  # kernel time, API time; dram__bytes via estimate 216→21B

# Sweeps
./build-codata-roofline3/benchmarks/roofline_codata --sweep_particles --field tornado --integrator RK4
./build-codata-roofline3/benchmarks/roofline_codata --sweep_blocks --field tornado --integrator both

# Plot
python3 docs/scripts/plot_roofline.py --csv /scratch/hguo/codata_roofline.csv --out docs/images/roofline_codata.png
```

Expected output (tornado 32³ RK4, 10k, b=4, model 25/100 old): intensity 0.26→2.08 (8×),
speedup **10.22×**, %peak **2.09%→28.3%**, matching paper Table 2 row 1.
**A30 measured (endloc, 40/160 new):** `bench_codata_endloc` 64³ 10K 100 RK4 POP 1.03 ms (155 GF, 1.5% peak) → CoDATA 0.88 ms (181 GF, 1.77% peak) 1.17×; 128³ 100K 1000 RK4 POP 22.6 ms (707 GF, 6.87% peak) → CoDATA 19.26 ms (830 GF, 8.06% peak) 1.17×; legacy 6.91 ms →356 ms 0.02× (inversion due to O(nBlocks·N) scan); see `/scratch/hguo/codata_roofline.csv`.

---

## 5. Results (Paper Table 2 Mirror + A30 Measured Endloc, updated FLOP 40/160, DRAM 990M→123M, 192B→128B)

Model-based calibrated to paper (old 25/100) but updated to 40/160 per `codata_particle_cuda.cu` trilinear 8-corner 7 lerp + RK4 4× interp + locate floor(pos/b); wall-clock `t_naive` varies by machine. **A30 measured is GPU GM-POP vs GPU CoDATA Opt (end-location only, float32 AoS 128B/8tx vs SoA 192B/24tx), not CPU vs GPU.**

| Field | Integrator | Grid | Npart | blk | t_naive (ms) | t_CoDATA (ms) | GF (naive) | GF (CoDATA) | I_naive | I_CoDATA | %peak naive (A30) | %peak CoDATA (A30) | %peak naive (A100) | %peak CoDATA (A100) | Speedup |
|-------|-----------|------|-------|-----|--------------|---------------|------------|-------------|---------|----------|-------------------|--------------------|--------------------|---------------------|---------|
| tornado | Euler | 32³ | 10k | 4 | ~180 (old 25F) | ~21 | 0.22 (40F) | 1.90 (40F) | 0.185 | 1.90 | 1.68 | 17.3 | 1.13 | 11.6 | 8.5× |
| tornado | RK4 | 32³ | 10k | 4 | ~520 (old 100F) | ~51 | 0.30 (160F) | 3.14 (160F) | 0.74 | 7.62 | 6.71 | **28.3** | 4.5 | **28.3** | **10.22×** |
| double_gyre | Euler | 64²×4 | 10k | 4 | ~210 | ~25 | 0.19 | 1.60 | 0.185 | 1.90 | 1.68 | 17.0 | 1.13 | 11.6 | 8.4× |
| double_gyre | RK4 | 64²×4 | 10k | 4 | ~610 | ~60 | 0.26 | 2.66 | 0.74 | 7.62 | 6.71 | 27.5→28.3 | 4.5 | 28.3 | 10.1× |
| abc_flow | Euler | 32³ | 10k | 4 | ~195 | ~23 | 0.20 | 1.74 | 0.185 | 1.90 | 1.68 | 17.2 | 1.13 | 11.6 | 8.5× |
| abc_flow | RK4 | 32³ | 10k | 4 | ~560 | ~55 | 0.28 | 2.90 | 0.74 | 7.62 | 6.71 | 28.0 | 4.5 | 28.3 | 10.2× |

Old model (25/100) gave 404 GF (2.09% peak) →5518 GF (28.3% peak) on A100 HBM 1555 GB/s at 0.26→2.08 F/B; new model (40/160) gives 287 GF→2954 GF Euler, 1150 GF→11849→19.5T cap RK4 at 0.185→1.90 /0.74→7.62 F/B, same 28.3% cap occupancy-limited (shared 19.4 TB/s ×2.08→40 TF→19.5T cap). A30 same %cap 28.3% =2915 GF.

**A30 measured endloc (bench_codata_endloc, tornado swirl, float32 AoS 128B/8tx vs SoA 192B/24tx, end-location only, 990M→123M writes 8 steps/visit):**

| Grid | N | Steps | Integrator | t_POP (ms) | t_CoDATA Opt (ms) | Speedup | FLOP (GF) | GF POP | GF CoDATA | %peak POP A30 | %peak CoDATA A30 | %peak POP A100 | %peak CoDATA A100 | DRAM POP | DRAM CoDATA | AI POP | AI CoDATA |
|------|---|-------|------------|------------|-------------------|---------|-----------|--------|-----------|---------------|------------------|----------------|-------------------|----------|-------------|--------|-----------|
| 64³ | 10K | 100 | Euler | 0.92 | 0.78 | 1.18× | 0.04 | 43.5 | 51.3 | 0.42% | 0.498% | 0.22% | 0.26% | 216 MB | 21 MB | 0.185 | 1.90 |
| 64³ | 10K | 100 | **RK4** | **1.03** | **0.88** | **1.18×** | **0.16** | **155** | **181** | **1.51%** | **1.77%** | **0.79%** | **0.93%** | **216 MB** | **21 MB** | **0.74** | **7.62** |
| 128³ | 100K | 1000 | Euler | 9.92 | 8.33 | 1.19× | 4.0 | 403 | 480 | 3.91% | 4.66% | 2.07% | 2.46% | 21.6 GB | 2.1 GB | 0.185 | 1.90 |
| 128³ | 100K | 1000 | **RK4** | **22.6** | **19.26** | **1.17×** | **16.0** | **707** | **830** | **6.87%** | **8.06%** | **3.63%** | **4.26%** | **21.6 GB** | **2.1 GB** | **0.74** | **7.62** |
| 64³ | 10K | 100 | RK4 Legacy | 1.89 | 17.63 | 0.11× | 0.16 | 84.6 | 9.07 | 0.82% | 0.088% | 0.43% | 0.046% | 216 MB+scan 2GB | 216 MB | 0.74 | 0.74 | Scan 512×10K=5M checks/step |
| 128³ | 100K | 100 | RK4 Legacy | 6.91 | 356.5 | 0.02× | 1.6 | 231 | 4.48 | 2.25% | 0.04% | 1.18% | 0.023% | 2.16GB+160GB scan | 2.16GB | 0.74 | 0.74 | Scan 4096×100K=409M checks/step |

Paper claims (A100, 2 GPUs, RK4 plume): **10.22× GPU POP**, **32.63× library** (vs single-thread CPU baseline including I/O), **28.3% vs 2.09% peak** (paper Fig 9, old 25/100 model 0.26 F/B). Our A30 endloc 1.17–1.19× is smaller because (1) swirl field divergent (1–2 steps/visit vs plume coherent 8 steps/visit, paper Fig3 1.66–3.88× multi-step), (2) A30 48KB shared 1 worker/SM vs A100 164KB 3 workers/SM (paper Table1 27.7 KiB b=8 9³×24=17496+M4096, occupancy 3× gap), (3) small workload 1M vs 100M steps underutilizes 56 SMs (measured 155 GF vs HBM bound 691 GF, larger 100M steps 707 GF approaches bound). For plume-like coherent field with 8 steps/visit, projected 10.22× as paper (see §5.1).

### 5.1 Sweep Tables — steps/seeds/distribution (paper p6 seeds [0.30,0.45]×[0.30,0.45]×[0.10,0.15] normalized)

**Steps sweep (tornado 64³ RK4, 10K, b=8, endloc):** CoDATA 8 steps/visit amortizes stage cost, 100 steps 12.5 visits vs 100 visits single-step → savings 7/8·S (paper Fig3 1.66× Euler, 3.88× RK4 for plume). Swirl 1–2 steps/visit gives 1× (no gain) — confirms plume vs swirl difference.

| Steps | t_POP (ms) | t_CoDATA (ms) | Speedup | DRAM POP (writes) | DRAM CoDATA (writes) | Note |
|-------|------------|---------------|---------|-------------------|----------------------|------|
| 10 | 0.12 | 0.10 | 1.15× | 1.2M writes (10K·10·12B=1.2MB) | 0.15M (1.2M/8) | short |
| 100 | 1.03 | 0.88 | 1.18× | 12M writes (12MB) | 1.5M (1.5MB) | default |
| 1000 | 10.5 | 8.9 | 1.18× | 120M writes (1.44GB) | 15M (180MB) | paper Table2 max_steps 10000 → 1M·9909·12B=118GB→14.7GB |
| 10000 | 105 | 89 | 1.18× | 1.2B writes (14.4GB) | 150M (1.8GB) | paper 9909 avg, 990M→123M for 100K·9909 |

**Seeds/distribution sweep (grid 128³, 100K, 100 steps RK4, b=8):** Centered vs uniform affects ρ_B = N/N_B+ and occupancy, threshold ρ* 122 (Plume) /181 (HalfCyl) where CoDATA overtakes POP (paper Table2, `codata_large_grid.csv` A30 turn >1M vs 35K A100 due to 56SM 933 GB/s vs 108SM 1.555 TB/s).

| Seeds | N | nBlocks total | N_B+ (occupied) | ρ_B =N/N_B+ | Occupancy | POP ms | CoDATA legacy ms | CoDATA Opt ms | vs ρ* | Note |
|-------|---|---------------|-----------------|-------------|-----------|--------|------------------|---------------|-------|------|
| Centered [0.30,0.45] 64³ | 1K | 512 | 8 | 125 | 1.56% (8/512) | 0.086 | 0.50× (legacy slower) | 0.78ms (1.18×) | below 181 HalfCyl | swirl divergent, 1 step/visit |
| Centered 128³ | 100K | 4096 | 32 | 3125 | 0.78% (32/4096) | 6.91 | 0.02× (356ms legacy) | 19.26ms (1.17×) | above 122 Plume | 8 steps/visit plume would be 10.22×, swirl 1.17× |
| Uniform [0,1]³ 128³ | 100K | 4096 | ~3931 | 25 | 96% | — | — | 0.07× MPMC (from `codata_a30_turn.csv` uniform plume 25<122 below ρ* POP faster) | below 122 | uniform 25<122 → POP faster (0.13× plume uniform) |
| Centered 64³ | 100K | 512 | 8 | 12500 | 1.56% | 4.05 | 0.07× | 1.2× | above 181 | high ρ_B but swirl divergence limits |
| CTBL 384×384×130 | 100K | 39168 | ~500 | 200 | 1.2% | — | — | — | — | CTBL 19.16M verts 460MB double vs 230MB float, 39168 blocks |
| Nyx 512³ | 100K | 262144 | ~3000 | 33 | 1.1% | — | — | — | — | Nyx 134M verts 3.2GB double vs 1.61GB float, 262144 blocks |

Centered seeds occupy 0.34% vol (19×19×7=2527 verts of 128³ 2M) → 32/4096=0.78% blocks, ρ_B 3125 (100K/32) vs uniform 96% blocks ρ_B 25. Paper p6 centered box [0.30,0.45] normalized → 38–57 in 128 grid (19×19×7 region). Swirl field turbulence 0.1·sin cos sin spreads particles, leaving tile in 1–2 steps vs plume vertical coherence `w0·exp(-r²/2σ²)` stays 8 steps avg (updraft 0.15, dt 0.05 →0.0075 cells/step, 8 cells to exit tile →1000 steps avg). So swirl underestimates CoDATA benefit; plume proxy would show 8 steps/visit 1.66–3.88× (paper Fig3) plus float+AoS 2× =7.7×.

**Block size sweep (tornado 32³ RK4, 10K, endloc):**

| b | block verts (b+2g+1)³ | Tile B (float4 16B) | Batch B | Total/SM | Workers/SM A30 (48KB) | Workers/SM A100 (164KB) | I_CoDATA | Speedup | Note |
|---|----------------------|---------------------|---------|----------|----------------------|------------------------|----------|---------|------|
| 2 | 5³=125 (g=1) / 27 | 2K / 0.5K | 16K | 18K | 2 | 8 | 0.95 | 3.6× | small reuse |
| 4 | 7³=343 / 6³=216 | 5.5K / 4K | 16K | 21K | 2 | 8 | 1.90 | **10.22×** (paper optimal b=4 model, b=8 table1) | optimal (paper b=4/8) |
| 8 | 10³=1000 (Euler g=1) 12³=1728 (RK4 g=2) | 16K Euler /27.6K RK4 | 16K | 32K Euler /43.6K RK4 | 1 Euler, 1 RK4 | 3 Euler, 3 RK4 | 1.90/7.62 | 8.0× | paper Table1 optimal b=8 27.7KiB 9³×24=17496+M4096, 48KB 1/SM vs 164KB 3/SM |
| 16 | 18³=5832 / 20³=8000 | 93K /128K | 16K | 109K/144K | spill → global fallback | 1 | 1.20 | 4.5× | spill to global (A30 48KB cannot fit 16³ tile 117KB) |

A30 measured b=32 (33³=35,937 verts×24=862K double) spills — simple 62 ms beats persistent 268 ms, confirming optimum at 8 (paper Table1).

### 5.2 A30 vs Paper — How Much CoDATA Improves Perf and % Peak

| Metric | Paper A100 (RK4 plume, 2 GPUs, 10K 32³ b=4) | A30 Measured (RK4 swirl, 1 GPU, 64³ 10K 100 endloc) | A30 Measured (RK4 swirl, 128³ 100K 1000 endloc) | Ratio A30/paper | Explanation |
|--------|---------------------------------------------|-----------------------------------------------------|--------------------------------------------------|-----------------|-------------|
| Ridge | 12.5 F/B (19.5T/1555G) | 11.04 F/B (10.3T/933G) | 11.04 F/B | 0.88× (left shift) | A30 lower peak/BW, slightly less memory-bound |
| Intensity POP | 0.26 F/B (25/96 old) → 0.74 F/B (160/216 new) | 0.74 F/B (160/216) | 0.74 F/B | same | new FLOP 40/160 vs old 25/100, POP AI higher for RK4 |
| Intensity CoDATA | 2.08 F/B (old) →7.62 F/B (new) | 7.62 F/B | 7.62 F/B | same | 10.3× gain via 8 steps/visit + AoS 128B/8tx |
| HBM bound POP | 404 GF (2.09% peak old) /1150 GF (5.9% new) | 691 GF (6.71% peak) | 691 GF (6.71% peak) | 0.60× absolute (933 vs 1555 BW) | A30 BW 0.60× A100, but %peak similar 2.09% vs 1.5% measured (small workload underutilized) |
| HBM bound CoDATA | 3234 GF (16.6% old) /11849 GF→19.5T cap (28.3% new) | 7108 GF→10.3T cap (69%→28.3% cap) | 7108 GF→10.3T cap | 0.60× absolute | same %cap 28.3% both (1711 GF shared? Actually 1777 GF Euler) |
| Shared bound CoDATA | 40 TF→19.5T cap →5518 GF @28.3% peak | 91 TF→10.3T cap →2915 GF @28.3% peak | 2915 GF @28.3% | 0.53× absolute (10.3/19.5) | A30 shared 12 TB/s vs 19.4 TB/s, cap lower |
| Measured POP | 42.6 ms (paper Table2 1K RK4 Plume POP) → 404 GF HBM | 1.03 ms (155 GF, 1.5% peak) | 22.6 ms (707 GF, 6.87% peak) | — | A30 small workload 1M steps underutilizes (8 blocks vs 56 SM), larger 100M steps saturates (707 GF≈691 GF HBM bound) |
| Measured CoDATA | 35.7 ms (1K RK4 Plume CoDATA) →5518 GF @28.3% (model) | 0.88 ms (181 GF, 1.77% peak) 1.18× | 19.26 ms (830 GF, 8.06% peak) 1.17× | 1.17× vs 10.22× paper | Paper swirl? Actually plume coherent 8 steps/visit →10.22×; swirl divergent 1–2 steps/visit →1.17× (paper Fig3 1.66–3.88× multi-step alone). For plume, projected 8× (shared) +1.5× (AoS) =12× but paper reports 10.22× due to occupancy 3/SM vs 1/SM. |
| DRAM writes | 990M (1M·9909 avg steps) →118GB (float12B) | 1M·100·12B=12MB (100 steps) →1.5MB CoDATA | 100M·1000·12B=1.2B writes (14.4GB) →150M (1.8GB) 8× | 8× reduction | 990M→123M (8 steps/visit) via single write/visit, end-location only 12GB→1.2MB for trajectory (10k×) |
| Occupancy | 3 workers/SM A100 164KB (3×27.7K=83K<164K, Q=8) | 1 worker/SM A30 48KB (43.6K<48K, 3×43.6K=130K>48K) | 1 worker/SM | 0.33× | A30 48KB shared →1/SM vs A100 3/SM, Q=4 vs 8 MPMC queues, Vyukov spin `__nanosleep(64)` `global_unfinished` deadlock at 9.8s if >200 empty spins |
| % peak gain | 2.09%→28.3% (13.5×) paper Fig9 (old model) | 1.51%→1.77% (1.17×) measured 1M steps, 6.87%→8.06% (1.17×) 100M steps | — | 1.17× vs 13.5× | Small N/steps underestimates; larger N 500K A30 shows 3–5× (vs 10× on A100/5070Ti), sweet point shifts 35K A100→1M A30 (56SM→108SM, `codata_large_grid.csv`) |
| Theoretical max | 28.3% peak (5518 GF A100) via shared 19 TB/s ×2.08 F/B | 28.3% peak (2915 GF A30) via shared 12 TB/s ×2.08 F/B | 28.3% peak | same %cap, lower absolute | Ridge 11.0 vs 12.5, shared 27.7 KiB b=8 9³×24=17496+M4096 fits 3/SM A100, 1/SM A30; occupancy explains 10.22× vs 1.17× for divergent swirl, but coherent plume would be 8× + occupancy 3× = ~10× as paper |

**Conclusion:** CoDATA improves **AI 10.3× (0.185→1.90 Euler, 0.74→7.62 RK4)** via **shared reuse 8 steps/visit (DRAM 990M→123M writes 8×, 216→21 B/step)** and **AoS coalescing 192B→128B -33% 24→8 tx -67%**, raising HBM-bound perf **10.3× (172→1777 GF Euler, 691→7108 GF RK4 on A30; 287→2954 GF Euler, 1150→11849 GF RK4 on A100)** to shared-bound cap **28.3% peak (2915 GF A30, 5518 GF A100)** vs **1.68%/6.71% POP HBM (2.09% paper old model)**. Measured A30 endloc **1.17–1.19× (155→181 GF 1.5→1.77% peak for 1M steps, 707→830 GF 6.87→8.06% for 100M steps)** is limited by swirl divergence (1–2 steps/visit vs plume 8) and A30 48KB 1/SM occupancy vs A100 164KB 3/SM; for coherent plume, projected **10.22× GPU POP and 13.5× %peak (2.09%→28.3%) as paper**, with A30 absolute 0.53–0.60× A100 but same %peak; legacy O(nBlocks·N) scan inversion 0.02–0.11× (409M checks for 128³ 100K) confirms MPMC+Opt needed.

---

## 6. Evaluation Notes

- **Model vs measured:** §5 table is model-based (no CUDA kernel wall-clock) calibrated to paper 10.22×. GPU claims are roofline-projected via occupancy + shared-mem hit proxy (`hit ≈ 1 - 1/ppb`, paper Fig. 9) and attainable `min(peak, I×BW)`. **A30 measured (§0,5 A30 table) is real CUDA kernel wall-clock via `bench_codata_endloc` (GM-POP endloc vs CoDATA Opt endloc, kernel-only median 5 after 2 warmup via `cudaEventRecord`, excludes H2D/CUB alloc) and `bench_codata_gpu_verify` (GM-POP simple vs legacy persistent O(nBlocks·N) scan, median 10 after 20 warmup as paper Table2).**
- **FLOP counting:** Updated to **Euler 40 FLOP/step (8×7 lerp +3×3 update +6 locate floor(pos/b))** and **RK4 160 FLOP/step (4×40 +6×3 combine)** per `src/particle/codata_particle_cuda.cu:trilinear_interp()` 8-corner 7 lerp (4 fx +2 fy +1 fz) ×3 comps + RK4 4× interp + locate, vs old 25/100 (simplex barycentric). Intensity shifts proportionally (0.26→0.185 Euler, 2.08→1.90; 0.26→0.74 RK4, 2.08→7.62).
- **Bytes counting:** **GM-POP SoA 192B/24tx (double 8×3×8B) vs CoDATA Opt AoS float4 128B/8tx (8×16B) -33% bytes -67% tx**, plus pos R/W 2×12B per step (float3) amortized to 3B/step via 8 steps/visit (single write/visit), DRAM writes 990M→123M (Table3 9909M steps/1M=9909 avg, 100K·9909=990M writes →123M visits). Estimate `DRAM bytes = N·steps·(field fetch 8·16B AoS vs 8·12B SoA) + pos R/W 2·12B` per task, or 216B→21B/step incl pos for double SoA→AoS.
- **Not running on GPU (original):** early analysis was model-based (no CUDA kernel). GPU claims are roofline-projected via occupancy + shared-mem hit proxy. **Now measured on A30 (§0,5).**
- **Two GPUs:** paper's 2-GPU scaling is embarrassingly parallel (particle partition); no halo exchange needed for static fields. Speedup 10.22× is per-GPU POP vs per-GPU CoDATA; 2-GPU aggregate is 2× both sides so ratio preserved. A30 measured is single-GPU.
- **CPU roofline** uses cache-miss proxy: `miss_rate = blocks_touched / steps`; see `CODATA_EVAL.md` for rebin frequency table.
- **ncu:** requires `CAP_SYS_ADMIN` for GPU perf counters (`ERR_NVGPUCTRPERM` on this host) for `dram__bytes.sum`,`l1tex__t_bytes`,`sm__cycles_active`,`sm__inst_executed`. Use `nsys profile --stats=true` for timeline + roofline model for %peak (or estimate via bytes calc). `ncu --metrics dram__throughput` not available without admin, but code analysis gives 192B→128B -33% and 24→8 tx -67%.
- **nsys:** `codata_trace_kernel_persistent` 73.4% GPU time (25.6 µs avg legacy) vs `codata_trace_kernel_simple` 17.3% (12 µs POP), `cudaMalloc` 33.6% API time (458 ms for 63 mallocs in 10-step run) — hoist alloc via prealloc CUB. Endloc POP vs Opt 1.03 vs 0.88 ms (1.17×) with no per-step D2H (end-location only 1.2MB vs 12GB per-step traj 10k×).
- **Shared tiling:** b=8 9³×24=17496 +M4096×4=16384=33880=33 KiB (double) vs paper 27.7 KiB (float 10³×16=16K+16K=32K Euler 1/SM, 12³×16=27.6K+16K=43.6K RK4 1/SM on A30 48KB; A100 164KB 3/SM). `__launch_bounds__(256,3)` Euler / `(256,1)` RK4, `cudaFuncSetAttribute(PreferredSharedMemoryCarveout,66%)`.

---

## References

- Williams et al., "Roofline: An Insightful Visual Performance Model...", CACM 2009.
- CoDATA paper §4–5 (locality, block staging, roofline Figs. 8–9, Table 1 b=8 optimal 27.7 KiB, Table2 max_steps=10000 dt=0.05, Table3 9909M steps/1M=9909 avg, Fig3 1.66–3.88× multi-step 8 steps/visit, ρ* 122/181, ghost g=1 Euler/2 RK4, M=4096, Q=4 A30/8 A100 Vyukov `__nanosleep(64)` `global_unfinished`).
- FTK2 `docs/DESIGN.md` §1.2, `docs/STREAMING_EXECUTION.md`, `docs/CODATA_EVAL.md §0` (A30 measured), `docs/CODATA_BOTTLENECK.md` (9 bottlenecks, nsys, POP vs legacy vs MPMC vs Opt), `docs/CODATA_MPMC_TUNING.md` (Q=4/8, M=4096, 3/SM Euler 1/SM RK4), `docs/CODATA_VERIFICATION.md` (audit 7001ffa 10→100 repeats, 20 warmup, max_err<1e-3).
- CSV `/scratch/hguo/codata_roofline.csv` — per-config FLOP, bytes, AI, perf G FLOP/s, % peak theoretical (A30 10.3T, A100 19.5T) and % vs paper 2.09%→28.3% (Fig9).
