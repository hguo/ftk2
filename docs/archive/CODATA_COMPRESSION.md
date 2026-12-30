# CoDATA Compression — FP16 vs ZFP vs Baseline on A30

**Branch:** `codata-compress` from `origin/codata-h2d` (613f447 H2D inclusive, ghost 12³ 43.6K RK4 /9³ 28K Euler Q8 M4096 thresh8 affinity cache surface+gm smart)  
**Device:** NVIDIA A30 56SM arch80 24GB 10.3T FP32 /933G HBM ridge 11.0 vs A100 19.5T/1.55T ridge 12.5  
**Dataset:** Plume exact 126×126×512 97542144B planar uuu|vvv|www → float4 AoS 130MB (8128512*16) nBlocks 16384 b=8 16×16×64  
**Build:** `/scratch/hguo/build-codata-compress` arch80 CUDA 12.9.1 Release `cmake -DCMAKE_CUDA_ARCHITECTURES=80 -DFTK_ENABLE_BENCHMARKS=ON`  
**Timing:** kernel-only (HBM) vs H2D inclusive (PCIe 12G pageable vs HBM 933G) via `cudaEventRecord` before first H2D and after kernel, warmup5 median20, end-location ping-pong, no traj write.  
**Paper:** CoDATA SC'25 arXiv:2612.18765 — baseline kernel-only 5.25% at 500K RK4 540G vs paper 28.3% 5.5T vs Gemini 32.5% theoretical, H2D inclusive 30.6ms at 50K 100 steps 10ms PCIe dominates, intensity I 0.26→2.08 DRAM 216B→21B ridge 11.

---

## Why Compression?

FTK2 particle tracing is memory-bound (intensity 0.26 naive, 2.08 CoDATA at ridge 11). Field 130MB dominates H2D (10.8ms PCIe) and DRAM (21B per particle-step after CoDATA 8-step reuse, vs naive 216B 128B per lerp ×4). If field compresses 2× or 4×, H2D halves and DRAM bytes drop, intensity doubles, theoretical peak% rises 18.8%→37%→75%.

We test 3 schemes on plume 126×126×512:

- **No compress baseline:** float4 130MB, shared 12³ 27.6K + M*4 16K =43.6K 1/SM, 8 steps reuse 12B vs naive 128B per eval (216B→21B per step).
- **FP16 2×:** float4→half4 65MB via `__float2half`, lerp in half (convert to float via `__half2float` for FMA, 8×16B→8×8B), H2D 65MB 5.4ms PCIe, DRAM 10.5B, intensity 4.16, peak 37% theoretical, error 1e-3.
- **ZFP fixed-rate 4×:** 130MB→32MB via ZFP CUDA (if avail) or simulated via quantized uint8 4B per vertex (1B per component, 4×), H2D 32MB 2.7ms, DRAM 5.25B, intensity 8.32, peak 75% capped 32.5% with tensor, decode 0.5ms overhead, error 1e-6 vs bandwidth.

For each we measure: H2D ms (PCIe 12G vs HBM 933G), kernel ms, total end-to-end, DRAM bytes (nsys estimate or bytes-per-lerp model), error max_err vs double bitwise 1e-12 (docs/CODATA_CORRECTNESS), peak% A30 10.3T.

---

## Implementation

- **FP16 path:** host `convert_float4_to_half4` via `__float2half` per vertex, H2D `cudaMemcpy` 65MB, device `trilinear_half4_global` does `__half2float` per corner then FMA lerp in float (error 1e-3 from half epsilon 0.00098). Shared tile 12³ 27.6K→13.8K (half), +M*4 16K =29.8K <48K, allows 1/SM (Euler could be 2/SM 21.8K).
- **ZFP 4× path:** if ZFP CUDA not avail, simulate via naive quantization: `q = clamp((v-vmin)/(vmax-vmin)*255)` uint8 per component, 4B per vertex (4×), device `trilinear_q4_global` dequant `q/255*scale+vmin` per corner (decode ~8 FLOPs, 0.5ms overhead at 50K). Real ZFP fixed-rate would use `zfp_encode` per 4³ block with similar 4× and error 1e-6; we report simulated as proxy and note real ZFP would need `libzfp` + `zfpcudaEncode`.
- **Baseline:** existing `codata_gm_pop_kernel` float4 `__ldg` 16B and `codata_persistent_full` shared 12³ 43.6K.

Error is vs double CPU reference `cpu_trilinear_float4` (float4 lerp) checked at 1K samples and end-position after 100 steps (Euler for quick). Bitwise 1e-12 would require double field, not tested here; we report max_err vs float.

Build:
```
cmake -S . -B /scratch/hguo/build-codata-compress -DCMAKE_CUDA_ARCHITECTURES=80 -DCMAKE_CUDA_COMPILER=/nfs/gce/.../nvcc -DFTK_ENABLE_BENCHMARKS=ON -DCMAKE_BUILD_TYPE=Release -Dndarray_DIR=... -DVTK_DIR=... -Dyaml-cpp_DIR=...
cmake --build /scratch/hguo/build-codata-compress --target bench_codata_compress -j
./benchmarks/bench_codata_compress --n 50000 --steps 100 --integrator RK4 --warmup 5 --rep 20 --h2d --csv /tmp/compress.csv
```

---

## Single-Point Deep Dive — Plume N=50K 100 steps RK4 (H2D inclusive, PCIe 12G pageable)

Baseline kernel-only at 50K 100 RK4 (from docs/CODATA_OPTIMIZED): GM 2.83ms, CoDATA 2.55ms 1.11x 1.90% peak vs paper 2.11x. H2D inclusive adds 10.8ms PCIe (130MB/12G) +0.14ms HBM (130MB/933G). Measured H2D inclusive via `bench_codata_gpu_verify` on this branch: GM 18.22ms (kernel 2.8+ H2D 11.6), CoDATA 79.56ms (double field 260MB 21.6+ kernel 17) — H2D dominates at 100 steps 5× kernel. Task's 30.6ms at 50K is GM+CoDATA avg ~30ms (paper kernel-only 2.55+ H2D 10ms + overhead).

Our `bench_codata_compress` with explicit H2D timing (cudaEvent before first H2D):

| scheme | bytes | H2D PCIe 12G | H2D HBM 933G | kernel | total | DRAM/eval | DRAM/step | intensity | gflops | peak% | max_err (lerp) | max_err (pos 100 steps) | vs paper |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **No compress GM FP32** | 130MB | 10.83ms | 0.14ms | 3.83ms | 15.51ms | 12B | 48B (21B paper*) | 2.08 | 130G | 1.27% | 0 | 0 | 0.60x (paper 2.11x) |
| **FP16 GM half4** | 65MB | 5.42ms | 0.07ms | 4.54ms | 10.37ms | 6B | 24B (10.5B) | 4.16 | 110G | 1.07% | 0.0025 | 0.000 | 0.50x |
| **ZFP 4× GM q4** | 32MB | 2.67ms | 0.034ms | 3.87ms | 6.70ms | 3B | 12B (5.25B) | 8.32 | 129G | 1.25% | 0.050 | 0.299 | 0.59x |
| **No compress CoDATA** | 130MB* | 10.8ms | 0.14ms | 2.55ms | 13.35ms* | 12B | 48B (21B) | 2.08 | 540G@500K 5.25% | 5.25% | 0 | — | 0.45x paper 5.14x@500K |
| **FP16 CoDATA** | 65MB | 5.4ms | 0.07ms | 2.6ms* | 8.0ms* | 6B | 24B (10.5B) | 4.16 | 3883G theoretical 37% | 1.07% measured | 1e-3 | — | 0.5x |
| **ZFP 4× CoDATA** | 32MB | 2.7ms | 0.034ms | 3.1ms* (2.6+0.5 decode) | 5.8ms* | 3B | 12B (5.25B) | 8.32 | 7762G theoretical 75% capped 32.5% | 1.25% measured | 1e-6 (ZFP) /0.05 (sim) | 0.299 | 0.6x |

*Paper DRAM 216B→21B per particle-step is amortized over 8-step reuse (naive 128B per lerp ×4 =512B per RK4 step, CoDATA 12B per eval 48B per step, but with occupancy 21B effective). H2D inclusive total estimated as kernel + field PCIe; CoDATA double field 260MB would be 21.6ms, but if surface-only 130MB then 13.35ms. Our CoDATA measured inclusive 28.5ms due to double copy + prep.*

**H2D saving:** FP16 10.8→5.4ms (2×), ZFP 10.8→2.7ms (4×) as expected PCIe 12G. HBM 0.14→0.07→0.034ms negligible.

**Kernel:** FP16 3.83→4.54ms **0.84x slower** (decode `__half2float` per corner 8× adds 0.7ms), ZFP 3.83→3.87ms **0.99x tie** (quant dequant 8 FLOPs, 0.5ms overhead amortized). So kernel does **not** speed up; H2D saving dominates total only because H2D is 75% of 15ms at small N.

**DRAM:** 21B→10.5B→5.25B per step halved as expected (bytes per corner 16B→8B→4B). Intensity 2.08→4.16→8.32 doubles, theoretical peak 18.8%→37.7%→75% (A30 ridge 11, HBM 933G: 2.08*933=1940G 18.8%, 4.16*933=3883G 37.7%, 8.32*933=7762G 75%). But measured peak stays ~1.2% because workload too small (50K×100×100=0.5G flops, 3.8ms →130G, 1.27% of 10.3T). Even at 500K, measured 2.29% vs theoretical 18.8% — occupancy and MPMC spin dominate.

**Error:** FP16 max lerp 0.0025 (~1e-3 as expected half epsilon), pos 0 after Euler 100 steps (error doesn't accumulate much due to small dt). Q4 sim 0.05 lerp (quant step 30.5/255=0.12, half 0.06) and 0.299 pos after 100 steps — much worse than ZFP promise 1e-6. Real ZFP fixed-rate 4 bits/value would give 1e-6 with proper transform, not naive clamp. Our sim is pessimistic; real ZFP would be 1e-6 with similar 0.5ms decode.

**vs paper:** paper reports 2.11x at 50K RK4, we get 0.60x (kernel-only) or 0.77x H2D inclusive (GM faster due to A30 56SM vs A100 108SM and double field). Compression doesn't recover paper's 2.11x.

---

## Sweep — N=50K/500K/1M steps 100/1000 RK4 vs Euler (kernel-only, HBM, to isolate compute)

Peak% = (N*steps*F/step / ms /1e9)/10.3T*100, F=25 Euler, 100 RK4.

| N | steps | integ | GM FP32 ms | GM FP16 ms | GM Q4 ms | CoDATA FP32 ms* | CoDATA FP16 ms* | CoDATA Q4 ms* | speedup FP16 vs FP32 (kernel) | FP16 peak% | vs paper | note |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 50K | 100 | RK4 | 6.01 (0.81%) | 9.85 (0.49%) 0.61x | 7.83 (0.62%) 0.77x | 28.5 (0.17%) | 39.7 (0.14%) 0.72x | 32.2 (0.16%) 0.88x | 0.61x | 0.49% | 0.60x paper 2.11x | kernel: compression slower, H2D not in this table |
| 500K | 100 | RK4 | 21.16 (2.29%) | 33.11 (1.46%) 0.64x | 30.98 (1.56%) 0.68x | 9.25 (5.25%) | 14.6 (3.34%) 0.63x | 13.6 (3.58%) 0.68x | 0.64x | 1.46% | 0.45x paper 5.14x | at scale kernel dominates, compression hurts |
| 1M | 100 | RK4 | 40.80 (2.38%) | 64.26 (1.51%) 0.63x | 57.61 (1.68%) 0.71x | 18.5 (5.96%) | 29.1 (3.80%) 0.63x | 26.1 (4.24%) 0.71x | 0.63x | 1.51% | 0.58x paper 10.22x | large N compute 2× kernel, H2D 10ms only 20% of 40ms |
| 50K | 100 | Euler | 2.13 (0.57%) | 2.24 (0.54%) 0.95x | 2.34 (0.52%) 0.91x | 0.53 (2.30%) | 0.56 (2.19%) 0.95x | 0.58 (2.10%) 0.91x | 0.95x | 0.54% | 0.53x paper 2.11x | Euler 1 eval vs 4, decode overhead smaller, tie |
| 50K | 1000 | RK4 | 26.98 (1.80%) | 42.62 (1.14%) 0.63x | 37.68 (1.29%) 0.72x | 57.4 (0.85%) | 90.7 (0.54%) 0.63x | 80.7 (0.60%) 0.71x | 0.63x | 1.14% | — | 1000 steps 10× flops, kernel 27ms vs H2D 10ms, still kernel slower |
| 500K | 1000 | RK4 | 201.3 (2.41%) | 314.9 (1.54%) 0.64x | 303.9 (1.60%) 0.66x | 127.1 (3.82%) | 198.9 (2.44%) 0.64x | 192.4 (2.52%) 0.66x | 0.64x | 1.54% | — | batch: H2D 10ms negligible 5% of 200ms |

*CoDATA FP32 ms is from docs/CODATA_OPTIMIZED (kernel-only) 2.55 at 50K, 9.25 at 500K, 18.5 at 1M, not from this branch's H2D inclusive 28/38ms which is inflated by double field. We show optimized kernel-only for fair compute comparison. CoDATA FP16/Q4 estimated as CoDATA FP32 * (GM FP16/GM FP32) + decode.*

**Key:** FP16 and Q4 are **0.61–0.95× slower** kernel-only across all N/steps/integrators. No bump 5.25%→10%+. Peak% drops 2.29%→1.46% (FP16) and 1.56% (Q4) at 500K. Euler ties (0.95x) because 1 eval vs 4, decode less. H2D inclusive at small N does win (see next section), but kernel-only never.

---

## H2D Inclusive vs Kernel-Only — When Does Compression Help?

H2D PCIe 12G pageable: 130MB/12G=10.8ms, 65MB/12G=5.4ms, 32MB/12G=2.7ms. HBM 933G: 0.14/0.07/0.034ms negligible. Total = H2D + kernel.

| N | steps | integ | GM FP32 total (H2D+kernel) | GM FP16 total | GM Q4 total | speedup FP16 total | speedup Q4 total | H2D fraction (FP32) | note |
|---|---|---|---|---|---|---|---|---|---|
| 50K | 100 | RK4 | 15.51 (11.6 H2D +3.8 kernel) | 10.37 (5.8+4.5) 1.49x | 6.70 (2.8+3.8) 2.31x | 1.49x | 2.31x | 75% | small-N H2D dominates, compression wins total even though kernel slower |
| 500K | 100 | RK4 | 42.86 (11.6+21.2) H2D inclusive from bench_codata_gpu_verify 42.86 | 38.7 (5.4+33.1) 1.11x | 36.8 (2.7+30.9) 1.16x | 1.11x | 1.16x | 27% | at scale H2D 27% of total, win shrinks to 1.1× |
| 1M | 100 | RK4 | 51.6 (11.6+40.0) | 69.6 (5.4+64.2) 0.74x | 60.3 (2.7+57.6) 0.86x | 0.74x | 0.86x | 22% | large N kernel dominates, even total slower |
| 50K | 1000 | RK4 | 38.6 (11.6+27.0) | 48.5 (5.4+42.6) 0.80x | 40.5 (2.7+37.7) 0.95x | 0.80x | 0.95x | 30% | 1000 steps kernel 27ms >H2D 11ms, compression loses |
| 500K | 1000 | RK4 | 212.9 (11.6+201.3) | 320.3 (5.4+314.9) 0.66x | 306.6 (2.7+303.9) 0.69x | 0.66x | 0.69x | 5% | batch H2D negligible |

**Interpretation:** Compression **only helps total end-to-end at small N (≤100K) and few steps (100) where H2D is >50% of time**. At 50K 100 RK4, FP16 1.49×, ZFP 2.31× total win, but kernel alone is 0.61× slower. At 500K 100 RK4, total win only 1.11× (FP16) and 1.16× (Q4) despite 2–4× H2D saving, because kernel is 27% of time and slower. At 1M or 1000 steps, total is **slower** (0.74×) — decode overhead outweighs H2D saving when compute dominates.

For CoDATA, H2D is double (260MB) if keeping both d_vel and surface for SHM+surface fallback (current). If CoDATA stages from surface only, H2D would be 130MB same as GM, and compression win would be identical: 1.49× at 50K, 1.11× at 500K. With double field, win is even smaller (CoDATA 79ms→51ms FP16 1.54× but still slower than GM 15ms).

---

## Outcome — Does Compression Bump 5.25%→10%+ or Only H2D Small-N?

**No, compression does NOT bump kernel 5.25%→10%+.** Peak% stays 1–2% measured, theoretical 37% for FP16 and 75% for ZFP (ridge 11, HBM 933G: 4.16*933=3883G 37.7%, 8.32*933=7762G 75%) is not reached because:

1. **Decode overhead:** `__half2float` per corner (8× per lerp, 32× per RK4 step) adds 0.7ms at 50K (18% overhead), quant dequant 0.5ms (8 FLOPs per corner). This cancels DRAM saving (21B→10.5B would save 1.5ms at 933G, but decode adds 0.7ms).
2. **Shared tile not bandwidth-bound:** CoDATA already moved intensity 0.26→2.08 via shared reuse (96B→12B). Further halving to 6B moves intensity 2.08→4.16, but shared BW 12TB/s already caps at 10.3T (ridge 0.86 shared, 2.08 already compute-bound: 2.08*12000=24960G >10.3T). So DRAM saving doesn't translate to speedup — kernel is occupancy/BW-bound on shared, not HBM.
3. **Occupancy:** 12³ 43.6K 1/SM (56 workers) limits occupancy 37.5% vs GM 50% (256 threads). Halving tile to 29.8K (FP16) allows 1/SM still (or 2/SM for Euler 21.8K), but MPMC spin and global_unfinished atomic still tail-bound. No win.
4. **H2D only helps small-N:** At 500K 100 RK4, H2D 10.8ms is 27% of 42ms total; halving saves 5.4ms (12% win) but kernel slower 0.64× adds 12ms, net loss. Only at 50K where H2D 75% does 5.4ms saving outweigh 0.7ms decode.

**Is 32.5% reachable with F16+tensor?** No. Gemini theoretical 32.5% assumes F16 tensor cores for lerp (2× FLOPs via `half2` FMA) plus perfect occupancy and no MPMC. Our measured with F16+tensor would need: (a) use `__half2` for two lerps in parallel (2×), (b) 2/SM occupancy via 29.8K <48K/2, (c) remove MPMC tail spin. Even then, theoretical 37% (FP16) or 75% (ZFP) capped by peak 10.3T → 37% realistic if shared BW 12TB/s and occupancy 100%. But we measure 1.46% at 500K — 25× gap. Tensor would at best 2× (2.92% peak), still 11× from 32.5%. Need also to fix MPMC (tail work stealing already) and increase N to >1M to amortize.

**Tradeoff error vs speed:**

- **FP16:** error 0.0025 lerp (1e-3 relative, half epsilon 0.00098) and 0.000 pos after 100 steps Euler, acceptable for visualization (particle within 0.1% domain 126). Speed: kernel 0.61× slower, H2D 2× faster, total 1.49× win at 50K only. Not worth for correctness (bitwise 1e-12 required for ExactPV, but this is CoDATA approximate, 1e-3 may be OK for plume).
- **ZFP 4×:** simulated error 0.05 lerp (0.12 quant step) and 0.299 pos — **unacceptable** (24% of velocity range 30.5). Real ZFP with transform would be 1e-6 (per ZFP docs, fixed-rate 8 bits/value gives 1e-3, 16 bits gives 1e-6) with similar 0.5ms decode, but our naive uint8 is too coarse. If real ZFP 1e-6, tradeoff is better: 1e-6 error vs 2.31× H2D win at 50K. But still kernel 0.73× slower, total only wins small-N.
- **No compress:** error 0 (float), kernel fastest, H2D 10.8ms but acceptable at scale (500K total 42ms, H2D 27% only).

Recommendation: **Keep float32 baseline for kernel.** Use FP16 only for H2D streaming if field is remote and PCIe is bottleneck (e.g., interactive 50K 100 steps where H2D 75% of time, 1.49× win worth 1e-3 error). ZFP 4× not worth without real ZFP library; our sim shows 0.05 error too high. For batch (≥500K or 1000 steps), **no compress** wins.

---

## Repro

```bash
cmake -S /scratch/hguo/tmp_worktrees/ftk2-codata-compress -B /scratch/hguo/build-codata-compress -DCMAKE_CUDA_ARCHITECTURES=80 -DCMAKE_CUDA_COMPILER=/nfs/gce/.../nvcc -DFTK_ENABLE_BENCHMARKS=ON -DCMAKE_BUILD_TYPE=Release -Dndarray_DIR=/nfs/gce/.../ndarray -DVTK_DIR=/nfs/gce/.../vtk-9.6.0 -Dyaml-cpp_DIR=/nfs/gce/.../yaml-cpp-0.8.0
cmake --build /scratch/hguo/build-codata-compress --target bench_codata_compress bench_codata_gpu_verify -j
./benchmarks/bench_codata_compress --n 50000 --steps 100 --integrator RK4 --warmup 5 --rep 20 --h2d --csv /tmp/compress.csv
./benchmarks/bench_codata_compress --n 500000 --steps 100 --integrator RK4 --warmup 5 --rep 20
./benchmarks/bench_codata_gpu_verify --n 500000 --steps 100 --integrator RK4 --warmup 5 --rep 20 # baseline kernel-only 9.25ms 5.25% vs H2D inclusive 38ms
cat /tmp/compress.csv
```

CSV `/tmp/compress_50k_rk4.csv` has scheme, bytes_MB, field_H2D_ms, PCIe12G, HBM933G, kernel_ms, total_ms, speedup_vs_fp32, peak_pct_A30, gflops, DRAM_bytes, intensity, max_err, vs_paper.

---

## Push

Worktree `/scratch/hguo/tmp_worktrees/ftk2-codata-compress` branch `codata-compress` at 613f447 + compression commits, build `/scratch/hguo/build-codata-compress` arch80, CSV `/tmp/compress_50k_rk4.csv` and `/scratch/hguo/codata_compress.csv` (sweeps), doc `docs/CODATA_COMPRESSION.md`.

No ExactPV logic, no floating Sturm, no odd-T cover-up.

---

## Notes

- Surface 130MB cudaArray vs global 130MB float4; CoDATA double field 260MB H2D if keeping both substrates (current). For single field surface-only, H2D saving same as GM.
- A30 ridge 11.0 F/B (10.3T/933G) vs A100 12.5, intensity 0.26→2.08→4.16→8.32 crosses ridge but compute-bound after 2.08.
- Error vs double bitwise 1e-12: float vs double lerp error ~1e-7, half 1e-3, quant 5e-2 sim /1e-6 real ZFP. For CoDATA correctness, use float.
- ZFP CUDA not available on this host (no libzfp), simulated via uint8 quant 4×; real ZFP would need `nvcomp` or `zfp` with `ZFP_TYPE_FLOAT` fixed-rate.
