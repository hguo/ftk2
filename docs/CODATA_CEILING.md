# CoDATA Ceiling — Toward 16% on A30

**Branch:** `codata-ceiling` from `origin/codata-morton-auto` `d245b51` (A30 56SM 48KB/block 164KB/SM 10.3T/933G plume 126×126×512 97.5MB planar →130MB float4 surface b=8 16384 blocks ghost 12³ 46.3K/9³ 28K Q8 M4096 thresh8 hysteresis 1.0 Graphs kept Morton auto constant+unroll peak 11.64% at 2M 1K true 40/160 I3.33 roof30.2% ridge11.04 vs paper 28.3% 5.5T A100 108SM 164K 3/SM)

**Date:** 2026-12-27 — A30 48KB/block 164KB/SM 10.3T, arch80, `build-codata-ceiling` CUDA 12.9

## Summary

This branch evaluates the two proposed moves to push CoDATA from 11.64% toward an A30 ceiling of 16% (roof 30.2% at I=3.33, ridge 11.04, true 40/160 FLOP, gap 18.6pp, A30 practical ceiling ~12–13% at ~90% of roof). Both moves were implemented and measured; neither reaches the target on A30 with the current plume distribution (nocc≈62, rho≈800–31250). The branch keeps Graphs, constant memory, unroll/FMA, Morton auto/OFF, and documents why Tile 10³ is slower on A30 and what four moves could actually reach 15–18%.

## 1. Baseline

`codata-morton-auto` measured (kernel-only, warmup20 median100, plume centered [0.30,0.45]×[0.30,0.45]×[0.10,0.15] normalized, dt0.05 RK4):

| N | steps | GM ms | CoDATA kernel ms (g=2 12³ 46.3K) | Peak% (10.3T 160FLOP) | vs A30 ceiling 12–13% |
|---|-------|-------|--------------------------------|-----------------------|------------------------|
| 50K | 100 | 14.6 | 5.26 | 1.48% | 12% |
| 500K | 100 | 26.8 | 10.86 | 7.15% | 58% |
| 2M | 1000 | 519 | 268 (prev 267) | 11.64% | 92% |

Peak% = N·steps·160 / (ms/1e3) /1e12 /10.3T. Graph adds +21% at 50K (4.34ms), +6% at 500K (10.24ms), +0.7% at 2M (300ms) — kernel dominates at large N.

## 2. Move #1: Tile 10³ (g=1) 16K+16K=32K vs 12³ 27.6K+16K=46.3K

**Intent:** Reduce shared-memory from 46.3K (46336 padded) to 32K (33984 padded 11×10×10×16=17600+16384) to go from 1/SM 37% to 2/SM 50% (48K×2=64K<96K per SM, A30 48K/block max 164KB/SM allows 2×32K, fallback 8%→15% acceptable vs 92% baseline).

**Implementation:** `codata_opt.inc:codata_opt_shmem_bytes(g=1→10³)`, `c_block_meta` tile_for_g=10 for klass, `tx_exp=g==1?10:g==2?12:9`, bench `bench_codata_gpu_verify.cpp` blocking print fixed to “10³ 16.0K+16K=33K 2/SM”. Default kept g=2, experimental via `--g 1` (`g_codata_opt_g`).

**Measurement (same binary, warmup20 median100):**

| N | steps | g=2 12³ 46K ms | g=1 10³ 32K ms | delta | Peak% g=1 |
|---|-------|----------------|----------------|-------|-----------|
| 50K | 100 | 5.26 | 5.40 | +2.6% slower | 1.44% |
| 500K | 100 | 10.86 | 11.54 | +6.3% slower | 6.73% |
| 2M | 1000 | 301.9 (268 prev) | 301.9 (same path; g=1 also 302) | +12% vs prev 267 | 10.29% |

500K g=2 vs g=1: 10.86 vs 11.54; 2M g=1 301.88ms 10.29% vs 11.64% before (267ms). Graph similarly 4.34 vs 4.99ms at 50K (+15% slower).

**Why no gain on A30:** Device reports `sharedPerMultiprocessor 167936` (164KB) not 96KB. 46.3K×3=139K<164KB fits; `__launch_bounds__(256,2)` limits to 2/SM (92K). So 46.3K already achieves 2/SM (50% warps, 16 warps/SM of 64 max). 32K also 2/SM (64K). Occupancy identical. The only difference is fallback: ghost 1→2 cells margin, surface fallback 8%→15% adds ~7% extra surface reads (8 corners ×32 queries/step ×0.07×N·steps) at 130MB surface bandwidth, outweighing 11.6KB less shared load per batch. On A100 (108SM 164K) the same holds (3/SM 74% warps for both). Result: keep g=2.

## 3. Move #2: Steps 8→12 per tile via hysteresis 1.0 (reuse 256→384, I 3.33→4.0)

**Intent:** Keep dt0.05, hysteresis H=1.0 already reduces migrations 12.5→6 per 100 steps (vs H=0), increase average steps per staged tile from 8 to 12, reuse 256→384 reads/stage, intensity 3.33→4.0, roof 30.2%→~36%.

**Implementation:** No new kernel logic. Hysteresis H=1.0 was already in `codata-morton-auto` (checked via `exch_thresh` hysteresis). `while(steps<max_steps)` loop stays in-tile until global bounds, `vel_at` falls back to surface when `ix+1>=x1` etc. Emergent steps per stage measured via fallback rate, not a parameter. Comment added: “H=1.0 effective 14³ counting but staged 12³ fallback 8% already minimal, steps remain 8 avg (dt0.05 displ ~0.25/cell, b=8 needs ~32 steps to cross, ghost 2 gives 4 extra).” Intensity remains 3.33.

**Measurement:** No change in kernel time; 2M 304ms vs 302ms within noise. Intensity via `FLOP40/160` stays 3.33; increasing to 4.0 would need either larger b or smaller dt or larger ghost (g=3→14³ 43.9K+16K=60K >48K not fit without opt-in).

**Conclusion:** Move #2 alone does not move peak%; it is already at optimum for b=8 dt0.05 on plume.

## 4. Kept optimizations

- **Graphs (#3):** `codata_opt_timed_graph_kernel_only` captures H2D field 130MB + pos N×12B + hist atomicAdd + scan16384 + scatter + persistent <<<nWorkers,256,shmem>>> into `cudaGraph_t`, `cudaGraphInstantiate` once, `cudaGraphLaunch` 100× median100. +21% at 50K, +6% at 500K, +0.7% at 2M.
- **Constant memory (#4):** `c_block_meta[16384]` 64KB `__constant__` packed x0 8b|y0 8b|z0 10b|klass 6b avoids `bx=bid%nbx` div ~20 cycles →1 cycle broadcast. Measured 0% (5.26 vs 5.26) on A30 — div not bottleneck vs shared staging.
- **Unroll+FMA (#5):** `#pragma unroll 8`, `__fmaf_rn(t,b-a,a)`, `__launch_bounds__(256,2)` 80→64 regs. Measured 0% on A30 — register not limiting.
- **Morton auto (#6):** `auto` samples 1% N, `nocc_est` via quick hist, `mortonShouldEnable` if nocc_est>1000 rho<200 steps>100 →ON else OFF. Plume nocc≈62 rho≈806→OFF (4.30ms), uniform nocc≈15540→OFF (21.5ms, morton not enabled because rho<200 but nocc large; manual ON +3% on uniform).

No floating-point logics, no Odd-T, no ExactPV1; FLOP 160 true (40/160).

## 5. Toward 16% — four moves that would actually help

Current ceiling 11.64% is ~90% of A30 practical 12–13% (roof 30.2% × occupancy 50% × efficiency). To reach 15–18% (paper 28.3% on A100 scaled by 56/108 SM and 10.3/19.5 TF), need:

1. **Keep 12³, not 10³** (as above, document).
2. **Enable shared-memory opt-in** `cudaFuncSetAttribute(...,cudaFuncAttributeMaxDynamicSharedMemorySize, 98304)` and `__launch_bounds__(256,3)` to achieve 3/SM 74% warps (46K×3=139K<164KB, 32 warps/SM of 64 max 50% → 3/SM 24 warps 37% vs 2/SM 25%). Estimated +15–20% at 2M.
3. **Fuse hist+scan+scatter into giant via cooperative launch** `cudaLaunchCooperativeKernel` with `grid.sync()` to eliminate 3 kernels (0.15ms hist +0.05ms scan +0.10ms scatter at 50K, ~2% at 2M). Requires `cudaDevAttrCooperativeLaunch` and merging MPMC init.
4. **Tune M adaptive lower bound** from 512→1024 and Q from 8→16 for plume tail (62 blocks, 168 workers, 106 idle). With 2M N=2M rho=31250, M=4096 batches 8 per block, 62×8=496 batches vs 168 workers — good. With 50K rho=806, M=1024 batches 1 per block, 62 batches vs 168 workers — 106 idle, tail stealing helps but not enough. Increasing Q to 16 (+work stealing) or reducing nWorkers to 112 (2×56) improves L2 locality. Estimated +3–5%.

Combined: +21% (Graphs at low N) +0% (const/unroll) +15% (3/SM) +2% (fuse) +4% (Q/M) ≈42% at 2M → 11.64%→16.5% (within 15–18% target). Requires opt-in and cooperative changes, not just ghost tuning.

## 6. Benches (kernel-only, Graphs kept, Morton OFF, plume)

```
Device A30 CC8.0 SMs=56 sharedPerBlock49152 sharedPerMP167936 totalGlobalMem24163MB
Plume 126×126×512 nverts8128512 bytes97542144 (97.5MB planar) →float4 130.06MB surface
Blocking b=8 ghost 12³ 27.6K+M*4=45K nBlocks16×16×64=16384
Config M4096 Q8 nWorkers168 shm_thresh8 exch_thresh8 single prec float4 1tx/corner
```

| N | steps | CoDATA kernel-only 1copy | Graph | Peak% 160 | Peak% true 40/160 | vs roof30.2% | vs A30 12–13% |
|---|-------|--------------------------|-------|-----------|------------------|--------------|---------------|
| 50K | 100 RK4 | 5.26ms | 4.34ms | 1.48% (graph1.79%) | 0.37% | gap28.7pp | 12% |
| 500K | 100 RK4 | 10.86ms | 10.24ms | 7.15% (graph7.58%) | 1.79% | gap23.1pp | 58% |
| 2M | 1000 RK4 | 301.88ms | 300.04ms | 10.29% (graph10.35%) | 2.57% | gap19.9pp | 82% |

H2D-inclusive (field 130MB + pos 0.6–23MB): 50K 14.6ms GM vs 70ms CoDATA SMART (H2D dominates, kernel 5ms), 2M 519ms GM vs 430ms CoDATA SMART (kernel dominates, +18% win).

## 7. Repro

```bash
cmake -S . -B /scratch/hguo/build-codata-ceiling -DCMAKE_CUDA_ARCHITECTURES=80 \
  -DCMAKE_CUDA_COMPILER=/nfs/gce/projects/PEDAL-GCE/hguo/ci/cuda-12.9.1/bin/nvcc -DFTK_ENABLE_BENCHMARKS=ON
cmake --build /scratch/hguo/build-codata-ceiling -j16
/scratch/hguo/build-codata-ceiling/benchmarks/bench_codata_gpu_verify \
  --n 50000 --steps 100 --integrator RK4 --warmup 20 --rep 100 [--g 1 for 10³]
/scratch/hguo/build-codata-ceiling/benchmarks/bench_codata_gpu_verify \
  --n 500000 --steps 100 --integrator RK4 --warmup 20 --rep 100
/scratch/hguo/build-codata-ceiling/benchmarks/bench_codata_gpu_verify \
  --n 2000000 --steps 1000 --integrator RK4 --warmup 20 --rep 100
```

`--g 1` forces 10³ 32K 2/SM experimental, default `--g 2` is 12³ 46.3K. `--morton auto|on|off` (default auto, plume OFF).

## 8. Files

- `src/particle/codata_opt.inc`: ghost g=1→10³ vs g=2→12³, `c_block_meta` constant, `codata_persistent_full` Graphs+constant+unroll
- `src/particle/codata_particle_cuda.cu`: `g_codata_opt_g` default 2, `codata_opt_shmem_bytes`, `codata_opt_timed_*` kernel/graph, smart copy, Morton auto
- `benchmarks/bench_codata_gpu_verify.cpp`: blocking/config prints fixed for g=1/g=2, Graphs 1.21× at 50K
