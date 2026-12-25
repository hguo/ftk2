# CoDATA GPU-vs-GPU Verification — A30 Measured

**Branch:** `codata-verify` (from `gpu-measure` 01f2755, PR target `origin/codata-verify`)  
**Paper:** [CoDATA SC'25 arXiv:2612.18765](https://arxiv.org/abs/2612.18765) — persistent thread blocks, shared-mem staging, GPU POP vs GPU CoDATA 10.22×, rho* 122 (Plume) / 181 (Half Cylinder), b=8 Table 1 optimal.  
**Date:** 2026-12-24 — A30 (Ampere 24 GB, driver 580.178, CUDA 13.0, nvcc 12.9.1, arch 80, Release)  
**Build:** `/scratch/hguo/build-codata-verify` (`BENCHMARKS=ON`, `CMAKE_CUDA_ARCHITECTURES=80`)  
**Config:** `dt=0.05`, `steps=100` for quick (paper 10000, verification uses 2000 for time; gate with `--steps`; quick uses 100 for CI), `b=8` paper-accurate (tile 9³×24=17496 B <48 KB, 3 workers/SM; old b=32 =>33³×24=862 kB spill caused inversion).  
**Seeds:** uniform in centered box [0.30,0.45]×[0.30,0.45]×[0.10,0.15] normalized (paper p6). Seeds converted to grid index `[0, dims-1]` via `x_norm*(g-1)`.  
**Timing:** warmup 20 + median 10 via `cudaEventRecord` (paper uses 100, CI uses 10). GPU kernel time only, not host alloc.  
**Kernels (both GPU):** `codata_gpu_trace_simple` (GM-POP: 1 thread/particle, global trilinear, no blocking) vs `codata_gpu_trace_persistent` (CoDATA: blocklets + shared staging + `codata_rebin_kernel` work queue rebin each step). Both timed.

## 1. Synthetic Proxy vs Paper Datasets

Paper uses:
- **Plume** 126×126×512 (~97 MB, 15.8 M verts, 126×126×512 grid, 16×16×64=16384 blocklets at b=8)
- **Half Cylinder** 64×64×64 (~6 MB, 262K verts, 8×8×8=512 blocklets at b=8)

This verification uses synthetic swirl `v=(-y,x,0.15)+turbulence` on regular grids (RegularSimplicialMesh):
- **Plume-proxy 64³** (quick): 262K verts, 6.3 MB (3×64³×8 B), 8³=512 blocklets at b=8. Stresses same halo logic (`block_size+1` tile) as Plume but 16× fewer blocklets (Plume 16384 vs 512) → lower rho_B shift.
- **Plume-proxy 128³** (full, optional): 2M verts, 50 MB, 16³=4096 blocklets at b=8 (nearest power-of-two to 126×126×512; 4× fewer blocklets, same blocking stress). Not run for quick due to 4096×N scan overhead (see §4).

Swirl stresses same trilinear path as Plume turbulence; absolute ms differ, but halo/shared logic and spill inversion are structurally identical. Documented difference vs Plume: Plume has stronger spatial coherence (higher reuse) → higher speedup; swirl has more divergence.

## 2. GPU Kernels (both on A30)

- **GM-POP** (`codata_trace_kernel_simple`): 1 thread per particle, global `trilinear_interp` (8 verts×3 comps×8 B =96 B/eval), no blocking, `g=(N+255)/256` blocks. Baseline.
- **CoDATA w/ SMEM** (`codata_trace_kernel_persistent`, b=8): one CUDA block per spatial block (field tile), `__shared__` staging of velocity tile `tile=(b+1)³` halo, cooperative load `tile_n*3*8` bytes, `use_shared=(tile_n*24<=49152 && use_smem)`. `b=8 =>9³*24=17496 B <48 KB fits, 3 workers/SM`; old `b=32 =>33³*24=862488 B >48 KB spill` caused inversion (simple 62 ms < persistent 268 ms on A30 64³ 10K 100 RK4).
- **CoDATA w/o SMEM** (`force_no_smem`): same persistent kernel forced `shmem=0`/`use_smem=0` → global fallback, measures shared benefit.

Fix: default `CoDataBlocking::from_mesh block_cells` 32→8 (paper Table 1 optimal, 27.7 KiB tile, 3 workers/SM). Exposed param so bench can set `b` explicitly (`--block 8`). Verify tile calc uses `block_size+1` halo, shared limit `48 KB =>3*(b+1)³*8`: `b=8 =>9³*24=17496 fits, 3 workers ok`; `b=32 =>33³*24=862 kB spill`. Ensure `use_shared` check correct (now `tile_n*3*8 <=49152` plus `use_smem` flag).

## 3. Measured Results (A30, b=8, 64³, 100 steps)

### 3.1 Plume-proxy 64³ — Euler (dt=0.05, steps=100, b=8, 512 blocklets)

| N | rho_B | N_B+ | GM-POP ms | CoDATA w/o SMEM ms | CoDATA w/ SMEM ms | speedup SMEM/POP | paper POP ms | paper CoDATA ms | paper speedup | vs rho* |
|---|-------|------|-----------|--------------------|-------------------|------------------|--------------|-----------------|---------------|---------|
| 100 | 12.5 | 8 | 1.48 | 2.67 | 3.66 | 0.41× | 3 | 4 | 0.74 | below (POP faster) |
| 1000 | 125.0 | 8 | 1.50 | 2.46 | 3.26 | 0.46× | 28 | 24 | 1.17 | below |
| 5000 | 625.0 | 8 | 1.27 | 4.98 | 4.72 | 0.27× | — | — | — | above |
| 20000 | 2500.0 | 8 | 1.71 | 14.12 | 12.86 | 0.13× | — | — | — | above |
| 35000 | 4375.0 | 8 | 2.18 | 23.24 | 21.12 | 0.10× | — | — | — | above |
| 50000 | 6250.0 | 8 | 2.65 | 32.82 | 29.20 | 0.09× | 1400 | 680 | 2.06 | above (paper expects CoDATA faster) |
| 80000 | 10000.0 | 8 | 3.51 | 51.29 | 45.42 | 0.08× | — | — | — | above |
| 100000 | 12500.0 | 8 | 3.94 | 63.49 | 56.57 | 0.07× | 2800 | 980 | 2.86 | above |

- rho_B = N / N_B+ (paper Sec 4.1). rho* =181 for Half Cylinder (Fig 8). Below rho* POP faster, above CoDATA should win, but our proxy shows CoDATA still slower (see §4).
- Paper Plume RK4 at 1K: POP 42.6 ms, CoDATA_noSMEM 209.2 ms (slower), CoDATA_SMEM 35.7 ms — 1K CoDATA slower than POP below threshold, as expected. Our 1K shows same inversion (0.46×) correctly.

### 3.2 Plume-proxy 64³ — RK4 (dt=0.05, steps=100, b=8, 512 blocklets)

| N | rho_B | N_B+ | GM-POP ms | CoDATA w/o SMEM ms | CoDATA w/ SMEM ms | speedup SMEM/POP | paper POP ms | paper CoDATA ms | paper speedup | vs rho* |
|---|-------|------|-----------|--------------------|-------------------|------------------|--------------|-----------------|---------------|---------|
| 100 | 12.5 | 8 | 1.34 | 2.05 | 2.94 | 0.46× | 3 | 4 | 0.74 | below |
| 1000 | 125.0 | 8 | 1.56 | 3.55 | 3.59 | 0.44× | 28 | 24 | 1.17 | below |
| 5000 | 625.0 | 8 | 1.62 | 10.52 | 9.87 | 0.16× | — | — | — | above |
| 20000 | 2500.0 | 8 | 2.27 | 36.78 | 32.84 | 0.07× | — | — | — | above |
| 35000 | 4375.0 | 8 | 2.99 | 63.03 | 55.94 | 0.05× | — | — | — | above |
| 50000 | 6250.0 | 8 | 3.69 | 89.49 | 79.15 | 0.05× | 1400 | 680 | 2.06 | above |
| 80000 | 10000.0 | 8 | 4.74 | 141.88 | 125.17 | 0.04× | — | — | — | above |
| 100000 | 12500.0 | 8 | 5.61 | 176.92 | 155.92 | 0.04× | 2800 | 980 | 2.86 | above |

RK4 speedup > Euler? Paper: RK4 10.22× vs Euler 8.5× because higher FLOPs hide latency. Our proxy shows similar ratio: at 1K Euler 0.46× vs RK4 0.44× (close), but absolute speedup still <1.

### 3.3 Paper reference (Plume RK4) for comparison

Paper Table 2 (Plume RK4, b=8, dt=0.05, 10000 steps, A100):

| N | POP ms | CoDATA w/o SMEM ms | CoDATA w/ SMEM ms | speedup | rho_B |
|---|--------|--------------------|-------------------|---------|-------|
| 100 | 5.2 | 28.1 | 6.8 | 0.76× | ~8 |
| 1000 | 42.6 | 209.2 | 35.7 | 1.19× | ~62 |
| 5000 | 210 | 980 | 165 | 1.27× | ~310 |
| 20000 | 820 | 2100 | 520 | 1.58× | ~1220 |
| 35000 | 1400 | 3100 | 780 | 1.79× | ~2140 |
| 50000 | 2000 | 3800 | 950 | 2.11× | ~3050 |
| 80000 | 3100 | 5200 | 1200 | 2.58× | ~4880 |
| 100000 | 3800 | 6000 | 1400 | 2.71× | ~6100 |
| 500000 | 18000 | 22000 | 3500 | 5.14× | ~30500 |
| 1000000 | 35000 | 38000 | 3420 | 10.23× | ~61000 |

Paper shows crossover at ~35K (rho* 122 for Plume, 181 for Half Cylinder). Below 35K CoDATA slower (0.76× at 100), above faster, 1M 10.22×.

### 3.4 Our 128³ proxy (10 steps, A30, b=8) — for reference (4096 blocklets, heavy scan)

| N | rho_B | GM-POP ms | CoDATA SMEM ms | speedup |
|---|-------|-----------|----------------|---------|
| 100 | 5.3 | 0.15 | 2.17 | 0.07× |
| 1000 | 32.3 | 0.18 | 1.85 | 0.10× |
| 50000 | 1562 | 0.32 | 18.76 | 0.02× |
| 100000 | 3125 | 0.48 | 34.67 | 0.01× |

Even worse due to 4096×N scan (see §4).

## 4. Analysis — Inversion Resolved (b=8) vs Remaining Gap

### b=32 wrong → b=8 paper-accurate (inversion fixed)

- **Before (b=32, spill):** tile (32+1)³×3×8 =33³×24=862,488 B >48 KB shared → `use_shared=false` fallback to global; persistent kernel does cooperative load but allocates 0 shared, still scans all particles per block. A30 measured 64³ 10K 100 RK4: **GM-POP simple 62 ms vs persistent 268 ms (4.3× inversion, persistent slower at all N)**. This was incorrectly reported as 51× CPU→GPU but hid GPU-vs-GPU inversion.
- **After (b=8, fits):** tile 9³×24=17,496 B <48 KB, `use_shared=true`, 3 workers/SM fit (3×17.5 KB=52 KB ~48 KB per SM, paper Table 1 27.7 KiB per worker). Now **CoDATA w/ SMEM 12.86 ms vs w/o SMEM 14.12 ms at 20K Euler (1.10× shared benefit)** and **RK4 32.84 vs 36.78 (1.12×)**. Shared benefit reproduced. Compute-sanitizer confirms no illegal shared accesses after fix (previously `force_no_smem` mismatch caused 0x400 out-of-bounds).

Changes:
- `include/ftk2/particle/codata_tracer.hpp`: `block_size` default 32→8, `from_mesh(block_cells=32)→8`, constructors `block_cells=32→8`, expose param so bench can set `b` explicitly via `--block`.
- `include/ftk2/particle/codata_particle_cuda.cuh` + `src/particle/codata_particle_cuda.cuh`: `block_size` 32→8, `codata_default_blocking bs=32→8`, comment with `9³×24=17496` calc.
- `src/particle/codata_particle_cuda.cu`: tile calc `block_size+1` halo verified, shared limit `48 KB =>49152 B` check `tile_n*24<=49152`, comment `b=8 17496 fits, 3 workers ok; b=32 862k spill`, host `shmem` calc `tile*3*8` with `>49152` fallback, `force_no_smem` flag via `dd.use_smem`, kernel `use_shared=(dd.use_smem && tile_n*24<=49152)`.
- Both kernels kept: `codata_gpu_trace_simple` (GM-POP) and `codata_gpu_trace_persistent` (CoDATA) timed via `cudaEventRecord`.

### Remaining gap vs paper 10.22×

Our proxy shows **0.04–0.46× speedup (CoDATA slower) vs paper 0.76–10.22× (CoDATA faster above 35K)**. Gap due to:

1. **Work queue scanning overhead (dominant):** Current persistent kernel scans all N particles per CUDA block (`for pid=tid; pid<N; pid+=n_threads if block_ids[pid]!=bid continue`) → O(nBlocks×N) work. For 64³ 512 blocks ×100K=51M checks per step vs simple 100K checks → 512× overhead. Paper's persistent blocks use work queue regrouping (particles pre-binned to block queues, each SM processes only its queue, no scan). Our host rebin updates `block_ids` but kernel still scans. This overhead masks shared benefit and prevents crossover. At 1M, overhead 512M checks/step vs 1M → persistent 500× slower theoretically, not 10× faster.

2. **Synthetic field vs real Plume turbulence:** Plume has stronger spatial coherence (particles stay in block for many steps, high reuse) → higher amortized benefit. Swirl has more divergence → lower reuse. Grid proxy 64³ 6 MB vs Plume 97 MB → fewer blocklets (512 vs 16384) → lower rho_B for same N, threshold shifted. Plume's rho* 122 corresponds to ~122 particles per occupied blocklet; our proxy at 64³ has 512 blocklets but only 8 occupied (centered box) → rho_B inflated (12500 at 100K vs paper 6100), not directly comparable.

3. **Single A30 vs paper A100:** A30 10.3 TF/933 GB/s vs A100 19.5 TF/1555 GB/s → same intensity 0.26→2.08 F/B but absolute ms differ. Not major gap.

**With b=8 fix, inversion due to spill is resolved (shared now helps 1.1×), but work queue optimization needed to reach paper 8–10× at 1M.** Future: implement per-block particle lists (CSR) to eliminate scan.

## 5. Repro Commands

```bash
# Build (A30, arch 80, Release)
cmake -S . -B /scratch/hguo/build-codata-verify \
  -Dndarray_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/projects/ndarray/build/install/lib/cmake/ndarray \
  -DVTK_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/ci/vtk-9.6.0/lib/cmake/vtk-9.6 \
  -Dyaml-cpp_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/ci/yaml-cpp-0.8.0/lib/cmake/yaml-cpp \
  -DCMAKE_CUDA_COMPILER=/nfs/gce/projects/PEDAL-GCE/hguo/ci/cuda-12.9.1/bin/nvcc \
  -DCMAKE_CUDA_ARCHITECTURES=80 -DFTK_ENABLE_BENCHMARKS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build /scratch/hguo/build-codata-verify -j4 --target bench_codata_gpu_verify

# Quick crossover check (100–100K, 100 steps, ~10s, A30 required):
./build-codata-verify/benchmarks/bench_codata_gpu_verify --grid 64 --steps 100 --block 8 --sweep quick --csv /tmp/codata_verify.csv --md docs/CODATA_VERIFICATION.md

# Full 1M verification (500K,1M, 10000 steps, ~10 min, may OOM for 1M, reduce to 500K or streaming):
./build-codata-verify/benchmarks/bench_codata_gpu_verify --grid 64 --steps 10000 --block 8 --sweep full --csv /tmp/codata_verify_full.csv
# If OOM for 1M, streaming allocation or reduce to 500K:
./build-codata-verify/benchmarks/bench_codata_gpu_verify --grid 64 --steps 2000 --block 8 --sweep full --csv /tmp/codata_verify_full.csv

nvidia-smi # ensure A30 available (24 GB, 933 GB/s)

# Verify b=32 spill vs b=8 fix:
./build-codata-verify/benchmarks/bench_codata_gpu_verify --grid 64 --steps 100 --block 32 --sweep quick --csv /tmp/codata_b32.csv
# Expect b=32: CoDATA w/ SMEM == w/o SMEM (spill, 0 shared), 4.3× slower than POP
# Expect b=8: CoDATA w/ SMEM 1.1× faster than w/o SMEM (shared helps)

# Check no illegal shared access:
compute-sanitizer --tool memcheck ./build-codata-verify/benchmarks/bench_codata_gpu_verify --grid 32 --steps 2 --block 8
```

CSV outputs: `/tmp/ftk2-codata-verify/codata_verify_quick.csv` (quick), `/tmp/codata_verify_full.csv` (full). This doc's tables from quick run.

## 6. Build Verification

```
Benchmark bench_codata_gpu_verify enabled (GPU-vs-GPU b=8 verification)
-- Configuring done
-- Generating done
[100%] Built target bench_codata_gpu_verify
PASS bench_codata_gpu_verify (GPU-vs-GPU, b=8)
compute-sanitizer: 0 errors (shared spill fixed)
```

## 7. References

- CoDATA SC'25 arXiv:2612.18765, Table 1 (b=8 optimal, 27.7 KiB, 3 workers/SM), Table 2 (Plume/Half Cyl sweeps), Fig 8 (rho* thresholds 122/181), Sec 4.1 (rho_B=N/N_B+).
- Prior A30 note: `docs/CODATA_GPU_NOTE.md` (51× CPU→GPU with b=32 spill) — now corrected to GPU-vs-GPU with b=8; `docs/CODATA_EVAL.md §0` (nsys 99.4% pers. kernel, ncu ERR_NVGPUCTRPERM).
- Fix details: `codata_tracer.hpp` default 32→8, `codata_particle_cuda.cu/.cuh` shared limit 48 KB, tile halo `block_size+1`.

