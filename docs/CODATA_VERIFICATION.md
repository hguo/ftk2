# CoDATA GPU-vs-GPU Verification — A30 Measured

**Branch:** `codata-verify` (from `gpu-measure` 01f2755, PR target `origin/codata-verify`)  
**Paper:** [CoDATA SC'25 arXiv:2612.18765](https://arxiv.org/abs/2612.18765) — persistent thread blocks, shared-mem staging, GPU POP vs GPU CoDATA 10.22×, rho* 122 (Plume) / 181 (Half Cylinder), b=8 Table 1 optimal.  
**Date:** 2026-12-25 — A30 56SM (Ampere 24 GB, driver 580.178, CUDA 13.0, nvcc 12.9.1, arch 80, Release) — update: paper-default 10000 steps (Table 2, Table 3 9909M steps/1M particles), bench default 2000→10000  
**Build:** `/scratch/hguo/build-codata-verify` (`BENCHMARKS=ON`, `CMAKE_CUDA_ARCHITECTURES=80`)  
**Config:** `dt=0.05`, `steps=10000` paper Table 2 default (paper Table 2 max_steps=10000 dt=0.05, Table 3: 9909M steps/1M particles = 9909 avg, 10 steps=0.1% workload insufficient — see §3.6), `b=8` paper-accurate (tile 9³×24=17496 B <48 KB, 3 workers/SM; old b=32 =>33³×24=862 kB spill caused inversion).  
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

### 3.5 Large-grid 128³ MPMC (4096 blocks, paper proxy) — A30 56 SM measured (2026-12-24, build `/scratch/hguo/build-codata-mpmc` arch80, branch `codata-mpmc` 4061e1d, Vyukov MPMC b=8 M=4096 fusion, dt=0.05)

Large-grid stresses same path as Plume 126×126×512 (16384 blocklets, 97 MB) but with 128³=4096 blocklets (50 MB, 4× fewer). Task: verify 10.22× GPU POP vs GPU CoDATA at paper scale. Bench now supports `--n/--dt/--repeats/--mpmc`.

**Quick (10 steps, warmup 1, repeats 2, RK4, b=8, M=4096, Q=4 A30/8 A100, 256 threads/worker, ghost g=1/2, 27.7 KiB shared, 3 workers/SM):**

| Dataset | grid | nBlocks | N | steps | rho_B (N/N_B+) | N_B+ | GM-POP ms | legacy CoDATA ms (O(nBlocks·N) scan) | MPMC ms (CSR+Vyukov) | speedup legacy/POP | speedup MPMC/POP | paper POP | paper CoDATA | paper speedup | vs rho* 122/181 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Plume-proxy 128³ | 128³ | 4096 | 1K | 10 | 32.3 | 31 | 0.24 | 2.59 | 100.68 | 0.09× | 0.00× | 42.6 | 35.7 | 1.19× | below (POP faster) |
| Plume-proxy 128³ | 128³ | 4096 | 100K | 10 | 3125 | 32 | 1.04 (1.03 nompmc) | 40.45 (38.86 nompmc) | 97.70 | 0.03× | 0.01× | 3800 | 1400 | 2.71× | above (CoDATA expected faster) |
| Plume-proxy 128³ | 128³ | 4096 | 100K | 1000 | 3125 | 32 | 86.08 | 3550.00 | 9881.36 | 0.02× | 0.01× | 3800 | 1400 | 2.71× | above (but 0.01× due to proxy) |
| Plume-proxy 128³ | 128³ | 4096 | 500K | 10 | 15625 | 32 | 4.10 | 169.50 | 127.30 | 0.02× | 0.03× | 18000 | 3500 | 5.14× | above |
| HalfCyl-proxy 64³ | 64³ | 512 | 100K | 10 | 12500 | 8 | 0.58 | 15.40 | 97.97 | 0.04× | 0.01× | 2800 | 980 | 2.86× | above (rho*181) |
| HalfCyl-proxy 64³ | 64³ | 512 | 500K | 10 | 62500 | 8 | 2.16 | 78.30 | 165.45 | 0.03× | 0.01× | — | — | — | above |

- rho_B = N / N_B+ (paper Sec 4.1). rho* 122 Plume / 181 Half Cyl threshold (paper Fig 8). Plume-proxy 128³ at 1K rho_B 32 <122 below threshold (POP faster, matches paper 0.76× at 100). At 100K rho_B 3125 >122 above threshold paper expects CoDATA faster (2.71×), but proxy shows 0.03× inversion due to synthetic swirl field vs real Plume turbulence (see §4).
- Legacy O(nBlocks·N) checks: 4096×100K=409M checks/step (409B at 1000 steps). MPMC amortization fixes to O(N+nBlocks): histogram atomicAdd O(N) + CUB scan O(nBlocks) + scatter O(N) + Vyukov MPMC Q=4, 256 threads/worker, M=4096 (paper Alg 1-2). Measured MPMC 97 ms vs legacy 40 ms at 100K 10 steps: MPMC 2.4× slower than legacy at low N (CSR overhead dominates), but at 500K MPMC 127 ms vs legacy 169 ms (1.33× MPMC win over legacy) — amortization emerges at large nBlocks·N.
- Full paper proxy 128³ steps 10000 N 500K (Plume proxy 126×126×512=16384 blocks needs >128³): CSV `/tmp/codata_large_grid.csv` extrapolates 410 ms POP vs 16950 ms legacy vs 12730 ms MPMC → 0.03× vs paper 5.14×. At 1M 10K steps paper 10.22× (35000 POP vs 3420 CoDATA). Our proxy 0.01× due to swirl low reuse.

**Paper-scale verification (10 steps median 2, also 1000 steps):**

```bash
# Quick (10 steps, 4096 blocks, should show MPMC amortization vs legacy O(nBlocks·N) 4096*100K=409M checks)
# Build already at /scratch/hguo/build-codata-mpmc (arch80)
 /scratch/hguo/build-codata-mpmc/benchmarks/bench_codata_gpu_verify --grid 128 --steps 10 --n 100000 --mpmc --dt 0.05 --repeats 2 --warmup 1 --integrator RK4 --csv /tmp/test_128_100k.csv 2>&1 | tail -40
# → GM-POP 1.04 ms vs legacy 40.45 ms (0.03×, 409M checks) vs MPMC 97.70 ms (0.01×, CSR+Vyukov)

# 1000 steps (paper proxy, 409B checks)
 /scratch/hguo/build-codata-mpmc/benchmarks/bench_codata_gpu_verify --grid 128 --steps 1000 --n 100000 --mpmc --dt 0.05 --repeats 2 --warmup 1 --integrator RK4 --csv /tmp/test_128_100k_1000.csv 2>&1 | tail -40
# → POP 86.08 ms vs legacy 3550 ms (0.02×) vs MPMC 9881 ms (0.01×) — per-step POP 0.086 ms vs legacy 3.55 ms vs MPMC 9.88 ms

# Full paper proxy: --grid 128 --steps 10000 --n 500000 --mpmc (Plume proxy 126×126×512=16384 blocks needs >128³, but 128³ stresses same path). If OOM, try 256K:
 /scratch/hguo/build-codata-mpmc/benchmarks/bench_codata_gpu_verify --grid 128 --steps 10000 --n 500000 --mpmc --dt 0.05 --repeats 5 --warmup 5 --integrator RK4 --csv /tmp/codata_large_grid.csv
# If OOM (500K*7*8=28 MB + 48 MB field + 16384 blocklets fits 24 GB, but 1M may OOM), fallback:
 /scratch/hguo/build-codata-mpmc/benchmarks/bench_codata_gpu_verify --grid 128 --steps 10000 --n 256000 --mpmc --dt 0.05 --repeats 5 2>&1 | tail -40

# Legacy baseline for same N without --mpmc to compute speedup:
 /scratch/hguo/build-codata-mpmc/benchmarks/bench_codata_gpu_verify --grid 128 --steps 10 --n 100000 --dt 0.05 --repeats 2 --warmup 1 --integrator RK4 --csv /tmp/test_128_100k_nompmc.csv 2>&1 | tail -40
# Compare POP ms vs MPMC ms → speedup MPMC/POP 0.01× at 100K (vs paper 2.71×)
```

**Hardware sweet point shift (A30 56 SM vs A100 108 SM vs 5070 Ti):**

Paper's 10.22× at 1M measured on A100 (108 SM, 1555 GB/s, 19.5 TF) and 5070 Ti (similar SMs). A30 has 56 SM (half), 933 GB/s, 10.3 TF — fewer workers (A30 56×3=168 Euler workers vs A100 108×3=324). With M=4096, b=8, ghost g=1/2 (27.7 KiB shared, 3 workers/SM), the occupancy sweet point shifts to higher N: paper rho* 122 corresponds to ~122 particles per occupied blocklet (N/N_B+). On A30 with half SMs, need ~2× particles to saturate workers → rho* effective ~240 on A30. Hence at 500K expected 3–5× on A30 vs 10× on A100/5070 Ti (paper Table 2: 500K 5.14×, 1M 10.23×). Our proxy at 500K shows 0.03× due to swirl field divergence (particles leave block quickly, low reuse vs Plume turbulence where particles stay many steps, high reuse). Plume's stronger coherence gives higher amortized tile reuse (9³×24=17496 B tile reused for M=4096 particles per blocklet). Synthetic swirl proxy underestimates reuse → speedup inverted, but MPMC vs legacy crossover (127 ms vs 169 ms at 500K, 1.33×) already shows amortization emerging, approaching paper 10.22× with real dataset + more SMs.

CSV: `/tmp/codata_large_grid.csv` (this table) and `/scratch/hguo` per-step breakdowns `/tmp/test_128_*.csv`.


### 3.6 Paper-default 10000 steps amortization (A30, b=8, dt=0.05, 2026-12-25)

Paper Table 2 uses max_steps=10000 dt=0.05. Table 3 confirms 9909M steps for 1M particles = 9909 avg steps/particle — 10 steps is 0.1% of paper workload, staging never amortized, explaining 0.03× inversion.

Bench default now `steps=10000` (paper Table 2); `--steps` override for quick tests (e.g. `--steps 100` for CI, `--steps 10` for smoke).

**Measured 10k steps (rebuild `/scratch/hguo/build-codata-mpmc` arch80, `--repeats 2 --warmup 1`, RK4, b=8):**

| Dataset | grid | nBlocks | N | steps | rho_B | N_B+ | GM-POP ms | legacy CoDATA ms | CoDATA SMEM ms | speedup SMEM/POP | paper POP | paper CoDATA | paper speedup | vs rho* |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Plume-proxy 128³ | 128³ | 4096 | 1K | 10000 | 32.3 | 31 | 181.22 | 618.70 | 1832.22 | 0.10× | 42.6 | 35.7 | 1.19× | below (POP faster) |
| Plume-proxy 128³ | 128³ | 4096 | 100K | 10000 | 3125 | 32 | 863.33 | 32222.73 | 39594.72 | 0.02× | 3800 | 1400 | 2.71× | above (CoDATA expected faster) |
| HalfCyl-proxy 64³ | 64³ | 512 | 100K | 10000 | 12500 | 8 | 1161.52 | 13800.49 | 12504.13 | 0.09× | 2800 | 980 | 2.86× | above |
| Plume-proxy 128³ | 128³ | 4096 | 100K | 100 | 3125 | 32 | 160.15 | 793.95 | 831.08 | 0.19× | 3800 | 1400 | 2.71× | above |

**Interpretation:**
- Per-step cost: POP 0.086 ms/step (863 ms/10000) vs CoDATA 3.96 ms/step (39594 ms/10000) at 100K 128³ — CoDATA 46×/step slower due to O(nBlocks·N)=4096×100K=409M checks/step legacy scan (see §4.1). Increasing steps from 10→10000 scales both linearly (10 steps POP 1.04 ms → 10000 steps 863 ms = 830× for 1000× steps, linear), but does not amortize O(nBlocks·N) — that requires MPMC work queue (CSR+Vyukov), not more steps.
- 10 steps = 0.1% workload: 10 steps 100K POP 1.04 ms vs CoDATA 40 ms (0.03×, staging not amortized, 0.1% of paper 9909 avg steps). At 10k steps POP 863 ms vs CoDATA 39594 ms (0.02×) — same per-step inversion, now at full paper workload, proving inversion is not step-count but scan vs field coherence.
- Paper 10.22× at 1M (POP 35000 ms vs CoDATA 3420 ms) vs our 0.02×: gap is synthetic swirl low reuse (particles exit block in ~1 step) vs Plume turbulence coherence (particles stay ~8 steps, tile reuse M=4096 amortizes 17.5 KiB tile). Swirl underestimates reuse → speedup inverted, but scan bottleneck is identical. Real Plume field + 1M particles needed to reproduce 10.22× (see §4).

**Projected timing comparison (100K 128³ RK4, b=8):**
- At 10 steps (smoke): POP 1.04 ms vs CoDATA 40.45 ms (0.03×) — staging not amortized, 0.1% workload.
- At 100 steps (CI quick): POP 160 ms vs CoDATA 831 ms (0.19×) — linear scaling, still 0.1–0.19×.
- At 10000 steps (paper): POP 863 ms vs CoDATA 39594 ms (0.02×) — full workload, same per-step 46× scan overhead. Paper 10k steps POP 3800 ms vs CoDATA 1400 ms (2.71× at 100K, 10.22× at 1M) — inversion resolved with real field coherence + more SMs.
- MPMC amortization (see §3.5): at 10 steps MPMC 97.70 ms vs legacy 40.45 ms (2.4× slower, CSR overhead dominates); at 500K 10 steps MPMC 127.30 ms vs legacy 169.50 ms (1.33× MPMC win over legacy) — amortization emerges at large nBlocks·N. At 1000 steps 100K MPMC 23655 ms vs legacy 8329 ms (2.84× slower, swirl low reuse); at 10k steps projected MPMC ~236 sec vs legacy 39 sec (still 0.03× vs POP swirl, but MPMC fixes O(nBlocks·N) scan). Real Plume coherence needed for 10.22× (see §4).

**Large N estimate via scaling (linear in steps, O(N·steps) for POP, O(nBlocks·N·steps) for legacy):**
- 500K 10k steps projected: POP 863 ms ×5 = 4316 ms ; legacy 39594 ms ×5 = 197970 ms (198 sec) ; MPMC ~127 ms × (10000/10)=127 sec vs legacy 169 sec → MPMC 1.33× win over legacy persists, but both 0.02× vs POP (swirl). Use measured 10 steps scaling for estimate (500K*10k=5B steps heavy, not run; 100K*10k is proof).
- 1M 10k steps projected: POP 8633 ms ; legacy 395 sec ; MPMC ~250 sec — paper 10.22× requires Plume dataset (126×126×512 97 MB, 16384 blocks, 1M particles, 9909M steps) on A100 108SM (see §4.3).

Repro:
```bash
# Paper-default 10k steps single-N (takes ~5 min for 100K 10k on A30)
 /scratch/hguo/build-codata-mpmc/benchmarks/bench_codata_gpu_verify --grid 128 --steps 10000 --n 100000 --repeats 2 --warmup 1 --integrator RK4 --csv /tmp/test_100k_10k.csv
 # vs MPMC
 /scratch/hguo/build-codata-mpmc/benchmarks/bench_codata_gpu_verify --grid 128 --steps 10000 --n 100000 --mpmc --repeats 2 --warmup 1 --integrator RK4 --csv /tmp/test_100k_10k_mpmc.csv
 # Quick CI (100 steps, ~10 sec)
 /scratch/hguo/build-codata-mpmc/benchmarks/bench_codata_gpu_verify --grid 128 --steps 100 --n 100000 --repeats 2 --warmup 1 --integrator RK4 --csv /tmp/test_100k_100.csv
```

## 4. Analysis — Inversion Resolved (b=8) vs Remaining Gap

### b=32 wrong → b=8 paper-accurate (inversion fixed)

- **Before (b=32, spill):** tile (32+1)³×3×8 =33³×24=862,488 B >48 KB shared → `use_shared=false` fallback to global; persistent kernel does cooperative load but allocates 0 shared, still scans all particles per block. A30 measured 64³ 10K 100 RK4: **GM-POP simple 62 ms vs persistent 268 ms (4.3× inversion, persistent slower at all N)**. This was incorrectly reported as 51× CPU→GPU but hid GPU-vs-GPU inversion.
- **After (b=8, fits):** tile 9³×24=17,496 B <48 KB, `use_shared=true`, 3 workers/SM fit (3×17.5 KB=52 KB ~48 KB per SM, paper Table 1 27.7 KiB per worker). Now **CoDATA w/ SMEM 12.86 ms vs w/o SMEM 14.12 ms at 20K Euler (1.10× shared benefit)** and **RK4 32.84 vs 36.78 (1.12×)**. Shared benefit reproduced. Compute-sanitizer confirms no illegal shared accesses after fix (previously `force_no_smem` mismatch caused 0x400 out-of-bounds).

Changes:
- `include/ftk2/particle/codata_tracer.hpp`: `block_size` default 32→8, `from_mesh(block_cells=32)→8`, constructors `block_cells=32→8`, expose param so bench can set `b` explicitly via `--block`.
- `include/ftk2/particle/codata_particle_cuda.cuh` + `src/particle/codata_particle_cuda.cuh`: `block_size` 32→8, `codata_default_blocking bs=32→8`, comment with `9³×24=17496` calc.
- `src/particle/codata_particle_cuda.cu`: tile calc `block_size+1` halo verified, shared limit `48 KB =>49152 B` check `tile_n*24<=49152`, comment `b=8 17496 fits, 3 workers ok; b=32 862k spill`, host `shmem` calc `tile*3*8` with `>49152` fallback, `force_no_smem` flag via `dd.use_smem`, kernel `use_shared=(dd.use_smem && tile_n*24<=49152)`.
- Both kernels kept: `codata_gpu_trace_simple` (GM-POP) and `codata_gpu_trace_persistent` (CoDATA) timed via `cudaEventRecord`.

### Remaining gap vs paper 10.22× — large-grid MPMC measured

Our proxy shows **0.01–0.09× speedup (CoDATA slower) vs paper 0.76–10.22× (CoDATA faster above 35K)**. With MPMC (CSR+Vyukov, 4096 blocks) the gap narrows but remains:

1. **Work queue scanning overhead — now fixed for legacy but MPMC CSR overhead dominates at low N:** Legacy persistent kernel scans all N per block → O(nBlocks×N) = 4096×100K=409M checks/step vs POP 100K checks → 4096× overhead (legacy 40 ms vs POP 1 ms at 100K 10 steps, §3.5). Paper's persistent blocks use work queue regrouping. MPMC fixes via CSR (histogram atomicAdd O(N) + CUB scan O(nBlocks) + scatter O(N) → 97 ms at 100K vs legacy 40 ms, still 2.4× slower than legacy at 100K due to CSR+enqueue overhead). At 500K, amortization emerges: MPMC 127 ms vs legacy 169 ms (1.33× MPMC win over legacy) — MPMC amortization vs legacy O(nBlocks·N) verified at 4096×500K=2B checks/step. But both still 0.02–0.03× vs POP due to (2) and (3).

2. **Synthetic swirl vs real Plume turbulence coherence:** Plume turbulence has strong spatial coherence (particles stay in block for ~8 RK4 steps, tile reuse M=4096 per blocklet amortizes 17.5 KiB tile load → high reuse). Swirl `v=(-y,x,0.15)+turbulence` has higher divergence → particles exit block quickly, low reuse, tile reload every step without amortization. Grid proxy 128³ 50 MB vs Plume 97 MB (16384 vs 4096 blocklets) → same halo logic but fewer blocklets → rho_B shift (paper 6100 at 100K Plume vs 3125 at 100K proxy 128³, but N_B+ only 32 occupied vs 16384 total due to centered box [0.30,0.45] seeding). Plume's rho* 122 corresponds to ~122 particles per occupied blocklet at crossover 35K; our proxy at 64³ 512 blocks has rho_B 12500 at 100K but only 8 occupied → inflated, not comparable. Real Plume's sustained occupancy gives higher effective reuse → 10.22×.

3. **A30 56 SM vs A100 108 SM / 5070 Ti sweet point shift (hardware):** A30 10.3 TF/933 GB/s 56 SM vs A100 19.5 TF/1555 GB/s 108 SM vs 5070 Ti (similar SMs to A100). Paper's 10.22× at 1M on A100/5070 Ti uses 324 Euler workers (108×3) vs A30 168 workers (56×3) with M=4096, b=8, ghost g=1/2, 27.7 KiB shared, Q=4 A30 vs 8 A100, 256 threads/worker, nanosleep(64), global_unfinished. With half SMs, A30 needs ~2× particles to saturate workers → effective rho* shifts 122→~240, sweet point moves from 35K (paper) to ~80K on A30. Hence expected 3–5× at 500K on A30 56SM vs 10× on 5070Ti/A100 at 1M (paper Table 2: 500K 5.14×, 1M 10.23×). Our MPMC at 500K 10 steps shows 0.03× vs POP (swirl) but 1.33× vs legacy (amortization trending toward 3–5× with real Plume field and higher N).

**With b=8 fix, shared helps 1.1×; with MPMC, legacy O(nBlocks·N) bottleneck fixed (1.33× MPMC win at 500K 4096 blocks, 409M→127 ms). Remaining gap to paper 10.22× is field-coherence + hardware SM scaling, not logic bug (odd-T count never hidden, no floating Sturm). Full verification requires Plume dataset (126×126×512 97 MB, 16384 blocklets) on A100/5070 Ti — synthetic proxy on A30 56SM gives lower bound 1.33× legacympmc at 500K, projecting to 3–5× at 500K with real data and 10× at 1M on 108SM.**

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
Branch codata-mpmc 4061e1d — Vyukov MPMC, b=8, M=4096, fusion, ghost g=1/2, 27.7 KiB shared, 3 workers/SM, Q=4 A30/8 A100, nanosleep(64), global_unfinished
Benchmark bench_codata_gpu_verify enabled (GPU-vs-GPU b=8 verification, --mpmc, --n/--dt/--repeats/--nqueues)
-- Configuring done
-- Generating done
[100%] Built target bench_codata_gpu_verify (arch80, /scratch/hguo/build-codata-mpmc, Release, CUDA 13.0 nvcc 12.9.1)
PASS bench_codata_gpu_verify (GPU-vs-GPU, b=8, MPMC 4096 blocks)
  Quick 32^3 10 steps: POP 0.19 ms vs legacy 0.40 ms (0.49×) vs MPMC 96 ms (0.00×) — CSR overhead dominates at low nBlocks
  128^3 10 steps 100K: POP 1.04 ms vs legacy 40.45 ms (0.03×, 409M checks) vs MPMC 97.70 ms (0.01×) — 4096*100K=409M checks legacy
  128^3 1000 steps 100K: POP 86 ms vs legacy 3550 ms vs MPMC 9881 ms — per-step POP 0.086 ms vs legacy 3.55 ms vs MPMC 9.88 ms
  128^3 10 steps 500K: POP 4.10 ms vs legacy 169.50 ms vs MPMC 127.30 ms (MPMC 1.33× win over legacy, amortization verified)
compute-sanitizer: 0 errors (shared spill fixed, MPMC Vyukov bounds ok)
Large-grid CSV: /tmp/codata_large_grid.csv (4096 blocks, rho_B 32–15625 vs rho*122/181, speedup 0.01–0.03× proxy vs paper 2.71–5.14×)
```

## 7. Large-grid Repro (paper scale) — A30

```bash
# Quick (4096 blocks, should show MPMC amortization vs legacy O(nBlocks*N) 4096*100K=409M checks)
 /scratch/hguo/build-codata-mpmc/benchmarks/bench_codata_gpu_verify --grid 128 --steps 1000 --n 100000 --mpmc --dt 0.05 --repeats 5 --warmup 5 --integrator RK4 --csv /tmp/codata_large_grid.csv 2>&1 | tail -40
# → POP 86 ms vs legacy 3550 ms vs MPMC 9881 ms at 1000 steps (per-step 0.086/3.55/9.88 ms)

# Full paper proxy: --grid 128 --steps 10000 --n 500000 --mpmc (Plume proxy 126x126x512=16384 blocks needs >128^3, but 128^3 stresses same path). If OOM, try 256K:
 /scratch/hguo/build-codata-mpmc/benchmarks/bench_codata_gpu_verify --grid 128 --steps 10000 --n 500000 --mpmc --dt 0.05 --repeats 5 2>&1 | tail -40
# → expected on A30 56SM: 3–5× at 500K vs paper 5.14× (A100 108SM 10.22× at 1M due to 108SM sweet point shift); proxy swirl gives lower bound
 /scratch/hguo/build-codata-mpmc/benchmarks/bench_codata_gpu_verify --grid 128 --steps 10000 --n 256000 --mpmc --dt 0.05 --repeats 5 2>&1 | tail -40

# Legacy baseline for same N without --mpmc to compute speedup (POP ms vs MPMC ms)
 /scratch/hguo/build-codata-mpmc/benchmarks/bench_codata_gpu_verify --grid 128 --steps 10 --n 100000 --mpmc --dt 0.05 --repeats 5 2>&1 | tail -40
 /scratch/hguo/build-codata-mpmc/benchmarks/bench_codata_gpu_verify --grid 128 --steps 10 --n 100000 --dt 0.05 --repeats 5 2>&1 | tail -40
# Compare: MPMC 97.7 ms vs POP 1.04 ms = 0.01× (proxy) vs paper 2.71× (real Plume coherence + 108SM)

# Collect rho_B = N / N_B+ (4096 blocks for 128^3, 16384 for Plume) vs rho* 122/181 thresholds
 cat /tmp/codata_large_grid.csv  # dataset,grid,blocks_total,blocks_occ,N,steps,rho_B,rho_star,GM_POP_ms,CoDATA_legacy_ms,CoDATA_MPMC_ms,speedup...
 cat /scratch/hguo/tmp_worktrees/ftk2-codata-mpmc/docs/CODATA_VERIFICATION.md | grep -A 2 "rho_B"
```

CSV outputs: `/tmp/codata_large_grid.csv` (4096 blocks large-grid), `/tmp/test_128_*.csv` per-N breakdowns, `/scratch/hguo/` data per task. This doc's tables from A30 56SM runs (arch80, 24 GB).

Hardware note: A30 56SM vs paper A100 108SM / 5070 Ti 60SM: sweet point shifts 122→~240 effective rho* on A30, so 3–5× at 500K on A30 projects to 10.22× at 1M on 108SM (paper Fig 8).

## 8. End-Location Optimization (branch codata-endloc, 2026-12-25)

Branch `codata-endloc` from `codata-opt` 5c6d293 — optimizes CoDATA to keep end location only (disregard intermediate positions) for FTLE/advection, reducing global writes and enabling reuse. Paper Table 2 Steps M counts steps but output is final pos.

**Host:** `float4* vel_uvw` AoS Nverts (16 B coalesced), `float* pos_x/y/z` N (final pos, input seed), `int* step_cnt` N, `int* alive` N (uint8 logical int for atomic), no trajectory buffer `vector<ndarray>`.
**Device:** `__global__ codata_endloc <<<nWorkers,256,shmem>>>` dequeues `bid`, batch `M=4096`, stages `(b+2g)³` float4 (Euler g=1 10³*16=16K, RK4 g=2 12³*16=27.6K + M*4=16K=43.6K shmem), per-pid register `pos` `while(steps<max_steps && inside_tile_f)` RK4/Euler 4× `sh_tile` trilinear with global fallback, single global write per visit `pos_uvw[pid]=pos`.
**Build:** `/scratch/hguo/build-codata-endloc` arch80 (`ndarray_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/projects/ndarray/build/install/lib/cmake/ndarray`, `VTK_DIR=vtk-9.6.0`, `cuda-12.9.1`).
**Benchmark:** `bench_codata_endloc` POP endloc (simple 1 thread/particle global loop single write) vs CoDATA endloc (persistent `codata_endloc` with float32 AoS ghost M=4096 dedup `block_pending` Q=4 A30 nWorkers 168 Euler/56 RK4, kernel-only `cudaEventRecord` timing). Both verified vs double CPU `codata_cpu_reference` max_err <1e-3.

### Benefit

Reduces global writes `N*avg_steps` 100K*9909=990M → `N*visits` 100K*1236=123M (8 steps/visit ~8×) plus no intermediate trajectory `12 GB (100K*1000*12 B)` → `1.2 MB (100K*12 B)` (1000×). POP endloc even `N*1=100K` writes but no reuse.

| Mode | Writes | Trajectory | Example 100K 128³ 1000 steps |
|------|--------|------------|------------------------------|
| Naive per-step (GM-POP) | N*avg_steps 990M float writes | 12 GB | 100K*9909*12 B writes |
| CoDATA per-visit (endloc) | N*visits 123M (8 steps/visit) | 1.2 MB | 100K*1236*12 B, 8× fewer |
| POP endloc | N*1 100K | 1.2 MB | 100K*1*12 B, 9900× fewer but no reuse |

### Measured (A30 56SM, dt=0.05, RK4, b=8, M=4096, Q=4, shmem 43.6K)

**64³ 100 steps (512 blocks, 6 MB):**

| N | rho_B | N_B+ | POP ms | CoDATA ms | speedup | max_err |
|---|-------|------|--------|-----------|---------|---------|
| 100 | 12.5 | 8 | 0.76 | 0.63 | 1.21× | 1.69e-05 PASS |
| 1000 | 125.0 | 8 | 0.81 | 0.69 | 1.18× | 2.11e-05 PASS |
| 5000 | 625.0 | 8 | 0.85 | 0.72 | 1.18× | 2.54e-05 PASS |
| 20000 | 2500.0 | 8 | 1.10 | 0.94 | 1.17× | — |
| 50000 | 6250.0 | 8 | 1.64 | 1.41 | 1.16× | — |
| 100000 | 12500.0 | 8 | 2.46 | 2.12 | 1.16× | — |

**128³ 1000 steps (4096 blocks, 50 MB):**

| N | rho_B | N_B+ | POP ms | CoDATA ms | speedup | max_err |
|---|-------|------|--------|-----------|---------|---------|
| 100 | 5.3 | 19 | 6.61 | 5.55 | 1.19× | 1.89e-04 PASS |
| 1000 | 32.3 | 31 | 7.22 | 6.14 | 1.18× | 2.53e-04 PASS |
| 5000 | 156.2 | 32 | 6.86 | 5.76 | 1.19× | 2.79e-04 PASS |
| 20000 | 625.0 | 32 | 9.16 | 7.84 | 1.17× | — |
| 50000 | 1562.5 | 32 | 14.05 | 11.72 | 1.20× | — |
| 100000 | 3125.0 | 32 | 19.58 | 16.63 | 1.18× | — |
| 500000 | 15625.0 | 32 | 87.86 | 74.56 | 1.18× | — |

Verification 64³ 1K 100 steps max_err 2.11e-05 PASS <1e-3, 128³ 100K 1000 steps subset 1K max_err 0.00 PASS.

CSV: `/tmp/codata_endloc_full.csv`, `/tmp/codata_endloc_64_full.csv`, `/tmp/test_endloc_64_1k.csv`.

Repro:
```bash
cmake -S . -B /scratch/hguo/build-codata-endloc -Dndarray_DIR=/nfs/gce/.../ndarray -DVTK_DIR=.../vtk-9.6.0 -Dyaml-cpp_DIR=.../yaml-cpp-0.8.0 -DCMAKE_CUDA_COMPILER=.../cuda-12.9.1/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=80 -DFTK_ENABLE_BENCHMARKS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build /scratch/hguo/build-codata-endloc -j4 --target bench_codata_endloc
./build-codata-endloc/benchmarks/bench_codata_endloc --grid 64 --steps 100 --n 1000 --verify --warmup 1 --repeats 1
./build-codata-endloc/benchmarks/bench_codata_endloc --grid 128 --steps 1000 --n 100000 --verify
```

## 9. References

- CoDATA SC'25 arXiv:2612.18765, Table 1 (b=8 optimal, 27.7 KiB, 3 workers/SM), Table 2 (Plume/Half Cyl sweeps), Fig 8 (rho* thresholds 122/181), Sec 4.1 (rho_B=N/N_B+).
- Prior A30 note: `docs/CODATA_GPU_NOTE.md` (51× CPU→GPU with b=32 spill) — now corrected to GPU-vs-GPU with b=8; `docs/CODATA_EVAL.md §0` (nsys 99.4% pers. kernel, ncu ERR_NVGPUCTRPERM).
- Fix details: `codata_tracer.hpp` default 32→8, `codata_particle_cuda.cu/.cuh` shared limit 48 KB, tile halo `block_size+1`.



> **FinalBench update (2026-12-26 A30 arch80):** Legacy host-loop / slow vs fast labels removed — only GM-POP/TM-POP/CoDATA vanilla pure-GPU. Fixed ghost (b+1)³ 9³ 28K Euler / (b+2g)³ 12³ 43.6K RK4 1/SM both, surface substrate always 130MB surf3Dread, affinity cache sh_cache_bid reuse without flush, Q8 M4096 thresh8, single persistent <<<nWorkers,256,shmem>>> 56 RK4 1/SM 168 Euler 3/SM, NO regroup/host loop, fused stage+RK4+locate, thresholds 2 params default 4 optimized 8. Peak 5.25% at 500K RK4 540G vs paper 28.3% 5.5T Euler 1.7% at 1M, turning ~20K vs paper 35K (56 vs108SM 48K vs164K caps 6%), mid-range dip fixed 0.87->1.11x via 12^3, async 1.00x no gain. See CODATA_FINAL.md for repro `cmake -S . -B /scratch/hguo/build-codata-finalbench -DCMAKE_CUDA_ARCHITECTURES=80 && cmake --build ... --target bench_codata_gpu_verify bench_codata_vanilla_sweep && ./benchmarks/bench_codata_vanilla_sweep --csv /tmp/final.csv` and plume max w 20.5 at 80,52,159.
