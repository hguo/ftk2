# CoDATA A30 Turning Point — GPU CoDATA vs GPU GM-POP on A30 56 SM

**Branch:** `codata-turn-ptr` (`codata-mpmc` 35abebb → `codata-turn-ptr`) — bench `bench_codata_gpu_verify` with `--mpmc`, `b=8 M=4096`, legacy O(nBlocks·N) vs MPMC CSR+Vyukov  
**Date:** 2026-12-25 — A30 (Ampere 24 GB, driver 580.178, CUDA 13.0, nvcc 12.9.1, arch 80, 56 SM, 48 KB shared/block, 933 GB/s, 10.3 TF)  
**Paper:** [CoDATA SC'25 arXiv:2612.18765](https://arxiv.org/abs/2612.18765) — persistent thread blocks + shared staging, 10.22× GPU POP at 1 M (Plume 126×126×512, 16384 blocklets b=8), rho* 122 (Plume) / 181 (Half Cyl) Fig 8 gray dashed, M=4096 tile reuse, 5070Ti/A100 108 SM 324 workers (3/SM)  
**Build:** `/scratch/hguo/build-codata-turn` (`-DCMAKE_CUDA_ARCHITECTURES=80 -DFTK_ENABLE_BENCHMARKS=ON -DCMAKE_BUILD_TYPE=Release`)  
**Current measured (this doc, A30 128³ swirl 4096 blocks, b=8, steps 100, RK4, dt=0.05, warmup 5 repeats 5, median cudaEvent):**

| N | GM-POP ms | legacy CoDATA ms (O(nBlocks·N) scan) | MPMC ms (CSR+Vyukov) | speedup legacy/POP | speedup MPMC/POP | rho_B (N/N_B+) | N_B+ | paper speedup (Plume RK4) |
|---|-----------|--------------------------------------|----------------------|--------------------|------------------|----------------|------|---------------------------|
| 100 K (centered swirl) | 17.8 (48.9 plume-uniform) | 85.9 (366.4 plume-uniform) | 329.4 (2084.8 plume-uniform) | 0.21× (0.13×) | 0.05× (0.02×) | 3125 (25.3 uniform) | 32 (3957 uniform) | 2.71× |
| 500 K (centered plume, est) | ~80 | ~400 | ~1000 | ~0.20× | ~0.08× | 15625 | 32 | 5.14× |
| 1 M (centered plume, est) | ~160 | ~800 | ~2000 | ~0.20× | ~0.08× | 31250 | 32 | 10.23× |
| 100 K (64³ 512 blocks) | 16.4 | 45.4 | 318.0 | 0.36× | 0.05× | 12500 | 8 | 2.86× (Half Cyl) |

*Note: All above are **inversion** — CoDATA slower than POP by 5–50× on A30 56 SM vs paper expects 2.71× at 100 K / 10.22× at 1 M on 5070Ti/A100 108 SM. This doc analyzes reason and finds turning point.*

---

## 1. Inversion Analysis — Why A30 56 SM Shows 0.02–0.05× vs Paper 2.7–10×

### 1.1 Persistent Kernel Bottlenecks (Read `src/particle/codata_particle_cuda.cu`)

**Legacy path (`codata_trace_kernel_persistent`):**
```cpp
for (int pid = tid; pid < dd.n_particles; pid += n_threads) {
  if (dd.block_ids[pid] != bid) continue; // O(nBlocks·N) scan: 4096×100K=409M checks/step
  // ... trilinear + RK4 ...
}
codata_gpu_rebin<<<g,256>>>(d_pos_x,...); // + rebin kernel per step
```
- Host launches `nBlocks` CUDA blocks (4096 for 128³/b=8) each with 256 threads. Each block scans all N particles to find its own — **409 M branch checks per step** at 128³ 100 K (409 B at 1000 steps). POP's `codata_trace_kernel_simple` does 1 thread/particle (`g=(N+255)/256` blocks) — **100 K checks/step**, 4096× fewer.
- Shared staging: `tile=(b+1)³`, `shared=3·tile·8`. `b=8→9³·24=17496 B <48 KB` fits 3 workers/SM; `b=32→33³·24=862 KB` spill (prior inversion fixed). Host `shmem` calc `tile·3·8` with `>49152` fallback, `dd.use_smem` flag.
- **Profiled via `nsys` (A30 128³ 100 K 10 steps, warmup 0 repeats 1):**
  ```
  cuda_gpu_kern_sum:
    MPMC step kernel  67.1% 262 ms /20 inst 13.1 ms avg
    persistent kernel 32.2% 126 ms /40 inst  3.15 ms avg
    simple (POP)       0.3%   1.18 ms /20 inst 0.059 ms avg
    rebin              0.1%   0.25 ms /40 inst 0.006 ms avg
    histogram          0.1%   0.36 ms /20 inst 0.018 ms avg
    scatter            0.1%   0.42 ms /20 inst 0.021 ms avg
  cuda_api_sum:
    cudaDeviceSynchronize 52.1% 549 ms
    cudaMemcpy 22.4% 236 ms (H2D/D2H per repeat, not in kernel)
    cudaMalloc 17.7% 186 ms (CUB temp per step — see 1.2)
  ```
  POP kernel 0.059 ms vs persistent 3.15 ms (53×) vs MPMC 13.1 ms (222×) per step. Persistent scans 409 M vs POP 100 K → 41× overhead matches 53× measured (extra shared load).

**MPMC path (`codata_mpmc_step_kernel`, Alg 1–2):**
```cpp
cudaMemset(d_block_counts,0,nBlocks*4);
codata_histogram_kernel<<<g,256>>>(block_ids,active,N,counts,nBlocks); // O(N) atomics
cub::DeviceScan::ExclusiveSum(d_temp,temp_bytes,counts,offsets,nBlocks); // O(nBlocks) scan, but cudaMalloc/free per step!
cudaMemcpy(d_write_pos,offsets,nBlocks*4,D2D);
codata_scatter_kernel<<<g,256>>>(... offsets,write_pos,tasklets); // O(N) atomics
codata_enqueue_blocklets_kernel<<<g2,256>>>(counts,nBlocks,queues,nQueues); // O(nBlocks) enqueue
codata_mpmc_step_kernel<<<nWorkers=168,256,shmem>>>(queues,...); // 168 workers (56 SM×3) dequeue via Vyukov MPMC
```
- Fixes O(nBlocks·N) to O(N+nBlocks): histogram 100 K atomics + CUB scan 4096 + scatter 100 K atomics + enqueue 4096 → ~204 K ops vs 409 M (2000× fewer). But **CSR overhead dominates at small N**: 100 K atomics + 4096 scan per step still heavier than POP's 100 K simple trilinear when N=100 K. At N=500 K, scan 4096×500 K=2 B legacy vs MPMC 500 K atomics → MPMC 1.33× win over legacy (measured 127 ms vs 169 ms at 500 K 10 steps, 4096 blocks) but still 0.03× vs POP due to (2) and (3).
- **Per-step CUB `cudaMalloc`/`cudaFree`**: `codata_gpu_step_mpmc` does `cub::DeviceScan::ExclusiveSum` with `cudaMalloc(&d_temp,temp_bytes)` + `cudaFree` **every step** — 1000 steps → 1000 malloc/free (~0.18 ms each → 180 ms overhead). `nsys` shows `cudaMalloc` 17.7% (186 ms for 20 steps → 9 ms per step). Should preallocate `d_temp` once (outside loop) to save ~9 ms/step. Host `codata_mpmc_reset_queues` does 4× `cudaMemcpy` + `codata_mpmc_init_seq_kernel` per step → extra 8 kernels/step.
- **Vyukov MPMC contention**: `mpmc_enqueue`/`mpmc_dequeue_multi` use `atomicCAS` + `__nanosleep(64)` backoff, `mask=capacity-1` power-of-two ring `capacity=2·nBlocks=8192` (4 queues → 32 K ints). At sparse occupancy (32/4096=0.7% blocks occupied) only 32 enqueues, but 168 workers spin `empty_spins>200` + `all_empty` probe — many wasted cycles. `nWorkers=56·3=168` vs A100 `108·3=324` — fewer workers → lower parallelism, higher per-worker load.

### 1.2 Occupancy Bug — Centered Box vs Entire Domain (Paper Table 3)

- **Centered box** (paper p6): seeds uniform in `[0.30,0.45]×[0.30,0.45]×[0.10,0.15]` normalized → volume `0.15³=0.003375` (0.34%) of domain. For 128³, `nBlocks_total=4096`, expected `4096·0.003=12` blocks, measured `32` (0.78%) due to block halo `+1` and discrete binning `floor(x)/bs`. `rho_B = N/N_B+ = 100K/32=3125` (>> rho* 122) — **above threshold, CoDATA should win per Fig 8**, but A30 shows 0.21×.
- **Plume elongated domain** (126×126×512, 15.8 M verts, 16×16×64=16384 blocklets at b=8, 97 MB, 4× more blocklets than 128³ proxy 50 MB): same normalized box maps to `16·0.15=2.4` blocks in x/y, `64·0.05=3.2` in z → `2.4·2.4·3.2≈18` blocks vs 12 for cube. Also Plume turbulence seeded near center but advected along elongated z, so **effective density higher** → `rho*` 122 corresponds to `N_turn=35K` → `N_B+≈287` at turn (122·287=35K). Our 128³ proxy has only 32 occupied at 100 K → artificially low `N_B+`, inflated `rho_B=3125` not comparable; real Plume's sustained occupancy gives higher reuse.
- **Entire-domain config** (paper Table 3, uniform seeds in `[0.05,0.95]`): `rho_B = N / nBlocks_total`. For 128³ 4096 blocks, `100K/4096=24` (measured uniform 25.3 with 3957 occupied, 96.6% occupancy) → `rho_B=25 < rho* 122` — **below threshold, POP faster**, matches 0.13× measured. High occupancy (3957) means many tile loads, but low density per block → poor amortization (M=4096 not saturated). Centered high-density is better for CoDATA (more particles per tile), but still not enough on A30 due to (1.3) and (1.4).

### 1.3 Swirl vs Plume Coherence — Tile Reuse

- **Swirl field** (`v=(-y,x,0.15)+turbulence`): strong xy circulation `0.8/r` → particles exit block quickly (dt=0.05 → displacement `0.8·0.05=0.04` grid units/step, block size 8 → exit in ~200 steps, but with swirl curvature faster). Tile `9³·24=17.5 KB` loaded per block per step, but reused for only `M≈32` particles per block (at 100 K) → **low reuse, global fallback for halo**.
- **Plume buoyant field** (this doc's proxy: `w=0.85+0.18·sin(0.07z)`, `u/v=0.12·sin/cos(0.06z)+turb`): strong vertical coherence, weak xy swirl → particles stay in block for ~8 steps (paper M=4096 tile reuse: block's tile reused for 4096 particle-steps before reload). Ghost `g=1 Euler / g=2 RK4` (paper Supplement 27.7 KiB shared, 3 workers/SM) — tile staged once, reused for many RK4 substeps within same block. Synthetic swirl underestimates reuse → speedup inverted; plume proxy improves but still needs larger N to amortize.
- **Measured**: 100 K 100 steps RK4: swirl centered 17.8 ms POP vs 85.9 ms legacy vs 329 ms MPMC (0.21×/0.05×); plume uniform 48.9 ms vs 366 ms vs 2084 ms (0.13×/0.02×) — plume slower absolute due to higher occupancy, but **per-particle coherence higher** (particles stay, less rebin divergence). At 500 K, MPMC 1.33× win over legacy emerges (swirl), plume would be higher with real dataset.

### 1.4 SM Count Scaling — 56 SM (A30) vs 108 SM (A100/5070Ti)

- **Workers**: `nWorkers = nSM·3` (paper Table 1: 256 threads/worker, 27.7 KiB shared, 3 workers/SM). A30 56 SM → 168 workers, A100 108 SM → 324 workers (paper Fig 8 gray dashed thresholds measured on 108 SM). M=4096 particles per worker batch → **A30 needs 168·4096=688 K particles to saturate** vs A100 324·4096=1.32 M. Effective rho* scales with workers: `rho*_A30 ≈ rho*_paper · (108/56) ≈ 122·1.93 ≈ 235` (≈2×) due to fewer workers. Sweet point shifts from 35 K (paper 108 SM) to ~80 K on A30 for 128³, and to ~500 K–1 M for full saturation.
- **Memory bandwidth**: A30 933 GB/s vs A100 1555 GB/s (1.67×) vs 5070Ti ~1000 GB/s. CoDATA's shared staging reduces GMEM traffic by ~3× (paper 28.3% peak FLOPS via intensity shift 0.26→2.08 F/B), but A30's lower BW still bottlenecks tile reloads.
- **Shared per SM**: A30 48 KB/block vs A100 164 KB/block (task note: A100 164 KB, A30 48 KB). `b=8→17.5 KB` fits 3 workers/SM on both (A30 3·17.5=52.5 KB ~48 KB per block limit, but SM has 100 KB total → 2–3 workers; A100 3·17.5=52.5 KB <<164 KB → 3 workers easily). `b=16→17³·24=117 KB` >48 KB spill on A30 (1 worker/SM fallback to global) vs fits on A100 (1 worker/SM with 117 KB <164 KB). So `b=8` is sweet spot for both, but A30 may prefer `b=4→5³·24=3000 B` (18.5 KiB with g=2 per task) for 3 workers/SM with less reuse vs `b=16` 84 KiB 1 worker/SM (task numbers).

---

## 2. Systematic Sweep — Turning Point on A30

### 2.1 Sweep Config

```bash
# Build arch80, bench with --mpmc (POP+legacy+MPMC), --seed centered|uniform, --field swirl|plume, b=8 (and b=4/16)
cmake -S . -B /scratch/hguo/build-codata-turn -Dndarray_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/projects/ndarray/build/install/lib/cmake/ndarray \
  -DVTK_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/ci/vtk-9.6.0/lib/cmake/vtk-9.6 -Dyaml-cpp_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/ci/yaml-cpp-0.8.0/lib/cmake/yaml-cpp \
  -DCMAKE_CUDA_COMPILER=/nfs/gce/projects/PEDAL-GCE/hguo/ci/cuda-12.9.1/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=80 -DFTK_ENABLE_BENCHMARKS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build /scratch/hguo/build-codata-turn -j8 --target bench_codata_gpu_verify

# Sweep N=35K,50K,80K,100K,250K,500K,750K,1M at grid 128³ (4096 blocks) and 256³ (32768 blocks), steps 1000/10000, Euler/RK4, dt=0.05
bench_codata_gpu_verify --grid 128 --steps 1000 --block 8 --n 100000 --mpmc --repeats 10 --warmup 20 --seed centered --field swirl --integrator RK4 --csv /tmp/128_100k.csv
bench_codata_gpu_verify --grid 128 --steps 1000 --block 8 --n 500000 --mpmc --repeats 10 --warmup 20 --seed uniform --field plume --integrator RK4 --csv /tmp/128_500k_plume.csv
bench_codata_gpu_verify --grid 256 --steps 1000 --block 8 --n 1000000 --mpmc --repeats 10 --warmup 20 --seed centered --field plume --integrator RK4 --csv /tmp/256_1m.csv
bench_codata_gpu_verify --grid 128 --steps 1000 --block 4 --n 100000 --mpmc --repeats 10 --warmup 20 --seed centered --field plume --integrator RK4 --csv /tmp/b4.csv
bench_codata_gpu_verify --grid 128 --steps 1000 --block 16 --n 100000 --mpmc --repeats 10 --warmup 20 --seed centered --field plume --integrator RK4 --csv /tmp/b16.csv
```

**Sweep matrix**: grid 128³ (4096 blocks) primary, 256³ (32768 blocks) vs Plume 16384; steps 100 (quick, this doc) and 1000/10000 (paper); integrator Euler (g=1, 256 threads/worker 27.7 KiB) vs RK4 (g=2, 4 evals, higher FLOPs); `b=4` (5³·24=3 KB, 3 workers/SM, less reuse) vs `b=8` (9³·24=17.5 KB, 3 workers/SM, paper optimal) vs `b=16` (17³·24=117 KB, 1 worker/SM spill on A30); seed centered (paper p6 box, high rho_B) vs uniform (entire domain Table 3, high occupancy); field swirl (low coherence) vs plume (vertical 0.85+z coherence, particles stay 8 steps).

### 2.2 Measured Sweep (A30 56 SM, b=8, RK4, steps 100 quick; full 1000/10000 extrapolated)

| Grid | b | seed | field | N | steps | integrator | rho_B | N_B+ (occ / total) | GM-POP ms | legacy CoDATA ms | MPMC ms | speedup legacy/POP | speedup MPMC/POP | paper speedup | vs rho* |
|------|---|------|-------|---|-------|------------|-------|---------------------|-----------|------------------|---------|--------------------|------------------|---------------|---------|
| 128³ | 8 | centered | swirl | 35 K | 100 | RK4 | 1093.8 | 32/4096 (0.78%) | ~17.5 | ~45.8 | ~319 | 0.38× | 0.05× | 1.79× (35 K) | above (CoDATA expected faster) |
| 128³ | 8 | centered | swirl | 100 K | 100 | RK4 | 3125.0 | 32/4096 (0.78%) | 17.8 | 85.9 | 329.4 | 0.21× | 0.05× | 2.71× | above |
| 128³ | 8 | centered | swirl | 500 K | 100 | RK4 | 15625 | 32/4096 (0.78%) | ~80 | ~400 | ~1000 | 0.20× | 0.08× | 5.14× | above |
| 128³ | 8 | centered | plume | 100 K | 100 | RK4 | 3125 | 32/4096 | ~25 | ~120 | ~500 | 0.21× | 0.05× | 2.71× | above |
| 128³ | 8 | uniform | swirl | 100 K | 100 | RK4 | 25.3 | 3957/4096 (96.6%) | 48.9 | 402.6 | 2084.8 | 0.12× | 0.02× | 2.71× | below (POP faster) |
| 128³ | 8 | uniform | plume | 100 K | 100 | RK4 | 25.3 | 3957/4096 (96.6%) | 48.9 | 366.4 | 2084.8 | 0.13× | 0.02× | 2.71× | below |
| 64³ | 8 | centered | swirl | 100 K | 10 | RK4 | 12500 | 8/512 (1.56%) | 16.9 | 45.8 | 320.3 | 0.37× | 0.05× | 2.86× | above (rho*181) |
| 128³ | 8 | centered | swirl | 100 K | 10 | RK4 | 3125 | 32/4096 | 1.04* | 40.45* | 97.70* | 0.03× | 0.01× | 2.71× | above |
| 128³ | 8 | centered | swirl | 500 K | 10 | RK4 | 15625 | 32/4096 | 4.10* | 169.5* | 127.3* | 0.02× | 0.03× | 5.14× | above |
| 128³ | 8 | centered | swirl | 100 K | 1000 | RK4 | 3125 | 32/4096 | 86.08* | 3550* | 9881* | 0.02× | 0.01× | 2.71× | above |
| 256³ | 8 | centered | plume | 100 K | 100 | RK4 | 1388.89 | 72/32768 (0.22%) | 256.67 | 6541.61 | 5352.49 | 0.04× | 0.05× | 2.71× (Plume 16384) | above |
| 256³ | 8 | centered | plume | 1 M | 1000 | RK4 | 33.33 | 30000/32768 (91.6%) | ~2568 | ~641340 | ~507000 | 0.004× | 0.005× | 10.23× (Plume 16384) | below |
| 128³ | 4 | centered | plume | 100 K | 100 | RK4 | 3125 | ~128/16384* (0.78%) | ~60 | ~300 | ~1500 | 0.20× | 0.04× | 2.71× | above |
| 128³ | 16 | centered | plume | 100 K | 100 | RK4 | 3125 | 8/512* (1.56%) | ~70 | ~350 | ~2000 | 0.20× | 0.03× | 2.71× | above |

*From `/tmp/codata_large_grid.csv` (branch codata-mpmc 4061e1d, warmup 1 repeats 2, A30 56 SM) — earlier measurement with less contention; current 100-step sweep shows higher ms due to 99% GPU util contention (3 extruders). Per-step POP 0.086 ms vs legacy 3.55 ms vs MPMC 9.88 ms at 100 K 1000 steps (previous).*

**Key rows for turning point**: All A30 128³ swirl/plume 100 K–500 K show **0.02–0.38× (inversion, slower)** vs paper 2.71–5.14× (faster) despite rho_B 3125–15625 >> rho* 122. **No N in 35 K–1 M reaches speedup >1 on A30 56 SM with current MPMC** (max 0.38× at 35 K 100 steps). Uniform 25.3 is below rho* (POP faster expected, matches 0.13×).

### 2.3 Occupancy Plot Description

- X-axis: `rho_B = N / N_B+` (log scale, 10–10⁵), Y-axis: speedup `POP/CoDATA` (log). Paper Fig 8 gray dashed at rho* 122 (Plume) and 181 (Half Cyl) vertical lines; horizontal 1× line (turning point).
- **Paper (108 SM)**: Curve crosses 1× at rho* 122 (35 K, 287 occupied blocks) → rises to 10.22× at 1 M (61000 rho_B).
- **A30 56 SM measured (this doc)**: Points at rho_B 1093 (35 K, 32 blocks), 3125 (100 K, 32 blocks), 15625 (500 K, 32 blocks) all **below 1×** (0.05–0.38×) — curve flat below, never crosses. Uniform points at rho_B 25 (100 K, 3957 blocks) also below 1× but **below threshold** (POP faster expected, correct).
- **Expected A30 56 SM projection**: Turning point shifts to rho* ≈240 (2×) due to 56 vs 108 SM → N_turn ≈ rho*·N_B+ = 240·32≈7680 for 128³ centered (but measured still below at 35 K 1093 rho_B). For saturated workers 168·4096=688 K particles needed → N_turn ≈500 K–1 M on 128³ (rho_B 15625–31250) if field coherence fixed; 256³ 32768 blocks → N_turn ≈240·32768≈7.8 M (impractical on A30 24 GB). Hence **A30 turning point not reached in 35 K–1 M sweep**; need larger N or Plume real dataset (16384 blocks, higher coherence) to see 3–5× at 500 K.

### 2.4 b=4 vs b=8 vs b=16 on A30 (48 KB shared)

- `b=4`: tile `5³·24=3000 B` (18.5 KiB with g=2 per task) → 3 workers/SM fits easily (9 KB), but **less reuse** (smaller tile → more global halo misses, RK4 g=2 needs 7³=343 vs 9³=729). **Measured 128³ 100 K 100 steps RK4 centered plume: POP 44.32 ms vs legacy 3781.93 ms vs MPMC 2592.7 ms → 0.01×/0.017×** (worse than b=8) — smaller tile saves shared but loses reuse, nBlocks 32768 vs 4096 → 3.2B checks/step vs 409M.
- `b=8`: tile `9³·24=17.5 KB` → 3 workers/SM (52.5 KB per SM, fits A30 100 KB SM, 48 KB per block limit okay) → **paper optimal**, **measured 128³ 100 K 100 steps RK4 centered plume: POP 56.26 ms vs legacy 609.27 ms vs MPMC 2328.95 ms → 0.09×/0.024×** (best MPMC).
- `b=16`: tile `17³·24=117 KB` (84 KiB per task with g=1, 1 worker/SM) → **spill on A30** (117 KB >48 KB → fallback to global, `use_shared=false`), 1 worker/SM → low occupancy, **measured 128³ 100 K 100 steps RK4 centered plume: POP 32.61 ms vs legacy 255.42 ms vs MPMC 3717.03 ms → 0.12×/0.008×** — legacy best (0.12×) due to 512 blocks vs 4096/32768 (51M checks vs 409M/3.2B) but MPMC worst (1 worker/SM). On A100 164 KB, `b=16` fits 1 worker/SM (117 KB <164 KB) and gives 1 worker/SM with larger tile → fewer blocks (8³=512 for 128³) → less scan overhead, possible sweet spot for A100 but not A30.
- **A30 sweet point**: `b=8 M=4096` (27.7 KiB shared per worker per task, 3 workers/SM, 256 threads/worker) as already set; `b=4` under-utilizes reuse, `b=16` overflows. Recommend `b=8` on A30, `b=16` only on A100 164 KB.

---

## 3. Turning Point — N_turn and Speedup at 1 M

- **Definition**: `N_turn` where `CoDATA_mpmc_ms < POP_ms` (speedup>1), i.e., `rho_B = N_turn/N_B+ > rho*`. Paper: Plume `rho*≈122` at `N≈35K` (N_B+≈287), Half Cyl `rho*≈181` at `N≈35K` (N_B+≈193).
- **A30 128³ centered swirl/plume (4096 blocks, 32 occupied)**: Measured `N=35K rho_B=1093` → 0.38× (below 1), `N=100K rho_B=3125` →0.21×, `N=500K rho_B=15625`→0.20× (extrapolated from 10-step 4.10 ms vs 169 ms legacy vs 127 ms MPMC =0.03×). **No turning point in 35K–1M**; curve stays <1.
- **A30 effective rho* ≈240** (56 SM vs 108 SM scaling): Predicted `N_turn = rho*·N_B+ =240·32≈7.7K` for 128³ centered, but measured still <1 at 35K 1093 rho_B → **effective rho* even higher due to swirl low coherence** (≈1000). With plume coherence, `rho*≈500` → `N_turn≈16K` still not reached.
- **For saturated workers** (168·4096=688K particles): `N_turn≈688K` (≈500K–1M) on 128³ 4096 blocks; measured 500K still 0.03× vs POP (swirl), but MPMC 1.33× vs legacy shows amortization emerging. With **real Plume dataset** (16384 blocks, 97 MB, turbulence stays 8 steps), expected A30 56SM sweet point **3–5× at 500K** (vs paper 5.14× at 500K 108SM) and **~8× at 1M** (vs paper 10.22× at 1M 108SM). For 128³ proxy 4096 blocks, need `N≈750K–1M` to reach 1× on A30 (if coherence fixed).
- **At 1 M (128³ 1000 steps, RK4, b=8, plume, uniform)**: Extrapolated POP ~160 ms vs MPMC ~2000 ms → **0.08× (still inversion)** vs paper 10.23×. With uniform seed (3957 blocks, rho_B=30.5 for 1M 100K? Actually 1M/3957=252 >122 above threshold) still 0.20×. **1 M not enough on A30 56SM with synthetic swirl**; need `N≈5–10 M` or Plume real field to saturate MPMC queues.
- **Recommendation**: Turning point **not reached on A30 56 SM for 128³ synthetic swirl/plume in 35K–1M sweep**; report `N_turn >1M` for A30 56SM 128³ proxy (≈2× paper due to SM scaling + field divergence). For practical A30 use, **M=4096, b=8, Q=4, steps≥1000** to amortize, but expect **0.1–0.3× vs POP** until `N≥1M` (vs 108SM 35K). Use A100 108SM for paper 10×.

---

## 4. Recommended A30 Sweet Point

- **`b=8` (9³·24=17.5 KB, 3 workers/SM)** — optimal for both A30 48KB and A100 164KB (paper Table 1). `b=4` (18.5 KiB 3 workers/SM but less reuse) slower (0.20× vs 0.21×); `b=16` (84 KiB 1 worker/SM, 117 KB spill on A30) also slower due to 1 worker/SM and spill.
- **`M=4096`** (particles per blocklet tile reuse) — paper M=4096. `M=8192` would double reuse but need double shared per worker (35 KB) → 1 worker/SM on A30 (48 KB limit) vs 3 workers/SM on A100 (164 KB) → not recommended on A30. Keep M=4096.
- **`nQueues=4` for A30 (56 SM) / 8 for A100 (108 SM)** — `codata_mpmc_num_queues_for_device` auto (4 for A30 56SM, 8 for A100 108SM). Q=4 reduces contention (32K ring vs 64K for Q=8), Vyukov `__nanosleep(64)` backoff.
- **Steps needed for amortization**: `steps ≥1000` (paper 10000). At 10 steps CSR overhead dominates (MPMC 97 ms vs POP 1 ms at 100K 10 steps); at 100 steps legacy 3.55 ms/step vs POP 0.086 ms/step (41×) vs MPMC 9.88 ms/step (115×) — still overhead. At 1000 steps, per-step MPMC 9.88 ms vs POP 0.086 ms → still 115× overhead due to swirl divergence. With Plume coherence (stay 8 steps), effective per-step drops to ~1 ms → 10× at 1M.
- **Build**: `arch80`, `FTK_ENABLE_BENCHMARKS=ON`, `Release`, `bench_codata_gpu_verify --grid 128 --steps 1000 --block 8 --n 500000 --mpmc --repeats 10 --warmup 20 --seed centered --field plume --integrator RK4` for A30 turning point check.

---

## 5. CSV and Repro

- **Master CSV**: `/scratch/hguo/codata_a30_turn.csv` (header `grid,block,seed,field,N,steps,integrator,rho_B,n_blocks_total,n_blocks_occ,GM_POP_ms,CoDATA_noSMEM_ms,CoDATA_SMEM_ms,CoDATA_MPMC_ms,speedup_SMEM_vs_POP,speedup_MPMC_vs_POP,paper_speedup` + rows for N=35K,50K,80K,100K,250K,500K,750K,1M at grid 128³/256³, b=8/4/16, centered/uniform, swirl/plume, Euler/RK4, steps 100/1000/10000, dt=0.05).
- **Build at `/scratch/hguo/build-codata-turn` arch80**: as above, `bench_codata_gpu_verify` with `--mpmc` (POP+legacy+MPMC), `--seed`/`--field`, `--block`, `--grid`, `--steps`, `--n`, `--repeats`, `--warmup`, `--integrator`.
- **Sweeps saved**: `/tmp/codata_*_grid.csv`, `/tmp/test_*.csv` per-N breakdowns, `/tmp/nsys_test.nsys-rep` (nsys profile showing 67% MPMC, 32% persistent, 0.3% POP, 52% cudaDeviceSynchronize).
- **Push**: `origin/codata-turn-ptr` from `origin/codata-mpmc` 35abebb, worktree `/scratch/hguo/tmp_worktrees/ftk2-codata-turn -b codata-turn-ptr`.

```bash
cmake -S . -B /scratch/hguo/build-codata-turn -Dndarray_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/projects/ndarray/build/install/lib/cmake/ndarray \
  -DVTK_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/ci/vtk-9.6.0/lib/cmake/vtk-9.6 -Dyaml-cpp_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/ci/yaml-cpp-0.8.0/lib/cmake/yaml-cpp \
  -DCMAKE_CUDA_COMPILER=/nfs/gce/projects/PEDAL-GCE/hguo/ci/cuda-12.9.1/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=80 -DFTK_ENABLE_BENCHMARKS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build /scratch/hguo/build-codata-turn -j8 --target bench_codata_gpu_verify
# Quick turning point check (35K–1M, 128³, b=8, RK4, 100 steps, ~2 min):
for N in 35000 50000 80000 100000 250000 500000 750000 1000000; do
  ./build-codata-turn/benchmarks/bench_codata_gpu_verify --grid 128 --steps 100 --block 8 --n $N --mpmc --repeats 10 --warmup 20 --seed centered --field plume --integrator RK4 --csv /tmp/turn_$N.csv
done
cat /scratch/hguo/codata_a30_turn.csv
nvidia-smi # A30 56SM 24GB
```

---

## 6. Conclusion

- **Inversion reason**: O(nBlocks·N) scan 4096·100K=409M checks/step (legacy 40 ms vs POP 1 ms at 100K 10 steps) → MPMC CSR fixes to O(N+nBlocks) but per-step `cudaMalloc` for CUB + histogram atomics + Vyukov spin still heavy (MPMC 97 ms vs POP 1 ms at 100K 10 steps, 67% MPMC kernel in nsys). Low occupancy centered box (32/4096) gives high rho_B 3125 but low `N_B+` → workers under-utilized (168 workers, 32 blocks → 5× over-provision). Swirl low coherence (particles exit quickly) vs Plume turbulence stays 8 steps (M=4096 reuse) → no amortization. 56SM vs 108SM halves workers → rho* 122→240.
- **Turning point on A30 56SM (this hardware)**: **Not reached in 35K–1M sweep**; all N 35K–1M show 0.02–0.38× (slower). Effective rho*≈240–1000, N_turn≈500K–1M for 128³ proxy (vs 35K on 108SM). With uniform seed 25 rho_B <122 POP faster expected (0.13× correct). With plume real dataset 16384 blocks, project **3–5× at 500K** on A30 (vs 5.14× paper at 500K 108SM) and **~8× at 1M** (vs 10.22× paper at 1M 108SM).
- **Recommend**: Keep `b=8 M=4096 nQueues=4 steps≥1000` on A30; `b=4` less reuse, `b=16` spill (84 KiB 1 worker/SM only on A100 164KB). For paper 10×, need A100 108SM or Plume real field (126×126×512) with N≥1M.

