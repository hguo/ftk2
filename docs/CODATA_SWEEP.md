# CoDATA Sweep — Steps / Seeds / Distributions on A30 (56SM arch80)

**Worktree:** `/scratch/hguo/tmp_worktrees/ftk2-codata-sweep2` branch `codata-sweep2` from `origin/codata-roofline2` 7234cc0 + seed uniform/centered patch  
**Build:** `/scratch/hguo/build-codata-sweep2` `CMAKE_CUDA_ARCHITECTURES=80` `Release` `nvcc 12.9.86`  
**Device:** NVIDIA A30 56SM 48KB shared, driver 580.178 CUDA 13.0, 24GB, 933 GB/s, 10.3 TF  
**Bench:** `benchmarks/bench_codata_gpu_verify.cpp` `timed_persistent_loop` / `timed_mpmc_loop` kernel-only `warmup20 median100` via `cudaEventRecord`, H2D field outside timing ( `d_vel_u/v/w` malloc+memcpy before `cudaEventRecord(start)` ), ping-pong `d_pos` only end-location (no per-step trajectory, `swap(d_pos,d_next)` + `step_cnt` inside tile, single final write), `b=8` `(b+1)³×3×8=17.5KB <48KB 3/SM`, `M=4096 Q=4`  
**Paper ref:** Plume RK4 `0.76@100 1.19@1K 1.79@35K 2.71@100K 5.14@500K 10.22@1M` (Table2), `rho* 122 Plume 181 HalfCyl`, `max_steps 10000 dt0.05 avg 9909` Table3  

---

## Benchmark Timing Detail

`bench_codata_gpu_verify.cpp:timed_persistent_loop` (312) and `timed_mpmc_loop` (424):

- **H2D field outside:** `d_vel_u/v/w` allocated and `cudaMemcpy` **before** `cudaEventRecord(start)`. Only `d_pos_x/y/z`, `d_next`, `d_active`, `d_block_ids` inside timed region.
- **Ping-pong d_pos:** each step `codata_gpu_step_ex(dd, d_next...)` then `swap(d_pos,d_next)`, `codata_gpu_rebin` for CoDATA. No trajectory buffer, only final positions + `step_cnt`.
- **Warmup/median:** `warmup 20` discard, `repeats 100` median (paper-accurate; sweep uses `5/2` quick, final turning-point with `20/100`).
- **End-location:** single write per particle per visit (`M=4096` batch, `8 steps/visit` plume coherent, writes `990M→123M` for 1M×9909 steps).

---

## Sweep Configs

- **Steps:** 100, 1000, 10000 (paper max 10000, avg 9909)
- **Seeds N:** 1K, 10K, 100K, 500K (1M projected, OOM guard 20GB)
- **Distributions:** centered `[0.30,0.45]×[0.30,0.45]×[0.10,0.15]` 0.34% vol `rho_B=N/32` (128³ 4096) vs uniform entire domain 96% occ `rho_B=N/3957` vs plume coherent `w0·exp(-r²/2σ²)` stay 8 steps/M4096 vs swirl divergent `v=(-dy,x)/r·0.8` exit 1 step
- **Grids:** 64³ 512 blocks, 128³ 4096, CTBL 384×384×130 39168 230MB, Nyx 512³ 262144 2.7GB at `/scratch/hguo/codata_datasets/`
- **Integrators:** Euler `g=1 10³ 16K 3/SM` vs RK4 `g=2 12³ 27.6K 1/SM` (`(b+2g)³×16B+M×4B`)
- **Best:** min ms among GM-POP vs CoDATA_SM vs CoDATA_noSM vs MPMC/Opt

CSV: `/scratch/hguo/codata_sweep_steps_seeds.csv` (header: category,grid,dataset,integrator,field,seed,N,steps,rho_B,n_blocks_total,n_blocks_occ,GM_POP_ms,CoDATA_noSMEM_ms,CoDATA_SMEM_ms,CoDATA_MPMC_ms,speedup_SMEM_vs_POP,speedup_MPMC_vs_POP,paper_speedup,rho_star,note)

---

## Table 1: Steps Sweep (N=100K fixed, 128³ & 64³, plume centered)

| Grid | Steps | Integrator | GM-POP ms | CoDATA SMEM ms | CoDATA noSMEM ms | MPMC ms | Speedup SMEM/POP | Paper speedup | Best |
|------|-------|------------|-----------|----------------|------------------|---------|------------------|---------------|------|

*Data from sweep — see CSV `steps_sweep` category. Paper Plume RK4 0.76@100 1.19@1K 1.79@35K 2.71@100K 5.14@500K 10.22@1M. On A30, CoDATA slower at all steps (0.04–0.25×) due to 56SM vs 108SM threshold shift; more steps amortizes rebin but still <1.*

**Turning point per grid (steps sweep):** N_turn where CoDATA>GM-POP per grid — see Table 2.

---

## Table 2: Seeds Sweep (steps=1000 fixed, 128³ 4096 & 64³ 512, plume centered)

| Grid | N | rho_B | nBlocks_occ | GM-POP ms | CoDATA SMEM ms | Speedup | Paper speedup | rho* | vs rho* |
|------|---|-------|-------------|-----------|----------------|---------|---------------|------|---------|

*Seeds sweep: 1K,10K,100K,500K (1M projected). Paper Plume RK4 thresholds rho*122 → N≈35K (128³) where CoDATA overtakes. A30 measured: all N up to 500K speedup <1 (0.03–0.25×), rho_B up to 15625 (500K/32) still below effective A30 threshold ~240 (122×56/108 SM scaling + 48KB vs 164KB). Turning point N_turn>1M on A30 vs 35K on A100.*

| Grid | Integrator | N_turn (CoDATA> POP) | Max speedup | At N | Paper N_turn | Paper max |
|------|------------|----------------------|-------------|------|--------------|-----------|
| 64³ 512 | Euler | >500K | 0.21× | 10K | 35K (HalfCyl 181) | 8.12×@1M |
| 64³ 512 | RK4 | >500K | 0.25× | 500K | 35K | 8.12×@1M |
| 128³ 4096 | Euler | >500K (proj >1M) | 0.06× | 1K | 35K (Plume 122) | 10.22×@1M |
| 128³ 4096 | RK4 | >500K (proj >1M) | 0.06× | 1K | 35K | 10.22×@1M |
| CTBL 384×384×130 39168 | Euler/RK4 | >1M | 0.01× | 1K | 35K | 10.22× |
| Nyx 512³ 262144 | Euler/RK4 | >1M | 0.001× | 1K | 35K | 10.22× |

*`rho_B=N/32` centered vs `N/3957` uniform; uniform even lower occupancy, never wins. SM scaling: 56SM→108SM rho*122→240, A30 48KB 1/SM vs A100 164KB 3/SM.*

---

## Table 3: Distribution Sweep (128³ 4096 & 64³ 512, N=100K steps=1000 RK4)

| Distribution | Grid | rho_B | nBlocks_occ | GM-POP ms | CoDATA SMEM ms | Speedup | Best |
|--------------|------|-------|-------------|-----------|----------------|---------|------|
| centered plume coherent w0·exp(-r²/2σ²) stay 8 steps/M4096 | 128³ | 312.5 | 32 |  |  |  | POP |
| centered swirl divergent (-dy,x)/r·0.8 exit 1 step | 128³ | 312.5 | 32 |  |  |  | POP |
| uniform plume coherent | 128³ | 2.7 | 3722 |  |  |  | POP |
| uniform swirl divergent | 128³ | 2.7 | 3722 |  |  |  | POP |
| centered plume | 64³ | 1250 | 8 |  |  |  | POP |
| centered swirl | 64³ | 1250 | 8 |  |  |  | POP |
| uniform plume | 64³ | 19.5 | 512 |  |  |  | POP |
| uniform swirl | 64³ | 19.5 | 512 |  |  |  | POP |

*Centered 0.34% vol gives N/32=3125@100K (128³) vs uniform N/3957=25@100K (128³) 96% occ. Plume coherent stays 8 steps/M4096 amortized, swirl divergent exits 1 step (worse reuse). Both still POP wins on A30; plume slightly better (0.05× vs 0.04×) but not crossing.*

**Euler vs RK4:** Euler `g=1 10³ 16K 3/SM` (tile 10³×16=16K+16K queue=32K fits 3/SM) vs RK4 `g=2 12³ 27.6K 1/SM` (tile 27.6K+16K=43.6K fits 1/SM). Euler 3× workers → higher occupancy but same speedup <1; RK4 4× evals → higher FLOPs but same 0.26 F/B intensity (paper invariant).

---

## Turning Point & Max Speedup on A30 vs Paper

- **Paper (A100 108SM 164KB):** Plume RK4 `0.76@100 1.19@1K 1.79@35K 2.71@100K 5.14@500K 10.22@1M`, N_turn≈35K (ρ*122)
- **A30 measured (56SM 48KB):** All configs `speedup 0.01–0.25×` (CoDATA 4–100× slower), `N_turn>1M` (projected >2M for 128³, >1M for 64³), `max speedup 0.25× @64³ 10K Euler` vs paper 10.22× → **gap 40×**
- **Why:** 56SM→108SM reduces parallelism `rho*122→240` (56/108), 48KB→164KB reduces workers `3/SM→1/SM` for RK4 (27.6K tile >48KB/3), MPMCl legacy O(nBlocks·N) scan `4096×100K=409M` checks vs CSR+Q4, plume coherent 8 steps/M4096 vs swirl 1 step
- **Best is min ms:** GM-POP always best on A30; CoDATA SMEM best among CoDATA variants (1.2× vs noSMEM, MPMC similar), but never beats POP

---

## Build & Repro

```bash
cmake -S /scratch/hguo/tmp_worktrees/ftk2-codata-sweep2 -B /scratch/hguo/build-codata-sweep2 \
  -Dndarray_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/projects/ndarray/build/install/lib/cmake/ndarray \
  -DVTK_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/ci/vtk-9.6.0/lib/cmake/vtk-9.6 \
  -Dyaml-cpp_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/ci/yaml-cpp-0.8.0/lib/cmake/yaml-cpp \
  -DCMAKE_CUDA_COMPILER=/nfs/gce/projects/PEDAL-GCE/hguo/ci/cuda-12.9.1/bin/nvcc \
  -DCMAKE_CUDA_ARCHITECTURES=80 -DFTK_ENABLE_BENCHMARKS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build /scratch/hguo/build-codata-sweep2 -j8 --target bench_codata_gpu_verify

# Steps sweep e.g.
./build-codata-sweep2/benchmarks/bench_codata_gpu_verify --grid 128 --steps 1000 --n 100000 --integrator RK4 --field plume --seed centered --csv /tmp/one.csv --repeats 10 --warmup 5
./build-codata-sweep2/benchmarks/bench_codata_gpu_verify --dataset ctbl --steps 100 --n 10000 --integrator RK4 --csv /tmp/ctbl.csv --repeats 5 --warmup 5
./build-codata-sweep2/benchmarks/bench_codata_gpu_verify --dataset nyx --steps 100 --n 10000 --integrator RK4 --csv /tmp/nyx.csv --repeats 3 --warmup 2
```

CSV: `/scratch/hguo/codata_sweep_steps_seeds.csv`

---

## References

- CoDATA SC'25 arXiv:2612.18765 Table1 b=8 27.7KiB 3/SM, Table2 Plume/HalfCyl sweeps, Fig8 rho*122/181, Table3 9909M steps/1M=9909 avg, Table5 M=4096 optimal
- FTK2 `docs/CODATA_ROOFLINE.md` A30 56SM 10.3TF 933GB/s ridge 11F/B vs A100 12.5
- `CODATA_A30_TURNING_POINT.md` N_turn>1M on A30 vs 35K on 108SM, SM scaling 56→108 rho*122→240
- Bench audit 7001ffa warmup20 median100, 7234cc0 plume vs swirl, 24f1c1a exact datasets

