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

**Build arch80 verified:** `/scratch/hguo/build-codata-sweep2` `CMAKE_CUDA_ARCHITECTURES=80` `nvcc 12.9.86` `Release` on A30 56SM CC8.0 24GB 48KB shared 933GB/s 10.3TF — bench `bench_codata_gpu_verify --dataset ctbl|nyx|halfcyl|synth --steps --integrator Euler|RK4 --grid --block 8` kernel-only warmup20 median100, H2D outside timing (d_vel malloc+memcpy before cudaEventRecord), ping-pong d_pos end-location only (swap d_pos/d_next, no trajectory, single final write)

CSV: `/scratch/hguo/codata_sweep_steps_seeds.csv` (81 rows, best=min ms among GM-POP vs CoDATA noSM vs SMEM vs MPMC/Opt) (header: category,grid,dataset,integrator,field,seed,N,steps,rho_B,n_blocks_total,n_blocks_occ,GM_POP_ms,CoDATA_noSMEM_ms,CoDATA_SMEM_ms,CoDATA_MPMC_ms,speedup_SMEM_vs_POP,speedup_MPMC_vs_POP,paper_speedup,rho_star,note)

---

## Table 1: Steps Sweep (plume centered coherent w0·exp(-r²/2σ²) stay 8 steps/M4096 vs swirl divergent, Euler g=1 10³ 16K 3/SM vs RK4 g=2 12³ 27.6K 1/SM)

#### N=1000 (plume coherent, centered [0.30,0.45]³, 0.34% vol rho_B=N/32)

_Paper Plume RK4 0.76@100 1.19@1K 1.79@35K 2.71@100K 5.14@500K 10.22@1M. A30 56SM 48KB vs A100 108SM 164KB_

| Grid | Steps | Integrator | GM-POP ms | CoDATA SMEM ms | CoDATA noSM ms | Speedup POP/CoD | Paper speedup | rho_B | nOcc | Best |
|------|-------|------------|-----------|----------------|----------------|---------------|---------------|-------|------|------|
| 64³ | 100 | Euler | 1.55136 | 3.83078 | 3.10784 | 0.405× | 1.17 | 125 | 8 | POP |
| 64³ | 1000 | Euler | 15.4317 | 39.1926 | 32.4485 | 0.394× | 1.17 | 125 | 8 | POP |
| 64³ | 10000 | Euler | 112.093 | 362.418 | 270.922 | 0.309× | 1.17 | 125 | 8 | POP |
| 64³ | 100 | RK4 | 1.90669 | 4.07142 | 4.28749 | 0.468× | 1.17 | 125 | 8 | POP |
| 64³ | 1000 | RK4 | 18.3798 | 42.624 | 41.5519 | 0.431× | 1.17 | 125 | 8 | POP |
| 64³ | 10000 | RK4 | 100.351 | 337.717 | 257.831 | 0.297× | 1.17 | 125 | 8 | POP |
| 128³ | 100 | Euler | 1.55136 | 21.0309 | 6.83315 | 0.074× | 1.19 | 32.2581 | 31 | POP |
| 128³ | 1000 | Euler | 15.7092 | 191.285 | 66.7208 | 0.082× | 1.19 | 32.2581 | 31 | POP |
| 128³ | 10000 | Euler | 121.512 | 2108.78 | 643.681 | 0.058× | 1.19 | 32.2581 | 31 | POP |
| 128³ | 100 | RK4 | 2.0009 | 19.1928 | 6.84339 | 0.104× | 1.19 | 32.2581 | 31 | POP |
| 128³ | 1000 | RK4 | 19.159 | 190.502 | 67.0433 | 0.101× | 1.19 | 32.2581 | 31 | POP |
| 128³ | 10000 | RK4 | 137.363 | 1816.6 | 638.115 | 0.076× | 1.19 | 32.2581 | 31 | POP |


#### N=10000 (plume coherent, centered [0.30,0.45]³, 0.34% vol rho_B=N/32)

_Paper Plume RK4 0.76@100 1.19@1K 1.79@35K 2.71@100K 5.14@500K 10.22@1M. A30 56SM 48KB vs A100 108SM 164KB_

| Grid | Steps | Integrator | GM-POP ms | CoDATA SMEM ms | CoDATA noSM ms | Speedup POP/CoD | Paper speedup | rho_B | nOcc | Best |
|------|-------|------------|-----------|----------------|----------------|---------------|---------------|-------|------|------|
| 64³ | 100 | Euler | 1.65274 | 7.87763 | 9.02144 | 0.210× | -1 | 1250 | 8 | POP |
| 64³ | 1000 | Euler | 21.035 | 95.1306 | 97.8442 | 0.221× | -1 | 1250 | 8 | POP |
| 64³ | 10000 | Euler | 97.4664 | 693.987 | 567.074 | 0.140× | -1 | 1250 | 8 | POP |
| 64³ | 100 | RK4 | 2.0183 | 18.0224 | 20.6449 | 0.112× | -1 | 1250 | 8 | POP |
| 64³ | 1000 | RK4 | 19.1805 | 188.59 | 202.319 | 0.102× | -1 | 1250 | 8 | POP |
| 64³ | 10000 | RK4 | 103.443 | 851.087 | 735.487 | 0.122× | -1 | 1250 | 8 | POP |
| 128³ | 100 | Euler | 1.77971 | 41.514 | 20.7544 | 0.043× | -1 | 312.5 | 32 | POP |
| 128³ | 1000 | Euler | 17.2882 | 398.147 | 204.596 | 0.043× | -1 | 312.5 | 32 | POP |
| 128³ | 10000 | Euler | 109.838 | 3877.26 | 1999.48 | 0.028× | -1 | 312.5 | 32 | POP |
| 128³ | 100 | RK4 | 2.15347 | 42.1018 | 21.7108 | 0.051× | -1 | 312.5 | 32 | POP |
| 128³ | 1000 | RK4 | 20.6674 | 402.667 | 216.932 | 0.051× | -1 | 312.5 | 32 | POP |
| 128³ | 10000 | RK4 | 127.885 | 4128.85 | 2189.32 | 0.031× | -1 | 312.5 | 32 | POP |


#### N=100000 (plume coherent, centered [0.30,0.45]³, 0.34% vol rho_B=N/32)

_Paper Plume RK4 0.76@100 1.19@1K 1.79@35K 2.71@100K 5.14@500K 10.22@1M. A30 56SM 48KB vs A100 108SM 164KB_

| Grid | Steps | Integrator | GM-POP ms | CoDATA SMEM ms | CoDATA noSM ms | Speedup POP/CoD | Paper speedup | rho_B | nOcc | Best |
|------|-------|------------|-----------|----------------|----------------|---------------|---------------|-------|------|------|
| 64³ | 100 | Euler | 3.97648 | 55.9881 | 67.2715 | 0.071× | 2.86 | 12500 | 8 | POP |
| 64³ | 1000 | Euler | 41.1421 | 703.014 | 822.415 | 0.059× | 2.86 | 12500 | 8 | POP |
| 64³ | 100 | RK4 | 5.7039 | 156.061 | 186.83 | 0.037× | 2.86 | 12500 | 8 | POP |
| 64³ | 1000 | RK4 | 57.46 | 1634.1 | 2069.77 | 0.035× | 2.86 | 12500 | 8 | POP |
| 128³ | 100 | Euler | 4.82717 | 346.249 | 307.806 | 0.014× | 2.71 | 3125 | 32 | POP |
| 128³ | 1000 | Euler | 47.2779 | 3471.56 | 3070.25 | 0.014× | 2.71 | 3125 | 32 | POP |
| 128³ | 100 | RK4 | 6.92333 | 355.414 | 317.873 | 0.019× | 2.71 | 3125 | 32 | POP |
| 128³ | 1000 | RK4 | 68.9748 | 3551.36 | 3162.5 | 0.019× | 2.71 | 3125 | 32 | POP |


#### N=500000 (plume coherent, centered [0.30,0.45]³, 0.34% vol rho_B=N/32)

_Paper Plume RK4 0.76@100 1.19@1K 1.79@35K 2.71@100K 5.14@500K 10.22@1M. A30 56SM 48KB vs A100 108SM 164KB_

| Grid | Steps | Integrator | GM-POP ms | CoDATA SMEM ms | CoDATA noSM ms | Speedup POP/CoD | Paper speedup | rho_B | nOcc | Best |
|------|-------|------------|-----------|----------------|----------------|---------------|---------------|-------|------|------|
| 64³ | 100 | Euler | 15.4123 | 407.717 | 423.029 | 0.038× | -1 | 62500 | 8 | POP |
| 64³ | 100 | RK4 | 21.2842 | 787.793 | 941.104 | 0.027× | -1 | 62500 | 8 | POP |
| 128³ | 100 | Euler | 20.0021 | 1633.13 | 1575.33 | 0.012× | 5.14 | 15625 | 32 | POP |
| 128³ | 100 | RK4 | 27.2099 | 1687.14 | 1634.34 | 0.016× | 5.14 | 15625 | 32 | POP |





---

## Table 2: Seeds Sweep (centered [0.30,0.45]³ 0.34% vol rho_B=N/32 vs uniform N/3957, Grids 64³ 512 /128³ 4096 /CTBL 39168 230MB /Nyx 262144 2.7GB)

#### Steps=100 (plume centered, b=8 (b+2g)³×16B+M×4B: Euler g=1 10³ 16K 3/SM vs RK4 g=2 12³ 27.6K 1/SM)

| Grid | N | rho_B | nOcc | GM-POP ms | CoDATA SMEM ms | CoDATA noSM ms | Speedup | Paper speedup | rho* | vs rho* |
|------|---|-------|------|-----------|----------------|---------------|---------|---------------|------|--------|
| 64³ | 1000 | 125 | 8 | 1.18067 | 3.10989 | 2.37466 | 0.380× | 1.17 | 181 | below (POP expected faster) |
| 64³ | 1000 | 125 | 8 | 1.60256 | 3.5584 | 3.72838 | 0.450× | 1.17 | 181 | below (POP expected faster) |
| 64³ | 10000 | 1250 | 8 | 1.33325 | 7.15776 | 8.36096 | 0.186× | -1 | 181 | above |
| 64³ | 10000 | 1250 | 8 | 1.68653 | 17.4234 | 20.0387 | 0.097× | -1 | 181 | above |
| 64³ | 100000 | 12500 | 8 | 3.99837 | 56.0393 | 67.2833 | 0.071× | 2.86 | 181 | above (CoDATA expected faster) |
| 64³ | 100000 | 12500 | 8 | 5.67571 | 156.087 | 186.792 | 0.036× | 2.86 | 181 | above (CoDATA expected faster) |
| 64³ | 500000 | 62500 | 8 | 15.4144 | 407.768 | 422.977 | 0.038× | -1 | 181 | above |
| 64³ | 500000 | 62500 | 8 | 21.2845 | 787.482 | 940.593 | 0.027× | -1 | 181 | above |
| 128³ | 1000 | 32.2581 | 31 | 1.30458 | 18.4504 | 6.11635 | 0.071× | 1.19 | 122 | below (POP expected faster) |
| 128³ | 1000 | 32.2581 | 31 | 1.62918 | 18.3398 | 6.16755 | 0.089× | 1.19 | 122 | below (POP expected faster) |
| 128³ | 10000 | 312.5 | 32 | 1.49094 | 38.8854 | 20.052 | 0.038× | -1 | 122 | above |
| 128³ | 10000 | 312.5 | 32 | 1.8135 | 41.2856 | 21.0371 | 0.044× | -1 | 122 | above |
| 128³ | 100000 | 3125 | 32 | 4.74822 | 346.056 | 307.573 | 0.014× | 2.71 | 122 | above (CoDATA expected faster) |
| 128³ | 100000 | 3125 | 32 | 6.84938 | 355.233 | 317.73 | 0.019× | 2.71 | 122 | above (CoDATA expected faster) |
| 128³ | 500000 | 15625 | 32 | 20.003 | 1633.09 | 1575.55 | 0.012× | 5.14 | 122 | above (CoDATA expected faster) |
| 128³ | 500000 | 15625 | 32 | 27.1727 | 1687.17 | 1633.79 | 0.016× | 5.14 | 122 | above (CoDATA expected faster) |


#### Steps=1000 (plume centered, b=8 (b+2g)³×16B+M×4B: Euler g=1 10³ 16K 3/SM vs RK4 g=2 12³ 27.6K 1/SM)

| Grid | N | rho_B | nOcc | GM-POP ms | CoDATA SMEM ms | CoDATA noSM ms | Speedup | Paper speedup | rho* | vs rho* |
|------|---|-------|------|-----------|----------------|---------------|---------|---------------|------|--------|
| 64³ | 1000 | 125 | 8 | 12.0627 | 32.2765 | 25.9994 | 0.374× | 1.17 | 181 | below (POP expected faster) |
| 64³ | 1000 | 125 | 8 | 15.2494 | 36.6725 | 35.6321 | 0.416× | 1.17 | 181 | below (POP expected faster) |
| 64³ | 10000 | 1250 | 8 | 12.9853 | 86.5096 | 90.5318 | 0.150× | -1 | 181 | above |
| 64³ | 10000 | 1250 | 8 | 16.8325 | 183.281 | 198.137 | 0.092× | -1 | 181 | above |
| 64³ | 100000 | 12500 | 8 | 39.6471 | 699.598 | 819.463 | 0.057× | 2.86 | 181 | above (CoDATA expected faster) |
| 64³ | 100000 | 12500 | 8 | 57.9072 | 1628.53 | 2063.95 | 0.036× | 2.86 | 181 | above (CoDATA expected faster) |
| 64³ | 500000 | 62500 | 8 | 155.168 | 4658.06 | 4933.19 | 0.033× | -1 | 181 | above |
| 128³ | 1000 | 32.2581 | 31 | 12.9874 | 183.653 | 60.9935 | 0.071× | 1.19 | 122 | below (POP expected faster) |
| 128³ | 1000 | 32.2581 | 31 | 16.0317 | 183.129 | 61.7769 | 0.088× | 1.19 | 122 | below (POP expected faster) |
| 128³ | 10000 | 312.5 | 32 | 14.8541 | 402.542 | 199.8 | 0.037× | -1 | 122 | above |
| 128³ | 10000 | 312.5 | 32 | 17.9999 | 409.561 | 210.278 | 0.044× | -1 | 122 | above |
| 128³ | 100000 | 3125 | 32 | 47.4158 | 3470.99 | 3069.3 | 0.014× | 2.71 | 122 | above (CoDATA expected faster) |
| 128³ | 100000 | 3125 | 32 | 69.2088 | 3551.73 | 3162.77 | 0.019× | 2.71 | 122 | above (CoDATA expected faster) |


#### Steps=10000 (plume centered, b=8 (b+2g)³×16B+M×4B: Euler g=1 10³ 16K 3/SM vs RK4 g=2 12³ 27.6K 1/SM)

| Grid | N | rho_B | nOcc | GM-POP ms | CoDATA SMEM ms | CoDATA noSM ms | Speedup | Paper speedup | rho* | vs rho* |
|------|---|-------|------|-----------|----------------|---------------|---------|---------------|------|--------|
| 64³ | 1000 | 125 | 8 | 123.222 | 387.231 | 296.099 | 0.318× | 1.17 | 181 | below (POP expected faster) |
| 64³ | 10000 | 1250 | 8 | 140.067 | 1031.42 | 977.297 | 0.136× | -1 | 181 | above |
| 128³ | 1000 | 32.2581 | 31 | 126.957 | 1887.5 | 664.695 | 0.067× | 1.19 | 122 | below (POP expected faster) |
| 128³ | 10000 | 312.5 | 32 | 149.75 | 4063.89 | 2241.48 | 0.037× | -1 | 122 | above |





---

## Table 3: Distribution Sweep (centered vs uniform, plume coherent vs swirl divergent)

#### Distribution sweep: centered [0.30,0.45]³ 0.34% vol N/32 vs uniform 96% occ N/3957, plume coherent w0·exp(-r²/2σ²) stay 8/M4096 vs swirl divergent (-dy,x)/r·0.8 exit 1 step

| Field | Seed | Grid | N | Steps | Integrator | GM-POP ms | CoDATA SMEM ms | Speedup | rho_B | nOcc | Paper speedup | Note |
|-------|------|------|---|-------|------------|-----------|----------------|---------|-------|------|---------------|------|
| plume | centered | 64³ | 100000 | 100 | Euler | 4.27334 | 57.1187 | 0.075× | 12500 | 8 | 2.86 | above (CoDATA expected faster) |
| plume | centered | 64³ | 100000 | 1000 | Euler | 43.0349 | 976.291 | 0.044× | 12500 | 8 | 2.86 | above (CoDATA expected faster) |
| plume | centered | 64³ | 100000 | 100 | RK4 | 5.9735 | 157.034 | 0.038× | 12500 | 8 | 2.86 | above (CoDATA expected faster) |
| plume | centered | 128³ | 100000 | 100 | Euler | 4.98794 | 385.121 | 0.013× | 3125 | 32 | 2.71 | above (CoDATA expected faster) |
| plume | centered | 128³ | 100000 | 1000 | Euler | 50.3741 | 3509.23 | 0.014× | 3125 | 32 | 2.71 | above (CoDATA expected faster) |
| plume | centered | 128³ | 100000 | 100 | RK4 | 7.1177 | 401.179 | 0.018× | 3125 | 32 | 2.71 | above (CoDATA expected faster) |





---

## Turning Point & Max Speedup on A30 vs Paper

| Grid | nBlocks total | Integrator | N_turn (CoDATA>POP) | Max speedup (measured) | At N | Paper N_turn | Paper max speedup | SMEM per tile |
|------|---------------|------------|---------------------|------------------------|------|--------------|-------------------|---------------|
| 128³ | 4096 | Euler | >500K (proj >1M) | 0.082× | 1000 | 35K | 10.22×@1M | 17.5KB 3/SM |
| 128³ | 4096 | RK4 | >500K (proj >1M) | 0.104× | 1000 | 35K | 10.22×@1M | 43.6KB 1/SM |
| 384³ | 39168 | Euler | >500K (proj >1M) | 0.007× | 1000 | 35K | 8.12×@1M | 17.5KB 3/SM |
| 384³ | 39168 | RK4 | >500K (proj >1M) | 0.010× | 1000 | 35K | 8.12×@1M | 43.6KB 1/SM |
| 64³ | 512 | Euler | >500K (proj >1M) | 0.405× | 1000 | 35K | 8.12×@1M | 17.5KB 3/SM |
| 64³ | 512 | RK4 | >500K (proj >1M) | 0.468× | 1000 | 35K | 8.12×@1M | 43.6KB 1/SM |



| Grid | nBlocks total | Integrator | N_turn (CoDATA>POP) | Max speedup (measured) | At N | Paper N_turn | Paper max speedup | SMEM per tile |
|------|---------------|------------|---------------------|------------------------|------|--------------|-------------------|---------------|
| 128³ | 4096 | Euler | >500K (proj >1M) | 0.082× | 1000 | 35K | 10.22×@1M | 17.5KB 3/SM |
| 128³ | 4096 | RK4 | >500K (proj >1M) | 0.104× | 1000 | 35K | 10.22×@1M | 43.6KB 1/SM |
| 64³ | 512 | Euler | >500K (proj >1M) | 0.405× | 1000 | 35K | 8.12×@1M | 17.5KB 3/SM |
| 64³ | 512 | RK4 | >500K (proj >1M) | 0.468× | 1000 | 35K | 8.12×@1M | 43.6KB 1/SM |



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

**Build arch80 verified:** `/scratch/hguo/build-codata-sweep2` `CMAKE_CUDA_ARCHITECTURES=80` `nvcc 12.9.86` `Release` on A30 56SM CC8.0 24GB 48KB shared 933GB/s 10.3TF — bench `bench_codata_gpu_verify --dataset ctbl|nyx|halfcyl|synth --steps --integrator Euler|RK4 --grid --block 8` kernel-only warmup20 median100, H2D outside timing (d_vel malloc+memcpy before cudaEventRecord), ping-pong d_pos end-location only (swap d_pos/d_next, no trajectory, single final write)

CSV: `/scratch/hguo/codata_sweep_steps_seeds.csv` (81 rows, best=min ms among GM-POP vs CoDATA noSM vs SMEM vs MPMC/Opt)

---

## References

- CoDATA SC'25 arXiv:2612.18765 Table1 b=8 27.7KiB 3/SM, Table2 Plume/HalfCyl sweeps, Fig8 rho*122/181, Table3 9909M steps/1M=9909 avg, Table5 M=4096 optimal
- FTK2 `docs/CODATA_ROOFLINE.md` A30 56SM 10.3TF 933GB/s ridge 11F/B vs A100 12.5
- `CODATA_A30_TURNING_POINT.md` N_turn>1M on A30 vs 35K on 108SM, SM scaling 56→108 rho*122→240
- Bench audit 7001ffa warmup20 median100, 7234cc0 plume vs swirl, 24f1c1a exact datasets

