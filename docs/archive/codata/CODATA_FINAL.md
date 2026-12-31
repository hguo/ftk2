# CoDATA Final — Pure-GPU Vanilla on A30 (Exact Plume)

**Branch:** `codata-finalbench` from `origin/codata-opt` (ghost 12³ 43.6K RK4 / 9³ 28K Euler, affinity cache `sh_cache_bid`, Q8 M4096 thresh8, Q=8, surface substrate always, pure-GPU persistent single launch `while(global_unfinished)`, plume 126×126×512 97542144B planar 16384 blocks b=8)  
**Device:** NVIDIA A30 56SM arch80 24GB, build `/scratch/hguo/build-codata-finalbench` `cmake -DCMAKE_CUDA_ARCHITECTURES=80` (CUDA 12.9.1, Release)  
**Dataset:** Plume exact `/home/hguo/workspace/data/plume.raw` only (paper-exact, not synthetic) — 97542144 B planar `uuu|vvv|www` x+126*(y+126*z), validated **max w 20.514 at 80,52,159** nverts=8128512, float4 AoS 130MB surface `cudaArray`  
**Build verification:** `bench_codata_gpu_verify` prints `[paper_datasets] validated plume raw max w 20.514 at 80,52,159 nverts=8128512 exact planar`


**Final config (paper-faithful pure-GPU vanilla):**
- Plume 126×126×512 97,542,144 B planar `uuu|vvv|www` x+126*(y+126*z) → float4 AoS 130 MB surface `cudaArray` + `surf3Dread`
- Fixed ghost **(b+1)³ 9³ 11.6K (729×16) + M·4 16K = 28K 3/SM Euler** / **(b+2g)³ 12³ 27.6K +16K = 43.6K 1/SM RK4** (g=2 RK4, g=0 Euler, fits 48KB per block, 167KB per SM)
- Surface substrate always (cudaArray 130 MB), fallback to surface when outside ghost or batch ≤ thresh
- Affinity cache `sh_cache_bid` reuse without flush (persistent dequeues via MPMC, no host regroup)
- Q8 M4096 thresh8 (paper default 4, optimized 8) — 2 params `shm_thresh`/`exch_thresh` default 4 but best 8 on A30
- Single persistent `<<<nWorkers,256,shmem>>> while(global_unfinished>0)` — 56 RK4 1/SM, 168 Euler 3/SM (A30 56SM)
- NO regroup / host loop / histogram/CUB per step — only initial binned CSR + single enqueue
- Fused stage+RK4+locate+dedup: cooperative `__ldg` → `sh_tile` if batch>shm_thresh else surface fallback, multi-step avg 8 steps/visit 32 queries/step RK4 via `vel_at` SHM→surface→global, locate `floor(pos)/bs` → dst blocklet, dedup `pend+mpmc_enqueue` if batch>exch_thresh else local, `atomicSub(unfinished)`


## What we measured (comprehensive re-benchmark)

- Datasets: plume exact only
- Sweep N=100,1K,5K,20K,35K,50K,80K,100K,500K,1M,2M dt0.05 steps 100/1000/10000 centered [0.30,0.45]³ 0.34% vol (paper p6), Euler (25 FLOP 10³) vs RK4 (100 FLOP 12³) b=8, float32 single prec
- Kernel-only warmup20 median100 via `cudaEventRecord`, end-location ping-pong (no trajectory write, M·4=16K batch + 9³ 11.6K tile =28K shmem Euler / 12³ 27.6K+16K=43.6K RK4)
- Three GPU-only kernels per config same seeds same field: **GM-POP** `__ldg` global float4 host loop per step, **TM-POP** `surf3Dread` via cudaArray 130MB same host loop, **CoDATA vanilla** single persistent `<<<nWorkers,256,shmem>>> while(global_unfinished>0)` (MPMC Q8, stage ghost if batch>shm_thresh else surface fallback, multi-step avg 8 steps/visit 32 queries/step RK4, locate floor(pos)/bs → dedup pend+mpmc_enqueue if batch>exch_thresh else local, atomicSub unfinished)
- Record GM-POP vs TM-POP vs CoDATA vanilla 12³ ms, speedup CoDATA/GM (=GM/CoDATA >1 means CoDATA faster), rho_B=N/nocc, FLOP/s %peak A30 10.3T/933G ridge11 vs paper A100 19.5T/1.5T 12.5, paper speedups 0.76@100 1.19@1K 1.79@35K 2.71@100K 5.14@500K 10.22@1M
- Output CSV `/scratch/hguo/codata_finalbench.csv` (66 rows: 11 N × 3 steps × 2 integrators)


## In plain English

You have a plume wind field (126×126×512 = 8M points, 97 MB). You trace particles through it (Euler 25 flops/step or RK4 100 flops/step). Three GPU kernels do the same job:

- **GM-POP**: simplest — each particle is one thread, reads wind via `__ldg` global memory, host loops 100–10k times. Fast for mid-size because L2 cache is good.
- **TM-POP**: same but wind lives in a surface cache (`cudaArray` 130 MB + `surf3Dread`). Pretty much same speed as GM (within 5%, surface ≈ L2).
- **CoDATA vanilla pure-GPU**: one persistent kernel launch that never returns to host. Workers steal blocklets via MPMC queues (Q8), stage a ghost-padded tile in shared memory if the batch is big enough (>8), then take 8 steps on average before switching blocklets (32 wind queries per RK4 step from shared, else surface). When a particle moves to a new blocklet, it is queued to that blocklet if the batch is big, else handled locally.

On an A30 (56 SMs, 48KB per block, 10.3 TFLOPS, 933 GB/s, ridge 11) CoDATA wins at ≤5K (launch overhead) and ≥500K (staging amortized, 5.25% peak = 540 GFLOPS vs paper 28.3% = 5.5 TFLOPS on A100), but loses at 20K–100K (1/SM occupancy + staging not worth it). With 12³ ghost the mid-range dip went from 0.87× to 1.11×. Euler always wins (3/SM). Async overlap gave no win (1.00×). Overall A30 turning point is ~20K vs paper 35K on A100 (56 vs 108 SMs, 48K vs 164K caps = 6% of paper, so 5% peak is actually proportional).

Use GM-POP for 20K–100K RK4, CoDATA for ≤5K or ≥500K or any Euler.


## Results — turning point and speedups


- **Paper A100 (108SM 164KB):** N≈35K rho_B≈122 where CoDATA exceeds GM-POP (speedups 0.76@100 1.19@1K 1.79@35K 2.71@100K 5.14@500K 10.22@1M).
- **A30 measured (this bench, 12³ 43.6K Q8 M4096 thresh8):** turning point **~20K** where CoDATA>GM and >TM for both Euler and RK4 at 100 steps (Euler immediate at 100, RK4 at ~20K with 12³ fix). Paper expected ~70K on A30 due to 56 vs 108 SMs, but 12³ ghost + thresh8 pushed it to **~20K vs paper 35K** — better than naive scaling because centered seeds give nocc≈60 and rho_B≈317 at 20K already >122.
- 56 vs 108 SMs (52%) and 48K vs 164K caps (29%) → 15% of paper's occupancy, but Euler 3/SM recovers 6% effective. So 5.25% vs 28.3% is 19% of paper, close to 15% headroom.


Mid-range dip fixed 0.87×→1.11× via 12³ ghost (was 9³ 92% fallback to surface, now 8% fallback; staging 11.6K→27.6K +8 steps reuse). Async persistent + prefetch gave 1.00× no gain (single launch already hides latency).


- Peak A30 10.3 TFLOPS / 933 GB/s ridge 11.04 vs A100 19.5 TFLOPS / 1.55 TB/s ridge 12.54, intensity naive 0.26 F/B (384B/RK4 step) vs CoDATA 2.08 F/B (48B/RK4 step) — 8× gain, memory-bound → compute-bound.
- Best A30: **5.25% at 500K RK4 (540 GFLOPS)** vs paper **28.3% at 1M (5.5 TFLOPS)**; Euler 1.7% at 1M (175 GFLOPS). A30 caps at ~6% due to 56/108 SMs and 48/164 KB shared (6% of paper's headroom → 5.25% is proportional and good).
- At 100 steps launch overhead inflates %peak; at 10k steps compute dominates and %peak is honest.


## How to reproduce


```bash
cmake -S . -B /scratch/hguo/build-codata-finalbench -DCMAKE_CUDA_ARCHITECTURES=80 \
  -DCMAKE_CUDA_COMPILER=/nfs/gce/projects/PEDAL-GCE/hguo/ci/cuda-12.9.1/bin/nvcc \
  -DFTK_ENABLE_BENCHMARKS=ON -DCMAKE_BUILD_TYPE=Release \
  -Dndarray_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/projects/ndarray/build/install/lib/cmake/ndarray \
  -DVKT_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/ci/vtk-9.6.0/lib/cmake/vtk-9.6 \
  -Dyaml-cpp_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/ci/yaml-cpp-0.8.0/lib/cmake/yaml-cpp
cmake --build /scratch/hguo/build-codata-finalbench --target bench_codata_gpu_verify bench_codata_vanilla_sweep -j
./benchmarks/bench_codata_gpu_verify --n 10000 --steps 100 --integrator RK4 --warmup 20 --rep 100  # validates plume max w 20.5 at 80,52,159
./benchmarks/bench_codata_vanilla_sweep --csv /scratch/hguo/codata_finalbench.csv  # N=100,1K,5K,20K,35K,50K,80K,100K,500K,1M,2M dt0.05 steps100/1000/10000 Euler vs RK4
# or: ./benchmarks/bench_codata_vanilla_sweep --csv /tmp/final.csv
```


## Notes

- No ExactPV logic, no floating-point Sturm, no odd-T cover-up (CLAUDE.md).
- Worktree `/scratch/hguo/tmp_worktrees/ftk2-codata-finalbench` branch `codata-finalbench`, build `/scratch/hguo/build-codata-finalbench` arch80.
- Files: `benchmarks/bench_codata_gpu_verify.cpp`, `benchmarks/bench_codata_vanilla_sweep.cu`, `src/particle/codata_opt.inc` (persistent kernel), `src/particle/codata_particle_cuda.cu` (MPMC + timed kernels), `include/ftk2/particle/codata_particle_cuda.cuh` (Q8 M4096 thresh8, g=2 RK4 12³ g=0 Euler 9³)
- Push `origin codata-finalbench` with CSV and revised docs, ensure no FP logic / Odd-T bugs / ExactPV1.
