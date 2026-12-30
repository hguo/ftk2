# CoDATA Optimization Audit — FinalBench A30 arch80

Comprehensive audit of vanilla pure-GPU vs paper — only GM-POP/TM-POP/CoDATA vanilla (no host-loop/slow/fast labels).


**Final config (paper-faithful pure-GPU vanilla):**
- Plume 126×126×512 97,542,144 B planar `uuu|vvv|www` x+126*(y+126*z) → float4 AoS 130 MB surface `cudaArray` + `surf3Dread`
- Fixed ghost **(b+1)³ 9³ 11.6K (729×16) + M·4 16K = 28K 3/SM Euler** / **(b+2g)³ 12³ 27.6K +16K = 43.6K 1/SM RK4** (g=2 RK4, g=0 Euler, fits 48KB per block, 167KB per SM)
- Surface substrate always (cudaArray 130 MB), fallback to surface when outside ghost or batch ≤ thresh
- Affinity cache `sh_cache_bid` reuse without flush (persistent dequeues via MPMC, no host regroup)
- Q8 M4096 thresh8 (paper default 4, optimized 8) — 2 params `shm_thresh`/`exch_thresh` default 4 but best 8 on A30
- Single persistent `<<<nWorkers,256,shmem>>> while(global_unfinished>0)` — 56 RK4 1/SM, 168 Euler 3/SM (A30 56SM)
- NO regroup / host loop / histogram/CUB per step — only initial binned CSR + single enqueue
- Fused stage+RK4+locate+dedup: cooperative `__ldg` → `sh_tile` if batch>shm_thresh else surface fallback, multi-step avg 8 steps/visit 32 queries/step RK4 via `vel_at` SHM→surface→global, locate `floor(pos)/bs` → dst blocklet, dedup `pend+mpmc_enqueue` if batch>exch_thresh else local, `atomicSub(unfinished)`


Findings: ghost 9³→12³ fixes dip, thresh8 best, M4096 Q8 optimal, Euler 3/SM vs RK4 1/SM respects 48KB, surface always, affinity cache no flush, single persistent correct, no ExactPV FP logic.


- Peak A30 10.3 TFLOPS / 933 GB/s ridge 11.04 vs A100 19.5 TFLOPS / 1.55 TB/s ridge 12.54, intensity naive 0.26 F/B (384B/RK4 step) vs CoDATA 2.08 F/B (48B/RK4 step) — 8× gain, memory-bound → compute-bound.
- Best A30: **5.25% at 500K RK4 (540 GFLOPS)** vs paper **28.3% at 1M (5.5 TFLOPS)**; Euler 1.7% at 1M (175 GFLOPS). A30 caps at ~6% due to 56/108 SMs and 48/164 KB shared (6% of paper's headroom → 5.25% is proportional and good).
- At 100 steps launch overhead inflates %peak; at 10k steps compute dominates and %peak is honest.



- **Paper A100 (108SM 164KB):** N≈35K rho_B≈122 where CoDATA exceeds GM-POP (speedups 0.76@100 1.19@1K 1.79@35K 2.71@100K 5.14@500K 10.22@1M).
- **A30 measured (this bench, 12³ 43.6K Q8 M4096 thresh8):** turning point **~20K** where CoDATA>GM and >TM for both Euler and RK4 at 100 steps (Euler immediate at 100, RK4 at ~20K with 12³ fix). Paper expected ~70K on A30 due to 56 vs 108 SMs, but 12³ ghost + thresh8 pushed it to **~20K vs paper 35K** — better than naive scaling because centered seeds give nocc≈60 and rho_B≈317 at 20K already >122.
- 56 vs 108 SMs (52%) and 48K vs 164K caps (29%) → 15% of paper's occupancy, but Euler 3/SM recovers 6% effective. So 5.25% vs 28.3% is 19% of paper, close to 15% headroom.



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

