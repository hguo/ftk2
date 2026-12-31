# CoDATA Bottleneck — A30 56SM 48KB vs A100 108SM 164KB

Bottleneck is shared per block 48K and SMs 56 vs 108 (52%) — caps at 6% of paper (48/164=29% ×52%=15% but Euler 3/SM recovers to 19% → 5.25% vs 28.3% = 18% proportional, good). HBM BW 933 vs 1555 (60%) also caps, ridge 11 vs 12.5. CoDATA moves 0.26→2.08 F/B 8× but still memory-bound at low rho on A30.


**Final config (paper-faithful pure-GPU vanilla):**
- Plume 126×126×512 97,542,144 B planar `uuu|vvv|www` x+126*(y+126*z) → float4 AoS 130 MB surface `cudaArray` + `surf3Dread`
- Fixed ghost **(b+1)³ 9³ 11.6K (729×16) + M·4 16K = 28K 3/SM Euler** / **(b+2g)³ 12³ 27.6K +16K = 43.6K 1/SM RK4** (g=2 RK4, g=0 Euler, fits 48KB per block, 167KB per SM)
- Surface substrate always (cudaArray 130 MB), fallback to surface when outside ghost or batch ≤ thresh
- Affinity cache `sh_cache_bid` reuse without flush (persistent dequeues via MPMC, no host regroup)
- Q8 M4096 thresh8 (paper default 4, optimized 8) — 2 params `shm_thresh`/`exch_thresh` default 4 but best 8 on A30
- Single persistent `<<<nWorkers,256,shmem>>> while(global_unfinished>0)` — 56 RK4 1/SM, 168 Euler 3/SM (A30 56SM)
- NO regroup / host loop / histogram/CUB per step — only initial binned CSR + single enqueue
- Fused stage+RK4+locate+dedup: cooperative `__ldg` → `sh_tile` if batch>shm_thresh else surface fallback, multi-step avg 8 steps/visit 32 queries/step RK4 via `vel_at` SHM→surface→global, locate `floor(pos)/bs` → dst blocklet, dedup `pend+mpmc_enqueue` if batch>exch_thresh else local, `atomicSub(unfinished)`


Mid-range dip fixed 0.87×→1.11× via 12³ ghost (was 9³ 92% fallback to surface, now 8% fallback; staging 11.6K→27.6K +8 steps reuse). Async persistent + prefetch gave 1.00× no gain (single launch already hides latency). — bottleneck was fallback surface reads (92% queries) due to undersized ghost, not compute.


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

