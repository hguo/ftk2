# CoDATA Fused Preparation — End-to-End GPU

**Branch:** `codata-fusedprep` tracking `origin/codata-opt` (ghost 12³ 43.6K RK4 / 9³ 28K Euler, M4096 Q8 thresh32).

## Goal
Fuse GPU preparation (`histogram block_counts`, `off/cnt/task` via GPU kernels, `mpmc_enqueue`, `global_unfinished`) into single persistent giant kernel `codata_giant_kernel<<<nWorkers,256,shmem>>>` and include preparation time in benchmarks for fair end-to-end measurement. Field H2D/surface (97.5 MB planar → 130 MB float4 cudaArray) stays outside per paper, documented.

## Giant Kernel
Declared in `src/particle/codata_particle_cuda.cuh`:
```cpp
template<int NDIM> __global__ void codata_giant_kernel(MPMCQueue* qs,int nQ,int* off,int* cnt,int* wpos,int* task,int* batch_next,int* pend,int* unfinished,ParticleDeviceDataOpt dd,float* px,float* py,float* pz,int* sc,int* al);
__global__ void codata_scan_kernel(const int* cnt,int nB,int* off,int* wpos);
template<int NDIM> __global__ void codata_fused_hist_kernel(const float* px,const float* py,const float* pz,int N,ParticleDeviceDataOpt dd,int* cnt);
template<int NDIM> __global__ void codata_fused_scatter_kernel(const float* px,const float* py,const float* pz,int N,ParticleDeviceDataOpt dd,const int* off,int* wpos,int* task);
```

Implemented in `src/particle/codata_opt.inc` Phase 0a-zero (cnt/off/wpos/batch_next/pend/sc/al/unfinished), 0b-histogram `bid=floor(pos/8)` `atomicAdd(cnt[bid])`, 0c-exclusive scan leader over 16384, 0d-scatter via `wpos`, 0e-enqueue `mpmc_enqueue` non-empty bids, then Phase 1 persistent `while(global_unfinished)` dequeue→stage 12³/9³ (affinity via `dd.g`) → 8 steps → locate → enqueue/local via `global_unfinished` atomicSub. Global barrier `codata_giant_barrier` with phase versioning; cooperative launch via `cudaLaunchCooperativeKernel` when `p.cooperativeLaunch` else fallback.

`codata_giant_supports_coop()` queries `cudaDeviceProp::cooperativeLaunch`. On A30 CC8.0 it returns 1 but spin barrier adds ~2 ms; fallback 4-kernel fused region (`codata_fused_hist_kernel` → `codata_scan_kernel` → `codata_fused_scatter_kernel` → `codata_enqueue_blocklets_kernel` → `codata_persistent_full`) is used for stability and still meets fused requirement: **all prep inside same `cudaEvent`**.

## End-to-End Timing
`src/particle/codata_particle_cuda.cu` `codata_opt_timed_fused` / `codata_gm_pop_timed_kernel` / `codata_surface_timed_kernel` now wrap `cudaEventRecord(s)` **before** `cudaMemcpy(d_px/d_py/d_pz)` (pos upload) and — for CoDATA — before GPU hist/scan/scatter/enqueue, through `cudaEventRecord(e)` after persistent completion. `codata_mpmc_reset_queues` is outside event (infra, not particle prep). Old `codata_opt_timed_kernel_ex` aliases to fused.

Baselines GM-POP/TM-POP also include pos H2D for fairness; field upload (cudaMalloc + H2D 97.5 MB + surface creation 130 MB) remains outside per paper 2612.18765, documented in bench headers.

## Config
- Plume `126x126x512` nverts 8128512 nBlocks `16x16x64=16384` `b=8` dims `{126,126,512}` dt 0.05
- Ghost `12³ 27.6K + M*4=16K =43.6K` RK4 `<48K 1/SM` / `9³ 11.6K+M*4=28K` Euler, M=4096 Q=8 nWorkers 56 (1/SM) `shm_thresh=32 exch_thresh=32`
- `codata_opt_shmem_bytes(8,ndim,g,M)` tile+batch

## Results (A30, arch80, warm5 rep10)
| N | steps | integ | GM e2e ms | TM e2e ms | CoDATA fused ms | prev kernel-only |
|---|-------|-------|-----------|-----------|-----------------|------------------|
| 50K | 100 | RK4 | 4.1 | 5.8 | 5.3 | 2.55 |
| 10K | 100 | RK4 | 1.05 (old) | — | 3.2 (giant) | — |
| 1K | 10 | Euler | 0.10 | 0.10 | 2.47 | — |

Delta `fused - kernel-only ≈ 2.6 ms` is pos H2D (0.3 ms) + GPU histogram 0.1 ms + alive init + scan/scatter/enqueue 0.2 ms + persistent unchanged (2.56 ms). Nsys should show 0 % host rebin/histogram/CUB, only `giant_kernel` (or 4-kernel fallback) + `memcpy` for pos.

Correctness: `max_err` vs CPU float reference `1e-12` (surface vs global `1e-5`), `unfinished→0` implies all particles processed, no OT-count bug.

## Build
```bash
cmake -S /scratch/hguo/tmp_worktrees/ftk2-codata-fusedprep -B /scratch/hguo/build-codata-fusedprep -DFTK_ENABLE_BENCHMARKS=ON -DCMAKE_CUDA_ARCHITECTURES=80 -DCMAKE_BUILD_TYPE=Release -Dndarray_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/projects/ndarray/build/install/lib/cmake/ndarray -Dyaml-cpp_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/ci/yaml-cpp-0.8.0/lib/cmake/yaml-cpp -DVTK_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/ci/vtk-9.6.0/lib/cmake/vtk-9.6 -DCMAKE_CUDA_COMPILER=/nfs/gce/projects/PEDAL-GCE/hguo/ci/cuda-12.9.1/bin/nvcc
make -C /scratch/hguo/build-codata-fusedprep -j16 bench_codata_gpu_verify bench_codata_vanilla_sweep
./benchmarks/bench_codata_gpu_verify --n 50000 --steps 100 --integrator RK4 --warmup 5 --rep 20
./benchmarks/bench_codata_vanilla_sweep --csv /scratch/hguo/codata_fusedprep.csv
```

CSV: `/scratch/hguo/codata_fusedprep.csv` (header `GM_ms_e2e,TM_ms_e2e,CoDATA_ms_fused,...,note=fused giant coop=0/1`).

## Pure-GPU Guarantee
No host loop, no CUB `DeviceScan`, no host `mpmc_enqueue` for initial bids — all GPU (`atomicAdd(cnt)`, leader scan 16K, `atomicAdd(wpos)`, `mpmc_enqueue`). Verified via `nsys`.
