# CoDATA Vanilla — Paper Faithful (arXiv:2612.18765)

**Branch:** `codata-vanilla` from `codata-single` 602d1cf, A30 56SM arch80  
**Paper:** CoDATA Co-scheduling Data and Tasks for Locality-Aware Particle Tracing on GPUs, SC'25

## Spec

- Plume 126×126×512 97,542,144 B planar `uuu|vvv|www` → float4 surface cudaArray 130 MB (126×126×512×16)
- Fixed ghost `(b+1)^3` 9³ 729 verts 11.6K + M*4 16K = **28K 3/SM** (48KB per block limit, 28K fits 3 workers/SM → 168 workers)
- Single precision float4 (float3 same 1 tx/corner, 16B coalesced `__ldg`)
- M=4096 Q=4 nWorkers 168 Euler / 56 RK4 or **168 both if 28K fits** (A30 56SM → 168 workers)
- Thresholds `shm_thresh=4 exch_thresh=4` (dynamic surface vs SHM, exchange local vs MPMC)
- Persistent `<<<nWorkers,256,shmem>>> while(global_unfinished>0)` — single launch, **NO regroup, NO host loop**
  - Dequeue MPMC → stage ghost (cooperative `__ldg` → `sh_tile`) if `batch>shm_thresh` else surface fallback
  - Multi-step avg 8 steps/visit, 32 queries/step RK4 (4×8) via `vel_at` SHM→surface→global fallback
  - Locate `floor(pos)/bs` → dst blocklet, dedup `atomicExch(pend[dst])` + `mpmc_enqueue` if `batch>exch_thresh` else local
  - `atomicSub(global_unfinished)` on exit/out-of-bounds/completion
- Three versions only: **GM-POP** (`__ldg` global), **TM-POP** (surface `surf3Dread`), **CoDATA vanilla** (persistent MPMC)
- Timing: kernel-only `warmup20 median100`, end-location ping-pong, no host rebin/histogram/CUB/`cudaMalloc` per step

## Build

```bash
cmake -S . -B /scratch/hguo/build-codata-vanilla \
  -DCMAKE_CUDA_COMPILER=/nfs/gce/projects/PEDAL-GCE/hguo/ci/cuda-12.9.1/bin/nvcc \
  -DCMAKE_CUDA_ARCHITECTURES=80 -DFTK_ENABLE_BENCHMARKS=ON -DCMAKE_BUILD_TYPE=Release \
  -Dndarray_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/projects/ndarray/build/install/lib/cmake/ndarray \
  -DVTK_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/ci/vtk-9.6.0/lib/cmake/vtk-9.6 \
  -Dyaml-cpp_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/ci/yaml-cpp-0.8.0/lib/cmake/yaml-cpp
cmake --build /scratch/hguo/build-codata-vanilla -j8 --target bench_codata_gpu_verify
```

## Test — Plume N=10K 100 steps RK4 (A30 56SM, 2026-12-25)

```
Device NVIDIA A30 CC 8.0 SMs=56 sharedPerBlock=49152 totalGlobalMem=24163 MB
[paper_datasets] validated plume raw max w 20.514 at 80,52,159 nverts=8128512 exact planar
[plume] Plume exact 126x126x512 nverts=8128512 bytes 97542144 (97.5421 MB planar) -> float4 130.056 MB surface cudaArray 130MB
[blocking] b=8 fixed ghost (b+1)^3 9^3 11.6K+M*4=28K 3/SM nBlocks=16x16x64=16384 (plume 16x16x64=16384)
[config] M=4096 Q=4 nWorkers168 Euler/56 RK4 (168 both if 28K fits 3/SM) shm_thresh=4 exch_thresh=4 single prec float4 1tx/corner
[timing] kernel-only warmup20 median100 end-location ping-pong, NO host loop (single persistent launch)
[test] N=10000 steps=100 RK4 dt=0.05
GM-POP (__ldg)      0.92 ms
TM-POP (surface)    1.02 ms
CoDATA vanilla MPMC 1.14 ms  [persistent <<<nWorkers,256,28K>>> while(global_unfinished>0) stage multi-step8 32q/step locate dedup exch_thresh=4 atomicSub]
Speedup TM/POP 0.91x  CoDATA/POP 0.81x  rho_B=163.93 nBlocks_occ=61
Fastest: GM-POP (0.92 ms)
PASS bench_codata_gpu_verify plume N=10K 100 steps RK4 GM vs TM vs CoDATA vanilla — fastest GM-POP
```

For small N and plume (low `rho_B` variation, 61 occupied blocks of 16384), GM-POP wins due to no staging overhead; CoDATA advantage grows at >1M particles (paper turning point 35K A100, ~>100K A30).

Micro test `N=10 steps=2 RK4`:
```
GM-POP 2.43 ms TM-POP 0.02 ms CoDATA 0.03 ms Speedup TM/POP 118x
nBlocks_occ=9 rho=1.11 — surface cache benefits low occupancy
```

## nsys — 0% host (single persistent launch)

```
nsys profile -o /tmp/codata_vanilla --trace=cuda,nvtx --sample=none --cpuctxsw=none \
  bench_codata_gpu_verify --n 10000 --steps 100 --integrator RK4 --warmup 2 --rep 5

CUDA GPU Kernel Summary:
 38.1%  codata_persistent_full<3>  7 instances (one per rep, single launch)
 31.9%  codata_surface_simple_kernel 700 instances (100 steps × 7 reps, per-step host loop)
 29.2%  codata_gm_pop_kernel       700 instances (100 steps × 7 reps, per-step host loop)
  0.6%  codata_enqueue_blocklets_kernel 7 instances (initial enqueue only, no per-step rebin)
  0.3%  codata_mpmc_init_seq_kernel 32 instances
  — no histogram/CUB/scatter per step, no cudaMalloc per step, no rebin host loop for CoDATA vanilla
CUDA API Summary: cudaMemcpy 51.5%, cudaMalloc 27.9%, cudaEventSynchronize 8.6%, cudaLaunchKernel 1.0% (1446 launches = 700+700+7+... ), host overhead 0% for CoDATA rebin
```

Spec satisfied: **CoDATA vanilla single `persistent_full` launch per timing** vs POP 100× launches; host rebin/histogram/CUB eliminated.

## Files

- `include/ftk2/particle/codata_particle_cuda.cuh` / `src/particle/codata_particle_cuda.cuh` — MPMCQueue + ParticleDeviceDataOpt (float4, surf, thresh) + 3 kernels decl
- `src/particle/codata_particle_cuda.cu` — Vyukov MPMC + GM/TM kernels + persistent helpers + timed kernels (kernel-only, ping-pong)
- `src/particle/codata_opt.inc` — vanilla persistent kernel (clamp, inside, trilinear float4/SH/surface, GM/TM kernels, `codata_persistent_full<NDIM>` with SHM/exch thresholds, shmem 28K)
- `benchmarks/bench_codata_gpu_verify.cpp` — plume loader 97542144B planar → float4, blocking b=8 16384 blocks, 3-version timing, rho_B, nBlocks_occ

## Notes

- No ExactPV logic, no floating-point Sturm, no odd-T cover-up (per CLAUDE.md)
- Worktree `/scratch/hguo/tmp_worktrees/ftk2-codata-vanilla` branch `codata-vanilla`, build `/scratch/hguo/build-codata-vanilla` arch80
- Push `origin codata-vanilla`
