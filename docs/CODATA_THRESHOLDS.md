# CoDATA Dynamic Thresholds — SHM vs Surface and Exchange vs Local (A30 arch80)

**Branch:** `codata-dynamic` from `codata-texture` (602d1cf) — plume 126×126×512 97.5MB float4 AoS, 16×16×64=16384 blocks b=8  
**Device:** A30 24GB arch80 56 SM 48KB shared/block, Q4 nWorkers 168 Euler / 56 RK4 live MPMC no regroup, single persistent launch, kernel-only warmup20 median100  
**Paper:** [CoDATA SC'25 arXiv:2612.18765](https://arxiv.org/abs/2612.18765) Sec4.1

## Substrate

CUDA surface is always substrate: host creates `cudaArray 126×126×512 float4` + `cudaSurfaceObject_t` once per run (`codata_surface_create`), device reads via `surf3Dread` for all CoDATA paths. `__ldg` global field path removed for CoDATA (kept for GM-POP/TM-POP baselines separate). Surface fallback for out-of-ghost and tail `<M=4096`.

Fixed ghost `(b+1)³ 9³`: tile `9³*16=11664` + `M*4=16384 =>28048` fits 3/SM, single-prec float3/float4, plume 16×16×64=16384 blocks.

## Two Thresholds (default both 4)

Exposed as `ParticleDeviceDataOpt.shm_thresh` / `exch_thresh`, device constants `d_codata_shm_thresh` / `d_codata_exch_thresh`, host API:

```cpp
void codata_opt_set_thresholds(int shm_thresh, int exch_thresh); // default (4,4)
void codata_opt_get_thresholds(int &shm_thresh, int &exch_thresh);
```

- `shm_threshold` (default 4): SHM vs surface. If `batch > shm_threshold` use cooperative shared staging of `(b+1)³` tile (`float4` 11.6K), else direct `surf3Dread` (no `__syncthreads` staging overhead). Tail batches `<M` and sparse blocks avoid staging.

- `exchange_threshold` (default 4): exchange vs local. If `batch > exchange_threshold` when particle leaves block, enqueue `dst` via `atomicExch(&block_pending[dst],1)==0` + `mpmc_enqueue(dst)` (Vyukov Q4), else keep locally (no queue, thread continues with surface `vel_at_surf` until completion regardless of crossings per paper — avoids MPMC contention for sparse blocks).

Both default 4 for parameter sweep; sweep range `[0,64]` step 1 (0=always SHM/always exchange, large=never).

## Kernel Logic (`codata_opt.inc:codata_persistent_full`)

```cpp
int shm_thresh = dd.shm_thresh, exch_thresh = dd.exch_thresh;
bool do_shm = (batch > shm_thresh) && (tile_n*sizeof(float4) <= 49152);
if(do_shm) cooperative stage tile;
__syncthreads();
batch load;

// inside particle loop: vel_at_sh checks do_shm, else surf
// on dst != bid: if(batch > exch_thresh) enqueue else local surf loop to completion
```

## Bench Flags

```
--shm-thresh N  --exch-thresh N   (default both 4)
```

`bench_codata_gpu_verify --dataset plume --n 10000 --steps 100 --integrator RK4 --opt --shm-thresh 4 --exch-thresh 4 --warmup 20 --repeats 100`

CSV/MD report `shm_thresh`/`exch_thresh` per run; kernel-only `cudaEventRecord` median.

## Sweep Plan

N=1K/10K/100K/500K steps100/1000 plume exact 16384 blocks, b=8 RK4 dt=0.05. Sweep `shm_thresh∈{0,4,8,16,32,64}` × `exch_thresh∈{0,4,8,16,32,64}` (36 combos), report fastest per N: expect small `shm_thresh` hurts sparse N (staging overhead), large `exch_thresh` helps sparse (local avoids MPMC), large N both low (amortize).

## Build

```bash
cmake -S . -B /scratch/hguo/build-codata-dynamic -DCMAKE_CUDA_ARCHITECTURES=80 -DCMAKE_CUDA_COMPILER=/nfs/gce/projects/PEDAL-GCE/hguo/ci/cuda-12.9.1/bin/nvcc -DFTK_ENABLE_BENCHMARKS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build /scratch/hguo/build-codata-dynamic -j4 --target bench_codata_gpu_verify
./build/benchmarks/bench_codata_gpu_verify --dataset plume --n 10000 --steps 100 --integrator RK4 --opt --shm-thresh 4 --exch-thresh 4
```

Live MPMC Q4 nWorkers 168/56, no regroup, 48KB shared, float32.
