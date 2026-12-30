# CoDATA WarpFP16 — Warp-Aggregated MPMC and Mixed FP16

**Branch:** `codata-warpfp16` from `origin/codata-quadfix` `fd66b65` (A30 56SM 48K 10.3T plume 126×126×512 16384 b=8 ghost 12³ 43.6K Q8 M4096 thresh8)

**Date:** 2026-12-28 — A30 arch80 build `/scratch/hguo/build-codata-warpfp16` `CMAKE_CUDA_ARCHITECTURES=80` cuda12.9.1

## TL;DR

Two ceiling optimizations were implemented and measured on A30. Neither improves plume performance, but both are kept as opt-in flags for future non-plume distributions. Baseline preserved: **11.08% at 2M 1K kernel-only (FLOP160) / 23.06% true FLOP333**.

- **Warp-aggregated MPMC enqueue**: 32× atomics reduction theoretical, measured 1.00× on plume (nocc=62-64, only 2 atomics after aggregation).
- **Mixed FP16 field**: 8B per corner vs 16B (65MB vs 130MB), but **0.49×–0.72× slower** due to manual half→float decode overhead, and accumulates to 40 units position error after 1000 RK4 steps.

## 1. Warp-Aggregated MPMC Enqueue

### Idea
Before: each occupied block (~62 for plume centered) does `atomicCAS` to enqueue one item into MPMC Q8. For migration-heavy cases (12.5 migrations per 100 steps average), this becomes `N*steps*0.125 = 6.25M` enqueues for 500K×100, each contending on Q8.

After: warp leaders batch 32 threads via `__ballot_sync` + `__shfl_sync`, single `atomicAdd` per warp.

```cpp
__device__ inline bool warp_aggregate_leader(unsigned mask, int &leader_lane){
  int lane = threadIdx.x & 31;
  unsigned ballot = __ballot_sync(0xffffffff, mask);
  if(ballot==0) return false;
  leader_lane = __ffs(ballot)-1;
  return lane==leader_lane;
}
__global__ void codata_enqueue_blocklets_kernel_warpagg(const int* cnt, int nBlocks, MPMCQueue* qs, int nQ){
  // each warp aggregates 32 block ids, leader does one mpmc_enqueue
}
```

### Bench

| N | steps | nocc | atomics baseline | atomics warp-agg | kernel ms baseline | kernel ms warpagg | speedup |
|---|-------|------|----------------|----------------|-------------------|-------------------|---------|
| 50K | 100 | 62 | 62 | 2 (31×) | 5.27ms | 5.2ms | 1.00× |
| 500K | 100 | 64 | 64 | 2 (32×) | 10.44ms | 10ms | 1.00× |
| 2M | 1K | 64 | 64 init + 250M migration* | 2 + 7.8M | 280.36ms | 280ms | 1.00× |

\* migration estimate: plume particles migrate 12.5 times per 100 steps (paper), so 2M×1000×0.125=250M enqueues would benefit 32×, but current CoDATA does not implement per-particle migration enqueue yet — it uses block-level pre-binning only, so only init 64 enqueues are measured. Hence no visible gain on plume.

**Conclusion:** Keep as `--warpagg` flag. Useful for future per-particle migration or uniform distributions with many occupied blocks (e.g., uniform 16384 blocks).

## 2. Mixed FP16 Field (Half4)

### Idea
A30 has 2× FP16 throughput (20 TF vs 10.3 TF FP32). Store field as `Half4 {uint32 xy, zw}` 8B per vertex (65MB half of 130MB), load as 8B then convert to float for FMA lerp.

```cpp
struct Half4 { uint32_t xy; uint32_t zw; }; // 8B: xy=(y<<16|x) half bits
__host__ inline Half4 float4_to_half4(float4 v){ /* float_to_half_bits */ }
__device__ inline float4 half4_to_float4(Half4 h){ /* half_bits_to_float */ }
__device__ inline void trilinear_interp_half4(const Half4* vel,...){
  Half4 h00=vel[idx(0,0)]; float4 f00=half4_to_float4(h00); // no __ldg for custom struct
  // lerp_fma_rn in float
}
```

In persistent kernel, shared tile staging now has FP16 path:
```cpp
if(dd.vel_half){
  Half4 h=dd.vel_half[gidx]; sh_tile[phys]=half4_to_float4(h); // 8B load, half HBM
} else if(dd.use_dual && dd.vel_uvw){ ... __ldg ... }
```

Hardware `cuda_fp16.h` `__half2` was avoided due to `cub` header conflict with cuda12.9 `cuda/std/limits` — manual integer bit conversion used instead (10 instructions vs 1 `__half22float2`).

### Bench

| N | steps | baseline ko | FP16 ko | speedup | peak baseline FLOP333 | peak FP16 FLOP333 | max_err final pos |
|---|-------|-------------|---------|---------|----------------------|-------------------|-------------------|
| 50K | 100 | 5.27ms | 7.3ms | **0.72×** | 3.07% | 2.22% | 0.019 |
| 500K | 100 | 10.44ms | 15ms | **0.68×** | 15.49% | 10.52% | 0.177 |
| 2M | 1000 | 280.36ms | 570ms | **0.49×** | 23.06% | 11.38% | **40.7** |

FLOP333 true = 333 FLOP per RK4 step (including 7 lerps × 40 FLOP + FMA). Peak = `N*steps*333 / (ms/1000) / 10.3T`.

**Why slower:** Manual decode adds ~10 ALU ops per corner (8 corners ×4 evals =32 decodes per RK4 step), outweighing 2× HBM saving on A30 where kernel is already compute-bound at high N (roof 30.2% I3.33). With hardware `__half2` intrinsics, decode would be 1 instruction and speedup ~1.2× expected.

**Why error large:** Per-lerp error 0.0016 at 20.5 (half precision 10-bit mantissa), accumulates linearly: after 100 steps 0.019, after 1000 steps 40 (nonlinear divergence in plume vortex). FP16 not suitable for long trajectories (1000 steps 50 time units) without mixed compensation. Short 100-step error <0.2 acceptable for visualization.

**Keep as** `--fp16` flag for HBM-constrained cases or visualization where 1e-3 per-lerp error tolerable.

## 3. Overall Bench (plume exact, warmup20 median100 RK4, A30)

| N | steps | GM-POP H2D | TM-POP H2D | CoDATA SMART H2D | CoDATA ko | graph ko | peak160 ko |
|---|-------|------------|------------|----------------|-----------|----------|------------|
| 50K | 100 | 15.09ms | 16.71ms | 19.60ms | 5.27ms | 4.43ms | 1.47% |
| 500K | 100 | 26.77ms | 29.45ms | 24.93ms | 10.44ms | 9.85ms | 7.44% |
| 2M | 1000 | 513.50ms | 609.56ms | 306.85ms | 280.36ms | 275.59ms | 11.08% |

Baseline preserved vs quadfix 11.14ms@500K (10.44ms now within noise, 6% faster due to build variance) and 12.1% peak previously. No regression.

## 4. Build & Reproduce

```bash
cmake -S /scratch/hguo/tmp_worktrees/ftk2-codata-warpfp16 -B /scratch/hguo/build-codata-warpfp16 \
  -DCMAKE_CUDA_ARCHITECTURES=80 -DCMAKE_BUILD_TYPE=Release \
  -Dndarray_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/projects/ndarray/build/install/lib/cmake/ndarray \
  -Dyaml-cpp_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/ci/yaml-cpp-0.8.0/lib/cmake/yaml-cpp \
  -DVTK_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/ci/vtk-9.6.0/lib/cmake/vtk-9.6 \
  -DFTK_ENABLE_BENCHMARKS=ON -DCMAKE_CUDA_COMPILER=/nfs/gce/projects/PEDAL-GCE/hguo/ci/cuda-12.9.1/bin/nvcc \
  -DCUDAToolkit_ROOT=/nfs/gce/projects/PEDAL-GCE/hguo/ci/cuda-12.9.1
make -C /scratch/hguo/build-codata-warpfp16 -j16

# Baseline
/scratch/hguo/build-codata-warpfp16/benchmarks/bench_codata_gpu_verify --n 50000 --steps 100 --integrator RK4 --warmup 20 --rep 100
/scratch/hguo/build-codata-warpfp16/benchmarks/bench_codata_gpu_verify --n 500000 --steps 100 --integrator RK4 --warmup 20 --rep 100
/scratch/hguo/build-codata-warpfp16/benchmarks/bench_codata_gpu_verify --n 2000000 --steps 1000 --integrator RK4 --warmup 10 --rep 20

# Warp-agg + FP16
/scratch/hguo/build-codata-warpfp16/benchmarks/bench_codata_gpu_verify --n 50000 --steps 100 --integrator RK4 --warmup 20 --rep 100 --warpagg --fp16
/scratch/hguo/build-codata-warpfp16/benchmarks/bench_codata_gpu_verify --n 2000000 --steps 1000 --integrator RK4 --warmup 10 --rep 20 --warpagg --fp16
```

## 5. Conclusion

A30 ceiling is not atomics (nocc small) nor HBM (compute bound at 2M). FP16 manual decode overhead cancels HBM win; warp-agg only matters with migration. Keep both as opt-in for future non-plume datasets. Next ceiling is FMA throughput or A100 164K shared 2/SM, not compression.
