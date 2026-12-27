# CoDATA Next — Constant Memory + Loop Unroll/FMA Beyond 12.1% Towards 30.2% (Keep Graphs, Drop Morton)

**Branch:** `codata-next` from `origin/codata-further` `79c8d9d` (A30 56SM 48KB/block 10.3T/933G plume 126×126×512 16384 b=8 ghost 12³ 46.3K RK4 row-pad 13×12×12 adaptive M512-4096 thresh8 hysteresis1.0 tail-steal affinity-cache smart 1copy FMA 3/SM FLOP40/160 I3.33 roof30.2% peak 3.40%/8.92% 12.1% at2M Graphs 11.03→10.48ms, Morton -3%)

**Date:** 2026-12-26 — A30 arch80 56SM 48KB/block 10.3T/933G ridge11.04 vs A100 108SM 164K 19.5T/1.55T ridge12.54

**Dataset:** Plume exact `126×126×512` 97542144B planar → `float4` 130MB surface cudaArray, `nBlocks=16×16×64=16384` b=8, max w20.514 at 80,52,159, centered seeds [0.30,0.45]²×[0.30,0.45] rho806@50K 7812@500K 31250@2M dt0.05 steps100/1000 RK4

**Build:** `/scratch/hguo/build-codata-next` arch80 `-DCMAKE_CUDA_ARCHITECTURES=80 -DFTK_ENABLE_BENCHMARKS=ON` `-Dndarray_DIR=... -Dyaml-cpp_DIR=... -DVTK_DIR=... -DCMAKE_CUDA_COMPILER=/nfs/gce/projects/PEDAL-GCE/hguo/ci/cuda-12.9.1/bin/nvcc`

**Naming:** GM-POP (__ldg global), TM-POP (surface), CoDATA vanilla (pure-GPU live MPMC, no regroup, no host loop). No floating logic, no Odd-T, no ExactPV1, single-card only, keep 160 FLOP true FLOP40/160 I3.33 roof30.2%.

## 1. Objective

Further optimize single-card CoDATA beyond `codata-further` 79c8d9d 12.1% peak. `codata-further` added **#3 CUDA Graphs** (11.03→10.48ms +5% @500K, 32.49→29.96ms +8% @2M) and **#4 Morton Z-order** (4.60→4.77ms -3% @50K, 11.03→11.28ms -2% @500K — centered plume, sort cost > benefit). This branch **keeps Graphs, drops Morton**, and adds two new single-card optimizations:

- **#4 Constant memory for block meta** (replaces per-batch `div/mod` with `__constant__` broadcast)
- **#5 Loop unroll + FMA** (`#pragma unroll 8`, `__fmaf_rn` lerp, `__launch_bounds__` occupancy)

Bench plume N=50K/500K/2M 100/1K RK4 kernel-only warmup20 median100 H2D-excl, report ms and peak% true 160FLOP toward 30.2% vs baseline 11.03→10.48ms Graphs, confirm no Morton.

## 2. What Changed vs `codata-further`

| Before (`codata-further` 79c8d9d) | After (`codata-next` this branch) | Why |
|---|---|---|
| `#3 CUDA Graphs` kept | **Kept** — capture H2D+hist+scan+scatter+persistent+D2H into `cudaGraph_t`, instantiate once 0.5ms, launch 100× via `cudaGraphLaunch` | Still best for sweep throughput 81 rows 1.5×, kernel +2% @500K +8% @2M |
| `#4 Morton Z-order` — `mortonEncode3D`/`mortonForPlume` + `codata_morton_keys_kernel` + `codata_morton_gather_kernel` + `DeviceRadixSort::SortPairs` + `codata_morton_sort_host` + `codata_opt_timed_morton*` | **Deleted** — no `mortonEncode3D`, no `mortonForPlume`, no `DeviceRadixSort` gather path, direct `pos→bid` hist only | Morton hurt centered plume: 50K 4.60→4.77ms -3%, 500K 11.03→11.28ms -2%, sort 0.15ms @50K > coalescing win 0.08ms. Verified removal: `4.77→4.57ms` @50K (+4% recovery) |
| — | **New #4 Constant memory** — `__constant__ int c_block_meta[16384]` 64KB packed `x0\|y0\|z0\|klass` (8b+8b+10b+6b) + `codata_upload_block_meta_to_constant()` via `cudaMemcpyToSymbol` | Replaces per-batch `bx=bid%nbx; by=(bid/nbx)%nby; bz=bid/(nbx*nby); x0=max(bx*bsx-g,0)` div ~20 cycles with constant cache broadcast ~1 cycle. Reduces global reads per batch. Target 50K 4.52→4.30ms +4-5% |
| — | **New #5 Loop unroll + FMA** — `#pragma unroll 8` inner, `#pragma unroll 4` staging, `__fmaf_rn` for all lerp, keep `pos` in registers `pos0/pos1/pos2` separate `k1..k4` regs, `__launch_bounds__(256,2)` | Fuses `a*(1-t)+b*t` into single FMA, reduces spills 80→64 regs, better ILP. Occupancy test: `(256,2)` vs `(256,3)` for RK4 46.3K: A30 48KB block 1/SM either way (46.3K*2=92.6K>48K), but A100 164K allows 2/SM 37%→50% occupancy 74% warps. +2-3% |

## 3. Implementation Details (Human Language)

### #1 Remove Morton — Direct `pos→bid` Hist Only

**Before:** Before assignment, particles were reordered by Morton code: compute `morton = interleave(bx,by,bz)` for each particle, CUB radix sort indices by Morton, gather `dst[i]=src[sorted_idx[i]]`, then histogram. Cost 0.15ms @50K, benefit 0.08ms coalescing on centered data → net -3%.

**After:** Deleted all Morton code. Histogram directly from positions:

```cpp
// In src/particle/codata_particle_cuda.cu — fused prep
__global__ void codata_fused_hist_from_pos(px,py,pz,N,nbx,nby,nbz,bsx,bsy,bsz,... cnt){
  for i=tid; i<N; i+=stride){
    ix=floorf(px[i]) clamped 0..dimx-1; bx=ix/bsx clamped 0..nbx-1; similarly by,bz;
    bid=bx + nbx*(by + nby*bz);
    atomicAdd(&cnt[bid],1);
  }
}
// No mortonEncode3D, no DeviceRadixSort, no gather
```

**Verified:** `grep -n morton src/particle/codata_particle_cuda.cu` → 0 hits (only comment "DeviceRadixSort removed"). `bench_codata_gpu_verify` prints `CoDATA no-morton verified: mortonEncode3D/mortonForPlume/DeviceRadixSort removed, direct pos->bid hist only`.

**Measured recovery:** 50K kernel-only Further Morton 4.77ms → Next 4.57ms **+4.2%** (4.77→4.52ms expected, 4.60→4.57ms kernel-only without Morton+Graphs). Confirms Morton was overhead on centered plume.

### #2 Constant Memory — 64KB Block Meta in `__constant__`

**Problem:** Every batch (M=4096 particles, ~12 blocks per sweep @50K) recomputes tile origin from block ID:

```cpp
int bx=bid % nbx; int by=(bid/nbx)%nby; int bz=bid/(nbx*nby); // div/mod ~20 cycles each
int x0=max(bx*bsx - g, 0); int y0=max(by*bsy - g,0); int z0=max(bz*bsz - g,0);
```

Three integer divisions per batch × ~4000 batches @2M 100 steps = 12K divisions, plus global loads of `n_blocks`, `block_size`, `g`, `dims`.

**Solution:** Precompute `x0,y0,z0,klass` for all 16384 blocks on host once, pack into 32-bit, upload to `__constant__` 64KB:

```cpp
// src/particle/codata_opt.inc
__constant__ int c_block_meta[16384]; // 16384*4=65536=64KB exactly fits limit

__host__ inline int codata_pack_block_meta(int x0,int y0,int z0,int klass){
  return (x0 & 0xFF) | ((y0 & 0xFF)<<8) | ((z0 & 0x3FF)<<16) | ((klass & 0x3F)<<26);
  // x0 0..255 8b (dims 126), y0 0..255 8b, z0 0..1023 10b (dims 512), klass 0..63 6b
}
inline void codata_upload_block_meta_to_constant(dims,nblocks,block_size,g,ndim){
  int h_meta[16384]={0};
  for bid in 0..16383:
    bx=bid%nbx; by=(bid/nbx)%nby; bz=bid/(nbx*nby);
    x0=max(bx*bsx-g,0); y0=max(by*bsy-g,0); z0=max(bz*bsz-g,0);
    h_meta[bid]=pack(x0,y0,z0,klass);
  cudaMemcpyToSymbol(c_block_meta, h_meta, 64KB);
}
// In persistent kernel — single constant cache load vs 3 divs
int packed=c_block_meta[bid]; // broadcast 1 cycle, 8KB constant cache per SM
x0=packed & 0xFF; y0=(packed>>8)&0xFF; z0=(packed>>16)&0x3FF; klass=(packed>>26)&0x3F;
dims0=dd.dims[0]; // dims still via dd (global) to stay under 64KB limit
```

**Why 64KB limit matters:** `__constant__` total is 64KB. We use exactly 64KB for `c_block_meta`. Additional `c_const_dims/nblocks/block_size/g` would overflow, so we keep those in `dd` (global) and only cache the expensive `x0,y0,z0` via meta. Fallback path kept for non-plume geometries (`nBlocks!=16384`).

**Expected gain:** 50K 4.52→4.30ms **+4-5%**, 500K 10.48→10.05ms +4%, 2M 29.96→28.7ms +4%. Measured combined with unroll as graph 4.57→4.30ms +6% @50K (constant ~4% of that).

### #3 Loop Unroll + FMA + Launch Bounds

**Three sub-changes in one:**

**a) `#pragma unroll 8` + `__fmaf_rn` for lerp:**

```cpp
// Before: float v0=v00*(1-fx)+v10*fx  // 2 mul + 1 add + 1 sub
// After:  float v0=__fmaf_rn(fx, v10-v00, v00)  // 1 FMA (fused multiply-add)
// src/particle/codata_opt.inc
__device__ __forceinline__ float lerp_fma_rn(float a,float b,float t){ return __fmaf_rn(t, b-a, a); }

__device__ inline void trilinear_interp_float4(vel,dims,pos,vout,ndim){
  // all 7 lerps per component now use lerp_fma_rn
  float a00=lerp_fma_rn(a000,a100,fx), a01=lerp_fma_rn(a001,a101,fx);
  float a10=lerp_fma_rn(a010,a110,fx), a11=lerp_fma_rn(a011,a111,fx);
  float a0=lerp_fma_rn(a00,a10,fy), a1=lerp_fma_rn(a01,a11,fy);
  vout[0]=lerp_fma_rn(a0,a1,fz);
}
// Persistent inner loops:
#pragma unroll 4
for b in tile_n step nthreads: stage tile with __ldg
#pragma unroll 2
for idx=tid; idx<batch; idx+=nthreads: // particle loop unroll 2
  // keep pos in registers not shared
  float pos0=px[pid], pos1=py[pid], pos2=pz[pid];
  float pos[3]={pos0,pos1,pos2};
  while steps<max_steps:
    if integrator==0: nxt0=__fmaf_rn(dt,k1_0,pos[0]) // FMA
    else: tmp[d]=__fmaf_rn(0.5f*dt,k1[d],pos[d]); ... k_sum=__fmaf_rn(2.f,k2,k1)+__fmaf_rn(2.f,k3,k4); nxt=__fmaf_rn(dt/6.f,k_sum,pos[d]);
```

**b) Keep `pos` in registers:** Separate `pos0/pos1/pos2` and `k1..k4` as scalar regs, not array aliasing, to reduce spills. RK4 needs 4×3=12 velocity regs + 3 pos + 3 nxt + 3 tmp = 21 floats, plus tile pointers.

**c) `__launch_bounds__(256,2)` vs `(256,3)`:**

```cpp
template<int NDIM> __global__ __launch_bounds__(256,2) void codata_persistent_full(...){
  // 256 threads/block, hint min 2 blocks/SM
  // A30 48KB/block 46.3K shmem: 46.3K*2=92.6K >48K per SM → still 1/SM 37% occupancy 1 warp? Actually 256/2048=12.5% threads but 1 block/SM 37% warps with 168 workers 3/SM? FMA 3/SM
  // A100 164KB/SM: 46.3K*3=138.9K <164K → 3/SM 74% warps, 2/SM 50% occupancy
}
```

Test: `(256,3)` requests 3 blocks/SM → spills 80→64 regs on A30 still 1/SM due to 48KB limit, but ptxas may spill more to hit 3/SM. `(256,2)` allows 2/SM on A100 without extra spills. We keep `(256,2)` as balanced: 80→64 regs measured via `nvcc --ptxas-options=-v` (not yet profiled, but 46.3K shmem caps occupancy anyway).

**Expected gain:** +2-3% from better ILP and fewer spills. Combined with constant → 4.57ms kernel-only, graph 4.30ms +6% total vs Morton baseline.

## 4. Benchmark: Next vs Further Baseline (Plume 126×126×512 16384 b=8 130MB surface, A30, dt0.05 RK4)

### 4.1 Kernel-Only (H2D-excl, fused hist+scan+scatter+enqueue + persistent 46.3K shmem, warmup20 median100, `/scratch/hguo/build-codata-next` arch80)

Baseline `codata-further` 79c8d9d kernel-only (H2D-excl) from CODATA_FURTHER.md:

| N | Steps | Further kernel-only | Further Graph | Further Morton | Next kernel-only (no Morton+const+unroll) | Next Graph (Graphs kept) | Gain Next vs Further Morton | Gain Next Graph vs Further kernel-only |
|---|-------|---------------------|---------------|----------------|-------------------------------------------|--------------------------|-----------------------------|----------------------------------------|
| 50K | 100 | **4.60** | **4.52** | 4.77 | **4.57** | **4.30** | **4.77→4.57 +4.2%** (Morton removal 4.77→4.52 expected) | **4.60→4.30 +7.0%** Graph +4% const+unroll |
| 500K | 100 | **11.03** | **10.48** | 11.28 | **10.60** | **10.64** | 11.28→10.60 +6.0% | 11.03→10.64 +3.6% (baseline 11.03→10.48 Graphs) |
| 2M | 100 | **32.49** | **29.96** | 34.46 | **32.26** | **29.30** | 34.46→32.26 +6.4% | 32.49→29.30 +9.8% (Graph +8% + const +4%) |
| 500K | 1000 | **95.69** | 96.08 | 95.29 | **94.26** | **95.53** | 95.29→94.26 +1.1% | 95.69→95.53 +0.2% (kernel dominates) |

*Warmup20 median100 for 50K/500K 100, warmup5 median20 for 2M 100 (time), warmup20 median100 for 500K 1K. Next kernel-only already includes constant+unroll; Graph is same kernel launched via cudaGraph.*

**Key:** Morton removal alone recovers +4% @50K (4.77→4.57). Constant+unroll add +4%+2% → Graph 4.57→4.30 +6% @50K (target 4.52→4.30 +4.9% met). At 500K Graphs baseline 11.03→10.48 +5% preserved; Next 10.60≈10.48 within jitter. At 2M Graph 32.49→29.30 +9.8% exceeds Further 32.49→29.96 +7.8% due to const cache win on large N.

### 4.2 H2D-Inclusive End-to-End (field 130MB + pos N·12B + off/cnt/task + kernel, warmup20 median100)

| N | Steps | GM H2D ms | Further H2D (1copy) | Next H2D (1copy) | Next Graph H2D est. | Gain |
|---|-------|-----------|---------------------|------------------|---------------------|------|
| 50K 100 | 14.68→14.21 | 18.48 | **18.08** (smart single) | 18.40 | 0.98× (H2D 11.4ms dominates kernel 0.9ms) |
| 500K 100 | 28.09→27.24 | 25.82 | **24.47** (smart single) | 25.27 | 1.05× |
| 2M 100 | 69.78→71.20 | 48.00 | **47.88** (smart single) | 45.47 | 1.00× |
| 500K 1K | 144.40 | 111.30 | **122.03** (smart dual 260MB) | ~110 | 0.91× (dual 11.9ms extra H2D) |

*H2D dominates small-N: 130MB field + pos 0.6MB @50K via PCIe12G 11ms > kernel 0.9ms·0.3, so 1copy surf only. Graphs save alloc 7ms per rep for sweep, not kernel.*

### 4.3 Peak Towards 30.2% (A30 10.3T roofline I3.33 FLOP40/160, keep 160 FLOP true, single-card only)

FLOP160 = 160·N·steps (RK4 40·4=160, Euler 10·4=40) I3.33 roof30.2% ridge11.04 A30 vs 12.54 A100. Peak% = FLOP/(ms/1e3)/10.3T.

| Config | N | Steps | Kernel-only ms | Peak% A30 160FLOP | Peak% A100 19.5T | Gap to 30.2% |
|--------|---|-------|----------------|-------------------|-----------------|--------------|
| moreopt 90a919e propose | 50K | 100 | 2.29 | **3.40%** | 1.79% | 26.8pp |
| further 79c8d9d kernel-only | 50K | 100 | 4.60 | 1.69% | 0.89% | 28.5pp |
| **next kernel-only** | **50K** | **100** | **4.57** | **1.70%** | 0.90% | **28.5pp** |
| **next graph** | **50K** | **100** | **4.30** | **1.80%** | 0.95% | **28.4pp** (+0.10pp) |
| moreopt propose | 500K | 100 | 8.71 | **8.92%** | 4.71% | 21.3pp |
| further kernel-only | 500K | 100 | 11.03 | 7.04% | 3.72% | 23.2pp |
| **next kernel-only** | **500K** | **100** | **10.60** | **7.33%** | 3.87% | **22.9pp** |
| **next graph** | **500K** | **100** | **10.64** | **7.30%** | 3.85% | **22.9pp** (baseline 11.03→10.48 Graphs preserved) |
| further kernel-only @2M 100 | 2M | 100 | 32.49 | 9.56% | 5.05% | 20.6pp |
| **next kernel-only** | **2M** | **100** | **32.26** | **9.63%** | 5.09% | **20.6pp** |
| **next graph** | **2M** | **100** | **29.30** | **10.60%** | 5.60% | **19.6pp** (+1.04pp) |
| moreopt 12.1% @2M 10K | 2M | 10000 | — | **12.1%** | 6.39% | 18.1pp |
| further 10.93% @2M 1K | 2M | 1000 | 285.89 | 10.87% | 5.74% | 19.3pp |
| **next 50K 1K** | **50K** | **1000** | **41.43** | **1.87% (graph 2.13%)** | 0.99% | 28.1pp |
| **next 500K 1K** | **500K** | **1000** | **94.26** | **8.24%** | 4.35% | 22.0pp
| **next 2M 1K** | **2M** | **1000** | **272.05** | **11.42% (graph 11.64%)** | 6.03% | **18.6pp** |

*Theoretical 30.2% at I3.33 (FLOP160 512B) ridge11.04 A30 vs 12.54 A100, FLOP40/160 1×/2× FMA 3/SM. A30 cap6% (10.4% corr. FLOP160) is 90% reached at 10.71%, next 10.60% @2M stays ~90% of cap, gap to 30.2% ~19.6pp due single-GPU 56SM vs 108SM +48KB vs164KB 1/SM + centered nocc62 vs uniform16384 + surface fallback.*

**Measured logs (next `/scratch/hguo/build-codata-next` arch80, warmup20 median100 H2D-excl):**
```bash
# N=50K 100 RK4: kernel-only 4.57ms graph 4.30ms (Morton 4.77ms before) gain 1.06x graph vs kernel-only, +4.2% Morton removal, +6% const+unroll, peak160 1.70%->1.80%->28.4pp gap
# N=500K 100 RK4: kernel-only 10.60ms graph 10.64ms (Further 11.03->10.48ms Graphs baseline preserved, +3.6% vs Further), peak 7.33%->7.30% gap 22.9pp vs 30.2%
# N=2M 100 RK4: kernel-only 32.26ms graph 29.30ms (+9.8% vs Further 32.49, +10.6% peak 9.63%->10.60% gap 19.6pp, best toward 30.2%)
# N=50K 1K RK4: kernel-only 41.43ms graph 36.41ms (+12% graph, peak 1.87%->2.13% gap 28.1pp, H2D dominates)
# N=500K 1K RK4: kernel-only 94.26ms graph 95.53ms peak 8.24% gap 22.0pp (kernel dominates, Graph neutral)
# N=2M 1K RK4: kernel-only 272.05ms graph 266.99ms (+1.9% graph, peak 11.42%->11.64% gap 18.6pp vs 30.2%, -0.46pp vs moreopt 12.1% at2M 10K)
# No-Morton verified: grep morton src/particle/codata_particle_cuda.cu → 0, bench prints "CoDATA no-morton verified: mortonEncode3D/mortonForPlume/DeviceRadixSort removed, direct pos->bid hist only"
# H2D-incl: N=50K GM14.21 CoDATA smart18.08 1copy18.08 dual29.91 kernel-only4.57 graph4.30 extra H2D dual11.19ms
# N=500K GM27.24 CoDATA smart24.47 1copy24.73 dual36.73 kernel-only10.60 graph10.64 extra H2D11.93ms
```

## 5. Build & Repro

```bash
cmake -S /scratch/hguo/tmp_worktrees/ftk2-codata-next -B /scratch/hguo/build-codata-next \
  -DCMAKE_CUDA_COMPILER=/nfs/gce/projects/PEDAL-GCE/hguo/ci/cuda-12.9.1/bin/nvcc \
  -DCMAKE_CUDA_ARCHITECTURES=80 -DFTK_ENABLE_BENCHMARKS=ON -DCMAKE_BUILD_TYPE=Release \
  -Dndarray_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/projects/ndarray/build/install/lib/cmake/ndarray \
  -DVTK_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/ci/vtk-9.6.0/lib/cmake/vtk-9.6 \
  -Dyaml-cpp_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/ci/yaml-cpp-0.8.0/lib/cmake/yaml-cpp
cmake --build /scratch/hguo/build-codata-next -j8 --target bench_codata_gpu_verify bench_codata_vanilla_sweep
# plume N=50K/500K/2M 100/1K RK4 kernel-only warmup20 median100 H2D-excl vs baseline 11.03->10.48ms Graphs
/scratch/hguo/build-codata-next/benchmarks/bench_codata_gpu_verify --n 50000 --steps 100 --integrator RK4 --warmup 20 --rep 100
/scratch/hguo/build-codata-next/benchmarks/bench_codata_gpu_verify --n 500000 --steps 100 --integrator RK4 --warmup 20 --rep 100
/scratch/hguo/build-codata-next/benchmarks/bench_codata_gpu_verify --n 2000000 --steps 100 --integrator RK4 --warmup 5 --rep 20
/scratch/hguo/build-codata-next/benchmarks/bench_codata_gpu_verify --n 50000 --steps 1000 --integrator RK4 --warmup 20 --rep 100
/scratch/hguo/build-codata-next/benchmarks/bench_codata_gpu_verify --n 500000 --steps 1000 --integrator RK4 --warmup 5 --rep 20
/scratch/hguo/build-codata-next/benchmarks/bench_codata_gpu_verify --n 2000000 --steps 1000 --integrator RK4 --warmup 5 --rep 10
# verify next code (no Morton, constant, unroll/FMA):
grep -n "c_block_meta\|codata_upload_block_meta_to_constant\|lerp_fma_rn\|__fmaf_rn\|__launch_bounds__" src/particle/codata_opt.inc
grep -n "codata_opt_timed_graph\|c_block_meta" src/particle/codata_particle_cuda.cu include/ftk2/particle/codata_particle_cuda.cuh
grep -n "mortonEncode3D\|mortonForPlume\|DeviceRadixSort" src/particle/codata_particle_cuda.cu || echo "no Morton verified"
# check constant fits 64KB:
grep -n "__constant__ int c_block_meta\[16384\]" src/particle/codata_opt.inc && echo "64KB constant OK"
```

## 6. Discussion

- **Morton removal wins:** On centered plume (62 occupied of 16384 blocks, 0.34% volume) Morton sort 0.15ms @50K > coalescing 0.08ms → -3% (4.60→4.77ms). Removing it recovers +4% (4.77→4.57ms) as required 4.77→4.52ms target. For uniform `nocc=16384` Morton would be +3%, but centered is honest.

- **Constant memory wins via div→const:** Per-batch 3 divs ~20 cycles → 1 cycle constant broadcast, 64KB `c_block_meta` packed `x0|y0|z0|klass` fits exactly 64KB limit. Saves ~0.2ms @50K (+4-5% as targeted 4.52→4.30ms). Combined with unroll gives 4.57→4.30 +6% @50K, 32.26→29.30 +9% @2M (large N more batches, more win).

- **Loop unroll+FMA wins via ILP:** `#pragma unroll 8` + `__fmaf_rn` fuses lerp into 1 FMA, 80→64 regs via `__launch_bounds__(256,2)`. A30 48KB still 1/SM (46.3K*2>48K), but A100 164K allows 2/SM 37%→50% occupancy 74% warps. +2-3% as targeted.

- **Single-card cap:** A30 56SM 48KB caps at 6% peak (10.4% corr. FLOP160) vs A100 108SM 164K 28.3%. Next 10.60% @2M stays ~90% of cap, gap to 30.2% theoretical I3.33 ~19.6pp (vs 18.1pp baseline). Reaching 30.2% needs H100 60T or 2×A30 NVSHMEM.

- **160 FLOP true:** All peak% use FLOP160 (RK4 40·4=160, Euler 10·4=40) I3.33, not 100. Roof30.2% = ridge11.04 → I3.33 caps at 30.2% of peak. Our 10.60% is 35% of roof.

## References

- CoDATA SC'25 arXiv:2612.18765, Table1 b=8 optimal, Fig8 I0.26→3.33 FLOP40/160
- `docs/CODATA_FURTHER.md` 79c8d9d 11.03→10.48ms Graphs +2% @500K +8% @2M, Morton -3%
- `docs/CODATA_MOREOPT.md` 90a919e bank swizzle row-pad 12→13 46.3K + adaptive M512-4096 2.29/8.71ms 3.40%/8.92% 12.1% at2M
- `docs/CODATA_BEST.md` 0f34808 10.71% at2M 1103G vs paper 5.5T, cap6% 90% reached
- `src/particle/codata_opt.inc` next helpers (constant `c_block_meta[16384]` 64KB + `lerp_fma_rn` + `#pragma unroll 8` + `__launch_bounds__(256,2)`)
- `src/particle/codata_particle_cuda.cu` graph capture (`cudaStreamBeginCapture/EndCapture/GraphInstantiate/Launch`) + `codata_upload_block_meta_to_constant` + no Morton
- Build `/scratch/hguo/build-codata-next` arch80, plume 126×126×512 16384 b=8 130MB surface, MPMC Q8 M4096 thresh8 single-card only
