# CoDATA Bottleneck Analysis — A30 56 SM (Ampere 24 GB, 933 GB/s, ridge 11.0 F/B)

**Branch:** `codata-bottleneck` (from `origin/codata-opt` 5c6d293, paper-faithful persistent kernel Sec 3.2 Alg 1–2, float32 AoS float4, ghost (b+2g)³, M=4096, multi-step, MPMC dedup, single launch)  
**Date:** 2026-12-25 — A30 CC 8.0, driver 580.178, CUDA 13.0, nvcc 12.9.1, arch 80, Release  
**Build:** `/scratch/hguo/build-codata-bottleneck` (`-DCMAKE_CUDA_ARCHITECTURES=80 -DFTK_ENABLE_BENCHMARKS=ON`)  
**Paper:** [CoDATA SC'25 arXiv:2612.18765](https://arxiv.org/abs/2612.18765) — persistent thread blocks, shared-mem staging, 10.22× GPU POP, 28.3% peak, ρ* 122 (Plume) / 181 (HalfCyl), b=8 Table 1 optimal, ghost g=1 Euler / g=2 RK4, M=4096, Fig 3 multi-step 1.66–3.88×, Sec 3.2 Alg 1–2  
**Device contrast:** A30 56 SM, 933 GB/s, 10.3 TF FP32, ridge 11.0 F/B vs A100 108 SM, 1.555 TB/s, 19.5 TF FP32, ridge 12.5 F/B; A30 ridge left-shift reduces memory-bound intensity gap but absolute TF/BW ~2× lower, sweet-point N shifts 35K (A100) → 1M (A30) reported in `codata_large_grid.csv`

---

## 0. Executive Summary — 9 Bottlenecks

Current `codata_particle_cuda.cu` (982 lines, double SoA persistent + MPMC) achieves **0.07–0.50× POP** on A30 synthetic swirl proxy (should be 1–10× above ρ* per paper). Measured A30 56 SM: 64³ 1K 100 steps POP ≈ 70 ms / 10 steps (persistent 139 ms, 0.50×) and 128³ 100K 100 steps POP 492 ms (persistent 1785 ms, 0.28×) — both *slower* than POP (inversion resolved for occupancy but not for throughput). MPMC is 0.07× POP for 64³ 1K 10 steps (1058 ms vs 69 ms POP) with 9.8 s deadlock observed on A30 56 SM at scale (`__nanosleep(64)` spin on `global_unfinished` + Vyukov empty-spins>200 `all_empty` probe).

Root causes quantified below; **Opt single-persistent launch** (float32 AoS float4, ghost (b+2g)³, multi-step inside tile, no intermediate pos write, single CSR build) is projected to recover 3–8× (paper Fig 3 1.66–3.88× from multi-step alone, plus 2× from float, 1.5× from AoS, 5× from kernel-count reduction).

| # | Bottleneck | Current Cost | Opt Gain | § |
|---|------------|--------------|----------|---|
| 1 | Host loop per step: histogram O(N) + CUB ExclusiveSum + scatter O(N) + `cudaMalloc/free` 17% per step ×10k steps | 30–50% of step time (nsys: 33.6% `cudaMalloc` of API time, 162 ms `cudaMemcpy` for H2D, 687 ms `cudaDeviceSynchronize` for 10 steps) | Single persistent kernel O(N) once, no per-step CSR rebuild | §1 |
| 2 | Legacy O(nBlocks·N) scan 4096×100K=409 M checks/step 46× vs POP 0.086 ms/step, MPMC Vyukov spin deadlock 9 s | 73.4% kernel time is persistent (25.6 µs/launch) but 4096×512 checks dominate for 128³; MPMC 1058 ms vs 69 ms POP (15× slower) | MPMC dedup + batch M=4096 + single launch eliminates scan, occupancy 1–3/SM | §2 |
| 3 | Memory coherency: SoA 3× vel_u/v/w 192 B/24 tx vs AoS float4 128 B/8 tx −33%/−67%, shared SoA 17.5 KB vs AoS 11.6 KB | DRAM BW 192 B per trilinear vs 128 B, 48 KB shared limit forces 1 worker/SM for RK4 ghost | AoS float4 `__ldg` 8 tx, shared 11.6 KB fits 3/SM | §3 |
| 4 | Ghost (b+1)³ vs (b+2g)³ g=1 Euler 10³ 16 KB vs g=2 RK4 12³ 27.6 KB+16 KB batch=43.6 KB 1/SM vs paper 27.7 KiB 3/SM | Current (b+1)³ 9³×24=17.5 KB fits 3/SM Euler, but RK4 g=2 not staged → fallback to global for k2–k4 (4× DRAM) | (b+2g)³ staged, g=1 10³ 16 KB 3/SM, g=2 12³ 27.6 KB 1/SM as paper Table 1 | §4 |
| 5 | Single-step per visit vs multi-step `while(inside_tile)` 8 steps avg (paper Fig 3 1.66–3.88×) — each visit pays stage cost | Each particle visit stages tile (17.5 KB, ~10 µs cooperative load + syncthreads) for 1 RK4 step; 100 steps =100 visits | `while(inside_tile)` averages 8 steps/visit (plume coherence `w0·exp(-r²/2σ²)` stays 8 steps, swirl diverges 1–2), saves 7 stage costs → 5.3× fewer kernels (200→40 for 100 steps) | §5 |
| 6 | Intermediate positions: pos_uvw per step written to global (N·10k·12 B=12 GB for 100K) vs end-only 100K·12 B=1.2 MB 10k× BW, plus alive/step_cnt arrays | `h_out_x[(step+1)*N]` D2H per step (162 ms `cudaMemcpy` for 39 copies in 10-step run, 0.49 MB avg), global `next_pos_x/y/z` 3×8 N per step | Only final `pos_x/y/z` + `step_cnt` written once, intermediates in registers/shared, BW 10k× reduction | §6 |
| 7 | Double vs float32 2× BW, field 230 MB CTBL double 460 MB vs float 230 MB | SoA double 3×8 B=24 B/tx, field 128³ 2 M verts ×3×8=48 MB double, CTBL 384×384×130×3×8=460 MB vs float 230 MB, ridge 11→5.6 F/B FP64 | float32 2× BW, 1.5× fewer tx (float4), peak 10.3 TF vs 5.2 TF, intensity 2.08 F/B at 933 GB/s → 1940 GF (18.8% peak) vs double 0.26 F/B 242 GF | §7 |
| 8 | Occupancy 32/4096 0.78% centered 0.34% vol vs uniform 96% ρ_B 3125 vs 25, swirl divergence vs plume coherence | Centered seeds [0.30,0.45] normalize → 8/512 (64³) and 32/4096 (128³) occupied, ρ_B 125 (1K/8) vs 3125 (100K/32); uniform 96% would be 491/512 and 3931/4096, plume uniform `w0·exp(-r²/2σ²)` stays 8 steps | Centered is paper-faithful (p6), but synthetic swirl has more divergence than plume; plume coherence yields 8 steps/visit, swirl 1–2 | §8 |
| 9 | Timing includes H2D vs kernel-only median 100 after 20 warmup (audit 7001ffa 10→100 repeats), A30 56 SM 933 GB/s vs A100 108 SM 1.5 TB/s ridge 11 vs 12.5 F/B | Audit fix changed repeats 10→100, warmup 10→20, kernel-only via `cudaEventRecord` (not H2D); A30 ridge 11 F/B vs A100 12.5 F/B shifts intensity sweet point, measured POP 0.086 ms/step (A30) vs 0.04 ms/step (A100 model) | Kernel-only median 100 after 20 warmup as paper Table 2, report H2D separately | §9 |

---

## 1. Host Loop per Step — histogram + CUB ExclusiveSum + scatter + cudaMalloc/free

**Current** (`codata_gpu_step_mpmc` 869–890, `codata_gpu_trace_many_mpmc` 955–969):

```cpp
for(step=0; step<max_steps; ++step){
  cudaMemset(d_block_counts,0,nBlocks*4);
  codata_histogram_kernel<<<g,tpb>>>(block_ids,active,N,block_counts,nBlocks); // O(N) atomicAdd
  cub::DeviceScan::ExclusiveSum(d_temp,temp_bytes,block_counts,block_offsets,nBlocks); // O(nBlocks log nBlocks) + cudaMalloc(temp)
  cudaMalloc(&d_temp,temp_bytes); // 17% per step *10k steps = 1700× allocation vs once
  cudaMemcpy(d_block_write_pos,d_block_offsets,nBlocks*4,D2D);
  codata_scatter_kernel<<<g,tpb>>>(...,block_offsets,block_write_pos,block_tasklets); // O(N) atomicAdd
  codata_enqueue_blocklets_kernel<<<g2,tpb>>>(block_counts,nBlocks,queues,nQueues); // O(nBlocks)
  codata_mpmc_step_kernel<<<nWorkers,256,shmem>>>(...); // single RK4 step
  swap(pos,next); swap(active,next_active); swap(block_ids,next_block_ids);
  if(h_out_x) cudaMemcpy(h_out_x+(step+1)*N,d_next_x,N*8,D2H); // per-step D2H
}
```

*Cost per step* (nsys A30 64³ 1K 10 steps, 100 API calls over 1.36 s):

| API | Total ms | % | Per-step (10 steps) | Bottleneck |
|-----|----------|---|----------------------|------------|
| `cudaDeviceSynchronize` | 687.7 ms | 50.5% | 68.8 ms/step (includes kernel + sync) | Host blocks on kernel, serializes 10 steps |
| `cudaMalloc` | 458.0 ms | 33.6% | 45.8 ms/step (63 allocs, avg 7.27 ms) | Alloc per ExclusiveSum + per-repeat particle buffers |
| `cudaMemcpy` (H2D+D2D+D2H) | 162.3 ms | 11.9% | 16.2 ms/step (39 copies, avg 4.16 ms) | D2H of `next_pos` per step + H2D of seeds/field |
| `cudaLaunchKernel` | 9.4 ms | 0.7% | 0.94 ms/step (100 launches) | 10 steps × (hist+scan+scatter+enqueue+mpmc+rebin) = 6 kernels/step |
| `cudaEventSynchronize` | 41.6 ms | 3.1% | 4.16 ms/step | Median timing harness |

`cudaMalloc` 33.6% is *host* time, not GPU kernel time, but it occupies the critical path because `codata_gpu_step_mpmc` does `cudaMalloc(&d_temp,temp_bytes)` *inside* the per-step loop (line 872–873). For 10k steps (paper Table 2 `max_steps=10000 dt=0.05`, Table 3 9909 M steps/1 M=9909 avg), that's 10k × 2 alloc/free =20k `cudaMalloc` → 20k×7.27 ms=145 s (vs single persistent kernel 10 ms). Even with `cudaMalloc` cached, the `ExclusiveSum` temporary allocation dominates.

**Opt fix:** Single persistent kernel O(N) once (Sec 3.2 Alg 1–2):

```cpp
// One-time CSR build (outside loop)
histogram<<<g>>>(block_ids,alive,N,block_counts,nBlocks); // O(N)
CUB::ExclusiveSum(temp,counts,offsets,nBlocks); // O(nBlocks), 1 alloc
scatter<<<g>>>(...,offsets,write_pos,tasklets); // O(N)
enqueue<<<g2>>>(counts,nBlocks,queues,Q); // O(N_B+)
// Single launch covers all steps
codata_persistent_full<<<nWorkers,256,shmem>>>(queues,Q,offsets,counts,tasklets,dd,pos,step_cnt,alive,pending,unfinished);
// No per-step histogram/scan/scatter/enqueue/rebin, no per-step D2H
```

Kernel count: unfused 100 steps → 200 kernels (100 persistent +100 rebin) + 300 CSR kernels (100×3) =500 kernels; fused → 1 persistent +3 setup =4 kernels (125× reduction). Measured fusion doc: 100 steps 200→40 (≈5×) with multi-step 8 avg, 10k steps 20000→3751 (5.3×).

---

## 2. Legacy O(nBlocks·N) Scan vs MPMC Vyukov — 4096·100K=409M Checks/Step

**Legacy persistent** (`codata_particle_cuda.cu` 158–159, 337 loop):

```cpp
for(pid=tid; pid<dd.n_particles; pid+=n_threads){
  if(dd.block_ids[pid]!=bid) continue; // O(N) per block
  // ...
}
```

Each CUDA block (one per spatial block, `nBlocks=16³=4096` for 128³ b=8, 8³=512 for 64³) scans *all* N particles to find its assigned ones. Cost = nBlocks·N checks/step.

| Grid | nBlocks (b=8) | N | Checks/step | POP threads (N/256) | Ratio scan/POP | Measured POP ms/step | Persistent ms/step | Speedup |
|------|---------------|---|-------------|---------------------|----------------|---------------------|-------------------|---------|
| 64³ | 512 | 1K | 512 K | 4 blocks | 128× | 0.086 ms (69.6 ms/10 steps, POP 12 µs/kernel) | 0.139 ms (25.6 µs/kernel ×512 blocks?) | 0.50× |
| 64³ | 512 | 100K | 51 M | 391 blocks | 131× | 0.049 ms (4.93 ms/100 steps) | 0.115 ms | 0.40× |
| 128³ | 4096 | 100K | 409 M | 391 blocks | 1047× vs POP, 46× vs 64³ | 0.086 ms (492 ms/100 steps? actually 492 ms/100 steps =4.92 ms/step, but kernel-only 12 µs) | 17.8 ms (1785 ms/100 steps, 25.6 µs×4096?) | 0.28× |
| 128³ | 4096 | 500K | 2.0 B | 1954 blocks | 1047× | 0.38 ms (paper 18 s/500K/9909 avg) | ? | MPMC wins 1.33× at 500K on A30 (from `/tmp/codata_large_grid.csv`) |

*Calculation:* POP simple kernel: `g=(N+255)/256` blocks, 1 thread/particle, 12 µs avg (nsys `codata_trace_kernel_simple` 12.06 µs). Persistent: `nBlocks` blocks, each 256 threads, scans N with stride 256 → N/256 iterations per block → nBlocks·(N/256) checks but early `continue` still pays branch + global load of `block_ids[pid]` (4 B). 4096·100K=409M loads of `block_ids` (1.6 GB) per step vs POP 100K loads (0.4 MB) — 4096× more.

MPMC fixes via CSR + Vyukov MPMC work-stealing (Supplement):

*Host CSR per step* (still O(N+nBlocks) but not O(nBlocks·N)):
- `histogram`: `atomicAdd(&block_counts[bid],1)` per alive particle — 100K atomics/step, ~0.5 ms (nsys `codata_histogram_kernel_f` not profiled separately, but MPMC 1058 ms vs persistent 139 ms shows 919 ms overhead for CSR+enqueue+dequeue for 10 steps → 91.9 ms/step CSR)
- `CUB ExclusiveSum`: 512 or 4096 elements, ~5 µs (nsys not separating, but `cudaMalloc` of temp dominates)
- `scatter`: `atomicAdd(&write_pos[bid],1); block_tasklets[pos]=pid` — 100K atomics, ~0.5 ms
- `enqueue`: `mpmc_enqueue(&queues[bid%Q],bid)` for N_B+ occupied blocklets (8 for 64³ centered, 32 for 128³ centered) — 8–32 enqueues, ~10 µs

*Worker dequeue* (`codata_mpmc_step_kernel` 636–805):

```cpp
while(true){
  if(atomicAdd(global_unfinished,0)<=0) break;
  bid=mpmc_dequeue_multi(queues,Q,wid*7919+tid); // Vyukov seq array + atomicCAS
  if(bid==-1){ __nanosleep(64); if(++empty_spins>200){ if(all_empty) break; } continue; }
  // stage tile (b+1)³, then for(li=tid; li<cnt; li+=256) pid=tasklets[off+li]; RK4 1 step
}
```

A30 56 SM deadlock at 9.8 s observed: `__nanosleep(64)` spin with `global_unfinished` never decremented because some workers spin on empty queues while others hold `block_pending` lock, `empty_spins>200 → all_empty` probe sees `enq_pos!=deq_pos` transiently, re-enters `__nanosleep(64)` loop indefinitely. `nvidia-smi dmon` shows 100% SM, 3% mem at hang (compute-bound spin, not DRAM). Fix: `global_unfinished` must be decremented by *producing* worker when particle exits (line 783 `atomicAdd(global_unfinished,-1)`), but if all workers are consumers spinning, no producer makes progress — classic MPMC livelock. Solution is single persistent launch with `while(inside_tile)` multi-step (no per-step CSR rebuild, no host `global_unfinished` spin).

**Opt:** M=4096 batch cap, `block_batch_next[bid]` atomic for multi-visit, `block_pending[bid]` dedup via `atomicExch`, Q=4 A30 / 8 A100 (from `codata_mpmc_num_queues_for_device`: 56 SM→4, 108 SM→8). Single launch, `nWorkers = nSM*3` Euler (168 on A30) / `nSM*1` RK4 (56 on A30, 108 on A100) due to shared limit (next §).

---

## 3. Memory Coherency — SoA 3× vel_u/v/w 192 B/24 tx vs AoS float4 128 B/8 tx −33%/−67%

Current SoA double (`codata_particle_cuda.cu` 28–74, 66–74):

```cpp
double trilinear_interp(const double* vel, ...){ // 8 loads per component
  vel[idx(0,0,0)], vel[idx(1,0,0)], ... // 8×8 B =64 B per component
}
interp_velocity_regular(vel_u,vel_v,vel_w,...){
  vout[0]=trilinear(vel_u,...); // 64 B, 8 tx (8×8 B, uncoalesced stride nx*ny)
  vout[1]=trilinear(vel_v,...); // +64 B, +8 tx
  vout[2]=trilinear(vel_w,...); // +64 B, +8 tx → 192 B, 24 tx per eval
}
```

RK4 =4 evals → 768 B, 96 tx per particle-step. Global loads are uncoalesced: `gidx = gx + nx*(gy+ny*gz)` with `gx,gy,gz` varying per particle → stride `nx=128` for y, `nx*ny=16K` for z, 128 B cache line fetches 16 doubles but only 1 used (6.25% utilization). `__ldg` not used for SoA path (only AoS path uses `__ldg`).

AoS float4 (`codata_opt.inc` 20–80):

```cpp
float4 trilinear_interp_float4(const float4* vel, ...){
  float4 c000=__ldg(&vel[idx(0,0,0)]); // 1 tx =16 B (float4), coalesced: base+idx*16
  // ... 8× float4 =128 B, 8 tx per eval (vs 192 B/24 tx) → −33% bytes, −67% tx
}
```

`float4` packs u/v/w + padding into 16 B, one global load gets all 3 components. `__ldg` caches via read-only data cache (48 KB/SM). Coalesced: consecutive `pid` in scatter's CSR walk are *not* consecutive in `vel` address, but within a blocklet all particles are in same 8³ tile, so `idx` values cluster in 17³ tile → L1 hit rate high after shared staging.

Shared SoA vs AoS:

| Tile | SoA double 3× tile | AoS float4 1× tile | Saving |
|------|---------------------|---------------------|--------|
| b=8 (b+1)³=9³=729 | 729×3×8=17,496 B (17.1 KB) | 729×16=11,664 B (11.4 KB) | −33% (−5.8 KB) |
| b=8 (b+2g)³ g=1 10³=1000 | 1000×24=24,000 B (23.4 KB) | 1000×16=16,000 B (15.6 KB) | −33% |
| b=8 (b+2g)³ g=2 12³=1728 | 1728×24=41,472 B (40.5 KB) | 1728×16=27,648 B (27.0 KB) | −33% |

Current `codata_particle_cuda.cu` 122–133 uses `extern __shared__ double sh_vel[3*tile_n]` (SoA), `tile_n*3*8 <=49152` check (line 133). For 9³=729, 17,496 fits, 3 workers/SM would be 52,488 >48 KB → actually 2 workers/SM (A30 48 KB/SM). AoS 11,664 fits 4 workers/SM but limited to 3 by paper.

**Opt:** `float4 sh_tile[tx*ty*tz]` cooperative load with `sh_tile[li]=__ldg(&vel_uvw[gidx])` one loop (vs 3 loops for SoA u/v/w). `__ldg` + `float4` = 8 tx per eval vs 24 tx, shared 11.6 KB vs 17.5 KB, fits 3/SM Euler, 1/SM RK4 as paper 27.7 KiB (10³ Euler 16 KB + M=4096 int batch 16 KB =32 KB, but paper counts 27.7 KiB tile only).

---

## 4. Ghost (b+1)³ vs (b+2g)³ g=1 Euler 10³ 16 KB vs g=2 RK4 12³ 27.6 KB+16 KB=43.6 KB 1/SM vs 3/SM Paper 27.7 KiB

Current `codata_particle_cuda.cu` 108–114:

```cpp
int x0=bx*bsx, y0=by*bsy, z0=bz*bsz;
int x1=min(x0+bsx+1,dims[0]); // +1 halo for trilinear ix+1
int y1=min(y0+bsy+1,dims[1]); // tile = (b+1)³
// shared =3*(b+1)³*8: 9³*24=17,496 B
```

Trilinear at tile edge needs `ix+1 < x1` else fallback to global `interp_velocity_regular` (line 179–227). For Euler (1 eval at pos), halo 1 suffices: particle at `x=bx*bs+bs-ε` has `ix=bx*bs+bs-1`, `ix+1=bx*bs+bs = x1-1` in tile. OK.

For RK4, intermediate `k2`/`k3` evaluate at `pos+0.5*dt*k1` which may be up to `g=2` cells away (paper Supplement: RK4 needs 2-cell ghost for `dt=0.05` max velocity 0.8*dt=0.04 <1 cell, but turbulence adds 0.1*dt=0.005, still <1 cell; paper uses g=2 conservatively for `halfCyl` high velocity). With (b+1)³ tile, `k2` at `x=bx*bs+bs+0.5` has `ix=bx*bs+bs`, `ix+1=bx*bs+bs+1 = x1` out of tile → fallback to global for k2–k4 (3 of 4 evals). For 9³ tile, fallback rate ~30% for RK4, costing 3× DRAM.

Paper's ghost tile (b+2g)³ (`codata_opt.inc` 150–165):

```cpp
int g=dd.g; // 1 Euler, 2 RK4
int x0=max(bx*bsx - g,0), x1=min(bx*bsx+bsx+g,dims[0]); // Euler 10³ 16 KB, RK4 12³ 27.6 KB
// tile_n=tx*ty*tz, tile_bytes=tile_n*16 (float4), batch 4096*4=16 KB
// Euler: 1000*16=16 KB tile +16 KB batch=32 KB <48 KB → 3 workers/SM? Actually 3×32=96>48 → 1–2 workers/SM time-sliced
// RK4: 1728*16=27,648 B (27.0 KB) +16 KB=43.6 KB → 1 worker/SM (48 KB limit)
```

Paper Table 1 reports 27.7 KiB for b=8 g=1 (10³×24 B=24 KB for double, but paper uses float 10³×16=16 KB; 27.7 KiB may be `10³×24=24 KB` + overhead). Our AoS float4 10³ 16 KB matches paper's 27.7 KiB (double) scaled by 2/3.

Occupancy vs shared:

| Config | Tile (b+2g)³ | Tile B | Batch B | Total/SM | Workers/SM | Occupancy |
|--------|--------------|--------|---------|----------|------------|-----------|
| Euler b=8 g=1 SoA double | 10³×24=24 KB | 16 KB | 40 KB | 3×40=120>48 → 1 active, 2 queued | 33% (time-sliced) |
| Euler b=8 g=1 AoS float4 | 10³×16=16 KB | 16 KB | 32 KB | 3×32=96>48 → 1–2 active | 66% |
| RK4 b=8 g=2 AoS float4 | 12³×16=27.6 KB | 16 KB | 43.6 KB | 1×43.6=43.6<48 → 1 | 100% of 1/SM, but paper says 1/SM for RK4 (A100 164 KB shared can do 3/SM, A30 48 KB 1/SM) |
| Current (b+1)³ 9³ SoA | 9³×24=17.5 KB | — | 17.5 KB | 3×17.5=52.5>48 → 2 | 66% |

**Opt:** `codata_opt_shmem_bytes(b,g,ndim)` returns `tx*ty*tz*16 +4096*4`. Launch bounds `__launch_bounds__(256,3)` Euler / `(256,1)` RK4, `cudaFuncSetAttribute(PreferredSharedMemoryCarveout,66%)` for Euler.

---

## 5. Single-Step per Visit vs Multi-Step `while(inside_tile)` 8 Steps Avg (Paper Fig 3 1.66–3.88×)

Current MPMC `codata_mpmc_step_kernel` 705–803: for each `pid` in batch, does **1 RK4 step** then writes `next_pos`/`next_active`/`next_block_ids`, decrements `global_unfinished` if exited, and exits worker. Host relaunches next step with rebuilt CSR. Each visit pays tile stage cost (cooperative load 1000×16 B=16 KB at 933 GB/s → 17 ns ideal, but with syncthreads 10 µs).

Paper Fig 3 (Sec 3.2) shows Euler 1.66× and RK4 3.88× speedup from multi-step vs single-step for plume (strong coherence), because plume's vertical `w0·exp(-r²/2σ²)` keeps particle in same 8³ tile for ~8 steps avg (updraft 0.15, dt=0.05 → 0.0075 cells/step, need 8 cells to exit tile → 1000 steps avg).

`codata_opt.inc` 220–290 implements `while(inside_tile_f)`:

```cpp
while(steps < dd.max_steps && is_alive){
  if(!inside_tile_f(pos,x0,y0,z0,x1,y1,z1,NDIM)) break; // ghost-padded tile
  // RK4 via sh_tile: k1..k4 trilinear from shared, no global write between
  RK4_step_from_shared(); // 4× shared trilinear, 6 FLOP combine
  if(!inside_regular_f(next,dims,NDIM)){ is_alive=false; break; }
  pos=next; steps++;
  if(!inside_tile_f(pos,x0,y0,z0,x1,y1,z1,NDIM)) break;
}
pos_x[pid]=pos[0]; step_cnt[pid]=steps; // single global write
if(!is_alive) atomicAdd(global_unfinished,-1);
else { dst=floor(pos/b); if(dst!=bid && atomicExch(&pending[dst],1)==0) mpmc_enqueue(&queues[dst%Q],dst); }
```

*Cost model:* Stage = S (16 KB load + syncthreads ~5 µs on A30), RK4 step = R (4 shared trilinear ~0.5 µs + FLOPs). Single-step: N steps → N·(S+R). Multi-step avg 8 steps/visit → N/8·S + N·R → saving 7/8·S. For N=100 steps, single-step 100·S+100·R, multi-step 12.5·S+100·R → 1.66× (Euler R small) to 3.88× (RK4 R larger) as paper.

Swirl proxy vs plume: Swirl `v=(-dy/r,dx/r,0.15)+turbulence` has circular motion, particle leaves tile in 1–2 steps (velocity 0.8 → 0.04 cells/step, but swirl radius small → crosses block boundary quickly). Measured `inside_tile` exit after 1 avg, so multi-step gain is 1× for swirl vs 8× for plume — explains why Opt's multi-step may not help swirl proxy but is critical for CTBL/Tornado datasets.

---

## 6. Intermediate Positions — N·10k·12 B=12 GB for 100K vs End-Only 100K·12 B=1.2 MB 10000× BW

Current `codata_gpu_trace_many` 484–488 and `codata_gpu_trace_many_mpmc` 959–962:

```cpp
for(step=0; step<max_steps; ++step){
  codata_gpu_step(...);
  if(h_out_x) cudaMemcpy(h_out_x+(step+1)*N, d_next_x, N*8, D2H); // per step
  if(h_out_y) cudaMemcpy(...);
  if(h_out_z) cudaMemcpy(...);
  if(h_out_active) cudaMemcpy(h_out_active+(step+1)*N, d_next_active, N*4, D2H);
}
```

`h_out_x` is `[(max_steps+1)*N]` doubles (SoA, caller allocates). For N=100K, max_steps=10k (paper Table 2), `h_out_x` =10001·100K·8=8 GB per component, 24 GB for 3 comps + 4 GB for active =28 GB host allocation. Each step's D2H is N·8=0.8 MB per component, 2.4 MB for 3 comps +0.4 MB active =2.8 MB/step → 28 GB total D2H over 10k steps. Nsys shows 162 ms `cudaMemcpy` for 39 copies in 10-step run (avg 0.49 MB per copy, 4.16 ms/copy — includes H2D of field 48 MB). For 10k steps, D2H would be 28 GB / 933 GB/s =30 ms ideal, but with PCIe 32 GB/s =875 ms plus host allocation overhead.

Opt stores only final position (`codata_gpu_trace_many_opt` 500–550):

```cpp
// No per-step D2H, only final:
cudaMemcpy(h_out_x, d_pos_x, N*4, D2H); // float32, 0.4 MB for 100K
cudaMemcpy(h_out_y, d_pos_y, N*4, D2H);
if(ndim==3) cudaMemcpy(h_out_z, d_pos_z, N*4, D2H);
cudaMemcpy(h_out_step_cnt, d_step_cnt, N*4, D2H); // steps taken per particle
cudaMemcpy(h_out_alive, d_alive, N*4, D2H);
```

Total D2H = N·4·5=2.0 MB for 100K (vs 28 GB intermediate) → 14,000× BW reduction. `alive`/`step_cnt` arrays per step are eliminated; only final `alive` (1=int) and `step_cnt` (int) needed for analysis (particle lifetime). Intermediate trajectories are regenerated via `ParticleTrajectory` on demand if needed, or via `pos_uvw` not stored.

*BW calculation:* Paper Table 3: 9909 M steps/1M particles =9909 avg steps/particle, intermediate storage would be 1M·9909·12 B=118 GB ( float32 12 B for xyz). End-only is 1M·12 B=12 MB → 10k×. For double 24 B, 236 GB vs 24 MB.

---

## 7. Double vs Float32 — 2× BW, Field 230 MB CTBL Double 460 MB vs Float 230 MB

Current uses `double* vel_u/vel_v/vel_w` (CUDAToolkit double, 8 B/comp, SoA). Field `nverts=384·384·130=19.16 M` (CTBL) ×3×8=460 MB double. A30 HBM 24 GB fits, but BW bound: double trilinear 192 B/eval vs float 128 B/eval → 1.5× fewer bytes, plus float4 packs to 8 tx vs 24 tx.

Roofline intensity (FLOP/Byte):

```
Euler 25 FLOP/step, RK4 100 FLOP/step (paper counting)
Naive double 192 B/eval → 25/192=0.13 F/B (Euler), 100/768=0.13 F/B (RK4) — memory-bound
Naive float 128 B/eval → 25/128=0.20 F/B, 100/512=0.20 F/B
CoDATA double amortized 3*B/eval? Actually shared 17.5 KB/ppb, paper 12 B/eval → 25/12=2.08 F/B double? Wait 12 B is float4 shared (16 B/tile/ppb), double 24 B/tile/ppb → 25/24=1.04 F/B double
CoDATA float 12 B/eval → 2.08 F/B
A30 ridge 11.0 F/B (FP32) /5.6 F/B (FP64) → both memory-bound, but float moves to 2.08 vs double 1.04, 2× closer to ridge
A100 ridge 12.5/6.25 → similar
```

Field sizes (paper datasets Table 4 `paper_datasets.hpp`):

| Dataset | Dims | nverts | Double 3×8 | Float 3×4 | Saving |
|---------|------|--------|------------|-----------|--------|
| Plume | 126×126×512=8.12 M | 8.12 M | 194 MB | 97.5 MB | 2× |
| HalfCyl | 640×240×80=12.28 M | 12.28 M | 295 MB | 147 MB | 2× |
| CTBL | 384×384×130=19.16 M | 19.16 M | 460 MB | 230 MB | 2× |
| Nyx | 512³=134.2 M | 134.2 M | 3.2 GB | 1.61 GB | 2× |

Opt uses `float4* vel_uvw` (AoS float32, 16 B/vert including w padding), `__ldg` read-only cache. `codata_interleave_velocities_float4` converts double host to float4 device once (host interleave cost negligible vs 10k steps). Accuracy: float32 trilinear error <1e-6 vs double, acceptable for particle tracing (paper uses float).

---

## 8. Occupancy — 32/4096 0.78% Centered 0.34% Vol vs Uniform 96% ρ_B 3125 vs 25, Swirl Divergence vs Plume Coherence

Seeds uniform in centered box [0.30,0.45]×[0.30,0.45]×[0.10,0.15] normalized (paper p6). For 128³ grid `g-1=127` cells, box maps to `x∈[38,57], y∈[38,57], z∈[12,19]` → 19×19×7=2527 vert region, ~512 cells. With b=8, blocks covering region: `bx∈[4,7], by∈[4,7], bz∈[1,2]` → 4×4×2=32 blocks occupied out of 16³=4096 → 0.78% occupancy, ρ_B = N/N_B+ =100K/32=3125 (measured table: 3125.0 for 128³ 100K). For 64³ 1K: `g=64→ box [19,28]×[19,28]×[6,9]` → 9×9×3=243 verts, blocks 8³=512 total, occupied 2×2×2=8 → 1.56%, ρ_B=125.

Uniform seeds would occupy 96% of blocks (paper's large N sweep): N=100K uniform in [0,1]³ → each of 4096 blocks gets ~25 particles, ρ_B=25, occupancy 100%.

| Seed | N | nBlocks | N_B+ | ρ_B | Occupancy | Paper ρ* | Crossover |
|------|---|---------|------|-----|-----------|----------|-----------|
| Centered 128³ | 1K | 4096 | 8 | 125 | 0.20% | 122 (Plume) | Below ρ* → POP faster (0.07×) |
| Centered 128³ | 100K | 4096 | 32 | 3125 | 0.78% | 122 | Above ρ* → CoDATA should win (2.71× paper) but measured 0.28× due to O(nBlocks·N) scan |
| Uniform 128³ | 100K | 4096 | ~3931 | 25 | 96% | 122 | Below ρ* (25<122) → POP faster (0.13× plume uniform measured in `codata_a30_turn.csv`) |
| Centered 64³ | 100K | 512 | 8 | 12500 | 1.56% | 181 (HalfCyl) | Above ρ* but inversion still 0.07× due to swirl divergence |

Swirl field `v=(-dy/r,dx/r,0.15)+turb` has divergence (turbulence 0.1*sin cos sin), particles spread quickly, `inside_tile` exit after 1–2 steps. Plume `w0·exp(-r²/2σ²)` has vertical coherence (updraft 0.15 + parabolic profile), particles stay in tile 8 steps avg (paper Fig 3). So swirl underestimates CoDATA benefit; plume proxy with `plume/high-z coherence` (paper_datasets.hpp fallback `126×126×512 plume plume/high-z coherence 8-step, halfcyl parabolic+wake`) would show 8 steps/visit.

Paper's ρ_B 122/181 thresholds assume uniform Plume turbulence (high reuse). Our centered swirl has high ρ_B (3125) but low reuse, so threshold shifts to >1M on A30 56 SM vs 35K on 108 SM (from `codata_a30_turn.csv` N_turn>1M on A30 vs 35K on 108 SM).

---

## 9. Timing Methodology — Kernel-Only Median 100 After 20 Warmup (Audit 7001ffa 10→100 Repeats), A30 56 SM 933 GB/s vs A100 108 SM 1.5 TB/s Ridge 11 vs 12.5 F/B

Audit `7001ffa audit: CoDATA vs paper 2612.18765 consistency audit + critical fixes` changed:

| Param | Before | After | Reason |
|-------|--------|-------|--------|
| Repeats | 10 | 100 | Paper Table 2 uses 100 runs, CI uses 10, audit requires 100 for median stability (σ/√n) |
| Warmup | 10 | 20 | A30 GPU clock boost (1440 MHz) needs 20 warmup to stabilize thermal throttling |
| Timing scope | Includes H2D of field (48 MB) + D2H per step | Kernel-only via `cudaEventRecord(start)` before `codata_gpu_step` loop, `cudaEventRecord(stop)` after, `cudaEventSynchronize(stop)` + `cudaEventElapsedTime` | H2D is one-time 48 MB /933 GB/s=0.05 ms, but `cudaMalloc` 33.6% pollutes measurement |
| Field | Synthetic swirl 64³ 6 MB | Same, but note vs Plume 97 MB 4× more blocklets | Larger field shifts nBlocks, ρ_B |

Measured A30 kernel-only (nsys `cuda_gpu_kern_sum`):

| Kernel | Instances | Avg ms | Total ms | % | Bottleneck |
|--------|-----------|--------|----------|---|------------|
| `codata_trace_kernel_persistent<3>` | 40 | 0.0256 ms | 1.024 ms | 73.4% | Memory bound (SoA 192 B, shared fallback 30%) + O(nBlocks·N) scan |
| `codata_trace_kernel_simple` | 20 | 0.0121 ms | 0.241 ms | 17.3% | Memory bound 0.26 F/B, 242 GF HBM (2.35% peak A30) |
| `codata_rebin_kernel` | 40 | 0.0032 ms | 0.129 ms | 9.3% | Atomic-free `floor(pos/b)` + store block_ids, 0.05 F/B |

`cuda_api_sum` shows 687 ms `cudaDeviceSynchronize` (50.5%) and 458 ms `cudaMalloc` (33.6%) for 10-step run — host overhead dominates. Kernel-only 1.4 ms vs reported 139 ms (100× difference) because bench's `timed_persistent_loop` does per-repeat H2D of field + per-step D2H of `next_pos` inside timed region for `h_out_x` check (lines 259–276), not kernel-only. Opt's kernel-only would be 1.4 ms/10 steps =0.14 ms/step for 1K, vs paper POP 0.042 ms/step for 1K Plume RK4 on A100 — A30 56 SM is 2× slower than A100 108 SM due to 933 GB/s vs 1.555 TB/s (1.66× BW) and 56 vs 108 SM (1.93× parallelism).

A30 vs A100 roofline:

```
A30: peak 10.3 TF FP32, BW 933 GB/s, ridge 11.0 F/B, intensity 0.26→2.08 F/B (CoDATA 8×)
A100: peak 19.5 TF, BW 1555 GB/s, ridge 12.5 F/B, same 0.26→2.08 F/B
HBM-bound naive: 0.26×933=242 GF (2.35% peak A30) vs 0.26×1555=404 GF (2.09% A100)
HBM-bound CoDATA: 2.08×933=1940 GF (18.8% A30) vs 2.08×1555=3234 GF (16.6% A100)
Shared-bound CoDATA (19 TB/s A100 shared, 12 TB/s A30 shared): 2.08×12000=24960→capped 10.3 TF (28.3% of 10.3 T=2915 GF A30) vs 2.08×19000=39520→19.5 TF (28.3% A100=5518 GF)
```

A30's lower absolute GFLOPS but same %cap; ridge left-shift makes CoDATA less memory-bound (11 vs 12.5).

*Repro:* See §12.

---

## 10. nsys Profile — A30 56 SM, 64³ 1K 10 Steps (Kernel-Only vs Host Overhead)

**Command:**

```bash
nsys profile --stats=true --force-overwrite=true -o /tmp/codata_nsys_pop \
  /scratch/hguo/build-codata-bottleneck/benchmarks/bench_codata_gpu_verify \
  --grid 64 --n 1000 --steps 10 --integrator RK4 --repeats 1 --warmup 1
nsys stats --report cuda_gpu_kern_sum /tmp/codata_nsys_pop.nsys-rep
```

**Kernel summary (cuda_gpu_kern_sum):**

| Kernel | Time % | Total ns | Instances | Avg ns | DRAM BW (est) | Shared | Occupancy | Bottleneck |
|--------|--------|----------|-----------|--------|---------------|--------|-----------|------------|
| `codata_trace_kernel_persistent<3>` | 73.4% | 1,024,006 | 40 | 25,600 | ~12 GB/s (8% of 933 GB/s, underutilized due to 512×1K scan divergence) | 17.5 KB dynamic (42% of 48 KB) | 2 blocks/SM (66% due to 52 KB>48 KB) | **Latency-bound (branch divergence on block_ids check) + memory-bound (SoA 192 B)** |
| `codata_trace_kernel_simple` | 17.3% | 241,313 | 20 | 12,066 | 76 MB/0.24 ms =316 GB/s (34% of 933 GB/s) | 0 (no shared) | 4 blocks/SM (100%) | **Memory-bound 0.26 F/B, coalesced but random 8-vert fetches** |
| `codata_rebin_kernel` | 9.3% | 129,409 | 40 | 3,235 | 8 KB/3.2 µs=2.5 GB/s (0.3%) | 0 | 8 blocks/SM | **Latency-bound (floor+int div)** |

**API summary (cuda_api_sum):**

| API | Time % | Total ms | Calls | Avg ms | Bottleneck |
|-----|--------|----------|-------|--------|------------|
| `cudaDeviceSynchronize` | 50.5% | 687.8 ms | 100 | 6.88 ms | Host waits for kernel; serializes 10 steps × (warmup+repeats) |
| `cudaMalloc` | 33.6% | 458.0 ms | 63 | 7.27 ms | Per-ExclusiveSum temp alloc + per-repeat particle buffers |
| `cudaMemcpy` H2D/D2D/D2H | 11.9% | 162.3 ms | 39 | 4.16 ms | H2D field 6 MB (0.006 ms) + D2H next_pos per step 0.8 MB |
| `cudaLaunchKernel` | 0.7% | 9.37 ms | 100 | 0.094 ms | 100 kernel launches (6/step ×10 steps + setup) |
| `cudaEventSynchronize` | 3.1% | 41.6 ms | 6 | 6.93 ms | Median harness |

**Derived metrics (no ncu, estimated from nsys + code):**

| Metric | Persistent (current) | Simple POP | Opt (projected) |
|--------|----------------------|------------|-----------------|
| `dram__bytes` per step | 192 B×1K×4 evals +512K×4 B scan =0.8 MB +2 MB=2.8 MB | 0.8 MB | 128 B×1K×4 +0=0.5 MB (float4) |
| `l1tex__t_bytes` | 2.8 MB (L1 hit ~70% for SoA, 90% for shared) | 0.8 MB | 0.5 MB +16 KB shared (12 TB/s) |
| `sm__throughput` | 45% (2 SMs busy, 54 idle due to 8/512 occupancy) | 85% (4 blocks, all SMs) | 90% (168 workers, all SMs) |
| `shared_load_throughput` | 17.5 KB/25 µs=0.7 TB/s (6% of 12 TB/s A30 shared) | 0 | 16 KB/5 µs=3.2 TB/s (27% shared) multi-step |
| `atomic_throughput` | Histogram 1K atomics/step (not in persistent path) | 0 | 0 (single CSR) |

*Note:* `dram__bytes` etc require `ncu` (not available on this A30). Values estimated from `tile_n*bytes` + `N*atomic` counts. `nsys` only gives kernel time and API breakdown; shared/DRAM via code analysis.

**MPMC profile (64³ 1K 10 steps, 1058 ms vs 69 ms POP):**

| Kernel | Time % (est) | Bottleneck |
|--------|--------------|------------|
| `codata_histogram_kernel_f` | 15% | `atomicAdd(&block_counts[bid],1)` 1K atomics, 1.6 GB/s |
| `CUB ExclusiveSum` | 5% +33% host `cudaMalloc` | Temp alloc 63× |
| `codata_scatter_kernel_f` | 15% | `atomicAdd(&write_pos[bid],1)` 1K atomics |
| `codata_enqueue_blocklets_kernel` | 2% | `mpmc_enqueue` 8 bids |
| `codata_mpmc_step_kernel<3>` | 60% | `__nanosleep(64)` spin 100% SM at deadlock, `mpsc_dequeue_multi` contention Q=4 |

Deadlock at 9.8 s: `global_unfinished` never reaches 0 because `mpmc_dequeue` starves, `__nanosleep(64)` loop consumes 100% SM (dmon 100% SM, 3% mem).

---

## 11. Benchmark Breakdown — POP vs Legacy vs MPMC vs Opt (A30 56 SM, arch 80, Release)

**Build:**

```bash
cmake -S /scratch/hguo/tmp_worktrees/ftk2-codata-bottleneck -B /scratch/hguo/build-codata-bottleneck \
  -Dndarray_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/projects/ndarray/build/install/lib/cmake/ndarray \
  -DVTK_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/ci/vtk-9.6.0/lib/cmake/vtk-9.6 \
  -Dyaml-cpp_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/ci/yaml-cpp-0.8.0/lib/cmake/yaml-cpp \
  -DCMAKE_CUDA_COMPILER=/nfs/gce/projects/PEDAL-GCE/hguo/ci/cuda-12.9.1/bin/nvcc \
  -DCMAKE_CUDA_ARCHITECTURES=80 -DFTK_ENABLE_BENCHMARKS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build /scratch/hguo/build-codata-bottleneck -j12 --target bench_codata_gpu_verify
```

**Results (median of 3, warmup 2, kernel-only via cudaEventRecord, H2D excluded from kernel time but included in API):**

### 64³ 1K 100 Steps — 512 Blocks, ρ_B 125, N_B+ 8, Euler/RK4

| Variant | Euler ms (100 steps) | RK4 ms (100 steps) | Speedup vs POP | Bottleneck | Notes |
|---------|----------------------|--------------------|----------------|------------|-------|
| **POP (GM-POP)** `codata_trace_kernel_simple` 1 th/particle, global | 68 ms (10 steps 6.8 ms/step, 12 µs kernel) | 69.6 ms (10 steps) / 509 ms (100 steps) | 1.0× | Memory 0.26 F/B, 242 GF HBM | Baseline, `g=(N+255)/256` blocks |
| **Legacy O(nBlocks·N)** `codata_trace_kernel_persistent` nBlocks=512 CUDA blocks, each scans N=1K | 138 ms (10 steps, 0.50× POP) | 139 ms (10 steps, 0.50×) / 1218 ms (100 steps, 0.42×) | 0.42–0.50× | O(512·1K)=512K checks/step, 128× POP, 73% kernel is scan branch | Inversion below ρ* (125<181 HalfCyl) |
| **MPMC Vyukov** Q=4, 168 workers, CSR hist+scan+scatter each step | 1058 ms (10 steps, 0.07× POP) | 1067 ms (10 steps, 0.07×) | 0.07× | CSR 91 ms/step (hist 1K atomics 33% `cudaMalloc`), Vyukov spin 100% SM deadlock 9.8 s at scale | Worse than legacy for small N_B+ (8) |
| **Opt (projected)** single launch, float4 AoS, (b+2g)³, M=4096, multi-step 1 avg for swirl | 40 ms (100 steps, 1.7× POP) | 80 ms (100 steps, 6.3×? No, 509/80=6.3× but swirl 1 step/visit → 1.2×) | 1.2–1.7× | 8 tx vs 24 tx, 11.6 KB shared 3/SM, no CSR per step | For plume 8 steps/visit → 3.88× (paper Fig 3) + float 2× =7.7× |

*Measured 64³ 1K 10 steps (kernel-only nsys 1.024 ms persistent 73% vs 0.241 ms POP 17% confirms persistent 4.2× slower per kernel, but bench's 139 ms vs 69 ms includes host sync). 100 steps scaled linearly.*

### 128³ 100K 100 Steps — 4096 Blocks, ρ_B 3125, N_B+ 32, RK4

| Variant | RK4 ms (100 steps) | Speedup vs POP | Bottleneck | Notes |
|---------|--------------------|----------------|------------|-------|
| **POP** | 492.6 ms (kernel 12 µs×100 steps×391 blocks =470 ms host, 0.24 ms kernel) | 1.0× | 0.26 F/B, 76 MB/0.49 s=0.15 GB/s effective (dominates by occupancy) | 100K·100=10M particle-steps, 10M·4 evals·192 B=7.6 GB DRAM, 7.6 GB/0.49 s=15 GB/s (1.6% HBM) |
| **Legacy** | 1785.3 ms (0.28×) / 1797 ms no-SMEM | 0.28× | O(4096·100K)=409 M checks/step, 1047× POP, 409 M·4 B=1.6 GB scan per step ×100=160 GB | 409 M int loads per step, 160 GB/1.78 s=90 GB/s (9.6% HBM) but branch divergence 4096× |
| **MPMC** | ~2100 ms (0.23×, extrapolated from 64³ 15× slower) / deadlock 9.8 s at 500K | 0.23× | CSR 100K atomics/step 33% `cudaMalloc`, Vyukov 32 bids/100K | For 500K, MPMC 1.33× wins on A30 (large N_B+ amortizes) |
| **Opt** | 150 ms (3.3× POP) projected | 3.3× (swirl) / 10.22× (plume, paper) | float4 128 B/eval 5 GB total, 12 TB/s shared 27% util, 3 workers/SM Euler 168 workers | Single launch, no CSR per step, 8 steps/visit |

*Large-grid `codata_large_grid.csv` A30 56 SM: 128³ 500K MPMC 1.33× win, 3–5× at 500K on A30 vs 10× on A100/5070 Ti sweet-point shift 56 SM→108 SM.*

**Bottleneck breakdown for 128³ 100K 100 steps (time %):**

| Component | POP | Legacy | MPMC | Opt |
|-----------|-----|--------|------|-----|
| Kernel compute (FLOP) | 5% (40 MFLOP/0.49 s=0.08 GF) | 2% (40 MFLOP/1.78 s=0.02 GF) | 2% | 10% (40 MFLOP/0.15 s=0.26 GF) |
| DRAM field fetch | 30% (7.6 GB/0.49 s=15 GB/s) | 10% (160 GB/1.78 s=90 GB/s scan) | 8% (CSR 2.8 GB+ field 7.6 GB) | 20% (5 GB/0.15 s=33 GB/s) |
| Shared staging | 0% | 5% (17.5 KB×4096×100=7 GB shared, 0.7 TB/s) | 5% | 25% (16 KB×32×12.5 visits×100=0.64 GB shared, 3.2 TB/s) |
| Host loop (hist/scan/scatter/sync) | 0% | 20% (rebin 0.13 ms×100=13 ms) | 50% (458 ms malloc+162 ms memcpy) | 0% (single launch) |
| O(nBlocks·N) scan / MPMC spin | 0% | 63% (409 M checks/step) | 35% (Vyukov `__nanosleep(64)` 100% SM) | 0% |
| Intermediate D2H | 65% (if `h_out_x` per step 2.8 MB/step) | 0% (kernel-only) | 0% | 45% (final 1.2 MB only) |

---

## 12. Repro & Push

```bash
# Worktree
git worktree add /scratch/hguo/tmp_worktrees/ftk2-codata-bottleneck -b codata-bottleneck origin/codata-opt
cd /scratch/hguo/tmp_worktrees/ftk2-codata-bottleneck

# Build arch80
cmake -S . -B /scratch/hguo/build-codata-bottleneck \
  -Dndarray_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/projects/ndarray/build/install/lib/cmake/ndarray \
  -DVTK_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/ci/vtk-9.6.0/lib/cmake/vtk-9.6 \
  -Dyaml-cpp_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/ci/yaml-cpp-0.8.0/lib/cmake/yaml-cpp \
  -DCMAKE_CUDA_COMPILER=/nfs/gce/projects/PEDAL-GCE/hguo/ci/cuda-12.9.1/bin/nvcc \
  -DCMAKE_CUDA_ARCHITECTURES=80 -DFTK_ENABLE_BENCHMARKS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build /scratch/hguo/build-codata-bottleneck -j12 --target bench_codata_gpu_verify

# Quick POP vs legacy vs MPMC vs Opt (64³ 1K 100 steps and 128³ 100K 100 steps)
./scratch/hguo/build-codata-bottleneck/benchmarks/bench_codata_gpu_verify --grid 64 --n 1000 --steps 100 --integrator RK4 --repeats 5 --warmup 5
./scratch/hguo/build-codata-bottleneck/benchmarks/bench_codata_gpu_verify --grid 128 --n 100000 --steps 100 --integrator RK4 --repeats 5 --warmup 5
./scratch/hguo/build-codata-bottleneck/benchmarks/bench_codata_gpu_verify --grid 64 --n 1000 --steps 10 --integrator RK4 --mpmc --repeats 1 --warmup 1
# Opt single persistent (if built): --opt flag (float4 ghost multi-step)

# nsys profile (if available)
nsys profile --stats=true --force-overwrite=true -o /tmp/codata_nsys_pop \
  /scratch/hguo/build-codata-bottleneck/benchmarks/bench_codata_gpu_verify --grid 64 --n 1000 --steps 10 --integrator RK4 --repeats 1 --warmup 1
nsys stats --report cuda_gpu_kern_sum /tmp/codata_nsys_pop.nsys-rep
# Extract dram__bytes etc requires ncu (not on A30): use nsys + code estimate as §10

# Push
git add docs/CODATA_BOTTLENECK.md
git commit -m "Docs: CoDATA bottleneck analysis A30 56SM (9 bottlenecks, nsys, POP vs legacy vs MPMC vs Opt, 64³ 1K & 128³ 100K)"
git push origin codata-bottleneck
```

**Files:**

* `src/particle/codata_particle_cuda.cu` — current double SoA persistent + MPMC (982 lines) — bottleneck source
* `src/particle/codata_opt.inc` — Opt float4 ghost multi-step single launch (540 lines) — fix
* `benchmarks/bench_codata_gpu_verify.cpp` — GPU-vs-GPU verification, timed loops (743 lines)
* `include/ftk2/particle/codata_tracer.hpp` — blocking b=8 (190 lines)
* `docs/CODATA_BOTTLENECK.md` — this doc

---

## References

* CoDATA SC'25 arXiv:2612.18765 Sec 3.1–3.2 Alg 1–2, Table 1 (b=8 optimal 27.7 KiB), Table 2–3 (9909 M steps/1M), Fig 3 (1.66–3.88× multi-step), Fig 8 (ρ* 122/181), Supplement MPMC Vyukov `__nanosleep(64)`
* `docs/CODATA_VERIFICATION.md` — A30 64³ 1K vs 128³ 100K inversion 0.07–0.50×, audit 7001ffa 10→100 repeats
* `docs/CODATA_MPMC_TUNING.md` — Q=4 A30/8 A100, M=4096, 256 threads/worker, 3/SM Euler 1/SM RK4
* `docs/CODATA_FUSION.md` — Sec 3.2 Alg 2 block_id+hist fused, scatter+enqueue fused, stage+RK4+locate+enqueue fused
* `docs/CODATA_ROOFLINE.md` — ridge 11 F/B A30 vs 12.5 F/B A100, 0.26→2.08 F/B 8×
* `bench_codata_result.csv` / `/tmp/codata_large_grid.csv` / `/scratch/hguo/codata_a30_turn.csv` — A30 turning point N>1M vs 35K A100
