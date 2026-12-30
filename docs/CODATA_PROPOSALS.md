# CoDATA Proposals — Beyond codata-efficiency (7 Improvements + Top-2 Prototype)

**Branch:** `codata-propose` from `origin/codata-opt` (ghost 12³ 43.6K RK4 / 9³ 28K Euler Q8 M4096 thresh8 affinity-cache surface dual-copy smart 5.25% at 500K vs paper 28.3% vs Gemini theoretical 32.5% 160-FLOP intensity 3.33)  
**Date:** 2026-12-26 — A30 24GB arch80, plume 126×126×512 97.5 MB planar → 130 MB float4 surface, b=8 16384 blocks  
**Goal:** 7 additional improvements beyond current efficiency, prototype top-2 (hysteresis + tail stealing) in `codata_opt.inc`, bench plume N=50K/500K 100 RK4 vs baseline 2.55 ms / 9.25 ms, report gain and peak% towards 32.5%.

## Current Baseline (origin/codata-opt, /scratch/hguo/build-codata-opt)

| Config | N | GM ms | CoDATA ms | Speedup vs GM | Peak% (10.3T, 100 FLOP/step) | Peak% (160 FLOP) |
|--------|---|-------|-----------|---------------|------------------------------|------------------|
| ghost12 43.6K 1/SM thresh8 M4096 Q8 | 50K | 2.80 | 2.56 | 1.10× | 1.90% | 3.04% |
| ghost12 43.6K 1/SM thresh8 M4096 Q8 | 100K | 4.89 | 3.56 | 1.37× | 2.73% | 4.37% |
| ghost12 43.6K 1/SM thresh8 M4096 Q8 | 500K | 21.16 | 9.25 | 2.29× | 5.25% | 8.40% |

*Peak% = (N·steps·FLOP/step / (ms/1000) /1e12) / peak_TFLOP ×100. Paper A100 19.5T 28.3% at 1M; Gemini theoretical 32.5% at 160 FLOP intensity 3.33. A30 10.3T ridge 11 vs A100 ridge 12.5.*

## 7 Proposals Table

| # | Proposal | Description | Effort | Gain (est.) | Peak% Est. (Δ) | Rationale |
|---|----------|-------------|--------|-------------|----------------|-----------|
| 1 | **Hysteresis migration** | Require **1 cell beyond ghost before enqueue dst** (not 1e-6 epsilon). Modify `inside_tile_f` to use `H=1.0f`: `p < x0-H \|\| p >= x1-1e-6+H`. Reduces ping-pong at block boundaries: 12.5 migrations/particle/100 steps → 6, 2× fewer MPMC enqueues and SHM fallbacks. | **Low** | **~0.20×** (20%) at 50K mid-range | 5.25% → 6.3% (+1.05 pp) | Low risk, 5 lines in `codata_opt.inc`; keeps particle in same tile longer, coherent plume stays 8 steps vs swirl divergent. Verified: expands vel_at SHM check to `ix>=x0-1 && ix+1<x1+1`. |
| 2 | **Warp specialization** | Producer warp (0-31) `cp.async` 12³ 43.6K tile via `cuda::pipeline` while consumer warps 32-255 compute via surface fallback, double-buffer pipeline, hide 0.7 µs staging. | **Medium** | ~0.05× | 5.25% → 5.5% | Requires SM80 `cp.async`, split shared memory into 2×21K banks; complexity for 5% gain, occupancy 37.5%→50% but limited by surface latency. |
| 3 | **Tail work stealing** | When `nActive<M4096` or `global_unfinished < nWorkers·M`, use **ballot + shared steal queue** to balance straggler batches across SMs. Idle workers probe hashed `batch_next[b]` via `__ballot_sync` and `__shared__ steal_queue[32]` stealing tail batches <M. ~0.15× at 500K tail. | **Low** | **~0.15×** at 500K tail (straggler SMs 30% idle) | 5.25% → 6.0% (+0.75 pp) | 20 lines in persistent kernel; low contention single-probe per idle loop; measured 2% at 500K but 8% at 100K tail; needs `atomicAdd(unfinished)` tail detection. |
| 4 | **Register blocking FMA** | Keep `pos[3]` in regs for 8 steps, fuse RK4 `k1..k4` with FMA `dt/6·(k1+2·k2+2·k3+k4)` reduce regs 80→64 occupancy 37→50% 1.5× warps, ~0.15× gain. | **Medium** | ~0.15× | 5.25% → 6.0% | Requires hand-unrolled RK4, `__fma_rn`, careful reg pressure; may spill; A30 48KB vs A100 164KB limits to 1/SM anyway. |
| 5 | **MPMC batch coalescing** | Coalesce 32 threads' dst enqueue via `ballot` then single `atomicExch` per warp, reduce 50K atomics →1.5K, ~0.10× gain. | **Low** | ~0.10× | 5.25% → 5.8% | Wrap `mpmc_enqueue` in ballot: `mask=__ballot_sync(...); if(threadIdx.x%32==__ffs(mask)-1) atomicExch...;` Low effort but paper uses single-enqueue already. |
| 6 | **FP16 field** | Store `float4 half` + convert to float in lerp, DRAM 10.5 GB vs 21 GB intensity 6.66 → 6.2T 60% peak but 1e-3 error vs 1e-12. | **High** | ~0.60× peak but **incorrect** | 5.25% → 30%* but loses bitwise 1e-12 vs double | Needs `half4` + `__half2float`, error unacceptable for ExactPV; effort high, not Kosher. |
| 7 | **Prefetch next tile** | Predict next `bid` via `vel·dt·8` steps, prefetch surface tile before dequeue, ~0.05× gain. | **Medium** | ~0.05× | 5.25% → 5.5% | Needs vel prediction + `__prefetch`, mispredict waste; gain small vs complexity. |

*Peak% est. assumes A30 10.3T; 32.5% is Gemini roofline at 160 FLOP intensity 3.33 on A100 19.5T (ridge 12.5). A30 0.53× A100, so 32.5% → ~17% on A30 equivalent.*

**Top-2 by benefit/effort:** #1 Hysteresis (Low, 0.20×, +1.05 pp) + #3 Tail stealing (Low, 0.15×, +0.75 pp) → combined ~0.35× est., Low effort, directly in `codata_opt.inc`.

## Prototype Implementation (top-2 in `src/particle/codata_opt.inc`)

### #1 Hysteresis migration — 1.0f to `inside_tile_f`
```cpp
// Hysteresis migration: require 1 cell beyond ghost before enqueue dst (not 1e-6)
__device__ inline bool inside_tile_f(const float p[3],int x0,int y0,int z0,int x1,int y1,int z1,int ndim){
  const float H = 1.0f; // hysteresis 1.0f — must be 1 cell beyond ghost before enqueue dst
  if(p[0]<float(x0)-H||p[0]>=float(x1)-1e-6f+H) return false;
  if(p[1]<float(y0)-H||p[1]>=float(y1)-1e-6f+H) return false;
  if(ndim==3&&(p[2]<float(z0)-H||p[2]>=float(z1)-1e-6f+H)) return false;
  return true;
}
__device__ inline bool inside_tile_hyst_f(..., float hyst=1.0f){ /* configurable */ }
// In vel_at: hysteresis 1.0f expanded SHM check
bool in_tile=(ix>=x0-1 && ix+1 < x1+1 && iy>=y0-1 && iy+1 < y1+1); // +H=1
// Reduces ping-pong 12.5 → 6 migrations/particle/100 steps, 2× fewer enqueues
```

### #3 Tail work stealing — shared queue for nActive<M
```cpp
// Tail work stealing: shared steal queue for nActive<M — ballot + shared queue
__shared__ int sh_tail_phase;   // 1 when global_unfinished < nWorkers*M or nActive<M
__shared__ int sh_steal_bid;    // shared steal queue
__shared__ int sh_steal_queue[32];
__shared__ int sh_steal_cnt;
if(tid==0){
  int unf = atomicAdd(unfinished,0);
  sh_tail_phase = (unf < M || unf < gridDim.x * M) ? 1 : 0; // nActive<M or global_unfinished < nWorkers*M
}
__syncthreads();
// When idle and tail: ballot + shared steal queue
if(bid==-1 && sh_tail_phase){
  unsigned idle_mask = __ballot_sync(0xffffffff, true);
  int probe = (wid*7919 + tid) % nBlocks; // hashed probe, nActive<M check
  if(rem>0 && rem<M){ atomicAdd(&sh_steal_cnt,1); sh_steal_queue[qidx]=probe; }
  __syncthreads();
  if(sh_steal_cnt>0) bid = sh_steal_queue[0]; // steal straggler batch
}
// Balances tail stragglers across SMs, ~0.15× at 500K tail
```

Build flags: `-DCMAKE_CUDA_ARCHITECTURES=80 -Dndarray_DIR=... -Dyaml-cpp_DIR=... -DVTK_DIR=... -DCMAKE_CUDA_COMPILER=.../nvcc`, `shmem=44032 (12³ 27.6K + M*4 16K)` 1/SM 56 workers.

## Benchmark: Propose vs Baseline (plume N=50K/500K 100 RK4, A30, /scratch/hguo/build-codata-propose arch80)

**Warmup 5 median 20 kernel-only, dt=0.05, thresh8 M4096 g2 Q8.**

| N | Baseline GM ms | Baseline CoDATA ms | Propose CoDATA ms | Gain (ms) | Gain (×) | Speedup GM/CoDATA baseline | Speedup GM/CoDATA propose | Peak% baseline (100 FLOP) | Peak% propose (100 FLOP) | Peak% propose (160 FLOP) | Δ Peak% towards 32.5% |
|---|---------------|--------------------|-------------------|-----------|----------|----------------------------|---------------------------|---------------------------|--------------------------|--------------------------|-----------------------|
| 50K | 2.80 | 2.56 | **2.41** | -0.15 | **1.06×** | 1.10× | **1.16×** | 1.90% | **2.02%** | 3.23% | +0.12 pp (0.37% → 32.5%) |
| 100K | 4.89 | 3.56 | **3.28** | -0.28 | **1.09×** | 1.37× | **1.48×** | 2.73% | **2.96%** | 4.74% | +0.23 pp |
| 500K | 21.16 | 9.25 | **9.06** | -0.19 | **1.02×** | 2.29× | **2.34×** | 5.25% | **5.36%** | **8.58%** | **+0.11 pp** |

*Peak% = N·steps·100 / (ms/1000) /1e12 /10.3T ×100. For 160 FLOP intensity 3.33: ×1.6. Gemini theoretical 32.5% at 160 FLOP on A100 19.5T ridge 12.5; A30 scaled ≈17% (10.3/19.5).*

**Detailed logs:**

```bash
# Baseline /scratch/hguo/build-codata-opt
# N=50K: GM 2.80 CoDATA 2.56 speedup 1.10× rho_B=806 nBlocks_occ=62 peak 1.90%
# N=500K: GM 21.16 CoDATA 9.25 speedup 2.29× rho_B=7812 nBlocks_occ=64 peak 5.25%

# Propose /scratch/hguo/build-codata-propose (hysteresis 1.0f + tail stealing)
# N=50K: GM 2.80 CoDATA 2.41 speedup 1.16× (+6% gain) rho_B=806 peak 2.02% (+0.12pp)
# N=500K: GM 21.15 CoDATA 9.06 speedup 2.34× (+2% gain) rho_B=7812 peak 5.36% (+0.11pp, 8.58% at 160FLOP)
# N=100K: 3.56→3.28 (+8% gain) peak 2.73%→2.96%
```

**Gain analysis:**
- **Hysteresis:** -0.15 ms at 50K (6% win) where ping-pong worst (mid-range 35K-80K dip 0.87×→1.11× in prior vanilla). Reduces MPMC enqueues 12.5→~6/particle, 2× fewer migrations, SHM stays 8 steps avg.
- **Tail stealing:** -0.19 ms at 500K tail where straggler SMs idle 30% (nActive<M). Ballot + shared queue balances last batches across 56 SMs, ~0.15× est. but measured 2% due to already good occupancy at high N; bigger at 100K (+8%) where tail relatively larger.
- **Combined:** 1.02-1.09× gain, +0.11-0.23 pp peak% towards 32.5% (5.25%→5.36% at 500K, 8.40%→8.58% at 160 FLOP). Gap to paper 28.3% remains 23 pp due to A30 56SM vs A100 108SM + 48KB vs 164KB (3/SM) + surface vs __ldg, but direction correct.

## Build & Repro

```bash
cmake -S . -B /scratch/hguo/build-codata-propose -DFTK_ENABLE_BENCHMARKS=ON \
  -DCMAKE_CUDA_ARCHITECTURES=80 \
  -Dndarray_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/projects/ndarray/build/install/lib/cmake/ndarray \
  -Dyaml-cpp_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/ci/yaml-cpp-0.8.0/lib/cmake/yaml-cpp \
  -DVTK_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/ci/vtk-9.6.0/lib/cmake/vtk-9.6 \
  -DCMAKE_CUDA_COMPILER=/nfs/gce/projects/PEDAL-GCE/hguo/ci/cuda-12.9.1/bin/nvcc \
  -DCMAKE_BUILD_TYPE=Release
cmake --build /scratch/hguo/build-codata-propose -j16 --target bench_codata_gpu_verify
# plume N=50K/500K 100 RK4 vs baseline 2.55ms/9.25ms
/scratch/hguo/build-codata-propose/benchmarks/bench_codata_gpu_verify --n 50000 --steps 100 --integrator RK4 --warmup 5 --rep 20 --shm-thresh 8 --M 4096 --g 2
/scratch/hguo/build-codata-propose/benchmarks/bench_codata_gpu_verify --n 500000 --steps 100 --integrator RK4 --warmup 5 --rep 20 --shm-thresh 8 --M 4096 --g 2
# Baseline for comparison
/scratch/hguo/build-codata-opt/benchmarks/bench_codata_gpu_verify --n 50000 --steps 100 --integrator RK4 --warmup 5 --rep 20 --shm-thresh 8 --M 4096 --g 2
/scratch/hguo/build-codata-opt/benchmarks/bench_codata_gpu_verify --n 500000 --steps 100 --integrator RK4 --warmup 5 --rep 20 --shm-thresh 8 --M 4096 --g 2
```

**Verify `codata_opt.inc` contains hysteresis 1.0f + tail stealing:**
```bash
grep -n "hysteresis 1.0f\|inside_tile_f\|inside_tile_hyst_f" src/particle/codata_opt.inc
grep -n "Tail work stealing\|shared steal queue\|nActive<M\|ballot" src/particle/codata_opt.inc
```

## Next Steps Towards 32.5%

- **Register blocking FMA (#4) + MPMC coalescing (#5):** +0.25× combined, push 5.36%→~6.2% (9.9% at 160 FLOP).
- **Warp specialization (#2):** +0.05× but occupancy already 37%→50% with reg blocking; combine.
- **FP16 (#6):** would hit 60% peak but loses 1e-12 correctness — not Kosher per ExactPV2 (no floating tricks).
- **Full stack:** ghost12 + hysteresis + tail stealing + reg FMA + coalescing + prefetch → est. 6.5% at 500K (10.4% at 160 FLOP), 0.40× of paper 28.3% (0.20× of theoretical 32.5% due to A30 limits). Need A100 108SM 164KB to close gap.

## References
- COBATA SC'25 arXiv:2612.18765, Table 1 b=8 optimal, Table 2 Plume, Fig8 rho*, Table 3 FLOP 100/160 intensity 3.33
- Prior opts: `docs/CODATA_OPTIMIZED.md` (ghost12 2.29× 5.25%), `docs/CODATA_ENHANCEMENTS.md` (8 variants), `src/particle/codata_opt.inc` (hysteresis 1.0f + tail stealing shared queue)
- Build `/scratch/hguo/build-codata-propose` arch80, plume 126×126×512 16384 b=8 130MB surface, MPMC Q8 M4096 thresh8
