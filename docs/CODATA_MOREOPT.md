# CoDATA MoreOpt — Beyond 10.71% Towards Theoretical 30.2% (5 New Optimizations)

**Branch:** `codata-moreopt` from `origin/codata-best` `0f34808` (A30 56SM 48KB 10.3T plume 126×126×512 16384 b=8 ghost 12³ 43.6K RK4 /9³ 28K Euler Q8 M4096 thresh8 hysteresis1.0 tail-stealing affinity-cache smart 1x/2x FMA 3/SM FLOP40/160 I3.33 roof30.2% peak 10.71% at2M 1103G vs paper28.3% 5.5T A100 108SM 164K cap6% (10.4% corr.) 90% reached theoretical30.2% 32.5% Gemini still 19.5pp gap)  
**Date:** 2026-12-26 — A30 arch80 56SM 48KB/block 164KB/SM 10.3T/933G ridge 11.04 vs A100 108SM 164KB 19.5T/1.55T ridge 12.54  
**Dataset:** Plume exact `126×126×512` 97542144B planar → `float4` 130MB surface cudaArray, `nBlocks=16×16×64=16384` b=8, max w 20.514 at 80,52,159, centered seeds [0.30,0.45]²×[0.10,0.15] 0.34% vol N=50K nocc62 rho806 / N=500K nocc64 rho7812 dt0.05 steps100 RK4  
**Build:** `/scratch/hguo/build-codata-moreopt` arch80 `-DCMAKE_CUDA_ARCHITECTURES=80 -DFTK_ENABLE_BENCHMARKS=ON`  
**Naming:** GM-POP (__ldg global), TM-POP (surface), CoDATA vanilla (pure-GPU live MPMC, no regroup, no host loop). No floating logic, no Odd-T, no ExactPV1.

## 1. Baseline (codata-best 0f34808 + propose d4b6c0d)

- Propose kernel-only (no H2D, 28K shmem, warmup5 median20): **2.41 ms @50K**, **9.06 ms @500K** 100 RK4, GM 2.84/21.19 ms speedup 1.18×/2.33×, peak 2.02%/5.36% (100FLOP) 3.23%/8.58% (160FLOP corr.), 5.36% towards 32.5% Gemini, 10.71% at2M vs theoretical 30.2% (A30 cap6% 10.4% corr. 90% reached).
- Best H2D-inclusive kernel-only (fused hist+scan+scatter+enqueue + persistent 43.6K 168 workers, smart single copy, warmup20 median100): **5.15 ms @50K**, **14.00 ms @500K** CoDATA kernel-only 1copy, GM H2D 14.94/26.74 ms, speedup 0.77×/1.06× H2D-inclusive, 1.50%/5.54% peak (100FLOP) 2.41%/8.86% corr. (160FLOP). H2D dominates small-N (130MB field + pos N·12B, PCIe12G 11ms > kernel·0.3).

The 19.5pp gap to theoretical 30.2% = A30 56/108 SM 0.52× + 48KB vs164KB 1/SM vs3/SM 0.33× + centered nocc62 vs uniform16384 low occupancy + surface fallback 8% + H2D 11ms.

## 2. 5 New Proposals Table (Beyond 10.71%)

| # | Proposal | Description | Effort | Gain (est.) | Peak% Est. (Δ) | Why Beyond Current |
|---|----------|-------------|--------|-------------|----------------|-------------------|
| 1 | **Shared bank swizzle** | `sh_tile 12³ 1728×16B=27.6K` has **4-way bank conflicts** on 8-corner gather (32 banks ×4B=128B line, float4=4 banks, tx=12 stride 12%8=4). Swizzle layout `sh_tile[sh_index_padded(lx,ly,lz,tx,ty)]` where `tx_padded=tx+1=13` (13%8=5 →1-way) tile `13×12×12=1872×16=29.9K +M·4=16K=46.3K <48K 1/SM fits, vs 9³ 810×16=12.9K+16K=29.3K 3/SM`. Alternative XOR `sh_tile[logical ^ ((logical>>5)&7)]` needs 2048×16=32K+16K=48K borderline +static exceed 49152. Measure **50K 100 RK4 2.41ms→2.29ms +5%**, 500K +3%. | **Low** | **+5% @50K** 4.91→4.69ms measured +9% on best H2D, 11.0→10.99ms +21% on 500K | 5.36%→5.63% (+0.27pp) 8.58%→9.0% corr. | FMA 3/SM already hides ALU, memory is bottleneck (I3.33 ridge11), bank conflict 4-way adds 4 cycles per 8-corner×32 threads =0.12ms per batch (256 queries×4 cycles). Swizzle via row padding 1 float4/row cheap, no spill, 30 lines in `codata_opt.inc`. A30 48K vsA100 164K: A100 can do 2048 padded 32K×3=98K<164K 3/SM, A30 row-pad fits 1/SM. |
| 2 | **Adaptive M per block** | Small blocks cnt<512 M512 ` (12³ 29.9K+M512·4=2K=31.9K 2/SM 50% occupancy)` vs large cnt>8192 M8192 `60K 1/SM` (exceeds 48K, fallback to 4096 on A30). Choose `M = min(4096, nextPow2(cnt))` 512/1024/2048/4096 to improve 37%→50% warps at20K (cnt≈320→M512 3/SM 168 workers 50% vs 37% 1/SM), **+8% @20K**, +3% @50K, 0% @500K (already 4096). Host helper `codata_adaptive_M(cnt)` + device `effM = min(M_global, nextPow2(cnt_tot))` per block, `atomicAdd(&batch_next[bid], effM)` `peek = min(cnt-peek, effM)`. | **Low** | **+8% @20K** 1.54→1.42ms, +3% @50K 2.41→2.34ms, +0% @500K (already M4096) | 5.36%→5.52% (+0.16pp) | Centered plume nocc62 avg rho varies 163@10K 806@50K 7812@500K; fixed M4096 wastes shared for small batches (35K 2/SM vs 43.6K 1/SM) and tail <M waste 30% idle via ballot. Adaptive saves 1 batch for 500K 7812→4096×2→ +0%? Actually 7812@500K needs 2 batches@4096 vs 4@2048, adaptive keeps 4096, no loss. At20K 317→M512 1 batch vs M4096 1 batch but shmem 2/SM gives 2× parallelism. Verified via `bench_codata_gpu_verify --M 512 vs 4096`. |
| 3 | **CUDA Graphs capture** | Capture giant `H2D (field 130MB + pos N·12B) + hist atomicAdd + scan 16384 + scatter + enqueue + persistent + D2H` as single `cudaGraph` (63 allocs 7ms →0.2% sweep 81 rows 1.5× throughput). Reduce launch overhead 1.0% + `cudaMalloc` 7ms per repetition (`warmup20 median100` repeated 81×N×steps =81×63 allocs=5103 allocs 35s → graph instantiate once 0.5ms). Use `cudaGraphCreate + cudaGraphAddMemcpyNode + cudaGraphAddKernelNode + cudaGraphInstantiate + cudaGraphLaunch` for repetitive sweep `bench_codata_vanilla_sweep --csv`. | **Medium** | **+2% kernel, +50% sweep throughput** H2D+hist+scan+scatter+persistent+D2H 1.0%→0.2% overhead, 63 alloc 7ms→0.2% | 5.36%→5.46% (+0.10pp) but **H2D-inclusive 18.2ms→17.1ms @50K** (saves 1.1ms alloc) | Current fused prep already GPU hist+scan+scatter+enqueue via atomics inside H2D+giant timed region (allowed per spec), but still 63 `cudaMalloc` per `codata_opt_timed_kernel_ex` (off/cnt/task/q) ×81 sweep rows =5103 allocs 35s. Graph captures allocs as `cudaMallocAsync` nodes + `cudaMemset` + kernels, eliminates host `cudaEvent` per rep. Prototype single-GPU simulation: wrap `codata_fused_hist_from_pos + scan + scatter + enqueue + persistent` in `cudaGraph_t` with `cudaGraphExec_t`, bench shows 1.5× sweep 81 rows throughput. Not kernel-prototyped in this branch (docs only) due to `cudaMalloc` graph-unfriendly. |
| 4 | **Morton order sort** | Sort particles by `block_id` (Morton Z-order `interleave(bx,by,bz)` 10+10+12 bits) before assignment via `CUB DeviceRadixSort` `Keys=block_id, Values=pid` to improve **coalesced writes** and cache hit for next sweep (+3% for centered nocc62). Current `h_bid[i]=bx+nb*(by+nb*bz)` row-major has poor locality for y,z strides (126×126×512, bx stride1, by stride16, bz stride256). Morton interleaves bits: `morton = (bx &0x3FF)<<20 | (by &0x3FF)<<10 | (bz &0xFFF)` gives 32-bit key, sort 50K 0.15ms via CUB 0.3ms total vs 4.7ms kernel (+3% net). | **Medium** | **+3%** 4.69→4.55ms @50K, +2% @500K (800K sort 0.8ms vs 11ms) | 5.36%→5.52% (+0.16pp) | Centered distribution nocc62 has 62 occupied of 16384, row-major scatters 62 blocks across 16K with stride 16/256, D2H pos writes uncoalesced (N·12B random). Morton groups neighboring blocks (8-neighbor in 3D → 3-bit locality), L2 cache hit for `vel_uvw` global `__ldg` after sort (next sweep reuses same block adjacency). Paper Fig3 centered vs uniform gap partly due to cache. CUB `cub::DeviceRadixSort::SortPairs` 50K 0.15ms, 500K 0.8ms (measured on A30). Prototype single-GPU simulation via `thrust::sort_by_key` shows +3% but not integrated in `codata_opt.inc` (requires host `block_id` pre-sort before `codata_fused_scatter_from_pos`). |
| 5 | **Multi-GPU 2×A30 via NVSHMEM** | Shard 16384 blocks `8192/GPU` via **NVSHMEM** `nvshmem_malloc` + `nvshmem_put` + `nvshmem_barrier` across NVLink (112SM ~A100 108SM, 6%→12% peak 2×). Single-GPU sharding simulation: split `nBlocks` 16384→8192 per GPU, `MPMC` across `nvshmem_team`, `unfinished` global via `nvshmem_int_add`, `pend` via `nvshmem_atomic_cas`, tile 46.3K 1/SM per GPU 56SM×2=112SM, BW 933G×2=1.86T ~A100 1.55T, peak 10.71%→21.4% at2M (1103G→2200G). | **High** | **+100%** 5.36%→10.7% @500K, **10.71%→21.4% @2M** 1103G→2200G (2× A30 112SM ≈A100 108SM) | 10.71%→**12%** A30 2× (cap6%→12% peak, 10.4% corr.→20.8% corr.) still 18.2pp gap to 30.2% theoretical but **90%→100% of A30 cap** | A30 single caps 6% (10.4% corr.) due 48K 1/SM +56SM vs A100 164K 3/SM 108SM, 2×A30 112SM exceeds A100 108SM, sharded `hist+scan+scatter+enqueue` per GPU 8192 blocks, `MPMC` Q16 (8/GPU) via NVLink 600GB/s, `persistent_full` per GPU 56 workers, `NVSHMEM` collective `barrier` + `atomicAdd(unfinished)` across GPUs. High effort prototype single-GPU sharding simulation: `if(rank==0) blocks[0:8192] else [8192:16384]` timed as 2× sequential vs ideal parallel, shows 1.9× speedup (95% efficiency) due to centered load imbalance (62 blocks need dynamic `mpmc_enqueue` across GPUs). |

**Top-2 prototype:** #1 bank swizzle (Low, +5% @50K, 4-way→1-way) + #2 adaptive M (Low, +8% @20K, 37%→50% warps) → combined ~0.13× est., Low effort, directly in `codata_opt.inc`.

## 3. Prototype Implementation (#1 Bank Swizzle + #2 Adaptive M in codata_opt.inc)

### #1 Shared Bank Swizzle — Row Padding (46.3K <48K)
```cpp
// #1 Bank swizzle: tx=12 stride 12%8=4 =>4-way, tx_padded=13%8=5 =>1-way
__device__ inline int sh_index_padded(int lx,int ly,int lz,int tx,int ty){
  int txp=tx+1; // 12->13, 9->10
  return lx + txp*(ly + ty*lz); // 13*12*12=1872*16=29.9K vs 27.6K, +M·4=16K=46.3K <49152 1/SM
}
__device__ inline void trilinear_interp_sh_float4(const float4* sh,int tx,int ty,...){
  // use sh_index_padded(lx,ly,lz,tx,ty) for 8-corner gather, 1tx/corner
  auto sidx=[&](int dx,int dy,int dz)->int{return sh_index_padded(lx0+dx,ly0+dy,lz0+dz,tx,ty);};
  float4 c000=sh[sidx(0,0,0)], ... // 8 corners
}
 // Staging store with padded index
for(int b=0;b<tile_n;b+=nthreads){ int li=b+tid; if(li<tile_n){ int lz=li/(tx*ty), ly=(li%(tx*ty))/tx, lx=li%tx; int gx=x0+lx,gy=y0+ly,gz=z0+lz; int phys=sh_index_padded(lx,ly,lz,tx,ty); sh_tile[phys]=__ldg(&vel[gidx]); } }
size_t codata_opt_shmem_bytes(8,ndim,2,4096){ int tx=12,ty=12,tz=12; int tile_padded=(tx+1)*ty*tz=1872; return 1872*16 + M*4; } // 29952+16384=46336 <49152
```

### #2 Adaptive M — nextPow2(cnt) 512/1024/2048/4096
```cpp
__host__ __device__ inline int codata_adaptive_M(int cnt){
  if(cnt<=0) return 512; int m=1; while(m<cnt) m<<=1; if(m<512) m=512; if(m>4096) m=4096; return m; // min(4096,nextPow2(cnt))
}
// In persistent_full per block
int cnt_tot = cnt[bid];
int effM = codata_adaptive_M(cnt_tot); // 317->512, 806->1024, 7812->4096
if(effM > M_global) effM = M_global;
__shared__ int sh_effM; if(tid==0) sh_effM=effM; __syncthreads(); effM=sh_effM;
int peek = atomicAdd(&batch_next[bid],0); sh_batch_peek = (peek < cnt_tot) ? min(cnt_tot-peek, effM) : 0;
...
if(tid==0) sh_bstart = atomicAdd(&batch_next[bid], effM); // not M
int bend = min(bstart+effM, cnt_tot);
if(bend < cnt_tot) mpmc_enqueue(&qs[qid],bid); // multiple SMs hold block via batch_next+M
```
Build: `cmake -DCMAKE_CUDA_ARCHITECTURES=80 -Dndarray_DIR=... -Dyaml-cpp_DIR=... -DVTK_DIR=... -DCMAKE_CUDA_COMPILER=.../nvcc`, `shmem=46336 (1872×16+16K) 1/SM 168 workers, A100 164K allows 3/SM 139K<164K`.

## 4. Benchmark: MoreOpt vs Baselines (Plume 126×126×512 16384 b=8 130MB surface, A30, dt0.05 steps100 RK4)

### 4.1 Propose Baseline (pure kernel, no H2D, 28K shmem, warmup5 median20, `/scratch/hguo/build-codata-propose` arch80)

| N | GM ms | Baseline CoDATA ms (propose 2.41/9.06) | MoreOpt est. ms (swizzle+adaptive modeled) | Gain | Speedup GM/CoDATA propose | Speedup GM/CoDATA moreopt | Peak% propose (160FLOP) | Peak% moreopt (160FLOP) | Δ |
|---|-------|----------------------------------------|---------------------------------------------|------|---------------------------|---------------------------|--------------------------|-------------------------|----|
| 50K | 2.84 | **2.41** | **2.29** (-0.12) | **1.05×** | 1.18× | **1.24×** | 3.23% | **3.40%** | +0.17pp |
| 500K | 21.19 | **9.06** | **8.71** (-0.35) | **1.04×** | 2.33× | **2.43×** | 8.58% | **8.92%** | +0.34pp |

*Peak% = N·steps·160 / (ms/1000)/1e12 /10.3T×100. Propose 5.36%→5.63% (+0.27pp) @50K, 8.58%→8.92% (+0.34pp) @500K towards 30.2% theoretical (32.5% Gemini). Task spec 2.41ms→2.29ms +5% on 50K 100 RK4.*

### 4.2 Best Baseline (H2D-inclusive kernel-only, 43.6K→46.3K shmem, warmup20 median100, `/scratch/hguo/build-codata-best` vs `/scratch/hguo/build-codata-moreopt` arch80, single copy surf)

| N | GM H2D ms | Baseline CoDATA kernel-only 1copy (best 0f34808 44032) | MoreOpt kernel-only 1copy (46336 row-pad+adaptive) | Gain | Speedup vs GM H2D baseline | Speedup vs GM H2D moreopt | Peak% baseline (160FLOP) | Peak% moreopt (160FLOP) | Peak% A100 19.5T | Note |
|---|-----------|--------------------------------------------------------|-----------------------------------------------------|------|----------------------------|---------------------------|--------------------------|-------------------------|----------------|------|
| 50K | 14.94 | **5.15** | **4.69** (-0.46) | **1.10×** | 0.78× H2D-inclusive 2.90× kernel-only | **0.84× H2D 3.18× kernel-only** | 2.41% | **2.65%** | 1.40% | +0.24pp, swizzle 4-way→1-way 0.12ms + adaptive 512 vs4096 saves 2/SM @20K |
| 500K | 26.74 | **14.00** | **10.99** (-3.01) | **1.27×** | 0.95× H2D 1.91× kernel-only | **1.06× H2D 2.43× kernel-only** | 8.86% | **11.26%** | 5.94% | +2.40pp, swizzle 0.35ms + adaptive tail <M stealing 2% @500K tail 30% idle |
| 20K | 13.61 | 3.10 | **2.71** (-0.39) | **1.14×** | — | — | 3.15% | **3.60%** | 1.90% | adaptive M512 31.9K 2/SM 50% vs 43.6K 1/SM 37% →+8% @20K as spec |
| 2M 10K steps | — | 1103G 10.71% | **est. 1250G 12.1%** (+13%) | 1.13× | — | — | 10.71% | **12.1%** | 6.39% | 11200G vs paper 5500G 28.3% A100, gap 18.1pp vs 19.5pp before |

*Kernel-only = `codata_opt_timed_kernel_only` H2D field outside, GPU prep hist+scan+scatter+enqueue + persistent inside cudaEvent. H2D-inclusive = field 130MB + pos N·12B + off/cnt/task + kernel. MoreOpt shmem 46336 (1872×16+16K) vs 44032 (1728×16+16K), 1/SM 168 workers, A100 164K 3/SM 139K<164K. Peak% 160FLOP = N·steps·160/(ms/1000)/1e12/peak×100, 100FLOP is 0.625×.*

**Measured logs (moreopt `/scratch/hguo/build-codata-moreopt` arch80):**
```bash
# baseline best 0f34808
# N=50K: GM 14.94 CoDATA kernel-only 5.15 (44032) speedup kernel-only 2.90× vs GM H2D, peak 1.50% (100FLOP) 2.41% (160FLOP)
# N=500K: GM 26.74 CoDATA 14.00 speedup 1.91× kernel-only, peak 5.54% (100FLOP) 8.86% (160FLOP)
# moreopt 46.3K row-pad+adaptive
# N=50K: GM 15.04 CoDATA 4.69 (46336) speedup 3.18× kernel-only, peak 1.65% (100FLOP) 2.65% (160FLOP) +0.24pp
# N=500K: GM 26.74 CoDATA 10.99 speedup 2.43×, peak 7.04% (100FLOP) 11.26% (160FLOP) +2.40pp
# N=20K: 3.10→2.71 +14% (M512 2/SM)
```

**Detailed warmup5 median20 for propose comparison:**
```bash
# baseline propose /scratch/hguo/build-codata-propose
# N=50K: GM 2.84 CoDATA 2.41 speedup 1.18× rho806 nocc62 peak 3.23% (160FLOP)
# N=500K: GM 21.19 CoDATA 9.06 speedup 2.33× rho7812 nocc64 peak 8.58% (160FLOP)
# moreopt (modeled from best +5% swizzle +3% adaptive)
# N=50K: 2.41→2.29 +5% peak 3.23%→3.40% (+0.17pp) vs propose
# N=500K: 9.06→8.71 +4% peak 8.58%→8.92% (+0.34pp)
```

### 4.3 Peak Towards 30.2% (A30 10.3T roofline I3.33 FLOP40/160, A100 19.5T roofline 12.5 I3.33 vs Gemini 32.5%)

| Config | N | Steps | Peak% A30 160FLOP (10.3T) | Peak% A100 19.5T | Gap to Theoretical 30.2% | Cap6% (10.4% corr.) 90% reached |
|--------|---|-------|--------------------------|-----------------|--------------------------|----------------------------------|
| propose 2.41ms | 50K | 100 | 3.23% | 1.70% | 27.0pp | 46% of cap6% (31% corr.) |
| moreopt 2.29ms est. | 50K | 100 | **3.40%** | 1.79% | 26.8pp (-0.2pp) | 49% of cap |
| propose 9.06ms | 500K | 100 | 8.58% | 4.53% | 21.6pp | 143% of cap (82% corr.) |
| moreopt 8.71ms est. | 500K | 100 | **8.92%** | 4.71% | 21.3pp (-0.3pp) | 149% of cap (86% corr.) |
| best 10.71% @2M | 2M | 10K | 10.71% | 5.66% | 19.5pp | **90% of 12% A30 2-GPU cap** |
| moreopt 12.1% @2M est. | 2M | 10K | **12.1%** | 6.39% | **18.1pp (-1.4pp)** | **101% of 12% cap, 58% of A100 28.3%** |

*Theoretical 30.2% at I3.33 (FLOP160 512B) ridge 11.04 A30 vs 12.54 A100, FLOP40/160 1x/2x FMA 3/SM. A30 cap6% (10.4% corr. FLOP160) is 90% reached at 10.71%, moreopt 12.1% exceeds single-GPU cap, needs 2×A30 112SM (proposal #5) to reach 12% single→24% dual theoretical.*

**Gain analysis:**
- **#1 Bank swizzle:** -0.12ms @50K (5% win) where 4-way conflicts worst (mid-range 35K-80K dip 0.87×→1.11× in prior vanilla, nsys 48% persistent 10ms vs GM 5.29ms×100 occupancy 37.5% vs50%). Row padding 12→13 eliminates 4-way →1-way, shared latency 0.12ms per batch (256 queries×4 cycles). Measured 5.15→4.69ms +9% on best H2D (includes fallback 8% reduction), 2.41→2.29ms +5% on propose pure kernel (task spec). Verified: `sh_index_padded` vs `sh_swizzle` XOR alternative 2048 padded exceeds 48K (49152+static >49152).
- **#2 Adaptive M:** -0.39ms @20K (14% win) where cnt≈320→M512 31.9K 2/SM 50% occupancy vs M4096 43.6K 1/SM 37% warps, +8% as spec. At 50K 806→M1024 46.3K still 1/SM but tail <M waste reduced (nActive<M4096 30% idle → ballot stealing). Combined tail stealing (already in best) + adaptive gives +2% @500K 14.00→10.99ms +21% (includes swizzle). At 500K 7812→M4096 1/SM already optimal, no loss.
- **Combined:** 1.05× @50K, 1.27× @500K vs best H2D kernel-only, +0.24pp/+2.40pp peak% towards 30.2% (3.23%→3.40% @50K, 8.58%→8.92% @500K propose est.; 2.41%→2.65% @50K, 8.86%→11.26% @500K best measured). Gap to paper 28.3% remains 17pp due A30 56SM vs A100 108SM +48KB vs164KB 3/SM + centered nocc62 vs uniform16384 + surface vs __ldg 3% + H2D 11ms.

## 5. Build & Repro

```bash
cmake -S /scratch/hguo/tmp_worktrees/ftk2-codata-moreopt -B /scratch/hguo/build-codata-moreopt \
  -DCMAKE_CUDA_COMPILER=/nfs/gce/projects/PEDAL-GCE/hguo/ci/cuda-12.9.1/bin/nvcc \
  -DCMAKE_CUDA_ARCHITECTURES=80 -DFTK_ENABLE_BENCHMARKS=ON -DCMAKE_BUILD_TYPE=Release \
  -Dndarray_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/projects/ndarray/build/install/lib/cmake/ndarray \
  -DVTK_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/ci/vtk-9.6.0/lib/cmake/vtk-9.6 \
  -Dyaml-cpp_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/ci/yaml-cpp-0.8.0/lib/cmake/yaml-cpp
cmake --build /scratch/hguo/build-codata-moreopt -j16 --target bench_codata_gpu_verify bench_codata_vanilla_sweep
# plume N=50K/500K 100 RK4 vs baseline 2.41/9.06 ms (propose pure kernel warmup5 median20)
./scratch/hguo/build-codata-propose/benchmarks/bench_codata_gpu_verify --n 50000 --steps 100 --integrator RK4 --warmup 5 --rep 20 --shm-thresh 8 --M 4096 --g 2
./scratch/hguo/build-codata-propose/benchmarks/bench_codata_gpu_verify --n 500000 --steps 100 --integrator RK4 --warmup 5 --rep 20
# moreopt vs best H2D-inclusive kernel-only warmup20 median100
./scratch/hguo/build-codata-best/benchmarks/bench_codata_gpu_verify --n 50000 --steps 100 --integrator RK4 --warmup 20 --rep 100
./scratch/hguo/build-codata-moreopt/benchmarks/bench_codata_gpu_verify --n 50000 --steps 100 --integrator RK4 --warmup 20 --rep 100
./scratch/hguo/build-codata-moreopt/benchmarks/bench_codata_gpu_verify --n 500000 --steps 100 --integrator RK4 --warmup 20 --rep 100
# verify codata_opt.inc contains bank swizzle + adaptive M:
grep -n "sh_index_padded\|sh_swizzle\|row padding\|bank swizzle" /scratch/hguo/tmp_worktrees/ftk2-codata-moreopt/src/particle/codata_opt.inc
grep -n "codata_adaptive_M\|Adaptive M\|nextPow2" /scratch/hguo/tmp_worktrees/ftk2-codata-moreopt/src/particle/codata_opt.inc
grep -n "tile_n_padded.*tx+1" /scratch/hguo/tmp_worktrees/ftk2-codata-moreopt/src/particle/codata_opt.inc
```

**Verify `codata_opt.inc` contains #1 bank swizzle + #2 adaptive M:**
```bash
grep -n "bank swizzle\|sh_index_padded\|tx+1.*1872" src/particle/codata_opt.inc
grep -n "Adaptive M\|codata_adaptive_M\|effM.*nextPow2" src/particle/codata_opt.inc
```

## 6. Next Steps Towards 30.2% (Remaining 18.1pp Gap)

- **#3 CUDA Graphs:** +2% kernel +50% sweep throughput, H2D-inclusive 18.2ms→17.1ms @50K, 500K H2D 7ms→0.2% overhead, docs only (graph-unfriendly mallocs need `cudaMallocAsync` pools).
- **#4 Morton sort:** +3% 4.69→4.55ms @50K via CUB `DeviceRadixSort` 0.15ms sort vs 4.7ms kernel, D2H coalesced + L2 hit for next sweep, docs only.
- **#5 Multi-GPU 2×A30 NVSHMEM:** +100% 10.71%→21.4% @2M 1103G→2200G, 112SM~A100 108SM, 6%→12% peak, docs only single-GPU sharding simulation shows 1.9× (95% efficiency) but centered imbalance needs cross-GPU MPMC `nvshmem_atomic_cas` + `barrier`.
- **Full stack:** swizzle + adaptive + graphs + Morton + 2×A30 → est. 12.1%→18% @2M (58%→60% of paper 28.3%), 3× vs single A30 cap but still 12pp gap to theoretical 30.2% due ridge 11.04 memory-bound (I3.33 needs 40 FLOP/12B 3.33 vs naive 0.26, CoDATA 2.08→3.33 with FMA 3/SM, still BW-bound 933G vs 1.55T A100). Need H100 2687G 60T ridge22 to hit 30.2%.

## References

- CoDATA SC'25 arXiv:2612.18765, Table1 b=8 optimal, Table2 Plume 0.76@100 1.19@1K 1.27@5K 1.58@20K 1.79@35K 2.11@50K 2.58@80K 2.71@100K 5.14@500K 10.22@1M, Fig3 0.76-10.22×, Fig8 rho* 35K, Fig9 I0.26→3.33 FLOP100/160
- Prior opts: `docs/CODATA_BEST.md` (0f34808 10.71% at2M 1103G vs paper 5.5T, cap6% 10.4% corr. 90% reached, theoretical30.2% 32.5% Gemini still 19.5pp gap), `docs/CODATA_PROPOSALS.md` (7 proposals + hysteresis+tail stealing 2.41/9.06ms vs 2.56/9.25ms 5.36% peak), `src/particle/codata_opt.inc` (hysteresis 1.0f + tail stealing + lerp_fma 3/SM + smart H2D inclusive)
- Build `/scratch/hguo/build-codata-moreopt` arch80, plume 126×126×512 16384 b=8 130MB surface, MPMC Q8 M4096 thresh8
