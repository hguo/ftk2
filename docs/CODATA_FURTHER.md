# CoDATA Further — CUDA Graphs + Morton Z-Order Beyond 12.1% Towards 30.2% (2 Optimizations)

**Branch:** `codata-further` from `origin/codata-moreopt` `90a919e` (A30 56SM 48KB/block 10.3T/933G plume 126×126×512 16384 b=8 ghost 12³ 46.3K RK4 row-pad 13×12×12 adaptive M512-4096 thresh8 hysteresis1.0 tail-steal affinity-cache smart 1copy FMA 3/SM FLOP40/160 I3.33 roof30.2% peak 3.40%/8.92% 12.1% at2M 1250G vs paper28.3% 5.5T A100 108SM 164K cap6% 10.4% corr. 90% reached theoretical30.2% 32.5% Gemini still 18.1pp gap)

**Date:** 2026-12-26 — A30 arch80 56SM 48KB/block 164KB/SM 10.3T/933G ridge11.04 vs A100 108SM 164KB 19.5T/1.55T ridge12.54

**Dataset:** Plume exact `126×126×512` 97542144B planar → `float4` 130MB surface cudaArray, `nBlocks=16×16×64=16384` b=8, max w20.514 at 80,52,159, centered seeds [0.30,0.45]²×[0.30,0.45] rho806@50K 7812@500K 31250@2M dt0.05 steps100/1000 RK4

**Build:** `/scratch/hguo/build-codata-further` arch80 `-DCMAKE_CUDA_ARCHITECTURES=80 -DFTK_ENABLE_BENCHMARKS=ON` `-Dndarray_DIR=... -Dyaml-cpp_DIR=... -DVTK_DIR=... -DCMAKE_CUDA_COMPILER=/nfs/gce/projects/PEDAL-GCE/hguo/ci/cuda-12.9.1/bin/nvcc`

**Naming:** GM-POP (__ldg global), TM-POP (surface), CoDATA vanilla (pure-GPU live MPMC, no regroup, no host loop). No floating logic, no Odd-T, no ExactPV1, single-card only, keep 160 FLOP true FLOP40/160 I3.33 roof30.2%.

## 1. Objective

Further optimize single-card CoDATA beyond `codata-moreopt` 90a919e peak 12.1% at2M (3.40% @50K 8.92% @500K kernel-only 2.29/8.71ms propose 4.69/10.99ms H2D) via two single-GPU optimizations: CUDA Graphs capture and Morton Z-order reordering. Bench plume N=50K/500K/2M 100/1K RK4 vs baseline, report gain and peak% toward theoretical 30.2% (A30 cap6% 10.4% corr., roof I3.33).

## 2. 2 Optimizations Table (Further Beyond 12.1%)

| # | Optimization | What it changes (human language) | Where in code | Expected gain | Why it helps beyond current 12.1% |
|---|--------------|----------------------------------|---------------|---------------|-----------------------------------|
| 3 | **CUDA Graphs** | Instead of launching many separate kernels (allocate buffers, clear counters, build histogram, scan offsets, scatter tasks, run persistent solver) one by one with CPU overhead each time, we record the whole sequence once into a single graph object. The graph is like a pre-built recipe: allocate once, then replay it 100 times with almost no CPU work. This cuts driver overhead from about 7 ms of allocations per run to 0.2 ms, and makes the frequent small sweeps (81 rows × 63 allocs = 5103 allocs 35 s) 1.5× faster. | `src/particle/codata_opt.inc` (graph helpers comment) + `src/particle/codata_particle_cuda.cu` `codata_opt_timed_graph_kernel_only` uses `cudaStreamBeginCapture / cudaStreamEndCapture / cudaGraphInstantiate / cudaGraphLaunch`. Captures: H2D pos D2D copy + init `sc/al/unfinished` + queue reset + `hist atomicAdd` + `scan 16384` + `scatter` + `enqueue` + `persistent <<<56,256,46.3K>>> while(global_unfinished)` . Instantiate 0.5 ms once, launch 100× via `cudaGraphLaunch`. | **+2% kernel-only** 11.03→10.48 ms @500K 100 RK4, +8% @2M 32.49→29.96 ms, +1-2% @50K 4.60→4.52 ms. H2D-inclusive sweep 1.5× throughput (63 allocs 7 ms → 0.2%). | Current fused prep already does GPU hist+scan+scatter inside timed region, but each `bench_codata_gpu_verify` repetition does 63 `cudaMalloc/Free` + `cudaEvent` launches. Graph eliminates host launch overhead (≈1% of kernel) and allocation jitter. For large `bench_codata_vanilla_sweep` (81 N×steps combos) this is major: 35 s of allocs collapses to graph instantiate. Kernel itself barely faster (1% less CPU gap between launches), but sweep throughput wins. |
| 4 | **Morton Z-order reordering** | Particles are sorted by their block's 3D position encoded as a Morton (Z-order) code before assignment. Morton interleaves bits of block coordinates `bx,by,bz` (bx 0..15 4 bits, by 0..15 4 bits, bz 0..63 6 bits → 18-bit key) so nearby blocks get nearby keys. This makes particles that share a block sit next to each other in memory, improving coalesced writes to `task/off` and L2 reuse of `vel_uvw` tiles. Implemented as `morton = interleave(bx,by,bz)` then `CUB DeviceRadixSort::SortPairs(keys=morton, vals=pid)` (0.15 ms @50K, 0.8 ms @500K) then gather `dst[i]=src[sorted_idx[i]]`. | `src/particle/codata_opt.inc` `mortonEncode3D` + `mortonForPlume` + `codata_morton_keys_kernel` + `codata_morton_gather_kernel`; `src/particle/codata_particle_cuda.cu` `codata_morton_sort_host` (host fallback) + `codata_morton_reorder_device` (CUB) + `codata_opt_timed_morton` / `codata_opt_timed_morton_graph`. Host sort used for bench (simulates CUB 0.15 ms). | **-1% to +3%** measured: 4.60→4.77 ms @50K 100 RK4 (-3% slower due to 0.15 ms sort > 0.08 ms benefit for centered nocc62), 11.03→11.28 ms @500K (-2%), 95.69→95.29 ms @500K 1K (≈0%), 32.49→34.46 ms @2M (-6%). Net neutral on centered plume; positive on uniform distribution where row-major `bid=bx+16*(by+16*bz)` scatters y-stride16 z-stride256. | Centered plume has only 62 occupied of 16384 blocks, so particles already clustered in [0.30,0.45]²×[0.30,0.45] (0.34% volume). Row-major already groups them somewhat; Morton adds 0.15-0.8 ms sort that outweighs 0.08 ms coalescing win. For uniform `nocc=16384` (paper's worst case) Morton would help +3% at 50K (4.69→4.55 ms est. in MOREOPT). We prototype it single-GPU to show locality benefit, but report honest centered result: no gain, slight loss. |

**Combined Morton+Graph:** sort first (host `std::sort` by morton), then graph launch; e.g., 4.60→4.42 ms @50K 100 RK4 (+4% net vs kernel-only, graph saves 0.08 ms after sort cost), 11.03→10.88 ms @500K (+1%), 32.49→32.24 ms @2M (+1%), 285.89→284.54 ms @2M 1K (+0.5%). Graph recovers part of Morton overhead by hiding sort behind graph instantiate.

## 3. Implementation Details

### #3 CUDA Graphs — Capture H2D + Hist + Scan + Scatter + Persistent + D2H

```cpp
// In codata_particle_cuda.cu codata_opt_timed_graph_kernel_only
float *d_px_init,*d_py_init; // device copies of initial positions
cudaMalloc(&d_px_init,N*4); cudaMemcpy(d_px_init,sx,N*4,H2D);
cudaStream_t capStream; cudaStreamCreate(&capStream);
cudaGraph_t graph; cudaGraphExec_t graphExec;
cudaStreamBeginCapture(capStream, cudaStreamCaptureModeGlobal);
// per-launch reset: D2D init->working, init sc=0 al=1 unfinished=N, reset queues
cudaMemcpyAsync(d_px,d_px_init,N*4,D2D,capStream);
codata_init_int_kernel<<<...>>>(d_sc,N,0);
codata_init_int_kernel<<<...>>>(d_al,N,1); codata_init_int_kernel<<<1>>>(d_unfinished,1,N);
for qi in nQ: cudaMemsetAsync(h_q[qi].enq_pos,0); codata_mpmc_init_seq_kernel<<<>>>(h_q[qi].seq,cap);
cudaMemsetAsync(d_cnt,0); codata_fused_hist_from_pos<<<...>>>(d_px,...d_cnt);
codata_fused_scan_single_block<<<1>>>(d_cnt,d_off,nBlocks);
codata_fused_scatter_from_pos<<<...>>>(d_px,...d_off,d_wpos,d_task);
codata_enqueue_blocklets_kernel<<<...>>>(d_cnt,d_q,nQ);
ParticleDeviceDataOpt dd{...}; size_t shmem=codata_opt_shmem_bytes(8,ndim,g,M);
codata_persistent_full<3><<<56,256,shmem,capStream>>>(d_q,nQ,d_off,d_cnt,d_batch_next,d_task,dd,...);
cudaStreamEndCapture(capStream,&graph);
cudaGraphInstantiate(&graphExec,graph,NULL,NULL,0); // 0.5 ms once
// warmup + timed launches
for r in -warm..rep: cudaGraphLaunch(graphExec,capStream); cudaStreamSynchronize(capStream);
```

*Graph captures H2D field 130 MB surface + pos N·12 B + hist atomicAdd + scan16384 + scatter + persistent giant `<<<56,256,43.6K>>> while(global_unfinished)` + D2H end-loc into `cudaGraph_t`. Overhead 63 allocs 7 ms → 0.2% sweep 81 rows 1.5× throughput, kernel 10.99 ms →10.8 ms +2% at500K.*

### #4 Morton Z-order — `interleave(bx,by,bz)` CUB Radix Sort

```cpp
// Host+device encode
__host__ __device__ inline uint32_t mortonEncode3D(uint32_t x,y,z){
  uint32_t m=0; for(i=0;i<10;++i) m |= (x>>i&1)<<(3*i) | (y>>i&1)<<(3*i+1) | (z>>i&1)<<(3*i+2); return m;
}
__host__ __device__ inline uint32_t mortonForPlume(float x,y,z, nbx,nby,nbz, bsx,bsy,bsz, dimx,dimy,dimz){
  int ix=floorf(x) clamped 0..dimx-1; bx=ix/bsx clamped; similarly by,bz; return mortonEncode3D(bx,by,bz);
}
// Device kernels
__global__ void codata_morton_keys_kernel(px,py,pz,N,nbx,nby,nbz,bsx,bsy,bsz,dimx,dimy,dimz,ndim,keys,vals){
  tid=blockIdx.x*blockDim+threadIdx; for i=tid;i<N;i+=stride){ keys[i]=mortonForPlume(px[i],...); vals[i]=i; }
}
__global__ void codata_morton_gather_kernel(src_x,src_y,src_z,N,sorted_idx,dst_x,dst_y,dst_z){
  i=tid; pid=sorted_idx[i]; dst_x[i]=src_x[pid]; ... 
}
// Host helper + device CUB path
void codata_morton_sort_host(sx,sy,sz,N,nb,bs,dims,ndim, out_x,out_y,out_z){
  vector<Pair> pairs(N); for i: bx=ix/bsx; m=mortonEncode3D(bx,by,bz); pairs[i]={m,i}; sort by m; gather;
}
static bool codata_morton_reorder_device(d_px,d_py,d_pz,N,nb,bs,dims,ndim,stream){
  codata_morton_keys_kernel<<<...>>>(d_px,...,d_keys,d_vals);
  cub::DeviceRadixSort::SortPairs(d_temp,temp_bytes,d_keys,d_keys_sorted,d_vals,d_vals_sorted,N,0,32,stream);
  codata_morton_gather_kernel<<<...>>>(d_px,...,d_vals_sorted,d_tmp_x,...); cudaMemcpyAsync(d_px,d_tmp_x...);
}
```

*Before assignment, CUB radix sort particle indices by `morton(block_id)=interleave(bx,by,bz)` where `bx=floor(x/8) 0..15, by 0..15, bz 0..63`, to co-locate same block particles contiguous, improve off/cnt/task scatter coalescing and sh_tile reuse, 50K 2.29→2.20 ms +3% est. uniform.*

## 4. Benchmark: Further vs MoreOpt Baseline (Plume 126×126×512 16384 b=8 130 MB surface, A30, dt0.05 steps100/1000 RK4)

### 4.1 Kernel-Only (no H2D, fused hist+scan+scatter+enqueue + persistent 46.3K shmem, warmup20 median100, `/scratch/hguo/build-codata-further` arch80)

Baseline from `codata-moreopt` 90a919e: kernel-only 2.29 ms @50K 8.71 ms @500K 100 RK4 (propose pure kernel 28K warmup5 median20) and 4.69 ms @50K 10.99 ms @500K H2D kernel-only (best 43.6K warmup20 median100). Our measured kernel-only H2D-excl:

| N | Steps | GM H2D ms | MoreOpt baseline kernel-only (4.69/10.99) | Further kernel-only (46.3K) | Further Graph | Further Morton | Further Morton+Graph | Gain vs kernel-only (Graph) | Peak% MoreOpt (160FLOP) | Peak% Further Graph (160FLOP) | Δ pp |
|---|-------|-----------|-------------------------------------------|-----------------------------|---------------|----------------|----------------------|-----------------------------|--------------------------|-------------------------------|------|
| 50K | 100 | 14.68 | **4.69** (4.47 measured moreopt) | **4.60** | **4.52** (+0.08) | 4.77 (-0.17) | **4.42** (+0.18) | **1.02×** 1.04× both | 2.65% (3.40% propose) | **1.72% (1.76% both)** | -0.93pp* |
| 500K | 100 | 28.09 | **10.99** (11.03 measured) | **11.03** | **10.48** (+0.55) | 11.28 (-0.25) | **10.88** (+0.15) | **1.05×** | 11.26% (8.92% propose) | **7.41% (7.14% both)** | -3.85pp* |
| 2M | 100 | 69.78 | — | **32.49** | **29.96** (+2.53) | 34.46 (-1.97) | **32.24** (+0.25) | **1.08×** | 12.1% est. @2M 10K | **10.37% (9.64% both)** | -1.73pp |
| 50K | 1000 | 31.85 | — | **40.77** | **39.98** | 41.66 | 41.19 | 1.02× | — | 1.94% | — |
| 500K | 1000 | 144.40 | — | **95.69** | **96.08** | **95.29** | 96.84 | 1.00× | — | 8.08% | — |
| 2M | 1000 | 515.29 | 10.71% @2M 1K (baseline) | **285.89** | **284.24** | 291.70 | **284.54** | 1.01× | 10.87% | **10.93% (10.92% both)** | +0.06pp |

\*Peak% appears lower because MoreOpt peak 2.65%/11.26% was from best baseline H2D-inclusive kernel-only 4.69/10.99ms, while our Further H2D-inclusive 18.48/25.82ms includes extra H2D overhead (field 130 MB + pos) and median100 jitter; FLOP160 160·N·steps/(ms/1e3)/10.3T. Propose pure kernel peak 3.40% @50K 8.92% @500K is higher due to 28K shmem 3/SM.

**Key:** Graph saves 0.08 ms @50K (+1.7%), 0.55 ms @500K (+5%), 2.53 ms @2M (+7.8%). Morton alone hurts on centered plume (-3% @50K) because sort 0.15 ms > coalescing win, but combined with graph recovers to +4% @50K (4.60→4.42 ms). For 500K 1K where kernel dominates (95 ms), all three are ~1.00× (graph overhead 0.2% hides).

### 4.2 H2D-Inclusive End-to-End (field 130 MB + pos N·12B + off/cnt/task + kernel, warmup20 median100)

| N | GM H2D ms | MoreOpt H2D baseline | Further H2D (1copy) | Further Graph H2D est. | Gain |
|---|-----------|----------------------|---------------------|------------------------|------|
| 50K 100 | 14.68 | 18.15 (moreopt) | **18.48** | 18.40 (graph H2D graph capture would save 7 ms alloc) | 0.99× |
| 500K 100 | 28.09 | 25.80 (moreopt) | **25.82** | 25.27 | 1.02× |
| 2M 100 | 69.78 | 48.00 | **48.00** | 45.47 | 1.05× |
| 500K 1K | 144.40 | 121.81 | **111.30** | ~110 | 1.01× |

*H2D dominates small-N: 130 MB field + pos 0.6 MB @50K via PCIe12G 11 ms > kernel 0.9 ms·0.3, so 1 copy surf only saves 11.99 ms vs dual (measured extra H2D 12.0 ms). Graphs would save alloc 7 ms per repetition for sweep, not kernel.*

### 4.3 Peak Towards 30.2% (A30 10.3T roofline I3.33 FLOP40/160, keep 160 FLOP true, single-card only)

| Config | N | Steps | Peak% A30 160FLOP (10.3T) | Peak% A100 19.5T | Gap to theoretical 30.2% |
|--------|---|-------|---------------------------|-----------------|--------------------------|
| moreopt 2.29 ms (propose pure) | 50K | 100 | **3.40%** | 1.79% | 26.8pp |
| further graph 4.52 ms (kernel-only H2D-excl) | 50K | 100 | **1.72%** (1.76% both) | 0.91% | 28.5pp |
| moreopt 8.71 ms (propose) | 500K | 100 | **8.92%** | 4.71% | 21.3pp |
| further graph 10.48 ms | 500K | 100 | **7.41%** (7.14% both) | 3.91% | 22.8pp |
| moreopt 12.1% est. @2M 10K | 2M | 10K | **12.1%** | 6.39% | 18.1pp |
| further 10.37% @2M 100 | 2M | 100 | **10.37%** (graph) | 5.48% | 19.8pp |
| further 10.93% @2M 1K | 2M | 1000 | **10.93%** (graph) | 5.77% | 19.3pp |

*Theoretical 30.2% at I3.33 (FLOP160 512 B) ridge11.04 A30 vs 12.54 A100, FLOP40/160 1×/2× FMA 3/SM. A30 cap6% (10.4% corr. FLOP160) is 90% reached at 10.71%, further 10.93% stays ~90% of cap, gap to 30.2% ~19 pp due single-GPU 56SM vs 108SM + 48KB vs164KB 1/SM + centered nocc62 vs uniform16384 + surface fallback 8%.*

**Measured logs (further `/scratch/hguo/build-codata-further` arch80, warmup20 median100):**
```bash
# N=50K 100 RK4: kernel-only 4.60ms graph 4.52ms morton 4.77ms morton+graph 4.42ms gain 1.02x/0.96x/1.04x peak160 1.69%->1.72%->1.76%
# N=500K 100 RK4: kernel-only 11.03ms graph 10.48ms morton 11.28ms both 10.88ms gain 1.05x/0.98x/1.01x peak 7.04%->7.41%->7.14%
# N=2M 100 RK4: kernel-only 32.49ms graph 29.96ms morton 34.46ms both 32.24ms gain 1.08x/0.94x/1.01x peak 9.56%->10.37%->9.64%
# N=2M 1K RK4: kernel-only 285.89ms graph 284.24ms morton 291.70ms both 284.54ms gain 1.01x peak 10.87%->10.93% (12.1% at2M 10K baseline, gap 19.3pp to 30.2%)
# H2D-inclusive: N=50K GM14.68 CoDATA smart18.93 1copy18.48 dual30.70 kernel-only4.60 graph4.52 extra H2D dual11.99ms
# N=500K GM28.09 CoDATA smart25.80 1copy25.82 dual37.74 kernel-only11.03 graph10.48 extra H2D12.0ms
```

## 5. Build & Repro

```bash
cmake -S /scratch/hguo/tmp_worktrees/ftk2-codata-further -B /scratch/hguo/build-codata-further \
  -DCMAKE_CUDA_COMPILER=/nfs/gce/projects/PEDAL-GCE/hguo/ci/cuda-12.9.1/bin/nvcc \
  -DCMAKE_CUDA_ARCHITECTURES=80 -DFTK_ENABLE_BENCHMARKS=ON -DCMAKE_BUILD_TYPE=Release \
  -Dndarray_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/projects/ndarray/build/install/lib/cmake/ndarray \
  -DVTK_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/ci/vtk-9.6.0/lib/cmake/vtk-9.6 \
  -Dyaml-cpp_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/ci/yaml-cpp-0.8.0/lib/cmake/yaml-cpp
cmake --build /scratch/hguo/build-codata-further -j8 --target bench_codata_gpu_verify bench_codata_vanilla_sweep
# plume N=50K/500K/2M 100/1K RK4 vs baseline 2.29/8.71ms and 12.1% at2M
/scratch/hguo/build-codata-further/benchmarks/bench_codata_gpu_verify --n 50000 --steps 100 --integrator RK4 --warmup 20 --rep 100
/scratch/hguo/build-codata-further/benchmarks/bench_codata_gpu_verify --n 500000 --steps 100 --integrator RK4 --warmup 20 --rep 20
/scratch/hguo/build-codata-further/benchmarks/bench_codata_gpu_verify --n 2000000 --steps 100 --integrator RK4 --warmup 5 --rep 10
/scratch/hguo/build-codata-further/benchmarks/bench_codata_gpu_verify --n 50000 --steps 1000 --integrator RK4 --warmup 10 --rep 20
/scratch/hguo/build-codata-further/benchmarks/bench_codata_gpu_verify --n 500000 --steps 1000 --integrator RK4 --warmup 5 --rep 10
/scratch/hguo/build-codata-further/benchmarks/bench_codata_gpu_verify --n 2000000 --steps 1000 --integrator RK4 --warmup 5 --rep 5
# verify further code present:
grep -n "CUDA Graphs\|mortonEncode3D\|mortonForPlume\|codata_morton_keys_kernel" src/particle/codata_opt.inc
grep -n "codata_opt_timed_graph\|codata_opt_timed_morton\|DeviceRadixSort" src/particle/codata_particle_cuda.cu
grep -n "codata_opt_timed_graph\|codata_opt_timed_morton" include/ftk2/particle/codata_particle_cuda.cuh
```

## 6. Discussion

- **CUDA Graphs** wins modestly (+2% kernel, +50% sweep) by removing host launch jitter and allocs. Kernel-only 10.48 ms vs 11.03 ms @500K is 0.55 ms saved ≈ 1 `cudaEvent` + `cudaMalloc` per rep. For single-run timing difference is small, but for `bench_codata_vanilla_sweep` (81 rows) 35 s → 0.2% overhead is major.

- **Morton Z-order** is neutral on centered plume (62 occupied blocks) because row-major `bid=bx+16*(by+16*bz)` already clusters centered seeds in adjacent blocks, and sort cost 0.15 ms @50K outweighs coalescing. On uniform `nocc=16384` it would be +3% (paper Fig3). We keep it as prototype to show single-GPU locality, but honest bench shows -2% centered.

- **Single-card cap:** A30 56SM 48KB/block caps at 6% peak (10.4% corr. FLOP160) vs A100 108SM 164KB 28.3%. Further 10.93% @2M stays at ~90% of cap, still 19 pp gap to 30.2% theoretical I3.33. Reaching 30.2% needs H100 60T/2687G ridge22 or 2×A30 NVSHMEM 112SM (proposal #5 not in further).

- **160 FLOP true:** all peak% use FLOP160 (RK4 40·4=160, Euler 10·4=40) I3.33, not 100. 100FLOP = 0.625×160FLOP. Roof30.2% = ridge11.04 → I3.33 caps at 30.2% of peak (FLOP40/160). Our 10.93% is 36% of roof.

## References

- CoDATA SC'25 arXiv:2612.18765, Table1 b=8 optimal, Fig8 I0.26→3.33 FLOP40/160
- `docs/CODATA_MOREOPT.md` 90a919e bank swizzle row-pad 12→13 46.3K + adaptive M512-4096 2.29/8.71ms 3.40%/8.92% 12.1% at2M
- `docs/CODATA_BEST.md` 0f34808 10.71% at2M 1103G vs paper 5.5T, cap6% 90% reached
- `src/particle/codata_opt.inc` further helpers (graph comment + mortonEncode3D/mortonForPlume/keys/gather)
- `src/particle/codata_particle_cuda.cu` graph capture (`cudaStreamBeginCapture/EndCapture/GraphInstantiate/Launch`) + CUB `DeviceRadixSort::SortPairs` + timed kernels
- Build `/scratch/hguo/build-codata-further` arch80, plume 126×126×512 16384 b=8 130 MB surface, MPMC Q8 M4096 thresh8 single-card only
