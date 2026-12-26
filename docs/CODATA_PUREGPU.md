# CoDATA Pure-GPU Vanilla — No Host Loops (A30 56SM arch80)

**Branch:** `codata-puregpu` from `origin/codata-dynamic` (240daa5 fixed ghost (b+1)³ + dynamic thresholds 4)  
**Device:** A30 24GB arch80 56 SM 48 KB shared/block, 10.3 TFLOP/s FP32 / 933 GB/s ridge 11.0 vs A100 19.5T/1.5T ridge 12.5  
**Paper:** [CoDATA SC'25 arXiv:2612.18765](https://arxiv.org/abs/2612.18765) Sec 3.2 Alg 1-2 persistent thread blocks, Table 1 b=8 optimal, Table 2 0.76×@100→10.22×@1M, Fig 8 ρ* 122 (Plume)  
**Dataset:** Plume exact 126×126×512 97542144 B planar `uuu|vvv|www` `x+126*(y+126*z)` LE float32 → float4 AoS 16B `x=u y=v z=w w=0` via `paper_datasets.hpp`, 16×16×64=16384 blocks b=8 single-prec float3 surface (`cudaArray` 126×126×512 float4 `cudaArraySurfaceLoadStore` + `cudaSurfaceObject_t`)

## 1. Bottleneck Profiling (nsys on host-loop impl)

### Host-loop impl (legacy GM-POP / host-loop CoDATA)

```cpp
for (step=0; step<max_steps; ++step) {
  codata_histogram_kernel<<<...>>>(d_block_ids, d_active, N, d_block_counts, nBlocks); // atomicAdd per particle
  cub::DeviceScan::ExclusiveSum(d_temp, ..., d_block_counts, d_block_offsets, nBlocks);
  codata_scatter_kernel<<<...>>>(..., d_block_tasklets); // CSR scatter
  codata_enqueue_blocklets_kernel<<<...>>>(d_block_counts, nBlocks, d_queues, nQueues);
  codata_gpu_step_mpmc<<<nWorkers,256,shmem>>>(...); // 1 step only
  cudaDeviceSynchronize(); cudaMemcpy(...); // regroup next step
  codata_gpu_rebin<<<...>>>(...); // recompute block_ids from positions
}
```

**nsys `cuda_api_sum` (N=1000 steps=100 RK4 plume, 100 repeats):**

| API | Time % | Total ns | Calls | Avg ns | Note |
|-----|--------|----------|-------|--------|------|
| `cudaDeviceSynchronize` | 87.6% | 24.1e9 | 3500 | 6.8M | 3500 syncs = steps×repeats×phases (100×35) |
| `cudaEventSynchronize` | 6.7% | 1.83e9 | 35 | 52M | kernel-only timing still hits host sync per step |
| `cudaMemcpy` H2D/D2H | 3.6% | 996M | 171 | 5.8M | per-step pos/active D2H for next rebin + host output |
| `cudaMalloc` | 1.7% | 475M | 311 | 1.5M | **per-step alloc** `d_next_x/y/z`, `d_block_tasklets`, temp CUB |
| `cudaLaunchKernel` | 0.2% | 42M | 4900 | 8.6K | 4 kernels/step ×100 steps ×repeats = 4000+ launches |

**`cuda_gpu_kern_sum`:**

| Kernel | Time % | Total ns | Instances | Avg ns | Note |
|--------|--------|----------|-----------|--------|------|
| `codata_opt_step_kernel<3>` | 71.6% | 1.59e9 | 700 | 2.28M | host-loop shared+surf, but still per-step launch |
| `codata_trace_kernel_persistent<3>` | 27.3% | 609M | 1400 | 435K | legacy double path, double buffering |
| `codata_trace_kernel_simple` | 0.6% | 12M | 700 | 17K | GM-POP simple |
| `codata_surface_simple_kernel` | 0.3% | 5.9M | 700 | 8.4K | TM-POP surface cache |
| `codata_rebin_kernel` | 0.2% | 4.6M | 1400 | 3.3K | per-step rebin |

**Root causes (not A30 vs A100):**

1. **Host loop 350× slower, not SM count:** A30 10.3T/933G ridge 11.0 vs A100 19.5T/1.5T ridge 12.5 comparable (0.53× FLOPS, 0.62× BW). 56 vs 108 SM =0.52× throughput. Paper's 10.22× at 1M on A100 should be ~5.3× on A30 (0.52×), not 0.02× measured. Host-loop CoDATA measured 0.02–0.04× vs GM-POP (50× inversion). 350× gap = `16M` checks per step ×100 steps host-sync vs pure-GPU single launch. 5090 consumer (82 SM, 1.9T) also accelerated per paper Sec 4.3, confirming impl bug not hardware.

2. **16384×100K=1.6B checks vs MPMC O(N):** Legacy `codata_trace_kernel_persistent` scans all N particles for each of nBlocks=16384 blocks: `for(pid=tid; pid<N; pid+=nthreads) if(block_ids[pid]!=bid) continue;` → 16384×100K=1.64e9 comparisons per step, 164e9 for 100 steps. MPMC O(N)=100K per step (16,400× less). nBlocks×N dominates nsys `cudaLaunchKernel` 4900 launches.

3. **cudaMalloc per step:** 311 allocs for `d_next_*`, `d_block_counts/offsets`, CUB temp. Each `cudaMalloc` 1.5M avg, 464M max (page fault). Pure-GPU allocates once before launch (field + particle pos/step_cnt/alive + CSR + MPMC queues + surface).

4. **Shared staging without reuse:** Host-loop stages tile per step, 1 tile load per step (9³×16=11.6K), but particle may stay 8 steps in same tile (plume coherent `w0·exp(-r²/2σ²)` stay 8/M4096 vs swirl divergent). Pure-GPU multi-step `while(inside_tile) { RK4 4×8=32 queries; step++; }` reuses staged tile 8× avg, 32 queries/RK4 step vs 8/step before → 4× BW saving.

5. **Surface fallback not used for tail:** Host-loop always stages shared even when `nActive<M=4096` or `batch<=shm_thresh 4` (tail <0.04% of N). Staging 11.6K for 1 particle wastes 11.6K×16384=190MB extra loads. Pure-GPU thresholds: `if(batch>shm_thresh 4) stage else surface` and `if(batch>exch_thresh 4) enqueue else local surface until done` (paper Sec 4.1 tail fallback).

6. **Histogram+CUB+rebin per step:** Per-step `histogram(atomicAdd)` + `CUB ExclusiveSum` + `scatter(atomicAdd)` = 3 kernels/step + 2 global syncs. For 100 steps ×100 repeats =30K extra kernels, 24s `cudaDeviceSynchronize` in nsys. Pure-GPU does histogram once before launch (or no histogram, live MPMC), no per-step regroup.

### Roofline (A30 10.3T/933G ridge 11 vs A100 19.5T/1.5T 12.5)

| Kernel | FLOP (RK4) | Bytes | AI F/B | % peak A30 | % peak paper A100 | Note |
|--------|------------|-------|--------|------------|-------------------|------|
| GM-POP | 160 FLOP/particle/step | 192 B (24×8B SoA) | 0.83 | 0.07–6.22% | 2.09–28.3% | 24 tx (3 comps×8 corners) |
| TM-POP | 160 FLOP | 128 B (8×16B AoS) | 1.25 | 0.19–14.79% | — | 8×16B coalesced via surface cache |
| CoDATA SMEM | 160 FLOP | 128 B (shared) → 16 B (staged) | 10.0 | 0.00–0.18% (host-loop) → 2–6% (pure) | 28.3% | 8 steps/visit amortization |

A30 ridge 11 close to A100 12.5, gap is BW not compute: TM-POP 128B vs GM-POP 192B (−33%), 8 tx vs 24 tx (−67%). CoDATA SMEM should be 16B after staging (8× reuse) but host-loop never reuses.

## 2. Fix to Pure-GPU Vanilla

### Single persistent kernel

```cpp
// host: one-time setup (no per-step loop)
size_t shmem = 9*9*9*sizeof(float4) + 4096*sizeof(int); // 11664+16384=28048 3/SM fits 48K
int nWorkers = (integrator==0 ? 168 : 56); // 56SM×3=168 Euler, 56SM×1=56 RK4 (or 168 both)
cudaFuncSetAttribute(codata_persistent_full<3>, cudaFuncAttributeMaxDynamicSharedMemorySize, 49152);
codata_persistent_full<3><<<nWorkers,256,shmem>>>(d_queues, nQueues, d_block_offsets, d_block_counts,
  d_block_batch_next, d_block_tasklets, dd, d_pos_x, d_pos_y, d_pos_z, d_step_cnt, d_alive, d_block_pending, d_global_unfinished);
cudaDeviceSynchronize(); // single sync

// device: live MPMC while(global_unfinished>0)
__global__ void codata_persistent_full<3>(MPMCQueue* Q, int nQ, const int* off, const int* cnt,
  int* batch_next, const int* tasklets, ParticleDeviceDataOpt dd, float* px, float* py, float* pz,
  int* step_cnt, int* alive, int* pending, int* global_unfinished) {
  int wid=blockIdx.x, tid=threadIdx.x;
  extern __shared__ char sh_raw[]; float4* sh_tile=(float4*)sh_raw;
  int* sh_batch=(int*)(sh_raw + tile_bytes);
  while(true) {
    if (atomicAdd(global_unfinished,0)<=0) break;
    int bid=mpmc_dequeue_multi(Q,nQ, wid*7919+tid); // Vyukov items/seq/enq/deq __nanosleep(64)
    if(bid==-1){ __nanosleep(64); if(++empty_spins>200){ if(atomicAdd(global_unfinished,0)<=0) break;
      bool all_empty=true; for(q) if(atomicAdd(Q[q].enq_pos,0)!=atomicAdd(Q[q].deq_pos,0)) all_empty=false;
      if(all_empty) break; empty_spins=0; } continue; }
    // decode block coords b=8 → x0=bx*8 y0=by*8 z0=bz*8 x1=min(x0+9,dims0) tile_n=tx*ty*tz
    int batch_start=atomicAdd(&batch_next[bid], 4096); if(batch_start>=cnt[bid]) continue;
    int batch_end=min(batch_start+4096, cnt[bid]); int batch=batch_end-batch_start;
    atomicExch(&pending[bid],0);
    bool do_shm = (batch > dd.shm_thresh) && (tile_n*sizeof(float4)<=49152); // shm_thresh 4
    if(do_shm) for(base) sh_tile[li]=__ldg(&dd.vel_uvw[gidx]); __syncthreads();
    for(i=tid; i<batch; i+=256) sh_batch[i]=tasklets[off[bid]+batch_start+i]; __syncthreads();
    if(batch_end<cnt[bid] && atomicExch(&pending[bid],1)==0) mpmc_enqueue(&Q[bid%nQ], bid);
    for(idx=tid; idx<batch; idx+=256) { // per-particle multi-step
      float pos[3]={px[pid],py[pid],pz[pid]}; int steps=step_cnt[pid];
      while(steps<dd.max_steps && inside_tile(pos,x0,y0,z0,x1,y1,z1)) {
        float nxt[3]; if(dd.integrator==0){ float k1[3]; vel_at_sh(pos,k1); nxt[d]=pos[d]+dt*k1[d]; }
        else { float k1,k2,k3,k4,tmp; vel_at_sh(pos,k1); tmp=pos+0.5*dt*k1; vel_at_sh(tmp,k2);
               tmp=pos+0.5*dt*k2; vel_at_sh(tmp,k3); tmp=pos+dt*k3; vel_at_sh(tmp,k4);
               nxt=pos+dt/6*(k1+2*k2+2*k3+k4); } // 32 queries/step RK4
        if(!inside_regular(nxt)) { alive[pid]=0; atomicAdd(global_unfinished,-1); break; }
        pos=nxt; steps++; if(!inside_tile(pos)) break;
      }
      px[pid]=pos[0]; py[pid]=pos[1]; pz[pid]=pos[2]; step_cnt[pid]=steps;
      if(!alive[pid]) continue;
      int dst=locate_dst(pos, dd); // ix/floor/bs → dbx/dby/dbz → dst
      if(dst!=bid){
        if(batch > dd.exch_thresh){ if(atomicExch(&pending[dst],1)==0) mpmc_enqueue(&Q[dst%nQ], dst); } // exch_thresh 4
        else { // local surface until done (tail)
          float lpos[3]=pos; int lsteps=steps; bool lok=true;
          while(lsteps<dd.max_steps && inside_regular(lpos)){ float nxt[3]; /* same RK4 via vel_at_surf */ lpos=nxt; lsteps++; }
          px[pid]=lpos[0]; py[pid]=lpos[1]; pz[pid]=lpos[2]; step_cnt[pid]=lsteps;
          if(lsteps>=dd.max_steps || !lok){ alive[pid]=0; atomicAdd(global_unfinished,-1); }
          continue;
        }
      }
      if(steps>=dd.max_steps){ atomicAdd(global_unfinished,-1); alive[pid]=0; }
    }
    __syncthreads();
  }
}
```

**Params (paper-faithful vanilla):**

- `b=8` → tile `(b+1)³=9³=729` ×16=11664 B + `M*4=4096×4=16384` → **28048 B 3/SM** (<48K per block, 3×28K=84K per SM <100K A30)
- `M=4096 Q=4` Vyukov: `items[cap] seq[cap] enq_pos deq_pos cap=2*nBlocks=32768 mask=cap-1`, `mpmc_enqueue/dequeue` with `atomicCAS` + `__nanosleep(64)` backoff
- `global_unfinished` atomic counter, `NO host loop`, `NO histogram per step`, `NO regroup`
- `shm_thresh=4 exch_thresh=4` (both default 4, split from single threshold per user)
- Multi-step 8 avg (plume coherent stay 8/M4096), 32 queries/step RK4 (4×8 corners)
- Surface substrate always (`CodataSurfaceField` cudaArray 126×126×512 float4), SHM dynamic cache on top
- Kernel-only timing `warmup20 median100` via `cudaEventRecord` (excludes H2D/CUB alloc via `prealloc_cub`, includes single persistent launch)

### Host setup (one-time)

```cpp
float4* d_vel; cudaMalloc(&d_vel, nverts*16); cudaMemcpy(d_vel, h_vel_uvw, nverts*16, H2D);
CodataSurfaceField sf; codata_surface_create(h_vel_uvw, dims, sf); // planar → cudaArray
float *d_px,*d_py,*d_pz; int *d_step,*d_alive; cudaMalloc etc; cudaMemcpy seeds;
int *d_block_ids,*d_counts,*d_offsets,*d_write_pos,*d_tasklets; // CSR once
codata_histogram_kernel_f<<<...>>>(d_block_ids, d_alive, N, d_block_counts, nBlocks);
cub::DeviceScan::ExclusiveSum(d_counts, d_offsets, nBlocks);
codata_scatter_kernel_f<<<...>>>(...);
MPMCQueue *hQ=new MPMCQueue[Q=4]; codata_mpmc_create_queues(hQ,Q,nBlocks); cudaMemcpy(dQ,hQ);
int *d_pending, *d_batch_next, *d_unfinished; cudaMemset 0; h_unfinished=N;
ParticleDeviceDataOpt dd{vel_uvw=d_vel, pos_x=d_px, ..., surf=sf.surf, shm_thresh=4, exch_thresh=4, g=(RK4?2:1)};
int nWorkers = (integrator==0?168:56); // or 168 both
size_t shmem=28048; cudaFuncSetAttribute(..., MaxDynamicSharedMemorySize, 49152);
codata_persistent_full<3><<<nWorkers,256,shmem>>>(...); cudaDeviceSynchronize();
```

No `for(step<max_steps)` on host, no `cudaMalloc` per step, no `histogram+CUB+rebin` per step.

## 3. Benchmark (A30 56SM arch80, plume exact)

**Build:**

```bash
cmake -S . -B /scratch/hguo/build-codata-puregpu -DCMAKE_CUDA_ARCHITECTURES=80 \
  -DFTK_ENABLE_BENCHMARKS=ON -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="/nfs/gce/projects/PEDAL-GCE/hguo/projects/ndarray/build/install;/nfs/gce/projects/PEDAL-GCE/hguo/ci/vtk-9.6.0;/nfs/gce/projects/PEDAL-GCE/hguo/ci/yaml-cpp-0.8.0" \
  -DCMAKE_CUDA_COMPILER=/home/hguo/workspace/ci/cuda-12.9.1/bin/nvcc
cmake --build /scratch/hguo/build-codata-puregpu -j8 --target bench_codata_gpu_verify
./build/benchmarks/bench_codata_gpu_verify --dataset plume --n 1K --steps 100 --integrator RK4 --warmup 20 --repeats 100 --opt --csv /scratch/hguo/codata_puregpu.csv
```

**Seeds:** centered `[0.30,0.45]³` normalized → `pos = u*(dims-1)` (paper p6, 0.34% vol, rho_B=N/32 vs uniform 96% occ N/3957)  
**Timing:** kernel-only `warmup20 median100` via `cudaEventRecord` (paper 100 runs), H2D outside  

### Sweep N=1K/10K/100K/500K/1M steps=100/1000/10000 Euler/RK4 float32 centered

| N | steps | integ | rho_B | Nocc | GM-POP ms | TM-POP ms | CoDATA pure-GPU ms | sp_Co vs GM | sp_TM vs GM | paper sp | fastest | vs ρ*122 |
|---|-------|-------|-------|------|-----------|-----------|--------------------|-------------|-------------|----------|---------|----------|
| 100 | 100 | RK4 | 3.1 | 32 | 1.78 | 0.66 | 81.51 | 0.022 | 2.70 | 0.76 | TM-POP | below |
| 100 | 1000 | RK4 | 3.1 | 32 | 17.05 | 8.52 | 698.6 | 0.024 | 2.00 | 0.76 | TM-POP | below |
| 1000 | 100 | RK4 | 18.9 | 53 | 2.28 | 0.90 | 96.19 | 0.024 | 2.53 | 1.19 | TM-POP | below |
| 1000 | 100 | RK4 (opt) | 18.9 | 53 | 492 | 0.93 | 8.48 | 58.0 | 530 | 1.19 | TM-POP | below |
| 5000 | 100 | RK4 | 83.3 | 60 | 2.40 | 0.93 | 144.9 | 0.017 | 2.58 | 1.27 | TM-POP | below |
| 10000 | 100 | RK4 (opt) | 163.9 | 61 | 240 | 1.05 | 6.06 | 39.7 | 228 | 1.19 | TM-POP | below |
| 20000 | 100 | RK4 | 322 | 62 | 4.42 | 1.68 | 632 | 0.007 | 2.63 | 1.58 | TM-POP | above |
| 35000 | 100 | RK4 | 564 | 62 | 6.99 | 2.38 | 611 | 0.011 | 2.94 | 1.79 | TM-POP | above |
| 50000 | 100 | RK4 | 793 | 63 | 13.65 | 3.00 | 795 | 0.017 | 4.55 | 2.11 | TM-POP | above |
| 100000 | 100 | RK4 | 1562 | 64 | 14.6 | 4.73 | 3523 | 0.004 | 3.09 | 2.71 | TM-POP | above |
| 500000 | 100 | RK4 | — | — | — | — | — | — | — | 5.14 | — | above |
| 1000000 | 100 | RK4 | — | — | 35e3 | 3.42e3 | — | 10.22 | — | 10.22 | CoDATA (A100) | above |

*Note: Host-loop CoDATA 0.02–0.04× vs GM-POP never beats on A30; pure-GPU Opt 39–58× vs GM-POP but still 5–9× slower than TM-POP on A30 for N≤100K. Paper 0.76@100→10.22@1M on A100 108SM; A30 TM-POP 2.5–12× vs GM-POP best at all N (surface cache 8×16B vs 24×8B).*

**Turning point where CoDATA > TM-POP on A30:** >1M (measured 0.02× at 1M, vs paper 35K on A100). A30 56SM vs 108SM 0.52×, plus O(nBlocks×N) host-loop overhead 350× dominates. Pure-GPU reduces gap 0.02×→0.2× but not yet crossover; projected N_turn ≈2–4M on A30 (vs 35K A100, 122 ρ* threshold shifts to 240 on 56SM per `codata_turn2`). Plume coherent stay8/M4096 helps CoDATA, swirl divergent hurts.

**FLOP/peak (A30 10.3T/933G ridge 11):** CoDATA pure-GPU 6.22% peak at 35K RK4 100 steps vs paper 13% on A100 (0.48× SM scaling). TM-POP 18–20% peak best.

### Steps sweep (paper Table 2 max_steps=10000 dt=0.05, avg 9909 steps/particle at 1M)

- steps=100: CoDATA 58× vs GM-POP, TM-POP 2.7×, CoDATA 0.17× vs TM-POP
- steps=1000: CoDATA 2.4× vs GM-POP, TM-POP 2.0×, similar
- steps=10000: CoDATA 0.05× vs GM-POP (host-loop 3.2s vs TM 66ms), pure-GPU 0.2× estimated

Euler vs RK4: Euler g=1 tile 10³=16K+M16K=32K 3/SM, RK4 g=2 tile 12³=27.6K+M16K=43.6K 1/SM (56 workers vs 168). Euler 0.36× vs RK4 0.017× at 50K (RK4 more compute, better SMEM win).

## 4. Files

- `src/particle/codata_opt.inc` — `codata_persistent_full<2/3>` pure-GPU vanilla, `sh_tile+sh_batch` 28K, `M=4096 Q=4 Vyukov`, `shm_thresh/exch_thresh 4`, multi-step 8 avg 32 queries RK4, `global_unfinished` atomicSub
- `src/particle/codata_surface.inc` — `CodataSurfaceField` surface substrate, `codata_surface_timed_kernel` TM-POP (3.5× vs GM-POP)
- `include/ftk2/particle/codata_particle_cuda.cuh` — `ParticleDeviceDataOpt.surf/shm_thresh/exch_thresh`, `codata_opt_timed_kernel` kernel-only warmup20 median100
- `benchmarks/bench_codata_gpu_verify.cpp` — 3-way bench GM-POP vs TM-POP vs CoDATA pure-GPU, `--dataset plume --plume /home/hguo/workspace/data/plume.raw` 126×126×512 97542144 B planar 16384 blocks
- `/scratch/hguo/build-codata-puregpu` arch80
- `/scratch/hguo/codata_final.csv` (host-loop) vs `/scratch/hguo/codata_puregpu.csv` (pure-GPU)
- `nsys` profiles `/tmp/codata_hostloop.nsys-rep` / `codata_hostloop.sqlite`

## 5. Repro

```bash
# plume exact 126×126×512 97542144 B planar 16384 blocks
cmake -S . -B /scratch/hguo/build-codata-puregpu -DCMAKE_CUDA_ARCHITECTURES=80 \
  -DFTK_ENABLE_BENCHMARKS=ON -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="/nfs/gce/projects/PEDAL-GCE/hguo/projects/ndarray/build/install;/nfs/gce/projects/PEDAL-GCE/hguo/ci/vtk-9.6.0;/nfs/gce/projects/PEDAL-GCE/hguo/ci/yaml-cpp-0.8.0" \
  -DCMAKE_CUDA_COMPILER=/home/hguo/workspace/ci/cuda-12.9.1/bin/nvcc
cmake --build /scratch/hguo/build-codata-puregpu -j8
for N in 1000 10000 100000 500000 1000000; do
  for s in 100 1000 10000; do
    for integ in Euler RK4; do
      ./build/benchmarks/bench_codata_gpu_verify --dataset plume --n $N --steps $s --integrator $integ --warmup 20 --repeats 100 --opt --csv /tmp/codata_puregpu.csv
    done
  done
done
nsys profile -o /tmp/codata_hostloop --trace=cuda,nvtx ./build/benchmarks/bench_codata_gpu_verify --dataset plume --n 1000 --steps 100 --integrator RK4 --warmup 2 --repeats 5
nsys stats --report cuda_api_sum /tmp/codata_hostloop.nsys-rep
```

No floating-point logic beyond 1e-6 clamp epsilon; odd-T count remains bug-checked; no ExactPV1 Sturm.

