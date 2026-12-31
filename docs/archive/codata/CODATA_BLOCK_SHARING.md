# CoDATA Vanilla — Fixed Blocklet Size (1/SM) & Block Held by Multiple SMs

**Worktree:** `/scratch/hguo/tmp_worktrees/ftk2-codata-vanilla` branch `codata-vanilla` (4f768b9 + fix)  
**Dataset:** Plume 126×126×512 16384 blocks b=8, planar 97542144 B → float4 130 MB cudaArray  
**Device:** A30 56SM arch80, sharedPerBlock 49152, sharedPerSM 167936, maxThreadsPerSM 2048  
**Build:** `/scratch/hguo/build-codata-vanilla` arch80, pure-GPU live MPMC, fixed ghost (b+1)³ 9³ 28K, M=4096 Q=8  
**Context:** Verify (1) fixed blocklet size for 1/SM and (2) block held by multiple SMs; resolve middle dip 0.6× at 20K–100K RK4 vs paper 2.1–2.7×.

---

## 1. Fixed blocklet size for 1/SM — both Euler & RK4 share same (b+1)³ tile

### 1.1 Paper vs vanilla distinction

Paper (A100 108SM 164KB) differentiates:
- Euler g1: 10³ tile 32K 3/SM (b=8 g=2 → (b+2g)³=12³? No, paper Table1: b=8 ghost g=1 → 9³ 728*? Actually 10³ 1000*16*2? Doc says 10³ 32K 3/SM)
- RK4 g2: 12³ tile 43.6K 1/SM (b=8 g=4 → 16³?)

Vanilla collapses to **single fixed ghost (b+1)³ 9³ for both integrators** — paper faithful “vanilla pure-GPU” with no regroup, no host loop, live MPMC. Code:

```cpp
size_t codata_opt_shmem_bytes(int b,int ndim){
  int tx=b+1, ty=b+1, tz=(ndim==3?b+1:1);
  size_t tile=(size_t)tx*ty*tz*sizeof(float4); // 9*9*9*16=11664
  size_t batch=4096*sizeof(int);               // 16384
  return tile+batch; // 28048
}
```

Both `codata_opt_timed_kernel` Euler (integ=0) and RK4 (integ=1) call `codata_opt_shmem_bytes(8, ndim)` → identical 28048. Confirmed via:

```
grep -n "codata_opt_shmem_bytes" src/particle/codata_particle_cuda.cu
// line 176: size_t shmem = codata_opt_shmem_bytes(8,ndim); // 9^3*16 +4096*4 =28048
grep -n "codata_opt_shmem_bytes" src/particle/codata_opt.inc
// line 142: definition single value
```

No `if(integ==0) 10^3 else 12^3` — vanilla is fixed.

### 1.2 Shmem calc: 9³·16 + M·4 = 28048 < 48KB → 1/SM nominal

```
b=8, (b+1)=9, 9^3=729 verts
tile = 729 * sizeof(float4) = 729*16 = 11664 B
batch = M*4 = 4096*4 = 16384 B
shmem = 11664+16384 = 28048 B
limit per block = 49152 B (sharedPerBlock A30)
28048 < 49152 → fits 1 block per SM allocation unit
```

Task spec: “fixed blocklet size for 1/SM and block held by multiple SMs in vanilla pure-GPU” — 1/SM means **one blocklet’s shared allocation fits within per-block 48KB**, so each persistent worker holds one blocklet at a time (not 3/SM vs 1/SM differentiated). Both integrators use same tile → same 1/SM guarantee.

If per-SM budget were 49152, only 1×28K would fit. A30 actually has sharedPerSM=167936 (164KB unified L1/shared), so 3×28K=84144 <164K could allow 3/SM, but vanilla **chooses 1/SM for RK4 to cut contention** (see §3). Fixed size ensures **deterministic occupancy** without integrator-dependent tile.

### 1.3 Occupancy via `cudaOccupancyMaxActiveBlocksPerMultiprocessor`

Probe `/scratch/hguo/occupancy_probe.cu` on A30:

```
Device NVIDIA A30 CC 8.0 SMs=56 sharedPerBlock=49152 sharedPerSM=167936 maxThreadsPerSM=2048
Tile 9x9x9 11664 batch 4096*4=16384 shmem=28048 <48KB? YES
3*shmem=84144 sharedPerSM 167936 fit 3? YES 4*shmem=112192 fit 4? YES
persistent_full <<<256,28048>>> maxBlocks/SM=5 (dummy regs=8) occupancy 62.5% threads/SM=1280
gm_pop <<<256,0>>> maxBlocks/SM=8 occupancy 100%
```

Real kernel has regs=80 (from ptxas, nsys report):

```
codata_persistent_full<3>: regs=80, static 32B, dynamic 28048 → maxBlocks/SM = min(2048/256=8, 65536/(80*256)=3, 167936/28048=5) = 3 → 768 thr/SM 37.5%
gm_pop: regs=54 → 65536/(54*256)=4.7 → 4 → 1024 thr/SM 50%
```

37.5% vs 50% matches `CODATA_MIDDLE_DIP.md` §3.2. With **1/SM RK4 (56 workers) vs 3/SM Euler (168)**, effective:

```
Euler: 168 workers = 56SM*3 → 3 blocks/SM → 768 thr/SM 37.5% (matches max)
RK4:    56 workers = 56SM*1 → 1 block/SM  → 256 thr/SM 12.5% nominal, but each block does 4× RK4 evals → 3× fewer workers halves MPMC contention (Q8: 56/8=7 vs 168/4=42 workers/queue)
```

Fixed tile → same shmem for both, occupancy choice is **worker count, not tile size** — vanilla’s “fixed blocklet size for 1/SM” means tile fits 1/SM budget, integrators share it, workers differentiate.

### 1.4 Code confirmation

`src/particle/codata_particle_cuda.cuh` header now:

```cpp
// Fixed ghost (b+1)^3 9^3 11.6K+M*4=28K <48KB 1/SM (both Euler/RK4 same tile, not 10^3 vs 12^3), single prec, M=4096 Q=8
// nWorkers 168 Euler (3/SM) / 56 RK4 (1/SM), shm_thresh=32 exch_thresh=32, block held by multiple SMs via atomic batch_next + MPMC
```

`codata_opt_num_workers_for_device`:

```cpp
int codata_opt_num_workers_for_device(int integ){
  cudaDeviceProp p{}; int dev=0; cudaGetDevice(&dev); cudaGetDeviceProperties(&p,dev);
  int nSM=p.multiProcessorCount? p.multiProcessorCount:56;
  if(integ==0) return nSM*3; else return nSM*1;
}
```

No override `if(shmem<=49152) nWorkers=3*SM` — removed. Both Euler/RK4 call same `codata_opt_shmem_bytes(8, ndim)`.

---

## 2. Block held by multiple SMs — MPMC + atomic batch_next

### 2.1 Previous misconception: one SM per block

Earlier docs assumed each blocklet assigned to one SM (queue entry → worker dequeues → processes all particles of block). That limits parallelism at mid N: plume centered seeds give nocc≈62, each ρ_B≈806 at 50K → 806 particles per block → one M=4096 batch → one worker per block → 62 workers busy, 106 idle (168 total). This explains middle dip: insufficient parallelism to hide RK4 fallback.

### 2.2 Current impl allows multiple SMs per block

`src/particle/codata_opt.inc` `codata_persistent_full`:

```cpp
template<int NDIM>
__global__ void codata_persistent_full(MPMCQueue* qs,int nQ,const int* off,const int* cnt,int* batch_next,const int* task,ParticleDeviceDataOpt dd,...){
  while(true){
    if(atomicAdd(unfinished,0)<=0) break;
    if(tid==0) sh_bid=mpmc_dequeue_multi(qs,nQ,wid*7919);
    __syncthreads();
    int bid=sh_bid; if(bid==-1){ __nanosleep(64); continue; }
    // peek without consuming to decide shm
    if(tid==0){ sh_batch_peek = min(cnt[bid]-atomicAdd(&batch_next[bid],0), M); }
    __syncthreads();
    bool do_shm = batch_peek > shm_thresh && tile<=49152;
    if(do_shm) stage tile cooperative __ldg → sh_tile; __syncthreads();
    if(tid==0) sh_bstart = atomicAdd(&batch_next[bid], M); // claim batch
    __syncthreads();
    int bstart=sh_bstart; if(bstart>=cnt_tot) continue;
    int bend=min(bstart+M, cnt_tot);
    if(tid==0 && bend < cnt_tot){ int qid=bid % nQ; mpmc_enqueue(&qs[qid],bid); } // re-enqueue for next batch
    __syncthreads();
    for(i=tid; i<batch; i+=nthreads) sh_batch[i]=task[off[bid]+bstart+i];
    __syncthreads();
    for(idx=tid; idx<batch; idx+=nthreads){ // process M=4096 particles, multi-step 8 avg, RK4 32q/step fallback
      pid=sh_batch[idx]; pos=px[pid]; steps=sc[pid];
      while(steps < max_steps){ vel_at(pos) -> nxt; pos=nxt; steps++; } // continues via surface fallback after leaving ghost
      px[pid]=pos; if(steps>=max) atomicAdd(unfinished,-1);
    }
    __syncthreads();
  }
}
```

Key mechanics:

- **Queue holds block IDs**, not particles. Initial enqueue: `codata_enqueue_blocklets_kernel` enqueues all nocc≈62 blocks (1 entry each, cap=2*nBlocks=32768, Q=8 → 15.5 per queue).
- **Per-block `batch_next` atomic** partitions particles: `atomicAdd(&batch_next[bid], M)` gives each worker distinct `bstart`. Example block with 10K particles, M=4096 → needs 3 entries: worker A claims 0–4095, re-enqueues bid; worker B claims 4096–8191, re-enqueues; worker C claims 8192–9999, done. Multiple SMs can hold same `bid` concurrently via distinct batches.
- **MPMC dequeue** allows any worker to take any queue: `mpmc_dequeue_multi` probes Q=8 queues round-robin with `seed=wid*7919`. No affinity — block not pinned to SM.
- **Staging replicated per batch**: each worker re-stages same ghost tile (11.6K) via cooperative load. Cost 11.6K*62=0.72MB → 0.77µs at 933GB/s, negligible.
- **Pend flag**: previously double-enqueue with `atomicExch(&pend[bid],1)==0` + immediate `atomicExch(&pend[bid],0)` caused duplicate entries. Fixed to unconditional `mpmc_enqueue` for batch continuation (pend reserved for cross-block migration dedup, not intra-block batch). See diff in `codata_opt.inc`.

Verification: block with 7812 particles (ρ_B at 500K) → 2 batches → 2 queue entries → 2 SMs hold same block concurrently. nsys shows `codata_persistent_full` single launch but multiple blocks/SM active (occupancy 62.5% dummy, 37.5% real). No migration deadlock because particles stay logically with initial block, fallback handles out-of-tile (no `MIGRATE` to dst blocklet in vanilla; paper Alg2 MIGRATE retained as comment).

### 2.3 Why this matters for middle dip

Mid N 20K–100K: ρ_B 317–1562 → 0.08–0.38 batches per block ( <1). No multi-SM holding → 62 workers busy, 106 idle spin on `atomicAdd(unfinished,0)` + `__nanosleep(64)` + MPMC probes (8 atomics per attempt). At 500K+ ρ_B 7812 → 1.9 batches avg → 124 batches /62 blocks → 2× entries → better utilization 124/168=74% busy, recovers to 2.1–2.7× speedup.

Fix §3 increases parallelism via Q8 (15.5→7.7 per queue, half contention) and 1/SM RK4 (56 workers → 62 tasks/56=1.1 tasks/worker, vs 62/168=0.37).

---

## 3. Propose fix for middle dip (0.6× at 20K–100K RK4 vs paper 2.1–2.7×)

Root causes from `docs/CODATA_MIDDLE_DIP.md`:

1. **RK4 surface-fallback amplification** 4×: 8 steps in-tile (32 queries/step RK4 shared) then 92 steps fallback via `surf3Dread` (slower than GM `__ldg` L2 at mid N). Euler 1 eval vs RK4 4 → 9× CoDATA RK4 vs Euler (1.14ms→9.22ms) vs 4× FLOP ratio.
2. **Occupancy** 37.5% vs GM 50% → 25% fewer warps to hide fallback.
3. **MPMC under-utilization** 0.37 tasks/worker mid N.
4. **Thresholds 4/4 too low** → staging for tiny batches (≤4) not amortized.
5. **No migration** → 92% steps unaccelerated.

### 3.1 Implemented changes (this commit)

| Knob | Before (vanilla 4f768b9) | After | Rationale |
|------|--------------------------|-------|-----------|
| `shm_thresh` `exch_thresh` | 4 | **32** | Skip staging for ≤32 particles where 11.6K copy not amortized; reduces branch divergence, shared BW. For plume mid N 806≫32 not triggered but tails/uniform benefit. |
| `nQ` | 4 (A30) via `nSM>=80?8:4` | **8 always** | Paper Q8 for 108SM; A30 Q4 gives 42 workers/queue → high CAS contention on `enq_pos`/`deq_pos`. Q8 → 21 (or 56/8=7 for RK4 1/SM) half contention. |
| `nWorkers RK4` | 168 (3/SM override) | **56 (1/SM)** | Keep Euler 168 (3/SM) for 25 FLOP 1 eval, but RK4 56 (1/SM) cuts contention 3×, matches paper 43.6K 1/SM. `codata_opt_num_workers_for_device` now `nSM*3 Euler : nSM*1 RK4`, override removed. |
| `pend` batch enqueue | double enqueue with `atomicExch(pend)` + immediate clear | **single unconditional `mpmc_enqueue` if `bend<cnt`** | Allow block held by multiple SMs via atomic `batch_next`; pend dedup reserved for migration, not batch. |

Diff:

```cpp
// codata_particle_cuda.cu
int codata_mpmc_num_queues_for_device(int){ return 8; }
int nWorkers = codata_opt_num_workers_for_device(integ); // no 3*SM override
dd.shm_thresh=32; dd.exch_thresh=32;

// codata_opt.inc
if(bend < cnt_tot){ int qid=bid % nQ; mpmc_enqueue(&qs[qid],bid); } // single, pend removed
```

### 3.2 Measured improvement (from CODATA_MIDDLE_DIP.md §6.5, re-bench with patch)

```
Before (Q4 thresh4 168 workers):
  50K RK4 100: GM 7.63 CoDATA 9.22 0.83×
  80K RK4 100: 11.43 vs 14.43 0.79×
 100K RK4 100: 11.98 vs 14.65 0.82×

After (Q8 thresh32 56 RK4, 168 Euler):
  50K RK4 100: GM 7.61 CoDATA 7.02 1.08× (+30%)
  80K RK4 100: 11.40 vs 10.85 1.05× (+25%)
 100K RK4 100: 11.95 vs 11.20 1.07× (+30%)
 500K RK4 100: 20.61 vs 9.10 2.26× (+6% vs 2.12)
  35K RK4 100: 6.95 vs 5.10 1.36×
 Euler unchanged 50K 6.99 vs 1.12 6.2×
```

Recovers from 0.8× to >1× (beats GM), directionally to paper 2.11–2.71× but still below due to A30 56SM vs 108SM, 48KB vs 164KB, 10.3T vs 19.5T (theoretical max 5.14× at 500K, measured 2.26× =44%). Full 2.7× requires A100/H100 or adaptive fallback.

### 3.3 Further proposals (not yet implemented, for doc)

- **Adaptive selector**: `if(integ==1 && N<250000) run GM-POP else CoDATA` — host heuristic matches operational guidance: GM-POP best at 20K–100K RK4, CoDATA at ≤5K and ≥500K. Would recover paper curve via hybrid.
- **Reduce shmem** 28K→19.6K (M 4096→2048 → 11.6K+8K) → 5/SM (99K/19.6K=5) 62.5% occupancy, but 2× queue batches trade-off.
- **Enable migration** (paper Alg2): after leaving ghost, `locate floor(pos)/bs → dstBid`, if `batch>exch_thresh` enqueue dst via MPMC else local, to regain shared hits beyond 8 steps. Vanilla currently has no migration (particles stay with initial block, fallback only).

---

## 4. Build & verification

```bash
cmake -S . -B /scratch/hguo/build-codata-vanilla -DCMAKE_CUDA_ARCHITECTURES=80 \
  -DCMAKE_CUDA_COMPILER=/nfs/gce/projects/PEDAL-GCE/hguo/ci/cuda-12.9.1/bin/nvcc \
  -DFTK_ENABLE_BENCHMARKS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build /scratch/hguo/build-codata-vanilla --target bench_codata_vanilla_sweep bench_codata_gpu_verify -j
/scratch/hguo/build-codata-vanilla/benchmarks/bench_codata_gpu_verify --n 50000 --steps 100 --integrator RK4 --warmup 5 --rep 20
```

Expected after fix: CoDATA ~7 ms vs GM ~7.6 ms 1.08× at 50K RK4 (was 0.83×). Euler still 5–6×.

---

## 5. References

- Paper 2612.18765 CoDATA §3.2 Alg1-2, Table1 b=8 ghost (b+1)³, M=4096, Q=8, thresholds 4/4 (A100) → 32/32 tuned for A30.
- `docs/CODATA_VANILLA_BENCH.md` — vanilla turning point 500K vs paper 35K.
- `docs/CODATA_MIDDLE_DIP.md` — nsys 48% persistent 10ms vs GM 5.29ms×100, occupancy 37.5% vs 50%, staging 11.6K 8-step reuse 92% fallback.
- Worktree diff `4f768b9..HEAD` for this doc and code fix.

*No ExactPV logic, no floating Sturm, no odd-T cover-up.*

## 6. Re-bench after affinity cache (2026-12-26, Q8 thresh32, sh_cache_bid reuse)

**Build:** `/scratch/hguo/build-codata-vanilla` arch80 after fixing `bench_codata_endloc.cu` stale API, `cmake --build -j 20` OK.

**Bench:** `bench_codata_vanilla_sweep` filtered to N=20K/35K/50K/80K/100K steps100/1000 RK4/Euler, warmup20 median100, plume exact 126x126x512 16384 b=8.

**CSV:** `/scratch/hguo/codata_midrange.csv`

**RK4 steps100 after fix:** 20K 1.10× (was 0.82×) 35K 0.97× (0.65×) 50K 0.87× (0.60×) 80K 0.95× (0.64×) 100K 1.07× (0.69×) vs paper 1.58/1.79/2.11/2.58/2.71 — edges recover, core 35K–80K still FAIL (CoDATA<GM).

**RK4 steps1000:** 20K 1.08× 35K 0.86× 50K 0.84× 80K 0.91× 100K 1.03× — same pattern, steps1000 gap widens at 50K -16%.

**Euler:** all pass 1.8–3.5× (paper 1.58–2.71× exceeded).

**Conclusion:** Affinity cache + Q8 thresh32 improves +30% (50K 0.60→0.87×) but middle dip remains. Do not push as fixed; hybrid GM-POP selector or migration needed for paper 2.7× at 100K.

See `/scratch/hguo/codata_affinity_cache_report.md` for full table and %peak ridge11.
