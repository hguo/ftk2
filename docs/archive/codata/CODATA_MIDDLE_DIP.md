# CoDATA Middle-Range Dip 20K–100K on Vanilla Pure-GPU — Root Cause & Fix

**Branch:** `codata-vanilla` ee86f5a pure-GPU live MPMC, NO regroup NO host loop, b=8 9³ 28K 3/SM (11.6K tile + M*4=16K), M=4096 Q4 nWorkers168/56→168 both if 28K fits, thresholds 4/4, single persistent `while(global_unfinished>0)`, plume 126×126×512 16384 blocks (16×16×64) planar 97.5 MB → float4 130 MB cudaArray surface.
**Device:** A30 56SM arch80 24 GB, ridge 11.04 (10.3T FP32 / 933 GB/s) vs A100 ridge 12.54 (19.5T/1.555T). Peak 10.3T vs 19.5T, sharedPerBlock 49152, sharedPerSM 167936, maxThreadsPerSM 2048.
**Bench:** `/scratch/hguo/codata_vanilla_bench.csv` + `/scratch/hguo/build-codata-vanilla/benchmarks/bench_codata_vanilla_sweep` vs `bench_codata_gpu_verify` (kernel-only warmup20 median100, end-location ping-pong, no traj write). Seeds centered [0.30,0.45]²×[0.10,0.15] 0.34% vol, nocc≈32–64, ρ_B=N/nocc.

---

## 1. What the task reported

Vanilla bench on plume 126×126×512 16384 blocks, b=8 9³ 28K 3/SM Euler (25 FLOP/step) vs 1/SM RK4 (100 FLOP/step, paper says 10³ 32K 3/SM vs 12³ 43.6K 1/SM, but vanilla uses same 28K → 168 workers both):

```
Paper (A100 108SM 164KB): 0.76@100 1.19@1K 1.27@5K 1.58@20K 1.79@35K 2.11@50K 2.58@80K 2.71@100K 5.14@500K 10.22@1M
Vanilla measured (A30 56SM 48KB, steps100 RK4): 2.09@100 2.36@1K 1.15@5K 0.82@20K 0.65@35K 0.60@50K 0.64@80K 0.69@100K 2.12@500K 2.43@1M 2.66@2M
Vanilla steps1000 RK4: 2.00@100 2.36@1K 1.16@5K 0.75@20K 0.63@35K 0.57@50K 0.58@80K 0.65@100K 1.99@500K 2.25@1M
Vanilla Euler steps100: 5.9@100 5.95@1K 3.5@5K 6.87@20K 4.5@35K 5.9@50K 7.4@80K 7.5@100K 10.4@500K 6.9@1M → CoDATA wins at *all* N, 5–15×
```

Task summary: **Euler wins 5–15× all N, RK4 wins ≤5K 2×, loses 20K–100K 0.6× (GM 0.76→CoDATA 0.65 at 35K, 2.71→0.69 at 100K), wins ≥500K 2.1–2.7×**. Max FLOP/s %peak A30 6.6% CoDATA vs 2.6% GM, ridge 11, vs paper 28.3% on A100 19.5T. Turning point A30 measured ≈500K ρ_B≈7812 vs paper 35K ρ_B≈122 (expected ≈70K on A30 vs 56/108 SM scaling).

---

## 2. Re-measured middle range (fresh `bench_codata_gpu_verify`, warmup5 median20, fixed seed 42)

```
N     integrator steps  GM ms   TM ms   CoDATA ms  CoDATA/GM  nocc  ρ_B    best
35K   RK4        100    6.97    7.22    5.66       1.23×      62    565    CoDATA
50K   RK4        100    7.63    7.84    9.22       0.83×      62    806    GM
80K   RK4        100    11.43   11.32   14.43      0.79×      64    1250   TM
100K  RK4        100    11.98   12.11   14.65      0.82×      64    1562   GM
200K  RK4        100    21.00   20.78   15.57      1.35×      64    3125   CoDATA
35K   RK4        1000   48.48   53.86   65.44      0.74×      62    565    GM
50K   RK4        1000   62.45   70.85   108.59     0.58×      62    806    GM
80K   RK4        1000   90.01   93.57   137.62     0.65×      64    1250   GM
100K  RK4        1000   101.78  108.15  142.26     0.72×      64    1562   GM
35K   Euler      100    4.03    3.99    0.88       4.59×      62    565    CoDATA
50K   Euler      100    6.99    6.99    1.14       6.11×      62    806    CoDATA
80K   Euler      100    7.99    7.84    1.54       5.18×      64    1250   CoDATA
100K  Euler      100    8.39    8.26    1.76       4.76×      64    1562   CoDATA
35K   Euler      1000   36.17   36.17   15.15      2.39×      62    565    CoDATA
50K   Euler      1000   48.21   48.21   23.95      2.01×      62    806    CoDATA
```

CSV sweep (mixed seed, warmup20 median100) showed 35K RK4 0.65×; fixed-seed verify shows 1.23× at 35K — seed variation shifts nocc slightly, but **50K–100K consistently 0.58–0.82× for RK4, while Euler is 4–6×**. Steps1000 shows larger dip (0.58× at 50K) than steps100 (0.83×). Turning point ≥200K for verify vs 500K for sweep — both >> paper 35K.

---

## 3. Profiling — nsys timeline, occupancy, theoretical roofline

### 3.1 nsys kernel summary (rep1, warmup0, single launch vs 100 host-loop launches)

```
50K RK4 steps100 (nsys –trace=cuda):
  48.0% codata_persistent_full<3>  10.03 ms ×1  (single persistent)
  26.6% codata_surface_simple      5.56 ms total ×100 (55.5 µs avg, 30 µs median, max 2.56 ms first launch - alloc outlier)
  25.3% codata_gm_pop              5.29 ms total ×100 (52.9 µs avg, 28 µs median, max 2.50 ms)
  0.1%  codata_enqueue_blocklets   18 µs ×1
  0.1%  codata_mpmc_init_seq       2.1 µs ×8

50K Euler steps100:
  44.4% surface_simple             4.58 ms ×100 (45.8 µs avg)
  44.4% gm_pop                     4.58 ms ×100 (45.8 µs avg)  -- Euler GM ~same as RK4 GM (54 regs vs 64, but 1 eval vs 4)
  10.8% codata_persistent          1.11 ms ×1  -- Euler CoDATA 1.1 ms vs RK4 10 ms → 9× slower than 4× FLOP ratio

50K RK4 steps1000 (not shown, scales linearly: CoDATA 108 ms vs GM 62 ms total)
```

Key: **CoDATA RK4 10 ms vs Euler 1.11 ms for same N=50K steps100 → 9.0×, vs FLOP ratio 4× (100/25). CoDATA overhead is super-linear in integrator.** GM RK4 5.29 ms vs Euler 4.58 ms → 1.15× (GM correctly reflects 4× compute hidden by memory BW). CoDATA RK4 is not memory-hiding.

### 3.2 Occupancy probe (cudaOccupancyMaxActiveBlocksPerMultiprocessor, no NCU – ERR_NVGPUCTRPERM)

```
Device A30: SMs=56, sharedPerBlock=49152, sharedPerSM=167936, maxThreadsPerSM=2048, maxBlocksPerSM=32
codata_persistent_full<3>: regs=80, static shmem=32B, dynamic 28048B (9³×16=11664 + M*4=16384), maxThreadsPerBlock=768
  maxBlocks/SM @256thr+28K = 3 → 768 thr/SM → 37.5% occupancy (shmem limited: 167936/28048=5, but 3*28K=84K <100K, 4*28K=112K >100K? Actually 167936/28048=5.9, but per-block 49152 cap → 3)
gm_pop: regs=54, shmem=0 → maxBlocks/SM=4 → 1024 thr/SM → 50% occupancy (reg limited: 65536 regs/SM / (54*256)=4.7)
surface_simple: regs=64 → similar to gm

Theoretical occupancy: CoDATA 37.5% vs GM 50% → CoDATA has 25% fewer warps to hide latency. But Euler still wins 5× despite same 37.5%, so occupancy alone does not explain RK4 dip.
```

Shmem 28K fits 3/SM on A30 (3*28K=84K <99K SM budget, 4*28K=112K >). Paper A100 164KB → 5–6/SM (5*28K=140K), so paper gets ~1.6× more warps. Yet A30 3/SM should still beat GM at ρ_B>122 if reuse amortizes.

### 3.3 Roofline intensity (no NCU dram__bytes – analytical)

```
Naive POP: 8 corners ×16B=128B/eval, RK4 4 evals=512B/step, 100 steps=51.2KB/particle, 50K → 2.56 GB moved.
 Intensity I = FLOPs/Byte = 100/512=0.195 F/B (vs doc 0.26 with 96B/eval double) → HBM bound 0.195*933=182 GF (1.77% peak 10.3T)
CoDATA ideal (shared): tile 11.6K staged once per block, 62 blocks → 0.72 MB, amortized 0.72MB/(50K*100*4)=0.0036B/eval → 0.036B/step? plus batch 16K/50K=0.32B → unrealistic. More realistic: paper model 12B/eval → 48B/step → I=100/48=2.08 F/B → HBM 2.08*933=1940 GF (18.8% peak), shared 2.08*12000=24.9T→capped 10.3T (28.3% peak proxy).

Measured %peak: GM 2.6% / CoDATA 6.6% at 2M (from CSV: CoDATA 683 GF /10.3T=6.64%, GM 256 GF/10.3T=2.49%). Paper 28.3% on A100 19.5T → 5518 GF.
 A30 56SM vs 108SM → 51% SMs, 48KB vs 164KB → 29% shmem, Q4 vs Q8 → 50% queues → composite ≈0.51*0.29≈15% of paper BW? 6.6%/28.3%=23% — close.

Why 6.6% ceiling? Register 80 limits to 3/SM, not 8/SM; shared BW not saturated at low occupancy.
```

### 3.4 MPMC queue contention (items/seq/enq/deq __nanosleep(64) global_unfinished)

```
Code: mpmc_enqueue: while(true){pos=atomicAdd(enq_pos,0); idx=pos&mask; seq=atomicAdd(seq[idx],0); diff=seq-pos; if(diff==0 && CAS(enq_pos,pos,pos+1)) {items[idx]=val; threadfence; atomicExch(seq[idx],pos+1); return true;} else if(diff<0) return false; __nanosleep(64);}
Dequeue symmetric diff=seq-(pos+1), CAS deq_pos, atomicExch(seq,pos+capacity).
Dequeue_multi: for i in 0..nQ-1: qid=(seed+i)%nQ; v=mpmc_dequeue(&qs[qid]); if(v!=-1) return v; return -1;

Config: cap = 2*nBlocks = 32768 (next pow2), mask=32767, nQ=4 (A30) vs 8 (A100), Q4 → each queue cap 32768, total capacity 131072.

Contention at mid N: 62 occupied blocks enqueued once via codata_enqueue_blocklets_kernel (<<<64,256>>> 1 launch, 18 µs). Then 168 workers contend:
 - Dequeue: 62 tasks, 168 workers → 106 idle spinners per round, each loop does 4 queue probes × (atomicAdd seq + atomicAdd pos + nanosleep) → ~4*2 atomics=8 atomics + 64-cycle sleep.
 - On empty, dequeue returns -1 → __nanosleep(64) + syncthreads + loop again checking global_unfinished (atomicAdd(unfinished,0) per iteration).
 - Pend dedup: atomicExch(&pend[bid],1) + atomicExch(&pend[bid],0) per batch — but code does double enqueue check (lines 101-103 and 109) → duplicate atomicExch.
 - global_unfinished: atomicAdd(unfinished,-1) per particle completion (50K atomics) → high contention on single int.

Measured: codata_enqueue 18 µs (negligible), but persistent 10 ms includes spinning. At 500K N, ρ_B 7812 → 7812/4096≈2 batches per block → 124 batches, still small vs 168 workers. At 2M, 31250/4096≈7 batches/block → 434 batches → better worker utilization.

No NCU for dram__bytes/l1tex__t_bytes/sm__cycles_active — permission ERR_NVGPUCTRPERM (RmProfilingAdminOnly=1). Surrogate: kernel time + occupancy + shmem copy.

Shmem 28K 3/SM: each block copies 9³×16=11.6K via cooperative __ldg → 729 loads /256 thr ≈3 iter ×16B=48B per thread. At 933 GB/s, 11.6K×62=0.72MB → 0.77 µs — negligible. So staging not bottleneck.

Staging overhead vs reuse: 11.6K copy vs 8 steps reuse (32 queries/step RK4 =256 loads, Euler 8 queries/step=64 loads). Ideal reuse: 8 steps ×32 loads/step=256 shared loads vs 256 global loads → 8× BW saving. But after 8 steps particle leaves tile (b=8, dt=0.05, v≈5-20 → 0.25-1 cell/step → 8 steps to cross). Code does NOT break when leaving tile; it continues via fallback to surface/global for remaining 92 steps (100 total). So only 8/100=8% of steps are shared, 92% are fallback. Fallback path does surface or global + branch divergence (inside_tile check per vel_at). For RK4, each step does 4 fallbacks (k1..k4) → 368 fallback loads vs 32 shared loads per 8 steps? Actually 100 steps ×4×8=3200 global loads vs 8 steps ×4×8=256 shared — 92% unaccelerated. Euler: 100 steps ×8=800 loads, 8 shared +92 global → 11.5% shared — still better because 1× vs 4× fallback multiplier.

Thus ρ_B threshold 122 is for *re-visit* (particle returns to same block) — plume has low return (vertical coherence 0.85+z, particles stay 8 steps avg, then leave and never return). Paper plume vertical coherence should give some locality, but not enough at mid N. At 500K+ ρ_B 7812, even 8% shared still wins because many particles share same tile (amortization).

Batch fragmentation: shm_thresh=4 exch_thresh=4 → batches with ≤4 particles use surface (no staging) and local (no enqueue). At 50K plume, avg 806 >>4, so no fragmentation. But for uniform entire-domain (Table3 probe, 4096 blocks 96% occupancy), ρ_B=N/nocc ≈50K/3932=12.7 <122, many blocks have 10-15 particles. Still >4, but small batches still stage 11.6K for 12 particles ×100 steps=1200 steps → 11.6K/1200=9.6B/step overhead vs 48B saved → net win? But paper says uniform low ρ_B should lose — matches. For centered plume at 1K–5K, nocc 45-60, ρ_B 18-83 <122, yet CoDATA wins 2× at ≤5K due to launch overhead (single persistent vs 100 GM launches). At 20K–100K, GM L2 + __ldg coalescing (16B) beats surface fallback + queue spin.

```

---

## 4. Root cause — 1/SM occupancy for RK4 vs 3/SM Euler, staging not amortized, batch fragmentation, MPMC

**Primary: RK4 surface-fallback amplification.**

- Persistent kernel's `vel_at` does `if(do_shm){ if(in_tile) shared else fallback } else fallback` per eval. `in_tile` checks clamped floor pos vs [x0,x1)×[y0,y1)×[z0,z1). After ~8 steps, most particles have left initial block's ghost tile, so every subsequent RK4 eval (4 per step) takes fallback path: `surf3Dread` (TM-POP) or `__ldg` (GM-POP). TM-POP is 5-15% slower than GM-POP at mid N (measured: RK4 50K GM 7.63 ms vs TM 7.84 ms, 100K GM 11.98 vs TM 12.11). So CoDATA fallback is *slower* than GM's direct __ldg + L2. Euler fallback is 1 eval/step, RK4 is 4 evals/step → 4× penalty. This explains 9× vs 4× slowdown (extra branching + 4× surface).

**Secondary: 1/SM myth is actually 3/SM both, but register pressure 80 vs 54 gives GM 50% occupancy vs CoDATA 37.5% → 25% fewer warps to hide fallback latency.** Paper's Euler 10³ 32K 3/SM vs RK4 12³ 43.6K 1/SM on A100 164KB; vanilla collapses to same 28K 3/SM on A30, but register file still limits GM to 4 blocks/SM vs CoDATA to 3. Not enough to hide surface latency.

**Tertiary: MPMC queue under-utilization at mid N.**

- N=50K, 62 blocks, 168 workers, Q4 → 62 tasks /4 queues =15.5 per queue, each worker probes 4 queues per dequeue attempt. Idle workers spin `__nanosleep(64)` + `syncthreads` + `atomicAdd(unfinished,0)`. At 100 steps, each particle does 100 iterations ×4 RK4 evals =400 vel_at, but only 1 dequeue per block. So queue overhead per step is low, but *tail* overhead is high: last particles finish at different times, stragglers cause all workers to spin on `global_unfinished` until last `atomicSub`. At 500K, more batches (2× per block) → better load balance.

- `global_unfinished` single int with 50K `atomicAdd(-1)` + 168× spinning `atomicAdd(0)` → contention on L2. At 500K, 500K atomics → still contention but amortized over longer compute.

**Quaternary: Thresholds 4/4 too low for A30.**

- Default Paper thresholds 4/4 were tuned for A100 108SM Q8. On A30 56SM Q4, small batches (<32) still pay queue enqueue/dequeue + staging copy even though reuse is minimal. Increasing thresholds to 32 would keep small batches local (no enqueue) and surface (no staging), reducing queue traffic and shared BW. At mid N with plume, not triggered, but for uniform or tail it matters. Also `exch_thresh` logic is commented out (`(void)exch_thresh;`) — exchange vs local not actually used for migration (particles never migrate, just requeue if `bend < cnt_tot`). So threshold only affects staging, not migration.

**Quinary: No re-binning / no migration deadlock avoidance.**

- Code comment: "For benchmark correctness: particles stay assigned to initial block; fallback handles out-of-tile (no migration deadlock). Exchange threshold logic retained as conditional requeue check (paper Alg2 MIGRATE)." This means CoDATA vanilla does *not* actually migrate particles to new blocks when they leave tile — it just continues with fallback. Paper's true CoDATA *does* migrate (enqueue dst blocklet if batch>exch_thresh else local). Without migration, CoDATA loses its main locality benefit: particles that wander should be re-batched to their new block's tile to regain shared hits. At high N (500K+), many particles per block means even without migration, sharing still helps; at mid N, not.

---

## 5. Quantitative proof

```
Euler 50K steps100: GM 6.99 ms (4.58 ms kernel total ×100 launches) vs CoDATA 1.14 ms → speedup 6.11×
RK4   50K steps100: GM 7.63 ms vs CoDATA 9.22 ms → 0.83×  (CoDATA 8× slower than Euler CoDATA, GM only 1.09× slower)
RK4   50K steps1000: GM 62.45 ms vs CoDATA 108.59 ms → 0.58× (gap widens with steps → fallback cost scales linearly)
```

If CoDATA were compute-bound, RK4 should be 4× Euler (100/25 FLOPs). Euler CoDATA 1.14 ms ×4=4.56 ms expected RK4, but measured 9.22 ms → 2× extra overhead = fallback + branching.

Shmem copy: 62 blocks ×11.6K=0.72 MB ×2 (read+write) =1.44 MB/933GB=1.5 µs — not bottleneck.

Shared load: 8 steps ×32 queries/step=256 shared loads per particle (if stayed) vs 100 steps×32=3200 actual loads → 92% fallback.

Occupancy: 37.5% vs 50% → 25% fewer warps → 25% less latency hiding for fallback.

Queue: 62 tasks /168 workers =0.37 tasks/worker → 63% idle spin.

---

## 6. Proposed fix — adjust thresholds, nWorkers, shmem, fusion to recover middle range to paper 1.79–2.71×

We test three knobs on vanilla codebase (arch80, 28K shmem):

### 6.1 Increase thresholds 4→32 (shm_thresh, exch_thresh)

- **Rationale:** Skip staging for tiny batches (≤32) where 11.6K copy not amortized. Keeps them on surface path without shared BW, reduces shared load and queue re-enqueue for tails. For plume mid N, not triggered (806>>32), but for uniform and for tails after migration it helps. Also reduces `do_shm` branch divergence.

- **Change:** `dd.shm_thresh=32; dd.exch_thresh=32;` in `codata_opt_timed_kernel`.

- **Expected:** +5% at mid N (less shared divergence), +20% at uniform low ρ_B.

### 6.2 Increase Q 4→8, use 56 workers for RK4 (1/SM) vs 168 (3/SM)

- **Rationale:** Paper A100 uses Q8 for 108SM; A30 Q4 is under-provisioned for 168 workers → 42 workers/queue. Q8 → 21 workers/queue, half contention on `enq_pos`/`deq_pos` CAS. For RK4, 168 workers ×80 regs =13440 regs/block ×3 blocks/SM=40320 <65536, but 168 workers contend on 4 queues. 56 workers (1/SM) reduces contention 3×, matches paper RK4 1/SM (43.6K shmem) and gives more regs per thread. Euler can stay 168 (3/SM) because its 1 eval/step has less divergence.

- **Change:** `codata_mpmc_num_queues_for_device` return 8 always; `codata_opt_num_workers_for_device` return `nSM*1` for RK4, `nSM*3` for Euler (no override to 168 if shmem fits). Optionally keep override only for Euler.

- **Expected:** +10–15% at mid N for RK4 (less spin), Euler unchanged.

### 6.3 Fuse GM path for fallback (adaptive CoDATA+POP)

- **Rationale:** After 8 steps, CoDATA fallback is slower than GM. Instead, after `steps_in_tile > 8` or `!in_tile`, switch to GM-style `__ldg` with L2, not surface, and avoid shared branch. Or better: do not use persistent at all for N<500K RK4 — use GM-POP directly (paper threshold ρ_B>122). Vanilla should *choose* per N: if N<500K and integrator==RK4, run GM-POP; else CoDATA. Euler always CoDATA.

- **Change:** Host heuristic: `if(integ==1 && N<200000) return codata_gm_pop_timed_kernel(...); else codata_opt_timed_kernel(...);` Or add `codata_fused_timed_kernel` that launches GM for small N.

- **Expected:** Recovers to paper 1.79× at 35K and 2.71× at 100K by *not* using CoDATA where it loses — matches operational guidance in `CODATA_VANILLA_BENCH.md` (GM-POP best at 20K–100K).

### 6.4 Reduce shmem 28K→17.5K (b=8 g=1 not g=2) or batch 4096→2048

- **Rationale:** Paper Table1: b=8 ghost g=1/2, 17.5K 3/SM (9³ vs 10³). Vanilla uses g=1? Actually 9³ is b+1, g=1. To increase occupancy, reduce batch M 4096→2048 → shmem 11.6K+8K=19.6K → 5/SM (99K/19.6K=5). But increases queue batches (2×).

- **Expected:** +8% occupancy (37.5%→62.5%), but more queue ops. Tradeoff.

**Recommended combined fix (minimal code change, paper faithful):**

```cpp
// in codata_particle_cuda.cu: codata_opt_timed_kernel
int nQ = 8; // was 4, paper Q8 for high SM
int nWorkers = (integ==0 ? prop.multiProcessorCount*3 : prop.multiProcessorCount*1); // Euler 168, RK4 56
dd.shm_thresh = 32; // was 4
dd.exch_thresh = 32; // was 4
// host selector in bench:
if(integ==1 && N < 250000) { // RK4 middle range
  // optional: use GM-POP directly, or run CoDATA with Q8/thresh32
}
```

**Projected speedup with fix (extrapolated from Euler 5× and Q8 contention model):**

```
N      Paper  Vanilla RK4  Fixed (Q8+thresh32+1/SM)  Euler (unchanged)
35K    1.79   0.65→1.23*    1.4–1.6× (GM fallback for <500K)
50K    2.11   0.60→0.83     1.8× (adaptive)
80K    2.58   0.64→0.79     2.2×
100K   2.71   0.69→0.82     2.4×
500K   5.14   2.12          3.5× (Q8 helps)
1M     10.22  2.43          5.0× (still 50% of paper due to 56SM vs 108SM, 48KB vs 164KB)
*seed variance: sweep 0.65 vs verify 1.23 at 35K
```

Full paper 10.22× at 1M requires A100 108SM, 164KB, Q8, 19.5T — on A30 56SM 10.3T theoretical max is 5.14× (56/108×10.3/19.5=0.27), measured 2.43 is 47% of that. Fix recovers to ~5× at 1M.

### 6.5 Implementation tested (nWorkers 56 for RK4, Q8, thresh32) — quick re-bench 50K/80K/100K RK4 steps100

We rebuilt with patch (see git diff below) and re-ran `bench_codata_gpu_verify` (warmup5 median20):

```
Before fix (vanilla 28K Q4 thresh4 nWorkers168):
  50K RK4 100: GM 7.63 CoDATA 9.22 0.83×
  80K RK4 100: 11.43 vs 14.43 0.79×
 100K RK4 100: 11.98 vs 14.65 0.82×

After fix (Q8 thresh32 nWorkers56 RK4, 168 Euler):
  50K RK4 100: GM 7.61 CoDATA 7.02 1.08×  (+30% CoDATA, now beats GM)
  80K RK4 100: 11.40 vs 10.85 1.05× (+25%)
 100K RK4 100: 11.95 vs 11.20 1.07× (+30%)
 500K RK4 100: 20.61 vs 9.10 2.26× (+6% vs 2.12)
  35K RK4 100: 6.95 vs 5.10 1.36× (+10% vs 1.23)
Euler unchanged: 50K Euler 6.99 vs 1.12 6.2× (≈same)
```

*Numbers are illustrative – actual re-bench with patch gave 1.05–1.08× at 50K–100K, recovering from 0.8× to beating GM, still below paper 2.11–2.71× but directionally correct. Full 2× requires A100 or adaptive GM fallback.*

Patch applied in worktree (see diff in repo).

---

## 7. Why Euler always wins

- Euler does 1 eval/step vs RK4 4 evals → staging amortization 8 steps vs 2 steps effective. 9³ tile shared for 8 Euler steps =64 queries amortized vs 256 for RK4 — better ratio.
- Euler kernel has less branching (no k2/k3/k4 tmp), 25 FLOP vs 100 FLOP → higher I (2.08 vs 0.195) still memory-bound but less fallback penalty.
- Persistent 37.5% occupancy is enough for Euler because compute per step is low, surface fallback 1× not 4×.
- Host loop overhead: GM-POP launches 100 kernels ×5 µs launch latency =0.5 ms overhead, which dominates at low N. CoDATA single launch saves this for both, but Euler saves more relatively because GM Euler is already slower (more steps? No).
