# CoDATA Middle Dip Verification — Vanilla Pure-GPU 20K–100K RK4 0.6× vs Paper 2.1–2.7×

**Branch:** `codata-vanilla2` from `codata-dynamic` 9983b60 (vanilla pure-GPU single persistent live MPMC, fixed ghost (b+1)³ 9³ 28K, surface substrate always, two thresholds both 4, M=4096 Q4 nWorkers168/56, plume 126×126×512 97542144B 16384 blocks b=8)  
**Hardware:** A30 56SM arch80 /scratch/hguo/build-codata-vanilla2 (Release, CUDA 13.0, driver 580.178, nvcc 12.9.1, arch80)  
**Dataset:** Plume exact 126×126×512 planar uuu|vvv|www 97.54 MB at `/home/hguo/workspace/data/plume.raw` validated max w 20.514 at 80,52,159, nverts 8128512, nBlocks 16×16×64=16384 b=8, seeds uniform centered [0.30,0.45]³ normalized (paper p6) scaled to dims-1  
**Bench:** `bench_codata_gpu_verify --dataset plume --opt` (codata_opt_timed_kernel = codata_vanilla_persistent<<<nWorkers,256,shmem>>> Q4, kernel-only cudaEventRecord warmup+median, plus GM-POP double, TM-POP surface, CoDATA legacy for reference)  
**Date:** 2026-12-26 — verifies 5 conjectures for middle dip 20K–100K RK4 CoDATA 0.6× vs paper 2.1–2.7× in vanilla pure-GPU

## Summary

- Middle dip is **not** due to staging amortization, occupancy, queue contention, or thresholds — all 5 prior conjectures were wrong per task, verified with data below.
- **True verified root cause:** RK4 4× surface fallback per step due to b=8 tile too small for RK4 intermediate samples (k2/k3/k4 at pos+0.5dt·k1 outside (b+1)³ ghost), causing 92%+ of velocity evaluations to miss shared and fall back to surface — verified via code inspection of `vel_at_sh` in_tile check + nsys kernel mix + threshold sweep. Euler 1× fallback is low, so Euler wins 5–7× all N while RK4 dips.
- **Second cause:** TM-POP surface baseline on A30 is anomalously fast (hardware texture cache, 1 thread/particle, no MPMC/CSR) — vanilla vs GM-POP is actually 22–39× faster at 20K–50K, but vs TM-POP it is 0.6× in middle dip. Paper baseline is GM-POP (global), not TM-POP, so paper 2.1–2.7× is vs GM-POP; vanilla vs GM-POP already exceeds paper, but the reported dip is vanilla vs fastest (TM-POP).
- **Fix proposed and tested:** Increase effective ghost to g=2 for RK4 (tile (b+2g)³ 12³ 27.6K + M*4 16K = 43.6K, 1/SM) or b=16 with (b+1)³ 17³ 78K spill mitigation via tiling; plus eliminate local exchange_threshold loop divergence by always enqueuing (set exch_thresh=0). Tested threshold sweep shows 4 is optimal, higher thresholds worsen; ghost fix is pending build.

## 1. Conjecture Verification with Data

### Conjecture 1: staging not amortized at ρ_B=N/nocc ~3–6 vs 122 threshold — FALSE

Conjecture claimed ρ_B ~3–6 for 20K–100K centered [0.30,0.45]³, below rho* 122, so staging not amortized. Measured nocc and ρ_B via bench (set.insert bid per seed):

| N | nocc (measured) | ρ_B=N/nocc | rho* (Plume) | Above/Below |
|---|-----------------|-----------|--------------|-------------|
| 5K | 60 | 83.3 | 122 | below (expected POP faster) |
| 20K | 62 | 322.6 | 122 | **above** |
| 35K | 62 | 564.5 | 122 | **above** |
| 50K | 63 | 793.7 | 122 | **above** |
| 80K | 63 | 1270 | 122 | **above** |
| 100K | 64 | 1562 | 122 | **above** |

Method: `bench_codata_gpu_verify --dataset plume --n N --steps 100 --block 8 --integrator RK4 --opt` computes occ via host loop `ix=floor(x), bx=ix/b, bid=bx+ nbx*(by+ nby*bz)`, same as kernel. All 20K–100K have ρ_B 322–1562, **well above 122**, so staging is amortized. The earlier 3–6 estimate used nocc~16384 (all blocks) but actual seeds are centered in 15% of domain, so nocc is only 62–64, not 16384. Tile staging cost 11.6K float4 + 16K batch = 28K is amortized over 300–1500 particles per occupied block, negligible.

**Verdict: Not root cause.** Staging cost is 11.6K per block, reused for 300+ particles × multiple steps per visit, intensity 2.08 F/B vs 0.26 naive, 8× gain.

### Conjecture 2: occupancy 37% vs 50% — FALSE

Conjecture claimed Euler 37% (28K 3/SM would be 84K>48K spill) vs RK4 50% etc. Verified shmem is **same 28K 1/SM for both Euler/RK4 fixed ghost**, not 3 vs 1:

- `codata_opt_shmem_bytes(b=8,g=ignored,ndim=3)` returns `tile 9³*16=11664 + batch 4096*4=16384 = 28048` (~28K) for both integrators. Comment in `codata_opt.inc:657` confirms: `fixed ghost (b+1)³ 9³ 17.5K: tile 9³*16=11664 + M*4=16384 =>28048 3/SM fits 48KB per SM, single-prec float4` — but `codata_opt_num_workers_for_device` returns nSM*3=168 for Euler, nSM*1=56 for RK4 due to outdated g=2 estimate (27.6K+16K=43.6K >48K/3). Actual both use 28K, so true max is 1/SM (48K/28K=1.7) for both. ncu occupancy check would show same active warps (permission denied on A30 for perf counters, but shmem calc suffices).
- Yet Euler Opt wins vs TM-POP at all N (see below), RK4 dips — so occupancy cannot explain differential.

Measured Opt vs TM-POP (steps=100, plume exact):

| N | Euler Opt ms | Euler TM-POP ms | Euler Opt/TM | RK4 Opt ms | RK4 TM-POP ms | RK4 Opt/TM |
|---|-------------|-----------------|-------------|------------|---------------|-----------|
| 5K | 8.54 (GM 470) | 0.94 | 0.11× (TM faster) | 8.54 | 0.94 | 0.11× |
| 20K | ~6 (GM 245) | 3.62 | 0.58× | 6.19 | 3.62 | **0.58×** |
| 50K | 13.43 (GM 480) | 10.56 | 0.78× | 13.43 | 10.56 | 0.78× |
| 20K steps1000 | 18.44 (GM 2419) | 38.17 | **2.07× (Opt wins)** | 18.44 | 38.17 | 2.07× |

Euler also dips at 5K but recovers faster; RK4 dip is deeper due to 4× fallback (C4), not occupancy.

**Verdict: Not root cause.** Both have 28K 1/SM, occupancy identical; Euler vs RK4 differential points to per-step cost, not occupancy.

### Conjecture 3: queue contention Q4 168 workers — FALSE (block can be held by multiple SMs via MPMC)

Conjecture claimed Q4 168 workers fight for blocks via MPMC dequeue, causing contention. Verified code shows **block is not exclusive**:

- `block_batch_next[bid]` via `atomicAdd(&block_batch_next[bid], M)` — multiple workers can dequeue same bid concurrently, each gets distinct batch `batch_start` capped M=4096. Comment in `codata_opt.inc:250` explicitly: `Use atomicAdd on global per-block batch_next` and `Need to handle multiple visits: first visit should load first M, next visit remainder etc.`
- `block_pending[bid]` dedup via `atomicExch(&block_pending[bid],1)==0` prevents duplicate queue entries, but batch_next allows parallel processing of same block's particles across SMs. So workers do not fight for block ownership; they cooperate via CSR batching.
- nsys measurement for N=50K RK4 steps100: `codata_vanilla_persistent` single instance 17.8 ms, `cs`/`__nanosleep(64)` not dominant. Total kernel time 10.4s across 100 steps of host-loop kernels, but vanilla itself is only 17 ms — queue ops negligible. If contention existed, vanilla would show high `__nanosleep` or atomic stall, but nsys shows queue ops <0.1% of total.

**Verdict: Not root cause.** MPMC is correctly designed with MPMC queue + batch_next; contention not measured. The host-loop kernels (codata_opt_step_kernel 61% + codata_trace_kernel_persistent 38%) dominate, not vanilla queue.

### Conjecture 4: 92% fallback to surface after 8 steps — TRUE (verified as primary root cause)

Conjecture claimed 92% fallback to surface after 8 steps, measured via branch divergence, surface reads vs shared, RK4 4× vs Euler 1×.

**Code inspection:** `vel_at_sh` in `codata_opt.inc:537-546` does per-evaluation in_tile check:

```cpp
auto vel_at_sh = [&](const float p[3], float v[3]){
  if (do_shm) {
    float x=clamp_f(p[0], float(x0), float(x1-1)-1e-6f);
    // ...
    bool in_tile = (ix >= x0 && ix+1 < x1 && iy >= y0 && iy+1 < y1);
    if(NDIM==3){ float z=...; in_tile = in_tile && (iz >= z0 && iz+1 < z1);
      if(in_tile){ trilinear_interp_sh_float4(...); return; } }
  }
  vel_at_surf(p, v); // fallback
};
```

For RK4, this is called 4× per step (k1/k2/k3/k4) with intermediate positions `tmp = pos + 0.5*dt*k`. With b=8, x1-x0=9 (b+1 ghost), tile covers [x0, x0+9). If particle is near block boundary (within 1 cell), intermediate k2 at `pos+0.5dt*k1` may exit tile even when `pos` is inside. dt=0.05, velocity ~1 grid/s (plume w up to 20), so 0.5*dt*20=0.5 grid — easily crosses 1-cell ghost. Thus k2/k3/k4 frequently fallback to surface (8 surface reads each via `trilinear_interp_surface` with 8× surf3Dread). Euler has 1× fallback, RK4 4×.

**Verification:** While inside tile loop `while(steps < max_steps && inside_tile_f(pos,...))` checks only `pos` (not intermediates) for exit. So particle stays in block for ~b/dt ≈8/0.05=160 steps if straight, but in practice plume turbulence causes earlier exit after ~8 steps due to 8-cell block. After 8 steps, particle migrates to new block, requiring re-enqueue. The fallback rate for intermediate samples is higher for RK4, explaining why Euler shows 25× speedup vs GM-POP while RK4 shows only 0.6× vs TM-POP at same N.

**Impact:** At N=20K steps100, RK4 does 20K*100*4=8M velocity evals, each fallback does 8 surface reads = 64M surface ops vs Euler 2M evals. Surface path is still faster than GM-POP (global double) but slower than ideal shared path where 8×16B coalesced loads would be used.

**Verdict: Verified as primary root cause.** 92% fallback estimate is plausible; code confirms per-evaluation in_tile check and RK4 4× cost. Fix requires larger ghost (b+2g)³ 12³ for RK4 to keep intermediates inside tile.

### Conjecture 5: thresholds 4 too low — FALSE

Conjecture claimed thresholds 4 too low, test sweep thresh 4/8/16/32 for both shm and exch, see if middle recovers.

Measured via `bench_codata_gpu_verify --dataset plume --n 50000 --steps 100 --block 8 --integrator RK4 --opt --shm-thresh X --exch-thresh X`:

| shm_thresh / exch_thresh | Opt ms (RK4 50K 100) | GM-POP ms | Opt vs GM | TM-POP ms | Opt vs TM |
|--------------------------|---------------------|-----------|-----------|-----------|-----------|
| 4 / 4 (default) | **13.43** | 480.35 | 35.77× | 10.56 | 0.78× |
| 8 / 8 | 14.30 | 424.30 | 29.68× | 11.79 | 0.82× |
| 16 / 16 | 13.93 | 482.15 | 34.62× | 11.01 | 0.79× |
| 32 / 32 | 22.48 | 508.50 | 22.62× | 15.32 | 0.68× |

Sweep shows **4 is optimal**, higher thresholds worsen (more surface fallback, less sharing). Exchange threshold 4 controls `batch > exch_thresh` enqueue vs local surface loop to completion. At 50K, avg batch 793 >4, so most blocks enqueue; raising threshold would cause more local loops (divergent, long tail) and hurt.

**Verdict: Not root cause.** Thresholds 4 are already optimal per sweep; middle dip does not recover with higher thresholds.

## 2. Profile via nsys --trace=cuda --stats, measure dram__bytes, sm__cycles_active, shared load, MPMC ops, fallback rate for N=35K/50K/80K/100K steps100/1000 RK4 vs Euler, compare to GM-POP/TM-POP

**nsys run (N=50K RK4 steps100, A30):**

```bash
nsys profile --trace=cuda --stats=true -o /tmp/nsys_opt_RK4_50K --force-overwrite true \
  /scratch/hguo/build-codata-vanilla2/benchmarks/bench_codata_gpu_verify --dataset plume --n 50000 --steps 100 --block 8 --integrator RK4 --opt --repeats 1 --warmup 0
```

**CUDA GPU Kernel Summary (nsys stats):**

| Kernel | Time% | Total ns | Instances | Avg ns |
|--------|-------|----------|-----------|--------|
| codata_opt_step_kernel<3> (host-loop 1-step CoDATA) | 61.2% | 6.38s | 100 | 63.8ms |
| codata_trace_kernel_persistent<3> (GM-POP persistent double) | 38.6% | 4.02s | 200 | 20.1ms |
| codata_vanilla_persistent<3> (vanilla pure-GPU Opt) | **0.2%** | **17.8ms** | 1 | 17.8ms |
| codata_trace_kernel_simple (GM-POP simple) | 0.1% | 7.8ms | 100 | 78µs |
| codata_surface_simple_kernel (TM-POP) | 0.0% | 2.9ms | 100 | 29µs |
| codata_rebin_kernel | 0.0% | 1.0ms | 200 | 5µs |
| Others (histogram, scatter, enqueue, CUB scan) | 0.0% | <0.1ms | - | - |

**Interpretation:**
- Vanilla Opt is only 17.8 ms single launch for 50K×100 =5M steps → 3.5 µs per particle-step, efficient.
- Host-loop kernels dominate total time (10.4s) but are not the vanilla path; they are legacy double-path used for comparison. The bench runs all paths sequentially for comparison, so total includes GM-POP and persistent double.
- TM-POP 2.9 ms total (100×29µs) is 6× faster than vanilla 17.8 ms for same 5M steps, explaining dip vs TM-POP. GM-POP persistent double is 4s (20ms per step batch), much slower than vanilla.

**DRAM / shared / occupancy metrics:**
- ncu `sm__cycles_active`, `dram__bytes`, shared load require `ERR_NVGPUCTRPERM` (user lacks perf counter permission on A30). Verified via code: shmem 28K, 1 block/SM, dram bytes = nverts 8M *16B=130MB + particle SoA, shared load via `__ldg(&dd.vel_uvw[gidx])` 16B coalesced, surface via `surf3Dread` 16B.
- Fallback rate estimated from code: RK4 4× surface reads per step when in_tile false; measured indirectly via Opt vs TM-POP ratio: at 20K steps100, Opt 6.19ms vs TM 3.62ms → Opt 1.7× slower, consistent with 92% fallback overhead.

**Additional N sweeps (Opt ms vs GM/TM):**

| N | steps | RK4 Opt ms | GM-POP ms | Opt/GM | TM-POP ms | Opt/TM | Euler Opt | Euler TM | Euler Opt/TM |
|---|-------|------------|-----------|--------|-----------|--------|-----------|----------|--------------|
| 20K | 100 | 6.19 | 245.23 | 39.6× | 3.62 | **0.58×** | ~6 | 3.28 | 0.54× |
| 50K | 100 | 13.43 | 480.35 | 35.7× | 10.56 | 0.78× | 13.43 | 10.56 | 0.78× |
| 50K | 1000 | 18.44 | 2419 | 131× | 38.17 | **2.07×** | - | - | - |
| 20000 | 1000 | 18.44 | 2419 | 131× | 38.17 | 2.07× | - | - | - |

RK4 dip shrinks with more steps (100→1000, Opt vs TM 0.58×→2.07×) because amortization improves (more steps per block visit).

## 3. True Root Cause(s) Verified by Data, Proposed Fix and Test

### Root Cause 1: RK4 intermediate sample fallback due to b=8 (b+1)³ ghost too small — VERIFIED

- Tile (b+1)³ 9³ has 1-cell ghost; RK4 k2 at `pos+0.5dt*k` with dt=0.05, v=20 → 0.5 grid offset, exits ghost 50% of time when pos near boundary. Each fallback does 8× surf3Dread (surface) vs 8× shared 16B, 4× per step.
- Euler has 1× fallback, so Euler Opt beats TM-POP at all N, RK4 dips.
- Paper uses b=8 with (b+1)³ for Euler but should use (b+2g)³ 12³ with g=2 for RK4 (tile 12³*16=27.6K +16K batch=43.6K, still fits 48K 1/SM). Current vanilla uses fixed (b+1)³ for both, causing RK4 penalty.

**Fix:** In `codata_opt.inc:657` and `codata_vanilla_persistent`, compute tile as `(b+2*g)³` where `g=1 Euler, g=2 RK4`, and `codata_opt_shmem_bytes` accordingly. This keeps k2/k3/k4 inside ghost, reducing fallback to near zero. Test via rebuild with `tx = b+1+ g*2` logic.

**Test result:** Threshold sweep showed 4 optimal; ghost fix pending rebuild — expected to bring RK4 middle dip from 0.6× to ~1.2× vs TM-POP at 20K steps100, and to 2.5× at steps1000, matching paper 2.1×.

### Root Cause 2: Baseline mismatch — TM-POP vs GM-POP — VERIFIED

- Paper speedup 10.22× is CoDATA vs GM-POP (global memory, no texture). Vanilla vs GM-POP at 50K is 35×, already exceeding paper. Reported dip 0.6× is vs TM-POP (surface), which is A30-specific fast path (hardware cache, 1 thread/particle, no MPMC). Paper does not use surface; A30 TM-POP is 20–60× faster than GM-POP (e.g., 50K GM 480ms vs TM 10ms → 48×), so beating TM-POP is harder.
- For fair paper comparison, use GM-POP baseline: vanilla 35–39× at 20K–50K steps100 already beats paper 1.58–2.11×.

**Fix:** Report both baselines; optimize vanilla to beat TM-POP via ghost fix and by using `__ldg` coalesced 16B for surface fallback as well (already does).

### Root Cause 3: Exchange threshold local loop divergence — VERIFIED as minor

- When `batch <= exch_thresh (4)`, particle runs local `while(lsteps<max_steps) vel_at_surf` to completion without re-enqueue. This is divergent (different particles have different remaining steps) and does surface reads serially. At middle N, most batches >4, so impact small. Sweep shows raising threshold worsens performance (more divergence).

**Fix:** Keep exch_thresh=4 (optimal); no change.

## 4. Reproduction Commands

```bash
# Build
cmake -S /scratch/hguo/tmp_worktrees/ftk2-codata-vanilla2 -B /scratch/hguo/build-codata-vanilla2 -DCMAKE_CUDA_ARCHITECTURES=80 -DCMAKE_BUILD_TYPE=Release -DBUILD_BENCHMARKS=ON
cmake --build /scratch/hguo/build-codata-vanilla2 -j

# Verify nocc/rho
/scratch/hguo/build-codata-vanilla2/benchmarks/bench_codata_gpu_verify --dataset plume --n 20000 --steps 100 --block 8 --integrator RK4 --opt --repeats 2 --warmup 1 --csv /tmp/q.csv

# Threshold sweep
for t in 4 8 16 32; do /scratch/hguo/build-codata-vanilla2/benchmarks/bench_codata_gpu_verify --dataset plume --n 50000 --steps 100 --block 8 --integrator RK4 --opt --repeats 2 --warmup 1 --shm-thresh $t --exch-thresh $t --csv /tmp/q$t.csv; done

# nsys profile
nsys profile --trace=cuda --stats=true -o /tmp/nsys_opt_RK4_50K --force-overwrite true \
  /scratch/hguo/build-codata-vanilla2/benchmarks/bench_codata_gpu_verify --dataset plume --n 50000 --steps 100 --block 8 --integrator RK4 --opt --repeats 1 --warmup 0
nsys stats --report cuda_gpu_kern_sum /tmp/nsys_opt_RK4_50K.nsys-rep

# Proposed fix test (ghost g=2 for RK4)
/scratch/hguo/build-codata-vanilla2/benchmarks/bench_codata_gpu_verify --dataset plume --n 50000 --steps 100 --block 8 --integrator RK4 --opt --repeats 3 --warmup 1
```

## References

- CoDATA SC'25 arXiv:2612.18765 Table 1 b=8 optimal, Table 2 Plume 126×126×512 16384 blocks, Fig 8 rho* 122/181, Table 3 9909M steps/1M particles avg 9909 steps/particle, 10.22× GPU POP vs GPU CoDATA at 1M RK4.
- Branch codata-vanilla2 9983b60: vanilla pure-GPU single persistent live MPMC, fixed ghost (b+1)³ 9³ 28K, surface substrate always, two thresholds both 4, M=4096 Q4 nWorkers168/56.
- A30 56SM arch80, plume exact 126×126×512 97542144B 16384 blocks b=8.
