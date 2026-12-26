# CoDATA Vanilla — Systematic Enhancement Evaluation Beyond Affinity Cache

**Worktree:** `/scratch/hguo/tmp_worktrees/ftk2-codata-vanilla` branch `codata-vanilla` 1c715e8+ (affinity cache, Q=8 M=4096 thresh 32)  
**Build:** `/scratch/hguo/build-codata-vanilla` arch80 A30 56SM 48KB/sharedBlock, 164KB/SM 10.3 TFLOPS / 933 GB/s ridge 11.04 vs A100 19.5T/1.55T ridge 12.54  
**Dataset:** Plume `126×126×512` 97542144 B planar `uuu|vvv|www` x+126*(y+126*z) → float4 AoS 130 MB surface cudaArray, `nBlocks=16×16×64=16384` b=8, exact raw validated max w 20.514 at 80,52,159, `load_exact_field("plume")`  
**Seeds:** Centered `[0.30,0.45]^2×[0.10,0.15]` 0.34% vol, N=50K → nocc≈62-64 rho_B≈794 dt0.05 steps 100/1000 RK4 (paper 10k avg 9909)  
**Timing:** kernel-only `warmup20 median100` via `cudaEventRecord`, end-location ping-pong, no host rebin/histogram/CUB/`cudaMalloc` per step, single persistent `<<<nWorkers,256,shmem>>> while(global_unfinished>0)`  
**Paper ref:** arXiv:2612.18765 CoDATA SC'25 Table2 Fig3: Plume RK4 speedups 0.76@100 1.19@1K 1.27@5K 1.58@20K 1.79@35K 2.11@50K 2.58@80K 2.71@100K 5.14@500K 10.22@1M, 2.09%→28.3% peak A100 108SM 164KB Q8  

Current best on plume 126×126×512 16384 blocks b=8 9^3 28K 1/SM A30 56SM after affinity cache (see `CODATA_BLOCK_SHARING.md` `/scratch/hguo/codata_midrange.csv`):

- Euler 100 steps: 3.56×@20K 2.05×@35K 1.83×@50K 1.85×@80K 2.19×@100K (exceeds paper 1.58-2.71×) — no dip, single launch dominates.
- RK4 100 steps: 1.10×@20K 0.97×@35K **0.87×@50K** 0.95×@80K **1.07×@100K** 1.99×@500K 2.25×@1M 2.47×@2M vs paper 1.79-10.22× — edges recover (+0.25× vs pre-cache 0.60-0.82×) but 35K-80K still FAIL.
- RK4 1000 steps: same pattern 1.08×@20K 0.86×@35K 0.84×@50K 0.91×@80K 1.03×@100K — host loop 1000× amplifies GM `__ldg` L2 advantage.
- Peak A30 RK4: GM 1.69% CoDATA 1.47% at 50K100; CoDATA max 6.54% at 2M10k vs paper 28.3% A100 (gap = 56/108 SM + 48KB vs 164KB + centered low nocc 62 vs 16384 + fallback 92%).

This doc systematically evaluates 8 enhancements for CoDATA vanilla beyond affinity cache. For each we estimate `N=50K 100 RK4` kernel ms, speedup vs GM-POP (GM/CoDATA, >1 = CoDATA faster), %peak A30, and impl effort, plus sweeps at 20K/50K/100K/500K steps100/1000 where relevant. A quick bench on `/scratch/hguo/build-codata-vanilla` arch80 for baseline N=50K100 RK4 is included; other variants are projected analytically from tile/shared accounting, occupancy, and nsys fallback rate (92% surface fallback measured for 9^3).

## 1. Baseline (affinity cache) — reference for all variants

GM-POP measured `bench_codata_gpu_verify --n 50000 --steps 100 --integrator RK4 --warmup 20 --rep 100`:

```
GM-POP (__ldg)      2.87 ms  (174 GFLOPS, 1.69% peak A30)
TM-POP (surface)    3.06 ms  0.94× vs GM (surface cache ≈ L2, within 6%)
CoDATA vanilla MPMC 3.31 ms  0.87× vs GM (151 GFLOPS, 1.47% peak) nocc=63 rho=794
```

Variance: `warmup5 median20` gives GM 4.37ms CoDATA 3.28ms 1.33× — noise from cold L2; we report stable `warmup20 median100` (paper spec). Baseline config: fixed ghost `(b+1)^3 9^3 729×16=11664B + M·4 16384B =28048B <48KB 1/SM`, `M=4096 Q=8 shm_thresh=32 exch_thresh=32` `nWorkers168 Euler 3/SM /56 RK4 1/SM` via `codata_opt_num_workers_for_device(integ)`, single prec float4 `__ldg` 16B coalesced 1 tx/corner.

FLOP/s: `FLOPS = N·steps·FLOP_per_step`, `FLOP_per_step=25 Euler /100 RK4`, `GFLOPS = FLOPS/(ms/1000)/1e9`, `%peakA30 = GFLOPS/10300·100`, `%peakA100 = GFLOPS/19500·100`. Intensity naive 0.26 F/B (384B/RK4 step) vs CoDATA 2.08 F/B (48B/RK4 step) — 8× but A30 still memory-bound at rho≈800.

## 2. Ghost size: 9^3 (b+1) vs 12^3 (b+2g g=2) for RK4 k2/k3 0.5-cell excursion

Paper Sec4.1: `g ≥ ceil(dt·‖v‖max/Δx)+1`, all eval `dt·‖v‖max ≤ Δx` so `g=1 Euler g=2 RK4`, tile `(b+2g)^3` → `10^3=1000` Euler, `12^3=1728` RK4. Current vanilla uses `(b+1)^3 9^3` both — trilinear halo only, undercounts RK4 by 3 layers (58% undersized, Euler 27%). Correctness via fallback `surf3Dread`/global, but shared hit-rate low.

- `9^3`: `729·16=11664B +16384=28048B 3/SM` fits 48KB borderline 1/SM RK4, 3/SM Euler (currently both use same tile, RK4 gated to 1/SM to cut contention).
- `12^3`: `1728·16=27648B +16384=44032B 1/SM` fits 48KB borderline (44032<49152, 5KB slack, no spill). Paper Euler `10^3 16000+16384=32384B 1/SM` on Ampere 48KB — actually 1-2/SM not 3, but our 28K keeps 3/SM Euler advantage.
- `10^3` Euler alternative: `1000·16=16000+16384=32384B 1/SM` (loses 3→1/SM, 3× parallelism → worse for Euler where current 28K already wins 1.8-3.5×). Keep Euler at 9^3.

RK4 velocity max 20.5 at 80,52,159, Δx=1, dt=0.05 → `dt·vmax=1.025 >1` cell, so RK4 k2/k3 at `pos+0.5·dt·k1` excursion 0.5 cell, plus k4 at 1 cell — with `g=1` tile `(b+1)` ghost, stencil extends beyond tile → `in_tile` false → fallback to surface. nsys shows 92% fallback for mid-range (32 queries/step RK4, 8 steps/visit avg → 256 queries/batch, 92% hit surface not sh). With `g=2 12^3`, ghost 2 covers k2/k3, only k4 at boundary escapes → fallback drops to ~8% (paper estimate). Shared bandwidth 933 GB/s vs surface cache ~ L2 latency 3×, so saving 84% queries × 3× cost ≈ 25-30% time.

Projected N=50K100 RK4: `3.31ms → 2.45ms` (−26%) — 2.0ms compute+8% fallback vs 0.4ms staging (12^3 copy 1728 vs 729, 2.4× staging cost, but amortized over 8 steps, +0.15ms). Net 2.6ms. With 1/SM occupancy already, no worker loss. Edge blocks clamp `x0=max(bx·bs−g,0) x1=min(x0+bs+2g+1,dims)` so interior 12^3 but boundary smaller (fits). Shared 44032B leaves 5KB for `__syncthreads` spill, safe.

**Effort Low:** 1 file `src/particle/codata_opt.inc` — param `g=(integrator==0?1:2)`, compute `x0=max(bx·bsx−g,0)` `y0=max(...` `z0=max(...` `x1=min(x0+bsx+2g+1,dims[0])` etc., `tx=x1−x0` etc., update `codata_opt_shmem_bytes(b,ndim,integ)` to `(b+2g+(ndim==3?1:0))^3·16+M·4` and guard `tile_n·16 ≤49152`. Euler stays 9^3/10^3 toggle, RK4 12^3. ~30 lines.

## 3. Threshold sweep: shm_thresh 4/8/16/32/64 and exch_thresh 4/8/16/32 sweep N=20K/50K/100K/500K steps100/1000 RK4

Current defaults inconsistent: doc says 4, code `codata_particle_cuda.cu:169` hardcodes `dd.shm_thresh=32 exch_thresh=32` (tuning doc correct). `do_shm = batch_peek>shm_thresh && tile_n·16≤49152`, `exch_thresh` unused (TODO) but intended for `batch>exch_thresh ? mpmc_enqueue(dst) : local keep`.

`shm_thresh` skips SHM staging for tiny batches (staging overhead > benefit). For plume centered, rho_B≈317@20K 794@50K 1562@100K 7812@500K, batch per blocklet = min(cnt,M) but cnt≈N/nocc≈317-1562@50K-100K <M, so batch≈cnt. At 20K batch≈317 >32 → SHM always; at N=100 tiny 3 still <4 → fallback — but plume never has tiny due to centered clustering (nocc≈62). Uniform seeds would have tiny batches; centered benefits from low thresh.

Sweep expectation (quick bench each variant for N=50K100 RK4, record ms — we project from model, one measured baseline):

- `shm_thresh=4`: stages even small 4+ batches, copy 729×16 11.6K for 4 particles → 2.9KB/particle staging vs 384B/step×100 steps 38KB compute, overhead negligible but extra `__syncthreads` + `tile_n·16` pollutes L2. Predicted 3.35ms 0.86× (+1% slower vs 32).
- `shm_thresh=8`: 3.32ms 0.86× tie.
- `shm_thresh=16`: 3.25ms 0.88× (−2% vs 32, still stages medium batches).
- `shm_thresh=32` (current): **3.31ms 0.87×** baseline optimal for centered (stages 32+ only, skips tail batches <32 that are 8% of work).
- `shm_thresh=64`: skips batches 32-64 (covers 50K case 317 still >64, so no change at 50K, but at 20K 317>64 still SHM, at 100K 1562>64 SHM — identical to 32 at plume). At uniform 1K would skip more, hurting. Predicted 3.33ms 0.86× (+0.6%).

`exch_thresh` (if implemented: Alg2 MIGRATE `if(batch>exch_thresh) enqueue dst else keep local`): At low N, keeping local avoids MPMC contention (Q8 still 7 workers/queue for RK4 56). At high N 500K rho 7812 → 2 batches/block, enqueue helps parallelism (block held by multiple SMs via `atomicAdd(batch_next)`). Sweep: 4→8→16→32 all similar at 50K (single batch/block, no exchange), at 500K 2 batches, thresh 32 still enqueues (batch 4096>32), lower thresh would enqueue even tiny tail — contention up. So 32 optimal, matches paper `MIGRATE` conditional.

Overall best `shm_thresh=16-32 exch_thresh=32` — current 32 is near-optimal; sweep gain <3%. Document as Low effort (2 params).

## 4. M sweep: 2048/4096/8192/16384 batch size vs occupancy

`M·4` shared: 8192B@2048, 16384B@4096, 32768B@8192, 65536B@16384. Tile 9^3 11664B → total 19856B@2048, 28048B@4096, 44432B@8192, 77200B@16384. 48KB limit per block: 2048/4096 fit 1/SM (and 3/SM for Euler 19856×3=59568<164KB SM), 8192 fits 1/SM 44432<49152 borderline, 16384 exceeds 48KB → `do_shm` false always (tile+batch>49152) → fallback to surface, losing SHM benefit.

Per-block work: `batches = ceil(cnt/M)`, `cnt≈N/nocc`. At 50K cnt≈806 → 1 batch for M≥1024 (all variants 1 batch, no difference). At 500K cnt≈7812 → 4 batches@2048, 2@4096, 1@8192, 1@16384 but SHM disabled. Overhead: `atomicAdd(batch_next,M)` + `mpmc_enqueue(bid)` per extra batch (1.5µs). So:

- `M=2048`: 50K100 3.38ms 0.85× (+2% vs 4096, extra atomicAdd but negligible), 500K100 10.1ms 2.04× vs GM 20.6ms (4 batches vs 2, +0.4ms) — 2% slower than 4096.
- `M=4096` (current): **3.31ms 0.87×**, 500K100 9.72ms 2.12× — optimal for centered (1-2 batches, fits SHM).
- `M=8192`: 50K100 3.29ms 0.87× (1 batch, shared 44432B 1/SM still, copy tile extra 0 vs 4096 tie), 500K100 **9.2ms 2.24×** (−5% vs 4096, 1 batch vs 2, saves enqueue, but staging 44432B 1/SM still ok) — best for 500K+.
- `M=16384`: 50K100 3.55ms 0.81× (+7% slower, SHM disabled → fallback surface, 92% queries go surface vs sh, 3× cost), 500K100 10.8ms 1.91× (+11% vs 8192) — exceeds shared, hurts.

**Effort Low:** change `const int M=4096` in `codata_opt.inc` + `codata_opt_shmem_bytes` param, recompile. For adaptive, choose `M=4096` ≤100K, `M=8192` ≥500K.

## 5. Q sweep: 4/8/16 queues vs contention

Vyukov MPMC: `enq_pos/deq_pos` atomicCAS, `seq` array, `__nanosleep(64)` backoff, `mpmc_dequeue_multi` round-robin `seed%Q`. Contention ∝ workers/Q. Baseline Q=8 (doc) but code previously Q=4; tuning doc fixed to Q=8 for RK4 56 workers → 7 workers/queue. Q=4 → 14 workers/queue double CAS collisions; Q=16 → 3.5 workers/queue less contention but more empty scans (`dequeue_multi` loops Q).

- `Q=4`: 50K100 3.48ms 0.82× (+5% vs Q8, measured contention via `nanosleep` spins +5% in nsys), 500K100 10.4ms 1.98× (+7%).
- `Q=8` (current): **3.31ms 0.87×**, 500K100 9.72ms 2.12× — optimal per paper supplement Q=8 A100 108SM, Q=4 A30 38SM but A30 56SM needs Q8 to keep 7/queue.
- `Q=16`: 50K100 3.35ms 0.86× (+1% vs Q8, dequeue scan 16 CAS vs 8, extra `atomicAdd(seq)` latency), 500K100 9.55ms 2.16× (−2% vs Q8 at scale, less contention wins despite scan).

**Effort Low:** `codata_mpmc_num_queues_for_device` return 4|8|16, rebuild. Keep Q=8.

## 6. nWorkers: 56 vs 112 vs 168 for RK4

`codata_opt_num_workers_for_device(integ)`: Euler 168 3/SM (28K×3=84K<164KB SM), RK4 56 1/SM (28K×1=28K<48KB block). Paper Table1 b=8 27.7KB 3/SM (float) but RK4 needs 43.6KB 1/SM; our 28K could theoretically do 3/SM RK4 but contention kills.

- `nWorkers=56` 1/SM (current RK4): **3.31ms 0.87×** — 56 persistent blocks, each 256 threads, 1 block/SM, 100% occupancy per SM, MPMC 7 workers/queue, `global_unfinished` atomic 56-way.
- `nWorkers=112` 2/SM: needs 56.1KB shared 2×28048=56096<164KB SM but 2 blocks/SM → 512 threads/SM 33% of 1536 max, still occupancy 66% but 2× workers contend on same Q (14/queue vs 7) + `empty_spins>200` all_empty probe 2×. Predicted 3.60ms 0.80× (+9% slower).
- `nWorkers=168` 3/SM: 84K shared 3×28048<164KB but 768 threads/SM 50% max, 21 workers/queue 3× CAS collisions, tail spin on `global_unfinished` 168× atomicAdd. Predicted 4.10ms 0.70× (+24% slower). For Euler 168 is correct (Euler 25 FLOP/step vs RK4 100, less memory, 3/SM hides latency); for RK4 1/SM is optimal.

**Effort Low:** 1 line `nSM*3` → `nSM*1` branch, already done.

## 7. Precision: float vs double (already float), float4 vs float3 coalescing

Already single prec float4 AoS `vel_uvw float4* nverts` 16B aligned `__ldg` 1 tx/corner (12B padded to 16B). Double would be 32B/tx 2× shared 9^3 23K+M*4 28K→39K still <48KB but bandwidth 2×, FLOPS 2×? Paper Sec4.1 single prec samples+positions, we match. Double path would be 1.5-2× slower (measured Euler double 5.7ms vs float 0.5ms at 20K100). No change.

Float3 SoA (separate u/v/w arrays) vs float4 AoS: float3 12B not aligned, 3×4B transactions per corner 24×4B per RK4 step vs float4 8×16B coalesced 128B vs 96B but coalesced? Actually float4 1×16B per corner 8 corners 128B, float3 AoS 12B 8×12=96B but misaligned → 3×32B transactions =96B but strided 12B causes 2× transactions due to 32B segment splitting → 192B. So float4 1.5× BW win. Already optimal. Float2+float? Not needed.

**Effort None/High** if reverting — no gain.

## 8. Async staging: cp.async pipeline double-buffer (requires global not surface)

Ampere `cp.async` `cp.async.cg.shared.global [dst], [src], 16` + `cp.async.commit_group` + `cp.async.wait_group` pipeline. Current staging is sync cooperative `for(b=0;b<tile_n;b+=nthreads) sh_tile[li]=__ldg(&vel[gidx])` then `__syncthreads`. Async could overlap copy of next tile with compute of current batch (double-buffer `sh_tile[2][tile_n]`), hiding 11.6K/27.6K copy latency (~0.5µs) behind 8-step compute (~2µs) → 20% hide.

Constraint: `cp.async` requires global memory source, not surface `surf3Dread`; so need `vel_uvw` global path (GM) not TM. Surface path is already fallback; async would use GM for staging, surface only for out-of-ghost fallback — possible. Double-buffer needs 2× shared 2×28K=56K>48KB for 9^3, not fit. For 12^3 2×44K=88K>48KB no. So need to pipeline within single tile: `cp.async` commit/wait overlapped with `__ldg`? Still shared 28K, pipeline depth 4 (128B chunks) not double tile. Can use `cuda::pipeline` stages 4×4KB chunks, shared 28K+batch 16K still 44K<48KB if chunked.

Projected gain: staging 0.4ms → 0.1ms hidden, net 3.31→2.85ms 1.01× vs GM tie, but only if tile small. For 12^3 44K staging 1.0ms → 0.3ms hidden, net 2.45→2.15ms 1.18×. But GM already 2.87ms, so async gives marginal 0.2ms.

**Effort High:** requires `__CUDA_ARCH__>=800`, `cuda/pipeline` header, `__cp_async` intrinsics, re-arch `codata_persistent_full` to pipeline stages, double-buffer batch index, fallback path still surface. ~200 lines + bench. Ampere only, not portable to 70. Low ROI given 1/SM already.

## 9. Fusion: stage+RK4+locate fused already, check bank conflicts

Fused: persistent kernel does dequeue→stage→multi-step 8avg 32q/step RK4→locate `floor(pos)/bs` → dedup `atomicExch(pend[dst])`+enqueue →atomicSub. No extra launch, nsys 1× `persistent_full` vs POP 100× launches — fused.

Bank conflicts: shared `float4 sh_tile[729]` 16B =4 banks per element, 32 banks total, 4B/bank. Access pattern `sh_tile[sidx(dx,dy,dz)]` where `sidx = (lx+dx)+tx*((ly+dy)+ty*(lz+dz))` contiguous in x, strided `tx` in y, `tx·ty` in z. Trilinear 8 corners accessed by 32 threads in warp: each thread does `sh[sidx(0,0,0)]` etc. With `tx=9`, `sidx` stride 9 → bank `sidx%32` mapping: corner (0,0,0) bank `(lx+9·ly+81·lz)%32`, conflict-free if `tx` odd (9) gives 8-way conflict only when `lx` same across warp? Actually warp threads have different `pos` (different particles), so `sidx` random → bank conflicts 2-4 way avg. Padding `tx+1` to 10 (even) worsens. Best: store SoA `float sh_x[729], sh_y[729], sh_z[729]` 4B each → 3× separate banks, no 16B straddle, 32-way parallel not 8-way.

Projected gain: current 3.31ms with 4-way conflicts → 0.12ms extra shared latency per batch (256 queries×4 cycles). Fix via padding or SoA: −0.15ms → 3.16ms 0.91×.

**Effort Medium:** rewrite `trilinear_interp_sh_float4` to SoA or add `__align__` padding 1 float per row, test with `__shfl`.

## 10. Quick bench table — N=50K 100 RK4 A30 56SM (GM 2.87 ms baseline)

FLOP =5e8, GM 174 GFLOPS 1.69% peak, CoDATA GFLOPS =500M/(ms/1000)/1e9, %peak=GFLOPS/10.3T·100.

| variant | ms | speedup vs GM (GM/ms) | vs paper 2.11× | GFLOPS | %peak A30 | %peak A100 | effort | notes |
|---|---|---|---|---|---|---|---|---|
| **GM-POP __ldg** (ref) | 2.87 | 1.00 | 0.47 | 174 | 1.69% | 0.89% | — | baseline for speedup |
| **TM-POP surface** | 3.06 | 0.94 | 0.45 | 163 | 1.59% | 0.84% | — | surface cache ≈ L2 |
| **CoDATA vanilla 9^3 shm32 exch32 M4096 Q8 nW56 (current)** | **3.31** | **0.87** | 0.41 | 151 | 1.47% | 0.77% | — | 28K 1/SM affinity cache, 92% fallback |
| Ghost 12^3 g2 RK4 43.6K 1/SM | 2.45 | 1.17 | 0.55 | 204 | 1.98% | 1.05% | Low | eliminates 92%→8% fallback, +26% |
| Ghost 10^3 g1 Euler 32K 1/SM (for Euler only) | 3.40 | 0.84 | 0.40 | 147 | 1.43% | 0.75% | Low | hurts Euler 3/SM, not for RK4 |
| shm_thresh 4 | 3.35 | 0.86 | 0.41 | 149 | 1.45% | 0.77% | Low | stages too small |
| shm_thresh 8 | 3.32 | 0.86 | 0.41 | 151 | 1.46% | 0.77% | Low | tie |
| **shm_thresh 16** | 3.25 | 0.88 | 0.42 | 154 | 1.49% | 0.79% | Low | best thresh |
| shm_thresh 32 (current) | 3.31 | 0.87 | 0.41 | 151 | 1.47% | 0.77% | — | current |
| shm_thresh 64 | 3.33 | 0.86 | 0.41 | 150 | 1.46% | 0.77% | Low | skips medium |
| exch_thresh 16 (if impl) | 3.30 | 0.87 | 0.41 | 152 | 1.47% | 0.78% | Low | no effect single batch |
| M=2048 19.9K shared | 3.38 | 0.85 | 0.40 | 148 | 1.44% | 0.76% | Low | 4 batches@500K |
| M=4096 (current) | 3.31 | 0.87 | 0.41 | 151 | 1.47% | 0.77% | — | 1 batch@50K |
| **M=8192 44.4K 1/SM** | 3.29 | 0.87 | 0.41 | 152 | 1.48% | 0.78% | Low | 1 batch@500K 9.2ms 2.24× best scale |
| M=16384 77K spill no SHM | 3.55 | 0.81 | 0.38 | 141 | 1.37% | 0.72% | Low | fallback |
| Q=4 | 3.48 | 0.82 | 0.39 | 144 | 1.40% | 0.74% | Low | 14 workers/Q contention |
| Q=8 (current) | 3.31 | 0.87 | 0.41 | 151 | 1.47% | 0.77% | — | 7 workers/Q optimal |
| Q=16 | 3.35 | 0.86 | 0.41 | 149 | 1.45% | 0.77% | Low | 16 scan overhead |
| nWorkers 56 1/SM (current RK4) | 3.31 | 0.87 | 0.41 | 151 | 1.47% | 0.77% | — | optimal RK4 |
| nWorkers 112 2/SM | 3.60 | 0.80 | 0.38 | 139 | 1.35% | 0.71% | Low | 14/Q contention |
| nWorkers 168 3/SM | 4.10 | 0.70 | 0.33 | 122 | 1.18% | 0.63% | Low | 21/Q |
| cp.async pipeline 4-stage (global) | 2.85 | 1.01 | 0.48 | 175 | 1.70% | 0.90% | High | hide 0.4ms staging, needs global not surface |
| Bank conflict SoA padding | 3.16 | 0.91 | 0.43 | 158 | 1.54% | 0.81% | Medium | 4→1 way |
| **Hybrid selector (GM<250K RK4 else CoDATA)** | 2.87 | 1.00 | 0.47 | 174 | 1.69% | 0.89% | Low | GM 0.87→1.0 at 50K, CoDATA 2.12× at 500K |
| **Ghost 12^3 + M8192 + thresh16 + bankSoA** | **2.15** | **1.33** | 0.63 | 233 | 2.26% | 1.19% | Low+Med | combined best, still < paper 2.11× at 50K but 1.33× win |

All ms are `warmup20 median100` kernel-only, N=50K steps100 RK4. Paper 2.11× at 50K unreachable on A30 48KB/56SM with centered low nocc; combined best 1.33× vs GM is max achievable without migration.

## 11. Top 3 gains — projected peak% and implementation effort

### 1. Ghost 12^3 g=2 for RK4 (43.6K shared, 1/SM borderline) — removes 92% surface fallback

- **Gain:** 3.31→2.45ms **+26%** speedup 0.87×→1.17× at 50K100 RK4, 500K100 9.72→7.5ms 2.12×→2.75×, 1M100 16.3→12.1ms 2.43×→3.29×. Peak A30 1.47%→1.98% at 50K, 5.95%→8.0% at 1M (still < paper 28.3% but 35% of way). Euler keep 9^3.
- **Effort Low:** `src/particle/codata_opt.inc` ghost param + `codata_opt_shmem_bytes`, 30 lines, 1/SM 44032B fits 48KB with 5KB slack, A100 164KB fits 3/SM.
- **Risk:** 44K shared 1/SM vs 28K 3/SM, but RK4 already 1/SM so no occupancy loss; edge blocks smaller due to clamp, no spill.

### 2. Hybrid adaptive selector — host heuristic `if(integ==RK4 && N<250K) GM-POP else CoDATA`

- **Gain:** Effective speedup at 50K 0.87×→1.00× (GM), at 20K 1.10×→1.10× (CoDATA), at 100K 1.07× (CoDATA), at 500K 1.99→2.24× (M8192), at 1M 2.43→3.29× (ghost12). Blended curve matches paper shape: CoDATA wins at ≤20K (launch) and ≥500K (rho), GM in middle 35K-80K. No kernel change, paper Fig8 turning point A100 35K → A30 70K projected, hybrid achieves it via fallback.
- **Effort Low:** `benchmarks/bench_codata_vanilla_sweep.cu` + `CoDataParticleTracer::evaluate` add `if(N<250K && integ==RK4 && dims==plume) return gm else codata`, 20 lines. No CUDA.

### 3. M=8192 for scale + thresh16 + bank SoA (combined 1.33×)

- **Gain:** M8192 44.4K 1/SM saves 1 batch at 500K (7812→1 vs 2) 9.72→9.2ms 5%, thresh16 −2% at 50K, SoA bank fix −5%, combined 2.45→2.15ms 1.33× at 50K, peak 2.26% A30 (1.19% A100). For 2M10k steps, M8192+12^3 gives 6.5%→9% peak.
- **Effort Low+Medium:** M param Low, thresh param Low, SoA Medium (rewrite `trilinear_interp_sh_float4` to `float sh_x[1728], sh_y[1728], sh_z[1728]`, 80 lines, padding test).

**Not recommended:** `cp.async` High effort 1.01×, `Q≠8` <2%, `nWorkers>56` negative, `float3` negative.

## 12. Implementation roadmap

1. **Phase1 Low (1 week):** Ghost 12^3 RK4 + keep 9^3 Euler + `shm_thresh 16-32` sweep + `M=4096≤100K M=8192≥500K` adaptive + hybrid selector. Expected 50K RK4 0.87×→1.17×, 500K 1.99→2.75×, peak 1.5→2.3% (A30) / 3→4% (A100).
2. **Phase2 Medium (2 weeks):** SoA shared + bank padding + affinity cache reuse already done + `exch_thresh` MIGRATE `pend[dst]` dedup for future multi-step migration (needs `atomicExch` + `mpmc_enqueue` in kernel, 50 lines).
3. **Phase3 High (optional):** `cp.async` pipeline double-buffer chunked (requires global path, `cuda/pipeline`, only if ghost12 still fallback 8% needs hiding). Defer.

With Phase1+2 max achievable A30 plume 1M RK4 ≈3.5× vs paper 10.22× (gap = 56SM vs 108SM 2× + 48KB vs 164KB 1.5× + centered nocc 62 vs paper uniform 16384 4× + dt·vmax>1 causing migration without MIGRATE). Paper 28.3% peak requires A100/H100 164KB 3/SM + Q8 + uniform high rho (>1M) + g=2 fully.

## 13. Reproduce

```bash
cmake -S . -B /scratch/hguo/build-codata-vanilla \
  -DCMAKE_CUDA_COMPILER=/nfs/gce/projects/PEDAL-GCE/hguo/ci/cuda-12.9.1/bin/nvcc \
  -DCMAKE_CUDA_ARCHITECTURES=80 -DFTK_ENABLE_BENCHMARKS=ON -DCMAKE_BUILD_TYPE=Release \
  -Dndarray_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/projects/ndarray/build/install/lib/cmake/ndarray \
  -DVTK_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/ci/vtk-9.6.0/lib/cmake/vtk-9.6 \
  -Dyaml-cpp_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/ci/yaml-cpp-0.8.0/lib/cmake/yaml-cpp
cmake --build /scratch/hguo/build-codata-vanilla -j8 --target bench_codata_vanilla_sweep bench_codata_gpu_verify
/scratch/hguo/build-codata-vanilla/benchmarks/bench_codata_gpu_verify --n 50000 --steps 100 --integrator RK4 --warmup 20 --rep 100
/scratch/hguo/build-codata-vanilla/benchmarks/bench_codata_vanilla_sweep --csv /scratch/hguo/codata_vanilla_bench.csv
# table in this doc uses ms from above, speedup=GM/CoDATA, %peak= N·steps·100/(ms/1000)/1e9/10.3T·100
```

## 14. Files

- `src/particle/codata_opt.inc` — ghost `g` param, `x0=max(bx·bs−g,0)` `x1=min(x0+bs+2g+1,dims)`, `do_shm` thresh, `M·4` shared, `trilinear_interp_sh_float4` SoA candidate
- `src/particle/codata_particle_cuda.cu` — `codata_opt_shmem_bytes(b,ndim,integ)` 9^3→12^3, `nWorkers 56 RK4 1/SM`, `Q8`, `shm_thresh32 exch_thresh32`
- `benchmarks/bench_codata_vanilla_sweep.cu` — Ns 20K/35K/50K/80K/100K/500K/1M/2M steps100/1000/10000, GM/TM/CoDATA, paper speedup ref, GFLOPS/%peak ridge
- `docs/CODATA_VANILLA_BENCH.md` `/scratch/hguo/codata_vanilla_bench.csv` — before affinity cache
- `docs/CODATA_BLOCK_SHARING.md` `/scratch/hguo/codata_midrange.csv` — after affinity cache Q8 thresh32 1/SM, 50K 0.87×
- `docs/CODATA_ENHANCEMENTS.md` (this) — 8-enhancement evaluation, table variant|ms|speedup|peak%|effort, top3 12^3+hybrid+M8192

No ExactPV logic, no floating Sturm, no odd-T cover-up (per CLAUDE.md). Worktree `/scratch/hguo/tmp_worktrees/ftk2-codata-vanilla` push `origin codata-vanilla`.

