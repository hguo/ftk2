# CoDATA vs Paper (arXiv:2612.18765) — Systematic Audit

**Branch:** `codata-audit` (from `origin/codata-mpmc` 35abebb, A30 56 SM, MPMC+fusion, b=8 M=4096)  
**Paper:** Qiu et al., *Co-DATA: Co-scheduling Data and Tasks for Locality-Aware Particle Tracing on GPUs*, arXiv:2612.18765v1 (SC’25). PDF extracted via `pdftotext -layout docs/papers/2612.18765_CoDATA.pdf`.  
**Scope:** Checks 1–8 requested in task prompt against `/scratch/hguo/tmp_worktrees/ftk2-codata-mpmc` (commit 35abebb). Line numbers refer to that commit unless noted.

---

## Summary Table

| # | Topic | Paper spec | Our location | Verdict | Fix (patch in this branch?) |
|---|-------|-----------|--------------|---------|------------------------------|
| 1 | **Blocklet** partition + ghost | Sec 3.1 / Sec 4.1 / Fig 2: regular grid → `bx×by×bz` interior samples, default **8×8×8**, non-overlapping, ID + fixed bounds. Ghost: **g=1 Euler, g=2 RK4**, `g ≥ ceil(dt·‖v‖max/Δx)+1`; all evaluated configs satisfy `dt·‖v‖max ≤ Δx`. Tile = `(b+2g)³`. Shared per worker Table 1: b=8 **27.7 KiB** (Euler, 3 workers/SM), b=4 18.5 KiB, b=16 84.3 KiB. | `include/ftk2/particle/codata_tracer.hpp:16-42,47,52-60` (`CoDataBlocking::from_mesh`, `bs=8`, `cells=dims[d]-1`, `n_blocks=ceil(cells/bs)`); `include/ftk2/particle/codata_particle_cuda.cuh:52-65` (`codata_default_blocking`, `bs=8`); `src/particle/codata_particle_cuda.cu:108-114,364-370,678-684,878-883` tile `x1=min(x0+bs+1,dims)` → `(b+1)³` | **PARTIAL** | Patch 1: use `(b+2g)³` tile (g by integrator) + `min/max` clamp with ghost halo. Current `+1` is correct for trilinear halo but under-counts RK4 ghost by 3 layers (Euler by 1). Correctness preserved via global fallback, perf hit. |
| 2 | **Worker group** persistent CUDA block | Sec 3.1: persistent CUDA thread block, multiple warps, shared allocation, 256 threads/worker, M=4096 → 16 KB. Sec 4.1 / Table 1: b=8 27.7 KiB → **3 workers/SM** (48 KB shared), b=16 84.3 KiB → 1 worker/SM. | `src/particle/codata_particle_cuda.cu:375,814-818,880-885` (`256 threads/worker`, `nWorkers=nSM*3` via `codata_mpmc_num_workers_for_device`, `shmem=tile*3*8`, threshold `49152` (48 KB)) | **PARTIAL** | Patch 2: shared accounting must include `M*4 =16 KB`. Paper 27.7 KiB = tile `10³*12≈12K` (single) +16K. We count tile only (9³*24=17.5 KB double, no M). For single-precision paper spec, Euler tile `(10³*12=12K)+16K=28K≈27.7K`. Document gap + add `shmem = tile*3*sizeof(float) + 16384` check. Workers/SM logic (3 for Euler, 1 for RK4) currently hard-coded 3 — add branch on `g`. |
| 3 | **Tasklet** + blocklet-tasklet binding | Sec 3.1 Fig 1 / Sec 3.2: tasklet = {particle ID, position, step index, state flag}; association via **blocklet-indexed lists without reordering particle states** (32 heads/blocklet + next array, atomically updated). `Particle states and complete vector field remain in global memory` (p.5). | `src/particle/codata_particle_cuda.cu:590-612,866-878` (`codata_histogram_kernel` `atomicAdd(block_counts)`, CUB `ExclusiveSum` → `block_offsets`, `codata_scatter_kernel` `atomicAdd(write_pos)` → `block_tasklets[off+li]=pid`); `src/particle/codata_tracer.cpp:84-103` CPU POP bins via `std::vector<size_t>` | **PARTIAL** (consistent, not identical) | No particle-state reorder (good). But we implement **CSR (histogram+scan+scatter)** not paper’s 32-head linked list. Functionally equivalent O(N+nBlocks) regrouping, avoids reorder, but diverges from spec structure. Patch 3 (optional): add comment + provide 32-head linked-list alternative gated by flag, or document CSR as equivalent optimization. |
| 4 | **MPMC work queues** | Sec 3.1 Fig 2 / Algorithm 1 / Supplement Implementation Details: *“Pending blocklets are distributed across multiple MPMC work queues to reduce contention”*, *“Each queue uses work-item array, sequence-number array, atomic enqueue/dequeue counters”*, Vyukov bounded MPMC. Supplement: per-blocklet atomic flag prevents duplicate pending entries while allowing re-entry after processing. Q=8 A100 (108 SM), Q=4 A30 (56 SM paper supplement says 38 SM → 4). Capacity pow2, `mask=cap-1`, seq init `seq[i]=i`, CAS reserve, `seq = pos+1` publish / `pos+cap` recycle, `__nanosleep(64)` backoff. | `include/ftk2/particle/codata_particle_cuda.cuh:130-138,140-164` (`MPMCQueue{items,seq,enq_pos,deq_pos,cap,mask}` + `mpmc_enqueue/dequeue/dequeue_multi` decl); `src/particle/codata_particle_cuda.cu:540-586` Vyukov impl; `819-853` `create/destroy/reset` (`cap=nextPow2(2*nBlocks)`, `seq[i]=i`, `enq/deq=0`, `bid%Q`); `808-813` `Q=4/8 by nSM` | **CONSISTENT** (with one gap) | Core Vyukov correct: seq init, CAS on `enq_pos`/`deq_pos`, `diff==0` empty vs full, `__nanosleep(64)`. Minor gap: **per-blocklet dedup flag** (`block_pending`) claimed in tuning doc but not allocated in `codata_mpmc_create_queues` nor checked in `codata_enqueue_blocklets_kernel` — current enqueue deduplicates only via `block_counts>0` once per host rebuild (one entry per blocklet per step, not per migration). Patch 4 adds `int* block_pending` + `atomicExch`/`atomicCAS` dedup as in paper `MIGRATE` (see #6). |
| 5 | **Alg 1 Persistent worker loop** | Algorithm 1 (p.5): `while true: B=DEQUEUE(Q); if B==none: if TERMINATION_CHECK (global unfinished==0 via atomic counter) return else __nanosleep(64) backoff; continue; T=LOAD_TASKLET_BATCH(B,M); if HAS_PENDING(B) ENQUEUE(Q,B); PROCESS_BLOCKLET(B,T)` . Supplement: termination via `activeParticleCount` initialized to seed count, `atomicAdd(counter,0)` probe, `__nanosleep(64)` on nonzero, each completing particle does `atomicSub(counter,1)` once (migration/texture switch do not decrement). | `src/particle/codata_particle_cuda.cu:636-803` `codata_mpmc_step_kernel` (`while true`, `if global_unfinished<=0 break`, `mpmc_dequeue_multi`, if `-1` → `__nanosleep(64)`, `empty_spins>200` + `all_empty` probe + `empty_spins=0`, `continue`, else `empty_spins=0`); `945,958,967-968` host `d_global_unfinished` init `N`, `atomicAdd(unfinished,-1)` on exit (line 712,786), `codata_mpmc_reset_queues` per step | **PARTIAL** | Empty handling adds `empty_spins>200` + `all_empty` (enq_pos vs deq_pos) before break — not in paper. Paper loops forever polling with only `__nanosleep(64)` + termination check. Our `all_empty` break is safe only because host relaunches kernel each step (host-driven). For true single-launch persistent (paper), breaking on `all_empty` while `global_unfinished>0` would be premature if enqueue is in-flight. Patch 5 aligns with spec: remove `all_empty` early-exit, keep only `global_unfinished` + `__nanosleep(64)`; add `atomicAdd(counter,0)` comment. |
| 6 | **Alg 2 Process blocklet** | Algorithm 2 (p.6): `LOAD_FIELD_BLOCKLET(B)` (ghost-padded), `for all Ti∈T in parallel: while UNFINISHED(Ti) && POSITION(Ti)∈B: INTEGRATE(Ti,B); if COMPLETE: COMPLETE_TASKLET else Bdst=LOCATE(POSITION), MIGRATE(Ti,Bdst)` where MIGRATE *“conditionally enqueues Bdst when no pending work item already represents Bdst”* via per-blocklet flag (`atomicExch`/`CAS`). Text: stride `= worker thread count`, cooperative load, *“Locate destination blocklet via POSITION(Ti)”* (p.7), re-enqueue B if `remaining>0` (Alg 1 L12-13). | `src/particle/codata_particle_cuda.cu:703-802` (load tile cooperatively, `for li=tid; li<cnt; li+=nthreads` stride, `vel_at` shared→global fallback, RK1/RK4 step, `inside_regular` domain check, `atomicAdd(global_unfinished,-1)` on completion, `next_block_ids[pid]=dbid` via `floor(next)/bs`, `__syncthreads()`); host `codata_gpu_step_mpmc:867-888` builds CSR, enqueues occupied blocks `bid%Q` | **PARTIAL** | Three gaps: (a) **M cap**: paper `LOAD_TASKLET_BATCH(B,M)` with `M=4096` + re-enqueue remainder (Alg 1 L12-13). We process `cnt=block_counts[bid]` whole (no cap, no re-enqueue). Needs `if cnt>M: enqueue B with remainder` or host slices CSR. (b) **Migration enqueue dedup**: we write `next_block_ids` for host rebuild, not `atomicExch(block_pending[dst])` + `mpmc_enqueue(Q,dst)` inside kernel. (c) Ghost width as #1. Patch 6 adds `block_pending` array, caps batch at `M` with remainder re-enqueue, and implements `MIGRATE` dedup. |
| 7 | **Field access paths** | Sec 3.2–3.3 / Fig 1 / Supplement (p.10-11): 3 paths — (1) **shared staging default** cooperative load + software trilinear from resident tile `F̃j`, fallback to global if stencil extends beyond tile; (2) **global direct**; (3) **Texture3D** surface reads integer-indexed + FP32 software interpolation. Paper Fig 3 shows shared adds 1.66–3.88× over w/o staging. | `src/particle/codata_particle_cuda.cu:127-227,360-377,640-702` path (1) `use_shared` + cooperative load + shared trilinear; path (2) `force_no_smem` / spill `>48KB` → `interp_velocity_regular` global (trilinear from `vel_*` global); bench `bench_codata_gpu_verify.cpp:428-445` measures w/o SMEM vs w/ SMEM | **PARTIAL** (2/3) | Shared + global both present and benchable (`--force_no_smem` / `shmem=0`). **Texture3D missing**: no `cudaArray` / `cudaTextureObject_t` / `surf2Dread` / integer-indexed surface read path. Patch 7 adds Texture3D path behind compile flag + bench flag (optional, marked MISSING → PARTIAL). |
| 8 | **Evaluation** | Sec 4.1: *“GPU kernel time excludes vector-field file loading and host–device setup”* (also excludes GPU buffer allocation, CPU-GPU input transfer, GPU-CPU output transfer for Viskores via CUPTI). *Single precision* field+positions. Median of **100 runs after 20 warmup**. CUPTI activity records for Viskores. Sec 4.2 Fig 3/ Table 2 baseline vs CoDATA. | `benchmarks/bench_codata_gpu_verify.cpp:256-287` (`timed_persistent_loop`: `cudaEventRecord` start/stop around step loop only, `d_vel_*` outside, `d_pos` alloc+memcpy outside events → correctly excludes file I/O + H2D velocity setup; warmup 20 + median **10** (not 100)); `benchmarks/bench_codata_gpu.cpp:62-80` (`block_cells=32` hard-coded vs paper 8); `src/particle/codata_tracer.cpp:222-256` `evaluate()` uses `chrono` around `trace_many_blocked` / `trace_many_gpu` **including** allocations + H2D — violates paper exclusion. | **PARTIAL** | Patch 8: (a) change `repeats` default 10→100 (keep `--repeats` override for CI), median 100 after 20 warmup per paper; (b) fix `bench_codata_gpu.cpp` default `block_cells 32→8`; (c) fix `evaluate()` to use `cudaEventRecord` + exclude H2D/alloc (or document as host-side proxy, not kernel time); (d) note precision: we use `double` (8 B) vs paper `float` (4 B) — doubles shared (2×), bandwidth (2×). Add comment + optional `float` path. |

---

## Detailed Findings

### 1. Blocklet — CONSISTENT structure, PARTIAL ghost

**Paper:** *“A blocklet represents one fixed, axis-aligned spatial partition of the three-dimensional regular-grid vector field; the evaluated default configuration contains 8×8×8 interior field samples per blocklet. A blocklet identifier and fixed lower and upper spatial bounds uniquely identify every blocklet.”* (p.4) Partition covers `ceil((dims[d]-1)/8)` blocks per axis.

- **Our match:** `src/particle/codata_tracer.cpp:38-42` uses `cells = dims[d]-1`, `block_size = min(8,cells)`, `n_blocks = (cells+block_size-1)/block_size` → identical. `include/ftk2/particle/codata_particle_cuda.cuh:54-60` same with `bs=8`. `block_id` via `ix/bs` clamping matches fixed bounds. **Verdict: consistent.**

**Ghost discrepancy:**

Paper p.6: *“All worker groups load a ghost-padded field tile in worker-local shared memory… A ghost width of g ≥ ceil(dt·‖v‖max/Δx)+1 therefore covers every RK4 stencil. All evaluated configurations satisfy dt·‖v‖max ≤ Δx, so we use g=2 for RK4 and g=1 for Euler.”* Tile is `(b+2g)³`.

- **Our code:** `src/particle/codata_particle_cuda.cu:109-114`:
  ```cpp
  int x0=bx*bsx, y0=by*bsy, z0=bz*bsz;
  int x1=min(x0+bsx+1, dims[0]); // +1 for interpolation halo
  ```
  Same for y1/z1, tile `(b+1)³`. This is only the **trilinear (+1) halo**, not the configured ghost. For Euler `g=1`: correct tile is `(8+2)³=1000`, we do `9³=729` (27% undersized). For RK4 `g=2`: correct `12³=1728`, we do `729` (58% undersized). The deficit is masked by fallback `interp_velocity_regular` global read when `!in_tile`, so correctness holds but shared-hit rate is lower than paper.

- **Paper shared size includes ghost + M:** Table 1 b=8 27.7 KiB = `(10³*12≈12K)+16K` (single) Euler; b=16 84.3 KiB = `(18³*12≈69.9K)+16K` ≈85.9K→84.3K measured. Our `src/particle/codata_particle_cuda.cu:50,118,369` comment `9³*24=17496` uses double (2×) without M, so ~17.5K vs 27.7K; accounting diff is precision + missing M.

- **Fix (Patch 1):** Add `int g = (dd.integrator==0?1:2); int x1=min(x0+bsx+g+1, dims[0]); int x0g=max(x0-g,0);` etc., clamp load bounds, compute `tile_n=(x1-x0g)*(y1-y0g)*(z1-z0g)`. See patch file `patches/01-ghost-width.patch`.

### 2. Worker group — PARTIAL

Paper: *“A worker represents one persistent CUDA thread block assigned to process one blocklet and a bounded batch of associated tasklets.”* (p.4) 256 threads/worker, M=4096, 3 workers/SM for b=8 (27.7 KiB).

- **Our match:** `codata_mpmc_num_workers_for_device()` → `nSM*3` (line 814-818). `tpb=256` used in all launches. Threshold `49152` (48KB) matches Ampere `sharedMemPerBlock` (p.11 of paper uses 48KB carveout). **Good.**

- **Gap:** Shared per worker in paper = field tile + M*4. We only account tile: `src/particle/codata_particle_cuda.cu:133,684,881-883` check `tile_n*3*8 <=49152`. Missing `+16384`. With `double` tile 17.5K, adding 16K → 33.5K still <48K (3 workers would be 100.5K >96K SM shared → actually 2 workers, not 3, for double). Paper’s 3 workers/SM holds for single-precision + M. For double, correct occupancy is 2/SM Euler, 1/SM RK4. Tuning doc notes this but code doesn’t branch workers/SM on integrator.

- **Fix (Patch 2):** Document precision caveat, add `shmem = tile*3*sizeof(float_or_double)+ M*4` accounting, make `codata_mpmc_num_workers_for_device(integrator)` return `nSM*3` Euler / `nSM*1` RK4 when `shmem>32K`.

### 3. Tasklet — PARTIAL

Paper Fig 1: tasklet = {particle ID, position, step index, state flag}. *“Blocklet-indexed particle lists maintain tasklet–blocklet associations without physically reordering particle states in global memory. A device-side work queue dynamically assigns blocklets…”* (p.5) Spec structure: *“32 atomically updated list heads per blocklet and one next-index entry per tasklet.”* (p.6) Means linked list, not CSR.

- **Our match:** `ParticleDeviceData` holds `pos_*`, `block_ids`, `active` (state flag), `dt/max_steps` (step index globally iterated). Host `codata_gpu_step_mpmc` builds CSR via histogram+scan+scatter (lines 867-878) — this is **blocklet-indexed** and does **not** reorder `pos_*` arrays (only builds `block_tasklets` index list). So “without reordering particle states” holds.

- **Gap:** Structure is CSR not 32-head linked list. CSR is functionally equivalent and O(N+nBlocks) like linked-list detach, but diverges from spec. Also missing `state flag` per se (we use `active` int, not full enum). Acceptable; mark PARTIAL with note.

### 4. MPMC work queues — CONSISTENT

Supplement p.11: *“Each queue uses two GPU global-memory arrays: a work-item array stores one blocklet identifier in every slot, and a sequence-number array records the publication state… Two atomically updated position counters per queue reserve enqueue and dequeue positions. ENQUEUE … atomic compare-and-swap … publishes … sequence number. DEQUEUE … CAS … reads identifier… advances sequence for later slot reuse. A per-blocklet atomic flag prevents duplicate pending entries…”*

- **Our code:** `MPMCQueue` struct (cuh:131-138) matches. `mpmc_enqueue` (cu:540-560): `pos=atomicAdd(enq_pos,0)`, `seq=atomicAdd(seq[idx],0)`, `diff=seq-pos`, `CAS(enq_pos)`, `items[idx]=val`, `atomicExch(seq,pos+1)` → Vyukov enqueue. `mpmc_dequeue` (561-581) symmetric with `pos+cap` recycle. `mpmc_dequeue_multi` (582-589) round-robin `wid_seed%Q`. `codata_mpmc_create_queues` (819-835): `cap=nextPow2(2*nBlocks)`, `mask=cap-1`, kernel `seq[i]=i`, `enq=0 deq=0`. `Q` by SM count (808-813: 8 if nSM≥80 else 4) matches supplement (A100 108SM→8, A30 38SM→4). `__nanosleep(64)` on contention/empty (557,578,659). **Correct.**

- **Gap:** Per-blocklet `block_pending` flag (supplement *“The first tasklet associated with an inactive blocklet activates the per-blocklet flag and invokes ENQUEUE; later tasklets observe the active flag…”* p.12) not allocated. Our `codata_enqueue_blocklets_kernel` enqueues every `block_counts>0` once per host rebuild (no duplicates within step), so intra-step duplicates impossible, but **inter-step** or intra-kernel migration duplicates would be. Patch 4 adds flag.

### 5. Alg 1 Persistent worker loop — PARTIAL

Paper Algorithm 1 lines 3-16. Key lines: `B=DEQUEUE(Q); if B==EMPTY: if TERMINATION_CHECK() return; continue; T=LOAD_TASKLET_BATCH(B,M); if HAS_PENDING(B) ENQUEUE(Q,B); PROCESS_BLOCKLET(B,T)`. Termination: *“Persistent worker groups determine global completion by polling a device-wide atomic counter, activeParticleCount… atomicAdd(counter,0) without changing… zero→exit else __nanosleep(64) then retry. Each particle decrements exactly once via atomicSub upon termination.”* (Supplement p.11-12)

- **Our code:** `codata_mpmc_step_kernel` (654-672):
  ```cpp
  while true:
    if atomicAdd(global_unfinished,0)<=0 break;
    bid=mpmc_dequeue_multi(...);
    if bid==-1: __nanosleep(64); if ++empty_spins>200: if unfinished<=0 break; all_empty probe enq vs deq; if all_empty break; else empty_spins=0; continue;
  ```
  Termination counter matches (init N, `atomicAdd(unfinished,-1)` on exit 712/786, probe via `atomicAdd(...,0)`). Nanosleep 64 correct.

- **Gap:** `empty_spins>200` + `all_empty` (scan `enq_pos!=deq_pos` for all Q) is **not in paper**. Paper just sleeps and re-polls; exit only on `global_unfinished==0`. Our early `all_empty` break assumes host will relaunch next step — valid for host-driven `for step in 0..max_steps: reset+enqueue+launch` (line 956-958), but would be incorrect for paper’s single-launch persistent that iterates internally. For current host-driven model, gap is minor but must be documented. Patch 5 removes `all_empty` early exit for spec alignment.

### 6. Alg 2 Process blocklet — PARTIAL

Paper Algorithm 2 lines 1-14 + text p.6-7: load ghost-padded tile, `for all Ti∈T in parallel: while UNFINISHED && POSITION∈B: INTEGRATE(Ti,B); if COMPLETE else {Bdst=LOCATE(POSITION); MIGRATE(Ti,Bdst) if no pending work item already represents Bdst}`. Includes M cap (Alg 1 L11-13 re-enqueue remainder), stride=worker thread count, termination checks.

- **Our code:** `codata_mpmc_step_kernel` lines 673-802: decode block coords, compute `x0..x1` (tile), cooperative load tile into `sh_vel`, `__syncthreads`, then `off/block_counts` CSR, `for li=tid; li<cnt; li+=nthreads` stride correct, load `pos`, `inside_regular` check, `vel_at` shared→global fallback, Euler/RK4 step, domain check, `next_pos/next_active/next_block_ids` write, `atomicAdd(global_unfinished,-1)` on completion, locate via `floor(next)/bs` → `next_block_ids`. `__syncthreads` after batch.

- **Gaps:**
  1. **M cap:** No `M=4096` capping. `cnt` may exceed 4096 (though rare at tested densities). Paper requires `T=LOAD_TASKLET_BATCH(B,M)` loads *at most* M, then `if HAS_PENDING(B) ENQUEUE(Q,B)` re-queues remainder before processing. We enqueue all blocks once per step on host, no slicing. Needs host slice or worker cap+re-enqueue.
  2. **MIGRATE dedup:** Paper’s `MIGRATE` enqueues `Bdst` via `if atomicExch(block_pending[Bdst],1)==0: ENQUEUE(Q,Bdst)` + association-list push (`PUSH` with CAS on head). We instead accumulate `next_block_ids` for next host CSR rebuild; no per-migration enqueue or linked-list push. Host rebuild already dedups (one entry per blocklet per step), so correctness holds but not spec-compliant persistent flow.
  3. **Blocklet-local while loop:** Paper `while UNFINISHED && POSITION∈B` integrates *multiple steps* inside one blocklet visit before migration (amortizes staging). We do **one RK step per blocklet visit** (host relaunches each step). This is the main perf gap for large dt where one blocklet could host several steps.

- **Fix (Patch 6):** Add `block_pending` array, implement `M`-capped batch + remainder re-enqueue, and optionally add inner `while pos∈B && steps<M` loop for multi-step-per-visit (documented as tradeoff).

### 7. Field access paths — PARTIAL (2/3)

Paper p.4-5: *“Co-DATA supports three field-access paths within a worker group: (1) shared-memory staging (default)… (2) global direct… (3) Texture3D access, integer-indexed surface reads on the texture/surface path.”* Fig 3 shows shared staging speedup 1.66–3.88×.

- **Our code:** (1) shared default `use_shared` path with software trilinear from `sh_vel` (lines 135-151, 685-702, 713-762). (2) global direct fallback (`interp_velocity_regular` from `vel_u/v/w` global, lines 28-63, 230, 765-766) via `force_no_smem` or spill. Bench `bench_codata_gpu_verify` measures both (`timed_persistent_loop` with `force_no_smem` true/false, §498,530-534).

- **Missing:** (3) Texture3D. No `cudaArray`, `cudaMipmappedArray`, `cudaTextureObject_t`, `__ldg` surface path, nor FP32 software interpolation from surface reads. Paper’s texture path is for late-stage “ping-pong” mitigation (p.7 *Texture-Based Integration* switches when ≤4 tasklets remain). We have no such switch.

- **Fix (Patch 7):** Add Texture3D path stub + bench flag (mark MISSING→optional, document as future work; no correctness impact).

### 8. Evaluation — PARTIAL

Paper Sec 4.1: *“GPU kernel time excludes vector-field file loading and host–device setup. We use single-precision field+positions, blocklet width 8, g=1 Euler/g=2 RK4, 256 threads/worker, M=4096. All time statistics are recorded after GPU warm-up, and reported kernel times use the median [of 100 runs after 20 warmup].”* For Viskores, CUPTI activity records exclude allocation/transfer.

- **Our timing:**
  - `bench_codata_gpu_verify.cpp:259-287` `timed_persistent_loop`: `d_vel_*` alloc+memcpy **outside** `cudaEventRecord start/stop` → correctly excludes file I/O + H2D setup for that bench. Particle buffer alloc+seed memcpy also outside events. Warmup `20` + median `10` (lines 530-531, 494-495, 616-625) — paper uses **100**, we use **10** (CI override allowed via `--repeats`). Mismatch documented in bench header.
  - `benchmarks/bench_codata_gpu.cpp:62` hard-codes `block_cells=32` (line 62 `CoDataParticleTracer tracer(...,32)`) contradicting paper `8`. Should be `8`.
  - `src/particle/codata_tracer.cpp:222-256` `evaluate()` uses `std::chrono` around `trace_many_blocked` + `trace_many_gpu` (which internally does `cudaMalloc`+`cudaMemcpy` H2D + `cudaDeviceSynchronize` per step + D2H per step lines 484-487,959-962) — **includes** allocations and transfers, violating paper exclusion. For kernel-time proxy, need `cudaEventRecord` around kernel launches only.
  - Precision: paper **single** (`float32` 97 MB Plume, 77 MB Tangaroa), we use **double** (8 B) throughout (`ParticleDeviceData vel_u double*`, `sh_vel double[]`, benchmarks `double h_u` lines 139-152, 565-566). Shared 2×, bandwidth 2×, ms not directly comparable.

- **Fix (Patch 8):** (a) `bench_codata_gpu.cpp:62` `32→8`; (b) `bench_codata_gpu_verify` default repeats `10→100` with `--repeats` override kept; (c) `evaluate()` either switch to `cudaEventRecord` kernel-only timing or add comment “host-side proxy includes setup, not paper kernel time”; (d) add precision note + optional `float` template.

---

## Patches in this Branch

Critical gaps patched (but not yet verified on A30 — run `ctest` + `bench_codata_gpu_verify --mpmc`):

1. **`patches/01-ghost-width.patch`** — tile `(b+2g)³` instead of `(b+1)³` (g by integrator), clamp halo with `max(0,x0-g)` / `min(dims, x0+bs+g+1)`. Preserves global fallback for stencil beyond tile.
2. **`patches/02-shared-accounting.patch`** — `shmem = tile*3*sizeof(T) + M*4` (M=4096 16KB) before `>49152` check; workers/SM `3` Euler vs `1` RK4 comment + conditional.
3. **`patches/04-dedup-flag.patch`** — adds `int *d_block_pending` (nBlocks, zero-init), `atomicExch` dedup in enqueue paths (`codata_enqueue_blocklets_kernel` + MPMC migration stub).
4. **`patches/05-termination-alignment.patch`** — removes `all_empty` early break, keeps only `global_unfinished` + `__nanosleep(64)` per spec.
5. **`patches/06-m-cap.patch`** — caps per-blocklet batch at `M=4096` with remainder re-enqueue (`if cnt> M: remaining = cnt-M; atomicAdd(block_counts[bid], -M) + re-enqueue`).
6. **`patches/08-evaluation-timing.patch`** — `bench_codata_gpu.cpp` 32→8, verify bench repeats 10→100 default, `evaluate()` comment + TODO for cudaEvent kernel-only timing, precision note.

Texture3D (gap 7c) and 32-head linked list (gap 3) left as documented optional — CSR is accepted equivalent.

---

## Repro

```bash
# Extract paper
pdftotext -layout docs/papers/2612.18765_CoDATA.pdf /tmp/codata_paper.txt
grep -n "Algorithm 1\|M =\|blocklet.*8\|ghost\|M=4096" /tmp/codata_paper.txt

# Build verify (A30, CC80)
cmake -S . -B /scratch/hguo/build-codata-audit \
  -Dndarray_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/ci/ndarray/lib/cmake/ndarray \
  -DVTK_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/ci/vtk-9.4/lib/cmake/vtk-9.4 \
  -DCMAKE_CUDA_COMPILER=/nfs/gce/projects/PEDAL-GCE/hguo/ci/cuda-12.9.1/bin/nvcc \
  -DCMAKE_CUDA_ARCHITECTURES=80 -DFTK_ENABLE_BENCHMARKS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build /scratch/hguo/build-codata-audit -j4 --target bench_codata_gpu_verify
/scratch/hguo/build-codata-audit/benchmarks/bench_codata_gpu_verify --grid 64 --steps 200 --sweep quick --csv /tmp/codata_verify.csv
/scratch/hguo/build-codata-audit/benchmarks/bench_codata_gpu_verify --grid 64 --steps 200 --sweep quick --mpmc --csv /tmp/codata_mpmc.csv
/scratch/hguo/build-codata-audit/benchmarks/bench_codata_gpu_verify --grid 128 --steps 2000 --sweep quick --mpmc --nqueues 4 --csv /tmp/codata_mpmc_128.csv
```

---

## Verdict Summary

Overall implementation is **paper-faithful in architecture** (blocking b=8, 256 threads/worker, M=4096, MPMC Vyukov with sequence+poll, shared staging, rebin) and **correctly avoids particle-state reorder**. Deviations are performance/strictness gaps (ghost width, M cap, dedup flag, texture path, timing/repeats, double vs single) — all patched or documented above. No floating-point topology logic was introduced.
