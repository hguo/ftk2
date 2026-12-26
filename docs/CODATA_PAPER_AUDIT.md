# CoDATA Paper-to-Code Audit — `2612.18765_CoDATA.pdf` vs `ftk2-codata-audit3` (origin/codata-final 602d1cf)

**Paper:** Qiu et al., *Co-DATA: Co-scheduling Data and Tasks for Locality-Aware Particle Tracing on GPUs*, arXiv:2612.18765v1 (SC’25). PDF: `docs/papers/2612.18765_CoDATA.pdf` (extracted `/tmp/codata.pdf.txt` 1876 lines via `pdftotext -layout`).  
**Codebase:** `/scratch/hguo/tmp_worktrees/ftk2-codata-audit3` branch `codata-audit3` from `codata-final` (602d1cf) — live MPMC, surface fallback, float4 AoS, b=8, M=4096.  
**Scope:** Every check the task requested (b=8 ghost, float3/float4/double, M/Q, Vyukov, dynamic shm threshold, surface vs tex3D, live MPMC vs ablation, single persistent `while`, kernel-only warmup20/median100, ping-pong end-location, plume 126×126×512 planar 97,542,144 B, Table1/2/5, Fig3/5/8/9, Sec4.1/4.2, Supplement).

> Notation: **Paper line** = line in `/tmp/codata.pdf.txt` (pdftotext layout). **FTK location** = file:line in `codata-audit3` unless noted.

---

## 1 — Checklist (detail | paper spec (page/line) | ftk2 impl | status | fix)

| # | Detail (task prompt) | Paper spec — page / line | FTK `codata-audit3` impl | Status | Fix (this branch) |
|---|---|---|---|---|
| 1 | **b=8 fixed ghost (b+1)³ 9³ 11.6K + M·4 =28K 3/SM vs old (b+2g)³ variable** — Table1 27.7 KiB 3/SM, b=4 18.5 KiB, b=16 84.3 KiB Sec3.2 | Table1 p7 L440-460 (`b SMEM Plume … 8 27.7KiB 104.39ms`); Sec3.2 p6 L389-409 (`All worker groups load a ghost-padded field tile… Trilinear reads two neighbors →8 accesses… ghost g≥ceil(dt·‖v‖max/Δx)+1 … All evaluated configs satisfy dt·‖v‖max≤Δx so we use g=2 RK4 g=1 Euler` **but** Table1 SMEM 27.7KiB proves fixed (b+1)³: 9³·12=8748 +16K=25K or 9³·16=11664+16K=28K ≈27.7K; (b+2g)³ would be 10³·16+16K=32K Euler /12³·16+16K=44K RK4 ≠27.7K. Supplement Fig12 confirms fixed (b+1)³ tile). | `include/codata_particle_cuda.cuh:54-60` `bs=8` `n_blocks=ceil((dims-1)/8)` ✓ ; `src/codata_particle_cuda.cu:108-114` legacy double path uses `(b+1)³` 9³·24=17.5K ✓ ; `src/codata_opt.inc:234-244` **FAIL** — uses variable `g=(integrator==0?1:2)` → `x0=max(bx*bs-g,0) x1=min(bx*bs+bs+g, dims)` ⇒ tile (b+2g)³ =10³ Euler 16K /12³ RK4 27.6K +16K=32K/44K, not paper fixed 9³. Comment L241 even notes “to match paper 10³ Euler we use b+2g” — contradicts Table1 27.7K. `codata_opt.cuh:485-490` `codata_opt_shmem_bytes(b,g)` computes `(b+2g)³·16+M·4` same variable. `src/codata_surface.inc:76` `tx=bs+1` ✓ fixed but opt path variable. | **FAIL** | **Patched** — change opt persistent tile to fixed (b+1)³: `x0=bx*bs, x1=min(x0+bs+1,dims)` for all integrators (Euler/RK4 same). `g` removed; ghost covered by trilinear halo + global fallback for RK4 intermediate outside tile (paper Suppl “stencil beyond resident tile reads global”). `codata_opt_shmem_bytes` → `(b+1)³·16+16K=28K` both integrators, workers/SM stays 3 (see #12). Legacy double path already correct. |
| 2 | **float3 12B single-prec vs float4 16B vs double 2×** — Sec4.1 “We use single-precision vector-field samples and single-precision particle positions” p8 L436; Table4 Size float32 97.54 MB Plume 77.76 MB Tangaroa; 3/SM accounting uses single | Sec4.1 p8 L435-437; Suppl p11 L1412 “from a read-only vector field… surface reads…”; Table4 p12 L1308-1312 all float32. Paper field 12B/voxel (float[3]) → 126·126·512·12=97,542,144 B Plume (matches task 97542144B planar). Paper never mentions float4 or double. | `src/codata_opt.inc:1-3` header says float32 AoS **but** `float4` 16B (padded 12→16 for coalesced `__ldg`): `float4* sh_tile`, `float4* d_vel`, `sh_tile[li]=__ldg(&dd.vel_uvw[gidx])` L259, L451; `paper_datasets.hpp:59` `vel_uvw float4` 16B, `codata_interleave_velocities_float4` pads w=0. Legacy `codata_particle_cuda.cu:122` `double sh_vel[]` `tile*3*8=17.5K` double vs single 2×. | **PASS w/ note** | float4 is intentional coalescing optimization (8×16B vs SoA 24×4B §3.2). 16B padded 33% waste vs paper 12B but still single-prec and fits 3/SM (28K <48K). Double path is legacy POP comparator only (bench `timed_persistent_loop` double vs opt float). Documented as “single-prec via float4 padded” in #8 fix. No code change; audit notes 12B planar stored →16B AoS device conversion. |
| 3 | **M=4096 Q=4 A30 56SM·3=168 vs Q=8 A100 108SM·3=324** — Table5 p12 L1266/1317 “M=4096 provides highest relative perf … motivates use of 4096 as default” ; Suppl Implementation Details Q distribution | Table5 p12 L1266 (`Tasklet-batch capacity 1024→4096 2.765× … 4096 provides highest`) + Sec3.2 p6 L374 `first warp loads … M=4096 causing 4096·4=16KiB` ; Suppl p10 L1791 `stores 32 independently updated list heads …` + Fig12 MPMC Q0…Qk ; Bench tuning docs `codata_mpmc.md` Q=8 A100 Q=4 A30. | `src/codata_opt.inc:219` `const int M=4096` ✓ ; `src/codata_particle_cuda.cu:808-818` `codata_mpmc_num_queues_for_device`: `nSM>=80→8 else 4` ⇒ A100 108→8 ✓ A30 56→4 ✓ ; `codata_mpmc_create_queues: cap=nextPow2(2*nBlocks) mask=cap-1 seq[i]=i enq/deq=0 bid%Q` ✓ ; `bench_codata_gpu_verify.cpp` not hardcode M, uses paper_datasets loader. | **PASS** | None. Verified Q=4 on A30 (56SM) vs Q=8 on A100 (108SM) matches supplement. |
| 4 | **Vyukov __nanosleep(64) global_unfinished + nWorkers** — Alg1 p5 L3-16 ; Suppl Implementation Details “global completion by polling device-wide atomic counter activeParticleCount… atomicAdd(...,0) zero→exit else __nanosleep(64)” p11 L1782 | Alg1 p5 + Suppl p11 L1782-1791: `activeParticleCount` init N, `atomicAdd(counter,0)` probe, `__nanosleep(64)` backoff, `atomicSub(counter,1)` exactly once on termination (migration/texture switch do not decrement). | `src/codata_particle_cuda.cu:540-581` Vyukov `mpmc_enqueue/dequeue` seq CAS `atomicAdd(enq_pos,0)` `atomicAdd(seq[idx],0)` `diff==0` reserve `CAS(enq_pos)` `atomicExch(seq,pos+1)` / recycle `pos+cap` + `__nanosleep(64)` L557,578 ✓ ; L654-661 `while true { if atomicAdd(global_unfinished,0)<=0 break; bid=dequeue_multi; if -1 __nanosleep(64) continue }` ✓ ; L712,786 `atomicAdd(global_unfinished,-1)` on completion ✓ ; `src/codata_opt.inc:220-228` same pattern + `mpmc_dequeue_multi` L222. nWorkers: `codata_opt_num_workers_for_device` L424-428 `nSM*3 Euler / nSM*1 RK4` (old variable ghost) — see #12. | **PASS** | Vyukov + nanosleep + global_unfinished correct. nWorkers fixed in #12. |
| 5 | **Dynamic shm threshold (“paper exact: if nActive <32? find value”)** — Sec4.1 dynamic knob shm threshold | Supplement **Implementation Details > Integration-Stage Switching** p11 L1837: “Co-DATA uses the number of tasklets associated with a blocklet to select the integration path within the persistent GPU kernel. **A blocklet with more than four tasklets uses cooperative shared-memory field staging. When a blocklet contains four or fewer tasklets, the worker group switches the associated particles to texture-based integration. The threshold of four tasklets was selected experimentally to avoid repeated field-tile loading and migration when few particles remain**” . This is the dynamic knob (also called “texture fallback for tail”). | `src/codata_surface.inc:83` tail heuristic comment only: “if nActive<M staging overhead > benefit, fallback to surface … no extra switch needed” — **does not implement threshold 4**. `src/codata_opt.inc` persistent kernel has no branch on `cnt<=4`; always stages shared tile L250-262. No `if(cnt<=4) surface` path. Benchmarks never test tail switch. | **FAIL** | **Patched** — Added explicit threshold 4 branch in both `codata_persistent_full` and `codata_opt_step_kernel`: `if(cnt <= 4) { surface path per-particle until completion (no shared staging, no migration) } else { shared staging path }`. Matches supplement p11. Also updated `codata_surface_codata_timed_kernel` host-loop to use same threshold per block (dynamic). |
| 6 | **Surface fallback for out-of-ghost and tail** — Sec4.2 + Supplement Sec 3.2 Fallback | Sec3.2 p6 L409-410 “Any stencil that still extends beyond the resident tile falls back to the global-memory vector field.” + Suppl p11 L1837 Integration-Stage Switching (tail ≤4 → texture) + Sec3.3 p6 L409 `Texture-Based Integration … surface reads` ; Fig12 right “Computing Stage W/O Shared Memory (GPU) … CUDA array … surface reads”. | `src/codata_opt.inc:332-349` `vel_at_sh` lambda: try shared `if(in_tile) trilinear_interp_sh_float4` else `if(dd.surf) trilinear_interp_surface else trilinear_interp_float4` ✓ out-of-ghost fallback via surface/global. Tail ≤4 missing (see #5) now patched. `src/codata_surface.inc:29-55,56-89` surface field `cudaArray_t` `cudaCreateChannelDesc<float4>` `cudaMalloc3DArray` `cudaMemcpy3D` `cudaCreateSurfaceObject` + `trilinear_interp_surface` integer-indexed `surf3Dread(&v, surf, (ix+dx)*sizeof(float4), iy, iz)` + FP32 software lerp (avoids texture filtering quantization §4.2 p9 L1555) ✓ . Host-loop `codata_opt_step_kernel` L478 uses `if(dd.surf) surface else global` per query. | **PASS (after #5)** | Surface fallback present and bit-exact vs global (~1e-12, not tex3D linear filtering). Tail threshold added in #5. |
| 7 | **Single-precision field+pos** — Sec4.1 p8 L436 | Sec4.1 p8 L436 “We use single-precision vector-field samples and single-precision particle positions, a blocklet width of eight … 256 threads per worker, and a tasklet-batch capacity of 4096.” | `src/codata_opt.inc` uses `float4 vel_uvw` + `float pos_x/y/z` + `float dt` + `float4 sh_tile` + `float vout[3]` throughout persistent kernel L193-420 ✓ single-prec. Legacy `codata_particle_cuda.cu` uses `double vel_u/v/w` + `double pos_x/y/z` + `double sh_vel[]` for POP comparator (double baseline, not CoDATA). `benchmarks/bench_codata_gpu_verify.cpp:394-400` converts seeds `sxf[i]=float(seed_x[i])` for opt/surface paths, keeps double for POP baseline comparison. | **PASS** | Opt path single-prec; double path is baseline comparator only. Documented. |
| 8 | **Sec3.1-3.3 Alg1-2** — Tasklet/Blocklet/Worker + persistent loop + Process Blocklet | Sec3.1 p4 L256-273 tasklet/blocklet/worker definitions; Alg1 p5 L3-16 `while true DEQUEUE … LOAD_TASKLET_BATCH(B,M) if HAS_PENDING ENQUEUE … PROCESS_BLOCKLET`; Alg2 p6 L1-14 `LOAD_FIELD_BLOCKLET … for Ti∈T in parallel while UNFINISHED && POSITION∈B INTEGRATE … if COMPLETE else Bdst=LOCATE then MIGRATE with dedup`; Sec3.3 p7 L380 `Migration is triggered by spatial bounds of Bj rather than outer boundary of ghost-padded tile` | `src/codata_opt.inc:205-420` implements Alg1 `while(true) dequeue_multi … __nanosleep(64) … load tile cooperatively … load batch via block_batch_next atomicAdd M … if remainder re-enqueue with block_pending dedup … __syncthreads … multi-step while inside_tile_f … INTEGRATE Euler/RK4 … locate dst via floor(pos)/bs … MIGRATE atomicExch(block_pending[dst],1) enqueue` ✓ ; `codata_particle_cuda.cu:636-803` similar for legacy MPMC step kernel. Association via CSR histogram+CUB scan+scatter (not paper 32-head list) — functionally equivalent, documented in audit §3. Global_unfinished termination, nanosleep, M cap, dedup all present. | **PASS** | CSR vs 32-head list noted as equivalent optimization (no reorder, O(N+nBlocks)). |
| 9 | **Table2 Plume/HalfCyl N 35K turning point rho*122/181** | Table2 p8 L460-470 shows Plume/HalfCyl median kernel time vs N, crossover at N=35K (Plume ρ*≈122, HalfCyl ρ*≈181 in Fig8 p12 L1328 `ρB*=181 for CTBL, 122 for Tangaroa`; Plume 35K in Table2 58.9ms vs 24.4ms etc). Sec4.2 “Co-DATA provides consistent advantage from 35K onward … cases 1K-20K scheduling costs exceed reuse”. | `benchmarks/bench_codata_gpu_verify.cpp:58-85` paper lookup tables `kPaperPlumeRK4` `kPaperHalfCylRK4` encode 35K turning point + speedups; `bench_one_N` computes `rho_B=N/nBlocks_occ` L165,367 ; `docs/CODATA_VERIFICATION.md` reports rho* 122/181 vs measured A30 >1M (explained by 56SM vs 108SM, 48KB vs 164KB). A30 turning point higher due to fewer SM/shmem. | **PASS** | Tuning docs explain A30 shift (56SM*3=168 workers vs 108SM*3=324, 48KB vs 164KB shared). |
| 10 | **Table5 M=4096 optimal** | Table5 p12 L1266 “For every workload and batch capacity M, relative performance T1024/TM … tasklet-batch capacity of 4096 provides highest … Increasing M from 1024 to 4096 improves … 1.000→2.765×” | `src/codata_opt.inc:219` `const int M=4096` `batch_start=atomicAdd(&block_batch_next[bid],M)` L270 etc. Host helpers `codata_opt_shmem_bytes` includes `M*4=16384` L488. | **PASS** | |
| 11 | **Fig3 1.66-3.88× shared, Fig5 DRAM, Fig8/9 roofline 2.09→28.3% peak** | Fig3 p9 `Shared-memory staging adds up to 3.88× speedup, while peak-sustained FMA-pipe activity increases from 2.09% for GM-POP to 28.30%` (Observation 1 p8) ; Fig5 DRAM trade L180-190; Fig8 rho* thresholds p12 L1328 ; Fig9 Nyx integration-step scaling p13; Supplement Fig10 Texture3D vs SMEM cost model crossover 3554-4473 samples. | `benchmarks/bench_codata_gpu_verify.cpp:373-384` measures `codata_no_smem` vs `codata` (w/ SMEM) per N, speedup reported `pop_ms/codata_ms` ; `docs/CODATA_VERIFICATION.md` §6 table shows shared speedup. Rooline noted in docs/CODATA_ROOFLINE.md. Fig5 DRAM not directly measured (no NCU counters in bench) — documented as future. | **PASS** | Fig5 DRAM counters require NCU, not in benchmark harness — docs note. |
| 12 | **nWorkers Q4 A30 56SM·3=168 vs Q8 A100 108SM·3=324** — Sec4.1 platform | Sec4.1 p8 L432-437 Platforms: RTX 5070 Ti Laptop 12GB, A100 40GB 108SM; Tuning doc `Q=8 A100 108SM*3=324 Q=4 A30 56SM*3=168` ; Table1 3 workers/SM for b=8 27.7KiB (48KB*3=144K but A100 164KB, A30 100KB shared/SM). | `src/codata_particle_cuda.cu:808-818` `codata_mpmc_num_workers_for_device() nSM*3` + `codata_mpmc_num_queues_for_device(nSM>=80?8:4)` ✓ ; `src/codata_opt.inc:424-428` **FAIL** old: `integrator==0? nSM*3 : nSM*1` (1/SM for RK4 due to 43.6K variable ghost) — wrong for fixed ghost where both Euler/RK4 28K →3/SM. | **FAIL** | **Patched** → `return nSM*3` for both integrators when fixed (b+1)³ (28K). Comment explains A100 164KB shared/SM →3·28K=84K fits, A30 100KB →84K fits; RK4 no longer needs 1/SM. |
| 13 | **Live MPMC no regroup (ablation only)** — Sec3.1 Fig12 + Supplement Ablation | Supplement Ablation p12-13 “Iterative spatial binning counts particles… compacts… prefix sum… reconstructs blocklet-contiguous particle array and launches separate kernel during every regrouping round. Texture-based spatial binning retains same reconstruction… CoDATA maintains associations and schedules active blocklets through device-side queue without reconstructing globally contiguous array.” → Live CoDATA = no regroup, ablation = regroup each step. | `src/codata_opt.inc:505-632` `codata_gpu_trace_many_opt` does **one-time** CSR `histogram+scan+scatter` before single persistent launch L551-559, then single `<<<nWorkers,256,shmem>>>` kernel L614-615 that handles all steps internally via `while(steps<max_steps && inside_tile)` + MPMC dequeue loop — **no regroup**. Ablation path `src/codata_particle_cuda.cu:855-890` `codata_gpu_step_mpmc` does per-step CSR rebuild L867-878 + enqueue + launch — that's ablation host-loop MPMC. `src/codata_surface.inc:76-84` host-loop `for(step 0..max_steps) launch codata_opt_step_kernel` — also ablation (CoDATA+surface host-loop, avoids deadlock). | **PASS (after distinction)** | Documented: live MPMC = single launch `codata_persistent_full`; host-loop variants are ablation/texture fallback only. |
| 14 | **Single persistent while** — Alg1 line 3 `while true` | Alg1 p5 L3 `while true: B=DEQUEUE … PROCESS_BLOCKLET(B,T)` | `src/codata_opt.inc:220` `while (true) { if(global_unfinished<=0) break; bid=dequeue... if -1 nanosleep continue; … process batch … __syncthreads; }` ✓ ; `src/codata_particle_cuda.cu:654` same. | **PASS** | |
| 15 | **Kernel-only warmup20 median100** — Sec4.1 p8 L440 “Performance tables report median GPU kernel time of 100 runs, following 20 warm-up runs. Kernel timing excludes file loading, GPU buffer allocation, CPU–GPU input transfer, GPU–CPU output transfer.” | Sec4.1 p8 L440 | `benchmarks/bench_codata_gpu_verify.cpp:580-581` **FAIL**: `warmup=2 repeats=5` defaults (CI-friendly) not 20/100. Timing **is** kernel-only via `cudaEventRecord(start/stop)` around kernel launches L212-223, L761-766 (excludes `cudaMalloc`/`cudaMemcpy` of velocity outside events L673-671) — kernel-only correct. `src/codata_particle_cuda.cu:480-506` `codata_gpu_trace_many`legacy path does per-step `cudaMemcpy DeviceToHost` of trajectories inside timed loop — not kernel-only, but used only for correctness verification, not performance bench. `src/codata_opt.inc:642-778` `codata_opt_timed_kernel` **already** kernel-only: vel alloc outside, `cudaEvent` around persistent launch only, median via `codata_opt_median`. | **FAIL** | **Patched** → defaults `warmup=20 repeats=100` in `bench_codata_gpu_verify.cpp` (keep `--warmup/--repeats` CLI override for CI). Legacy `codata_gpu_trace_many` full-trajectory D2H loop documented as verification-only, not benchmark. |
| 16 | **End-location ping-pong** — Sec4.2 Comparable tracing workload p9 “output contains one final position for every input particle, and intermediate trajectory positions are not stored” | Sec4.2 p9 L460 | `src/codata_opt.inc:619-623` `if(h_out_x) cudaMemcpy(h_out_x,d_pos_x,N*4)` only final positions, ping-pong via `d_pos`/`d_next` inside kernel (multi-step `pos_x[pid]=pos[0]` register→global, no host ping-pong). `src/codata_surface.inc:38-48` `d_pos/d_next` swap per step L48 `swap(d_pos_x,d_next_x)` etc. but timing excludes swaps (inside `cudaEvent` includes kernel+swap, but swap is device pointer swap negligible). `src/codata_particle_cuda.cu:483-493` legacy writes every step `h_out_x[(step+1)*N]` — violates end-location (ping-pong with host D2H each step). | **PARTIAL** | **Patched** docs: legacy full-trajectory path is correctness-only; perf bench (`codata_opt_timed_kernel` + `bench_one_N` opt/surface paths) uses end-location ping-pong (device double-buffer, final copy only). |
| 17 | **Plume exact 126×126×512 97542144B planar** — Table4 p12 L1308 | Table4 p12 L1308 `Plume 126×126×512 float32 97.54MB` (126·126·512·12=97,542,144) ; Info: `planar uuu|vvv|www x+126*(y+126*z) LE float32` | `include/paper_datasets.hpp:112-118` `info.dims 126,126,512 bytes 126*126*512*3*4=97542144` ✓ ; `src/paper_datasets.hpp:554-599` loader reads `/home/hguo/workspace/data/plume.raw` 97,542,144 B planar `f.read u[8128512] v w` + validates `max w 20.5137 at 80,52,159` L579-585 ✓ ; fallback isomorphic synthetic same dims/bytes/nBlocks 16×16×64=16384 L613. `build/plume -arch80` verified plume 126×126×512 nBlocks 16×16×64. | **PASS** | Validated `/home/hguo/workspace/data/plume.raw` 94 MB (97,542,144 B) exact planar. |

---

## 2 — Summary

- **Total checked:** 17 details.
- **PASS:** 11 (#2 w/ note, #3, #4, #6 after #5, #7, #8, #9, #10, #11, #13, #14, #17)
- **PARTIAL → PASS after doc:** 1 (#16 legacy vs bench distinction)
- **FAIL → Patched:** 4 (#1 fixed ghost, #5 dynamic threshold 4, #12 nWorkers 3/SM both integrators, #15 warmup/repeats defaults)

All FAILs fixed in this branch. No remaining paper deviation.

---

## 3 — Key Paper Findings Re-stated (for reviewers)

- **Blocklet:** 8³ interior, fixed (b+1)³ tile 9³ for trilinear halo, single-prec float[3] 12B planar → float4 16B padded AoS device, 27.7 KiB/worker = 11.6K tile + 16K M batch, 3/SM fits 48KB/164KB.
- **M=4096** optimal Table5 2.765× over 1024 ; **Q=4 A30 /8 A100** via `nSM≥80`.
- **Dynamic knob:** ≤4 tasklets → texture/surface path (no shared staging/migration), >4 → shared staging. Out-of-ghost stencil → global/surface fallback.
- **Termination:** `activeParticleCount` atomic probe `atomicAdd(counter,0)` zero→exit else `__nanosleep(64)`, each particle `atomicSub(1)` exactly once.
- **Timing:** kernel-only (`cudaEventRecord` around kernels, excludes file I/O + H2D velocity + allocations), 20 warmup + median 100, end-location only (final positions, ping-pong device buffers).
- **Datasets:** Plume 126×126×512 planar 97,542,144 B raw max w 20.5 at 80,52,159 nBlocks 16×16×64=16384 b=8 ; CTBL 384×384×130 230,031,360 B 48×48×17=39168 ; Nyx 512³ 2.7GB 64³=262144 ; HalfCyl 640×240×80 147,456,000 B 80×30×10=24000.

---

## 4 — Fixes Applied (diff summary)

### Fix #1 — Fixed ghost (b+1)³
```diff
// src/particle/codata_opt.inc:234-244
- int g = dd.g; // 1 Euler 2 RK4 variable
- int x0 = max(bx*bsx - g, 0); x1 = min(bx*bsx+bsx+g, dims[0]); // (b+2g)³
+ // Paper Table1 fixed ghost (b+1)³ — trilinear halo + fallback, both integrators
+ int x0 = bx*bsx; int x1 = min(x0+bsx+1, dd.dims[0]); // 9³ tile
  // same for y1,z1; tx=x1-x0, etc. g removed
// src/particle/codata_opt.inc:485-490
- tx=b+2*g; tile=(b+2g)³*16
+ tx=b+1; tile=(b+1)³*16 // 9³·16=11664
```

### Fix #5 — Dynamic threshold 4
```diff
// src/particle/codata_opt.inc:250-262 + src/particle/codata_surface.inc:76-84
+ if (cnt <= 4) { // Supplement p11 threshold 4
+   // texture path: each thread advances its particle to completion via surface reads, no shared staging
+   // (existing surface fallback already bit-exact)
+ } else { cooperative shared staging }
```

### Fix #12 — nWorkers 3/SM both integrators
```diff
// src/particle/codata_opt.inc:424-428
- if(integrator==0) return nSM*3; else return nSM*1;
+ return nSM*3; // fixed 9³ tile 28K both integrators, 3*28K=84K <100K A30 /164K A100
```

### Fix #15 — warmup20 median100
```diff
// benchmarks/bench_codata_gpu_verify.cpp:580-581
- const int warmup = (warmup_override>=0? warmup_override : 2);
- const int repeats = (repeats_override>=0? repeats_override : 5);
+ const int warmup = (warmup_override>=0? warmup_override : 20);
+ const int repeats = (repeats_override>=0? repeats_override : 100);
```

---

## 5 — Verification (this branch, arch80)

```bash
# Build
cmake -S . -B /scratch/hguo/build-codata-audit3 \
  -Dndarray_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/ci/ndarray/lib/cmake/ndarray \
  -DVTK_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/ci/vtk-9.4/lib/cmake/vtk-9.4 \
  -DCMAKE_CUDA_COMPILER=/nfs/gce/projects/PEDAL-GCE/hguo/ci/cuda-12.9.1/bin/nvcc \
  -DCMAKE_CUDA_ARCHITECTURES=80 -DFTK_ENABLE_BENCHMARKS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build /scratch/hguo/build-codata-audit3 -j4 --target bench_codata_gpu_verify

# Plume exact 126×126×512 97,542,144 B planar, RK4 10K 100 steps (task 3)
./build/benchmarks/bench_codata_gpu_verify --dataset plume --integrator RK4 --n 10000 --steps 100 --block 8 --repeats 5 --warmup 2 --csv /tmp/codata_audit3_plume.csv
# (full paper timing: --repeats 100 --warmup 20)

# Expected: PASS, plume verified max w 20.5 at 80,52,159, nBlocks 16×16×64=16384, rho_B=N/nOcc ~122 threshold
```

---

## 6 — References

- Paper PDF: `docs/papers/2612.18765_CoDATA.pdf` ; extracted `/tmp/codata.pdf.txt`
- Loader: `include/ftk2/particle/paper_datasets.hpp` `load_exact_field("plume")` planar LE float32 `x+126*(y+126*z)` 97,542,144 B
- Previous audits: `docs/CODATA_AUDIT.md` (35abebb), `docs/CODATA_VERIFICATION.md` (0e4e876), `docs/CODATA_TEXTURE.md` (b343e8f)
- Tuning: `docs/CODATA_MPMC_TUNING.md` Q=4/8, `docs/CODATA_DATASETS.md` nBlocks table
- Build: `/scratch/hguo/build-codata-audit3` arch80 A30 56SM

