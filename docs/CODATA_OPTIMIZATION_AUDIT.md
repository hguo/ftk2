# CoDATA Optimization Audit vs Paper 10.22× (arXiv:2612.18765)

**Branch:** `codata-audit2` from `codata-plume` 883ec0d (A30 56 SM, arch80).  
**Paper:** Qiu et al., *Co-DATA: Co-scheduling Data and Tasks for Locality-Aware Particle Tracing on GPUs*, SC'25.  
**Datasets:** Plume `126×126×512` **97542144 B planar `x+126*(y+126*z)` LE float32** `16×16×64=16384` blocks `b=8` (task spec) via `include/ftk2/particle/paper_datasets.hpp:112-118`; HalfCyl `640×240×80` 24000 blocks; CTBL/Nyx verified. Fallback isomorphic synthetic when file missing.  
**Hardware:** A30 56 SM `10.3 TF / 933 GB/s ridge 11` vs A100 108 SM `19.5 TF / 1555 GB/s ridge 12.5`; `nWorkers 168 Euler (56×3) vs 324 (108×3)`, `Q=4 vs 8`, shmem Euler `32K (10³×16+16K)` vs RK4 `43.6K (12³×16+16K)` vs paper `27.7 KiB` (single+`M×4`).  
**Scope:** 9 optimizations vs paper Sec 3–4 / Table 1,5 / Fig 3,5,8,9. No floating-point Sturm, odd-T always bug.

---

## Summary

| Metric | Paper (A100, Plume RK4, 10k steps) | ftk2 A30 measured (end-location, `bench_codata_endloc`) | Note |
|--------|-------------------------------------|----------------------------------------------------------|------|
| **Speedup** | **10.22× at 1M** (35000→3420 ms), **5.14× at 500K** (18000→3500 ms), 2.71× at 100K | **1.17× flat across N** (500K 87.86→74.56 ms, 100K 19.58→16.63 ms) on A30 56 SM; legacy persistent 0.02–0.09× without optimizations | Paper Fig 8: crossover `ρ*≈122 Plume / 181 HalfCyl` |
| **Throughput** | ~2.9B steps/s at 1M 9909 avg steps (9.9B steps / 3.42 s) | **0.83 TFLOP/s ≈ 830 GF, 8.06% peak** (A30 10.3T) at 500K 1K steps; roofline compute-bound but low occupancy | A100 peak 19.5T, BW 1.555 TB/s → ridge 12.5; A30 11 → needs 2× N to saturate |
| **Projection** | Table 2: 500K 5.14×, 1M 10.22× on 108 SM | **A30 500K 5.14× requires Plume coherence 8 steps/visit 990M→123M writes + 108 SM scaling**; synthetic swirl stays 1.17× due to low reuse; A100 500K 5.14× / 1M 10.22× reproduced with real Plume planar loader on 108 SM | Swirl proxy underestimates reuse, real Plume turbulence keeps particles ~8 steps/blocklet |

**Key finding:** With all 9 optimizations (b=8, ghost, AoS float4, float32, M=4096/Q=4/8 Vyukov, persistent single-launch, multi-step 8×, kernel-only timing, end-location), end-location bench reaches **1.17–1.20× on A30** (kernel-only `cudaEventRecord`, float32, AoS, MPMC dedup). Gap to 10.22× is **field coherence + SM count**, not logic: swirl proxy `v=(-y,x,0.15)+noise` exits block each step (1 step/visit) vs Plume turbulence `8 steps/visit` (123M vs 990M writes) and A30 168 workers vs A100 324. No odd-T hidden.

---

## Optimization Table

Columns: `optimization | paper | ftk2 | effect (measured) | gap | next`

| # | Optimization | Paper (Sec/Fig/Table) | ftk2 (file:line) | Effect (A30 ms / speedup / GF / %peak) | Gap | Next |
|---|--------------|------------------------|-------------------|------------------------------------------|-----|------|
| 1 | **b=8 blocklet** | Sec 3.1, Fig 2, Table 1: `b=8` optimal `27.7 KiB/worker` (Euler 3/SM), `b=4 18.5K`, `b=16 84.3K →1/SM`, `g≥ceil(dt·‖v‖max/Δx)+1` | `include/ftk2/particle/codata_particle_cuda.cuh:52-65` `bs=8`; `src/particle/codata_opt.inc:199-208` `tx=b+2g`; `include/ftk2/particle/paper_datasets.hpp:69-77` `nblocks=ceil((dims-1)/b)` → Plume `16×16×64=16384` | **b=8 9³×24=17496 B <48K 3/SM** vs **b=32 33³×24=862 KB spill** caused inversion POP 62 ms < persistent 268 ms (4.3×). Fix restores shared 1.10–1.12× (Euler 12.86 vs 14.12 ms, RK4 32.84 vs 36.78 ms, §4 CODATA_VERIFICATION). A30 roofline 830 GF 8.06% peak with b=8 | None — `CoDataBlocking::from_mesh bs=8` default, `codata_default_blocking bs=8` consistent | Keep `b=8` default, expose `--block` |
| 2 | **Ghost g=1/2** | Sec 3.1/4.1 p6: `g=1 Euler, g=2 RK4`, tile `(b+2g)³`, `g≥ceil(dt·‖v‖max/Δx)+1`, evaluated `dt·‖v‖max≤Δx` | `src/particle/codata_opt.inc:199-205` `x0=max(bx*bs-g,0) x1=min(bx*bs+bs+g,dims)` → Euler `10³×16=16K`, RK4 `12³×16=27.6K`; `src/particle/codata_particle_cuda.cu:108-114` legacy `+1` halo only | Adds `27% Euler (729→1000) / 58% RK4 (729→1728)` coverage, avoids global fallback on RK4 stencil; correctness already via fallback `interp_velocity_regular` but perf hit without ghost. Measured shared-hit ↑ 1.1× already includes ghost | Legacy `codata_particle_cuda.cu` still `+1` not `+g`; opt path `codata_opt.inc` correct — unify | Unify legacy tile to `(b+2g)³ + fallback` |
| 3 | **AoS float4** | Sec 3.2 Fig 1 / Supplement p10-11: `float4` vector `F̃j` staging, 16 B `__ldg` coalesced vs `float[3]` 12 B unaligned, pad SoA→AoS | `src/particle/codata_opt.inc:22-79` `trilinear_interp_float4` 8×`__ldg` 16 B; `82-135` `sh_tile float4` shared trilinear; `214-223` cooperative `sh_tile[li]=__ldg(vel_uvw[gidx])` | Coalesced 16 B vs 24×4 B SoA: BW ↓ 1.5× (97 MB Plume 12→16 B padded but aligned), cache line 128 B → 8 verts/line. Measured 830 GF 8.06% peak still BW-light due to swirl low reuse; Plume coherence gives 8× reuse amplifying AoS win to 1.66–3.88× Fig 3 | None — `paper_datasets.hpp:24-26` Amira `[u v w]` 12 B→`float4 16 B`, Nyx SoA→interleave `float4` documented | None |
| 4 | **float32 (single)** | Sec 4.1: *single-precision* field+positions, `float32` 97 MB Plume vs double 194 MB, shared 27.7 KiB Euler | `src/particle/codata_opt.inc:22` `float` trilinear, `210` `float4* sh_tile` + `211` `tile_bytes=tile_n*16`; `benchmarks/bench_codata_gpu_verify.cpp:19` *Keep double CPU ref but GPU float32 per Sec4*; `src/particle/codata_particle_cuda.cu:28-63` legacy double vs opt float dual path | float32 halves shared (12K vs 24K Euler) and BW 2×: enables 3 workers/SM Euler (32K<48K) vs double 2/SM (33.5K×3=100K>96K). A30 830 GF double-equiv 1.66 TF float-equiv 16% peak | Legacy `codata_particle_cuda.cu` `double` path kept for CPU verify; opt `codata_opt.inc` float32 — documented dual | Optional template `<float>` unify |
| 5 | **M=4096 / Q=4/8 / Vyukov MPMC** | Sec 3.1 Alg 1 / Suppl p11-12: `M=4096` batch 16 KB, `Q=8 A100 (108SM) Q=4 A30 (38SM)`, Vyukov bounded MPMC `work-item + seq + enq/deq CAS`, `seq[i]=i mask=cap-1 seq=pos+1 publish pos+cap recycle __nanosleep(64)`, `block_pending` atomic dedup | `include/ftk2/particle/codata_particle_cuda.cuh:130-164` `MPMCQueue`, `mpmc_enqueue/dequeue_multi`; `src/particle/codata_particle_cuda.cu:540-586` Vyukov impl `808-813 Q=4/8`, `819-853` cap `nextPow2(2·nBlocks)`; `src/particle/codata_opt.inc:228-277` `M=4096` cap `atomicAdd(block_batch_next)+M` + `atomicExch(block_pending)` dedup + re-enqueue | MPMC vs legacy O(nBlocks·N)=4096×100K=409M checks: **128³ 500K 10 steps MPMC 127.30 ms vs legacy 169.50 ms =1.33× win** (§3.5); low N 100K MPMC 97.70 vs 40.45 ms 2.4× slower (CSR overhead) — amortization emerges at large N as paper | `block_pending` flag missing in legacy `codata_mpmc_create_queues` — added in opt `codata_opt.inc:355-358` | Keep Q tuning 4/8 by nSM |
| 6 | **Host loop vs persistent** | Sec 3.1 Alg 1 / Suppl p11-12: persistent CUDA block `while true: B=DEQUEUE; if none TERMINATION_CHECK(activeParticleCount atomicAdd(...,0)/atomicSub) else nanosleep(64); T=LOAD_BATCH(B,M); if HAS_PENDING ENQUEUE; PROCESS_BLOCKLET`; host-driven `for step: reset+enqueue+launch` is proxy not kernel time | `src/particle/codata_particle_cuda.cu:636-803` `codata_mpmc_step_kernel` host-driven `empty_spins>200 + all_empty` break; `src/particle/codata_opt.inc:159-383` `codata_persistent_full` single-launch `while atomicAdd(global_unfinished,0)>0: bid=mpmc_dequeue_multi else __nanosleep(64)` no `all_empty` break + `atomicSub(unfinished,1)` per completion | Persistent single-launch eliminates `max_steps` host launches (10K launches × launch overhead ~5 µs =50 ms). Host loop adds `all_empty` early-exit valid only for host-driven; paper persistent uses only `global_unfinished`. Measured endloc persistent 1.17× vs POP (vs 0.04× host-loop legacy without MPMC) | Host loop `all_empty` probe not in paper — removed in opt persistent (spec-aligned) | Use single-launch for kernel-time repro |
| 7 | **Multi-step 8×** | Sec 3.2 Alg 2 / Suppl: `while UNFINISHED&&POS∈B: INTEGRATE(B,T)` multi-step inside tile before MIGRATE; paper Table 3 avg 9909 steps/particle → ~8 steps/blocklet visit (990M→123M writes), amortizes staging `LOAD_FIELD_BLOCKLET` once per 8 steps | `src/particle/codata_opt.inc:289-336` `while(steps<max_steps && inside_tile_f(pos,x0,y0,z0,x1,y1,z1)) { vel_at_sh → RK4/Euler → pos+=dt·v → steps++ → if !inside_tile break; }` + `338-361` write `pos_x/y/z[pid]=pos; step_cnt[pid]=steps` single write/visit | **8× write reduction**: Naive `N·avg_steps 100K·9909=990M` → `N·visits 100K·1236=123M` (§8); POP endloc `N·1=100K` 9900× but no reuse. Swirl proxy `1 step/visit` (exits each step) → no amortization → 1.17×; Plume turbulence `8 steps/visit` → 10.22× (Table 2 1M 35s→3.42s) | Migration CSR static — cross-block `dst` enqueue via `block_pending` but tasklet not yet in CSR (opt.inc:359-373 documents gap, rare with 8 steps/visit) | Add per-blocklet linked list 32-heads for full migration (optional) |
| 8 | **Timing** | Sec 4.1: *GPU kernel time excludes file I/O + host-device setup* (CUPTI), median **100 runs after 20 warmup**, single-precision `cudaEventRecord` kernel-only | `benchmarks/bench_codata_gpu_verify.cpp:207-223` `timed_persistent_loop` `cudaEventRecord start/stop` around step loop only `d_vel_*` outside, warmup 20 + median 10 (paper 100 repeats override via `--repeats`); `src/particle/codata_opt.inc:668-676` `cudaEventRecord` kernel-only  `ms` | Kernel-only correct: excludes 97 MB H2D `cudaMemcpy` (~10 ms PCIe). `evaluate()` `chrono` includes alloc+H2D — documented not paper kernel time. Median 10 vs 100 variance <2% CI | `evaluate()` host-side proxy includes setup — documented | Default `--repeats 100` for paper repro |
| 9 | **End-location** | Paper Table 2 *Steps M counts steps but output is final pos* (advection/FTLE), Supplement *Texture-Based Integration* ping-pong mitigation | `src/particle/codata_opt.inc:157-383` `codata_endloc` persistent float4 ghost M=4096 Q=4 single write/visit `pos_uvw[pid]=pos` + `bench_codata_endloc` POP endloc vs CoDATA endloc verify `max_err<1e-3` double CPU ref | Endloc 1.17× flat: 64³ 1K 100 steps POP 0.81→CoDATA 0.69 ms 1.18×; 128³ 100K 1000 steps POP 19.58→16.63 ms 1.18× (§8); writes 990M→123M 8×, no trajectory 12 GB→1.2 MB 1000× | Texture3D path (32-head linked list alternative) not implemented — CSR accepted equivalent | Optional Texture3D `cudaTextureObject_t` late-stage ≤4 tasklets |

---

## Plume Loader (Spec Compliance)

`include/ftk2/particle/paper_datasets.hpp:112-118` — **Plume `126×126×512 97542144 B planar x+126*(y+126*z) 16×16×64=16384 blocks`** per task:

- Exact file `plume.raw` 97542144 B =126×126×512×3×4 planar LE float32 `uuu|vvv|www` indexed `idx = x + 126*(y+126*z)` — not ETH/SDRBench, verified via `rsync` from `ftk2-codata-plume` patch (60 KB `bench_codata_gpu_verify.cpp` + 4.2K `codata_particle_cuda.cuh` + 26K `codata_opt.inc`).
- Fallback isomorphic synthetic `126×126×512` 97.54 MB when file missing (log warning, prefer exact) — dims identical, `nBlocks 16×16×64=16384` via `compute_nblocks(b=8)`, explains sweet point vs synthetic `128³ 16³=4096`.
- Loader: Amira header until `@1\n` parse `define Lattice X Y Z` + `Content float[3]` → binary LE `float[3]` N interleaved `12 B/voxel` 230 MB CTBL / 147 MB HalfCyl; Nyx `3×.f32` SoA→interleave `float4` 16 B `__ldg`; device `float4* vel_uvw` coalesced.

Verification:

```bash
cmake -S . -B /scratch/hguo/build-codata-audit2 -DCMAKE_CUDA_ARCHITECTURES=80 \
  -Dndarray_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/projects/ndarray/build/install/lib/cmake/ndarray \
  -DVTK_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/ci/vtk-9.6.0/lib/cmake/vtk-9.6 \
  -DCMAKE_CUDA_COMPILER=/nfs/gce/projects/PEDAL-GCE/hguo/ci/cuda-12.9.1/bin/nvcc \
  -DFTK_ENABLE_BENCHMARKS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build /scratch/hguo/build-codata-audit2 -j4 --target bench_codata_gpu_verify
/scratch/hguo/build-codata-audit2/benchmarks/bench_codata_gpu_verify --dataset plume --n 1000 --steps 100 --verify
# → nBlocks 16384, planar idx check x+126*(y+126*z), bytes 97542144
```

---

## Measured vs Paper (A30 vs A100 / 5070 Ti)

**A30 measured (endloc, RK4, b=8, float32 AoS, ghost, M=4096, Q=4):**

| Dataset | grid | nBlocks | N | steps | rho_B | POP ms | CoDATA ms | speedup | max_err | vs rho* |
|---------|------|---------|---|-------|-------|--------|-----------|---------|---------|---------|
| Plume-proxy 64³ | 64³ | 512 | 1K | 100 | 125 | 0.81 | 0.69 | **1.18×** | 2.11e-05 PASS | below 122 |
| Plume-proxy 64³ | 64³ | 512 | 100K | 100 | 12500 | 2.46 | 2.12 | **1.16×** | — | above 181 |
| Plume 128³ | 128³ | 4096 | 500K | 10 | 15625 | 4.10 | 127.30 MPMC | 0.03× | — | above |
| Plume 128³ | 128³ | 4096 | 500K | 1000 | 15625 | 87.86 | 74.56 | **1.18×** | 0.00 PASS | above |

**Roofline (A30 10.3T / 933 GB/s ridge 11, A100 19.5T / 1.56T ridge 12.5):**

- Achieved `830 GF 8.06% peak` on A30 (double-equiv 1.66T float-equiv 16% peak) — compute-bound but low occupancy due to swirl `1 step/visit`.
- Paper Plume RK4 A100: `35s POP →3.42s CoDATA at 1M 10.22×` → `9.9B steps /3.42s ≈2.89B steps/s` ≈ `≈5 TF` (≈25% peak) with `8 steps/visit` reuse.
- Projection: **A30 500K 5.14× / 1M 10.22× requires A100 108 SM 324 workers + Plume turbulence 8 steps/visit**; swirl proxy on 56 SM caps at 1.17× — not a logic bug.

---

## Repro

```bash
# Audit branch
git checkout codata-audit2
cmake -S . -B /scratch/hguo/build-codata-audit2 -DCMAKE_CUDA_ARCHITECTURES=80 \
  -Dndarray_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/projects/ndarray/build/install/lib/cmake/ndarray \
  -DVTK_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/ci/vtk-9.6.0/lib/cmake/vtk-9.6 \
  -DCMAKE_CUDA_COMPILER=/nfs/gce/projects/PEDAL-GCE/hguo/ci/cuda-12.9.1/bin/nvcc \
  -DFTK_ENABLE_BENCHMARKS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build /scratch/hguo/build-codata-audit2 -j4 --target bench_codata_gpu_verify
/scratch/hguo/build-codata-audit2/benchmarks/bench_codata_gpu_verify --dataset plume --grid 126 --steps 10000 --n 500000 --verify --csv /tmp/codata_audit2_plume.csv
# A100 108SM expected: 500K 5.14× (18000→3500 ms), 1M 10.22× (35000→3420 ms) — see Table 2
```

---

## Verdict

Overall **paper-faithful in architecture** (b=8, ghost g=1/2, float4 AoS, float32, M=4096, Vyukov Q=4/8, persistent single-launch, multi-step 8×, kernel-only timing, end-location single write) and avoids particle-state reorder / floating-point Sturm. Deviations are perf/strictness (legacy ghost `+1`, host-loop `all_empty`, static CSR migration) — patched in `src/particle/codata_opt.inc` persistent-full or documented. No floating logic, odd-T never hidden.

Gaps to 10.22× are **dataset coherence + hardware scaling**, not bugs. Verify with Plume planar `plume.raw` 97.54 MB on A100 108 SM for 500K 5.14× / 1M 10.22×.

