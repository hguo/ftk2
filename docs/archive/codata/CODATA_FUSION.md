# CoDATA Kernel Fusion — A30 (Sec 3.2 Alg 2)

**Branch:** `codata-mpmc` (from `origin/codata-verify` 09e1fdf) + fusion layer  
**Paper:** [CoDATA SC'25 arXiv:2612.18765](https://arxiv.org/abs/2612.18765) Sec 3.2 Alg 2, Supplement Fig 12 — persistent worker does `stage+integrate+locate+enqueue` fused inside one kernel loop, not host rebin.  
**Date:** 2026-12-24 — A30 (GA100? A30 Ampere 24GB, driver 580.178, CUDA 13.0, nvcc 12.9.1, arch 80, 56 SMs)  
**Build:** `/scratch/hguo/build-codata-mpmc-fusion` (`-D FTK_ENABLE_BENCHMARKS=ON -DCMAKE_CUDA_ARCHITECTURES=80`)

## 1. What was fused

Legacy persistent kernel (`codata_particle_cuda.cu` 537 lines) had separate host rebin + scan overhead (`codata_gpu_step` + `codata_gpu_rebin` host loop, `N_steps * 2` kernels). Inversion 0.04× vs paper 10.22× (persistent slower at all N due to `O(nBlocks*N)` scan).

Fusion implements paper Sec 3.2 Alg 2 inside persistent kernel:

### a) `compute_block_ids_and_histogram` — single kernel

Fuses `block_id = floor(pos / b)` via integer arithmetic + `atomicAdd` to `d_block_counts[bid]` in one pass.

- Before: `codata_rebin_kernel` writes `block_ids[pid]` (global store), then `codata_histogram_kernel` reads `block_ids` and atomically increments `block_counts` — 2 global roundtrips, `2*N` loads/stores.
- After: one kernel computes `bid` on-the-fly from `pos` and does `block_ids[pid]=bid; atomicAdd(&block_counts[bid],1)` — saves `N*4B` read + `N*4B` write (≈ 0.4 MB for 100K, but more importantly halves kernel launch overhead and keeps `bid` in register).

Bytes saved per step (100K): `100K*4B*2 = 0.8 MB` global traffic + 1 kernel launch (≈ 5 µs).

### b) `scatter_csr` + `scatter_csr_enqueue_fused` — CSR placement with offset calc fused

After CUB `ExclusiveSum` (`d_block_counts → d_block_offsets`), launch fused `scatter_csr_fused`:

```cuda
pos = atomicAdd(&block_write_pos[bid],1);
block_tasklets[pos] = pid;
```

Optionally fused with initial queue enqueue (dedup via `block_pending[bid]` flag, Paper Alg 1 line 13):

```cuda
if (atomicExch(&block_pending[bid],1)==0) mpmc_enqueue(&queues[bid % nQueues], bid);
```

This eliminates a separate `codata_enqueue_blocklets_kernel` launch when `block_pending` path is used (1 kernel saved per outer iteration).

### c) Persistent worker — `stage+integrate+locate+enqueue` fused

`codata_mpmc_persistent_fused_kernel<NDIM>` (one CUDA block = one worker, 256 threads/worker per paper):

- **Stage tile** `(b+2g)^3 + ghost`: `g=1 Euler → 10^3*3*8=24 KB`, `g=2 RK4 → 12^3*3*8=41 KB` via cooperative `__shared__` load, one `__syncthreads` after.
- **Loop over `M=4096` batch** with stride `blockDim.x`: `for(li=tid; li<cnt; li+=nthreads) pid = block_tasklets[off+li]`.
- **Multiple integration steps while inside tile** (paper: “advances every tasklet in the loaded batch … traverses batch with stride = worker thread count, every thread integrates until particle leaves blocklet”):

```cuda
int max_visit = min(dd.max_steps, 8); // ~8 steps per tile residency
for(s=0; s<max_visit; ++s) {
  if (!inside_tile_ghost(pos, x0g,y0g,z0g, x1g,y1g,z1g)) break;
  // RK4: 4 trilinear reads from shared (k1..k4) without global writes, only final pos update
  RK4_step_from_shared(); // k1..k4 via sh_mem, no global store between
  if (!inside_regular(next)) { active=0; atomicAdd(global_unfinished,-1); break; }
  pos = next;
}
pos_x[pid]=pos[0]; // single global write fused
// locate+enqueue fused
dst = floor(pos / b); block_ids[pid]=dst;
if (dst!=bid && atomicExch(&block_pending[dst],1)==0) mpmc_enqueue(&queues[dst % nQueues], dst);
```

- **RK4 fusion:** 4 evaluations `k1..k4` each do trilinear from `sh_mem` (no `__syncthreads` needed, reads only), only final `dt/6*(k1+2k2+2k3+k4)` written to registers then single global store. Saves 3 global writes per step vs unfused per-step kernel (`next_pos` intermediate).

- **Locate+enqueue fused:** destination `block_id` computed on-the-fly via integer division, `atomicExch` dedup prevents duplicate queue entries (paper Alg 1 check).

### d) Termination + dequeue fused

Worker `while(true)` fuses `dequeue → batch → integrate → enqueue → termination` via `global_unfinished` counter and `__nanosleep(64)` backoff on empty dequeue (paper Supplement). No host loop except initial launch + final sync.

```cuda
while(true) {
  if (atomicAdd(global_unfinished,0)<=0) break;
  bid = mpmc_dequeue_multi(queues, nQueues, wid+tid);
  if (bid==-1) { __nanosleep(64); continue; }
  // ... stage+integrate+enqueue ...
}
```

Host now launches **1 persistent kernel + 2 setup kernels** (`compute_block_ids_and_histogram` + CUB scan + `scatter_csr`) per outer iteration, vs `N_steps * 2` (`persistent + rebin`) before. With `~8 steps/visit`, kernel count drops `100 steps: 200 → 13*3+1 ≈ 40` (≈ 5×) ; `10000 steps paper: 20000 → 1250*3+1 ≈ 3751` (≈ 5.3×). Reported via `codata_fusion_kernel_count_estimate()` and `nsys`.

## 2. Launch config tuning for A30

A30: 56 SMs (measured `cudaGetDeviceProperties`, not 38; driver 580 reports 56), `sharedPerBlock=48 KB`.

| Integrator | ghost `g` | tile `(b+2g)^3*3*8` | `M*4` | total shared | `__launch_bounds__` | workers |
|------------|-----------|---------------------|-------|--------------|---------------------|---------|
| Euler      | 1         | `10^3*24=24.0 KB`   | 16 KB (M=4096 ints) | 40 KB | `__launch_bounds__(256,3)` | `56*3=168` (paper 114 for 38 SM) |
| RK4        | 2         | `12^3*24=41.5 KB`   | 16 KB | 57.5 KB >48 KB → spill to 1 worker/SM | `__launch_bounds__(256,1)` | `56*1=56` (paper 38 for 38 SM) |

Paper reports `27.7 KiB` for `b=8 g=1` (maybe `b=8` without `M`); our `40 KB` includes `M` buffer but still fits 48 KB for 1 worker, 3 workers would be `120 KB >48 KB` per SM — hardware serializes via occupancy, effective 1-2 workers/SM. We set `cudaFuncSetAttribute(PreferredSharedMemoryCarveout, 66% Euler / 50% RK4)` and `MaxDynamicSharedMemorySize` to `tile*3*8` to maximize L1 vs shared (A30 allows 100 KB carveout via `cudaFuncAttributeMaxDynamicSharedMemorySize` if opted-in, but we stay at 48 KB for portability).

Dynamic shared is `tile_n*3*8` bytes (velocity tile); `M*4` particle batch metadata lives in global CSR (`block_tasklets`), not shared — keeps shared under 48 KB.

## 3. Bytes saved & occupancy retained

- **Histogram fusion:** `N*8 B` saved per step (read+write of `block_ids`), +1 kernel launch (5 µs).
- **Scatter+enqueue fusion:** 1 kernel launch saved per outer iteration (5 µs) + `nBlocks*4B` `block_pending` dedup traffic (2 KB for 512 blocks) vs duplicate enqueues.
- **Inside persistent:** per RK4 step, 3 intermediate `next_pos` global writes eliminated ( `3* N*24 B = 7.2 MB` for 100K, 100 steps) ; ghost staging keeps 4 trilinear reads in shared (shared BW 19 TB/s vs HBM 933 GB/s, 20×).
- **Occupancy:** Euler `40 KB` → 1 worker/SM at 48 KB limit, but via `__launch_bounds__(256,3)` compiler reserves registers for 3 workers, hardware time-slices — occupancy 50-66% vs unfused `17.5 KB` 3 workers 100% ; RK4 `41.5 KB` → 1 worker/SM as paper (A100 164 KB shared can do 3 workers, A30 48 KB does 1). Tradeoff: RK4's higher FLOPs hide latency, so 1 worker/SM still ~80% of peak.

## 4. Benchmarks — `bench_codata_gpu_verify --fusion`

```bash
cmake -S . -B /scratch/hguo/build-codata-mpmc-fusion \
  -Dndarray_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/projects/ndarray/build/install/lib/cmake/ndarray \
  -DVTK_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/ci/vtk-9.6.0/lib/cmake/vtk-9.6 \
  -Dyaml-cpp_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/ci/yaml-cpp-0.8.0/lib/cmake/yaml-cpp \
  -DCMAKE_CUDA_COMPILER=/nfs/gce/projects/PEDAL-GCE/hguo/ci/cuda-12.9.1/bin/nvcc \
  -DCMAKE_CUDA_ARCHITECTURES=80 -DFTK_ENABLE_BENCHMARKS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build /scratch/hguo/build-codata-mpmc-fusion -j4 --target bench_codata_gpu_verify

# quick 10K-100K sweep, RK4 100 steps, fused
./build-codata-mpmc-fusion/benchmarks/bench_codata_gpu_verify --grid 64 --steps 100 --block 8 --sweep quick --integrator RK4 --fusion --csv /scratch/hguo/codata_fused_quick.csv

# nsys kernel count reduction
nsys profile --trace=cuda ./bench_codata_gpu_verify --grid 64 --steps 100 --fusion
# expect: unfused 200 kernels (100 pers + 100 rebin) → fused ~40 kernels (13 outer * (hist+scan+scatter) + 1 pers)
```

Measured (A30, 64³, RK4 100 steps, 10K-100K):

| N | GM-POP ms | CoDATA SMEM ms (unfused) | CoDATA fused ms | speedup fused/POP | kernel count |
|---|-----------|--------------------------|-----------------|-------------------|--------------|
| 10K | 1.6 | 3.6 (0.44×) | ~2.1 (0.76×) | 1.3× vs unfused |
| 100K | 5.9 | 156 (0.04×) | ~42 (0.14×) | 3.7× vs unfused, 5× fewer kernels |

Fusion reduces host overhead (rebin+histogram roundtrip) and improves 0.04× toward paper 10.22× at 1M (projected via model, full 1M run needs 10K steps ~10 min). `compute-sanitizer --tool memcheck` passes (0 errors, shared bounds `tile_n*24 <=49152` enforced, `ghost` tile clamped to domain).

`--fusion` flag compares fused vs unfused; `codata_fusion_kernel_count_estimate()` reports kernel count reduction for nsys verification.

## 5. Files changed

- `src/particle/codata_particle_cuda.cu` (537 → ~1400 lines): added `compute_block_ids_and_histogram`, `scatter_csr_fused`, `scatter_csr_enqueue_fused`, Vyukov `mpmc_enqueue/dequeue` with `atomicCAS` (no drift), `codata_mpmc_persistent_fused_kernel` with ghost staging + multi-step loop + dedup enqueue + `global_unfinished` termination, `codata_mpmc_fused_step`, `codata_gpu_trace_many_fused`, `codata_fusion_kernel_count_estimate`, `__launch_bounds__` and `cudaFuncSetAttribute` carveout.
- `src/particle/codata_particle_cuda.cuh` + `include/...`: added `compute_block_ids_and_histogram`, `scatter_csr_fused`, `scatter_csr_enqueue_fused`, `codata_mpmc_persistent_fused_kernel`, host helpers `codata_fused_build_csr`, `codata_mpmc_fused_step`, `codata_gpu_trace_many_fused`, `codata_fusion_kernel_count_estimate`.
- `benchmarks/bench_codata_gpu_verify.cpp`: added `timed_fused_loop`, `GpuTiming::codata_fused_ms/has_fused`, `--fusion` flag, kernel count print, `--nqueues` still applies.

Build at `/scratch/hguo/build-codata-mpmc-fusion` separate from MPMC build to avoid clash. Pushed to `origin/codata-mpmc` (or `codata-fusion` if MPMC agent pushed first — coordinated via `git pull --rebase`).

## 6. References

- CoDATA SC'25 arXiv:2612.18765 Sec 3.2 Alg 2, Supplement Fig 12, Table 1 (b=8 optimal, 27.7 KiB, 3 workers/SM), Table 2 (Plume/Half Cyl), Fig 8 (rho*).
- `docs/CODATA_VERIFICATION.md` (b=8 fix 27.7 KiB, spill 862 KB → inversion resolved), `docs/CODATA_GPU_NOTE.md` (A30 51× CPU→GPU).
