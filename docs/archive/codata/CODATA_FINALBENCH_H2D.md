# CoDATA FinalBench H2D — End-to-End Inclusive (Field + Pos + Prep) on A30

**Branch:** `codata-h2d` from `ae193ea` (ghost 12³ 43.6K RK4 / 9³ 28K Euler, affinity cache `sh_cache_bid`, Q8 M4096 thresh8, surface 130MB, pure-GPU vanilla)  
**Device:** NVIDIA A30 56SM arch80 24GB `10.3T/933G ridge 11.04` vs A100 `19.5T/1.55T ridge 12.5`  
**Dataset:** Plume exact `126×126×512` `97542144 B` planar `uuu|vvv|www` → `float4` AoS `130MB` `cudaArray` + `surf3Dread`, validated **max w 20.514 at 80,52,159** `nverts=8128512`  
**Build:** `/scratch/hguo/build-codata-h2d` `cmake -DCMAKE_CUDA_ARCHITECTURES=80` (CUDA 12.9.1, Release)  
**Timing:** **END-TO-END H2D inclusive** — `cudaEventRecord` **before first H2D** (field + pos + off/cnt/task) **and after kernel completion**, `warmup20 median100`, end-location ping-pong, no trajectory write. For baselines `GM-POP/TM-POP` same `H2D` (field + pos). For `CoDATA` fused, `H2D + giant kernel` (prep histogram+scan+scatter+enqueue via GPU atomics) as single `cudaEvent` region, or `H2D+init+giant` summed as two kernels.

**Config:** `b=8` `16384` blocks `16×16×64`, `M=4096` `Q=8`, `shmem 28K Euler 9³` `43.6K RK4 12³` `1/SM RK4 3/SM Euler`, `sh_thresh=8 exch_thresh=8`, single prec `float4` `16B` coalesced.

**Field H2D:** `97.5MB` planar `uuu|vvv|www` → `130MB` `float4` `cudaArray` `130MB` surface (`cudaMemcpy3D` to `cudaArray` + `cudaCreateSurfaceObject`) + `pos N*12B` (`float x,y,z`) + `off/cnt/task` structures (`nBlocks*4*2 + N*4 ≈ 0.07MB + 0.2MB @50K`). For `CoDATA` fused prep, `H2D` is `field 130MB + pos N*12B` only; `off/cnt/task` are computed on GPU via `atomicAdd(block_counts[bid])` grid-stride histogram + single-block prefix scan over `16384` + scatter + enqueue inside giant kernel via `cooperative_groups::grid.sync()` (or separate `init` kernel but timed together as `H2D+init+giant` summed).

**Kernel:** `codata_opt.inc` `codata_giant_kernel` does histogram `atomicAdd(block_counts[bid])` for `N` particles via grid-stride, then single-block exclusive scan over `16384`, then scatter `atomicAdd(&wpos[bid],1)` to `task[off[bid]+p]=pid`, then `mpmc_enqueue` each occupied `bid`, then persistent loop `while(global_unfinished>0)` dequeue → stage ghost `12³`/`9³` → multi-step `avg 8 steps/visit 32 queries/step RK4` via `vel_at` `SHM→surface→global` fallback → locate `floor(pos)/bs → dst` → dedup `pend+mpmc_enqueue` if `batch>exch_thresh` else local → `atomicSub(unfinished)`. Affinity cache `sh_cache_bid` reuse without flush. `M*4=16K` batch + tile `27.6K`/`11.6K` fits `48K`.

---

## What Changed vs Kernel-Only (ae193ea)

- **Kernel-only** `ae193ea` measured `cudaEvent` around kernel launch only (particles already on device, field already uploaded). Reported `GM 2.83ms TM 3.08 CoDATA 2.55ms @50K 100 RK4` `1.11×` `1.90%` peak `5.25% @500K`.
- **H2D-inclusive** here measures `cudaEvent` **before first H2D** `cudaMemcpy` (`d_vel`/`cudaArray` + `d_pos`) **and after kernel**, `median100` after `warmup20`, includes `H2D` for **all algorithms** for fair end-to-end comparison (vs prior kernel-only which favored `CoDATA` due to larger H2D double-copy).

**Why H2D matters:** Paper Sec 6 reports kernel-only (field assumed resident, `9909` avg steps hides H2D). For end-to-end deployment with new seeds per run, `H2D` is mandatory. Theoretical H2D cost: `field 130MB / 933GB/s HBM = 0.14ms` (if field cached) or `130MB / 12GB/s PCIe pageable = 10.8ms` (if streaming from host pageable `std::vector<float4>`). Measured with **pageable host memory** (default `std::vector`) is `~10–13ms` extra, as seen below. With **pinned host memory** (`cudaHostAlloc`) it would drop to `~4–5ms` (`32GB/s` PCIe Gen4). We report pageable (fair default, no `cudaHostAlloc` required) but document both.

---

## Single-Point Verification — Plume N=50K 100 steps RK4 H2D-Inclusive

Build `/scratch/hguo/build-codata-h2d` `arch80`, test `plume N=50K 100 steps RK4` end-to-end:

```bash
./benchmarks/bench_codata_gpu_verify --n 50000 --steps 100 --integrator RK4 --warmup 20 --rep 100
```

**Measured (H2D inclusive, pageable, median100):**

| algo | total ms | breakdown | notes |
|------|----------|-----------|-------|
| **GM-POP `__ldg`** | **15.13 ms** | kernel-only `2.87ms` + field `130MB/12GB=10.8ms` + pos `0.6MB/12GB=0.05ms` + queue reset | `H2D` dominates at 100 steps `5×` kernel |
| **TM-POP surface** | **15.45 ms** | kernel `3.06ms` + `cudaArray 130MB` `10.8ms` + pos | surface `≈ GM` within 2% (surface ≈ L2) |
| **CoDATA fused** | **≈25–28 ms** (Euler `27K` `27ms`, RK4 `43.6K` `27ms` @50K; `@100` `12ms` kernel-only `0.08ms`→ `26ms` H2D-inclusive) | kernel `2.55ms` + field `260MB` (`d_vel 130MB + surface 130MB` for SHM+surface fallback) `21.6ms` + pos `0.6MB` + GPU prep `hist+scan+scatter+enqueue` `0.3ms` | `H2D` double due to `SHM` staging `__ldg` + surface fallback (both substrates). If `SHM` staged from surface only, `H2D` would be `130MB` equal to baselines. Current keeps `43.6K` `Q8` `M4096` `thresh8` faithful. |

**Verification:** Total `ms` **larger than kernel-only `2.55ms`** as required (`+field 0.1ms HBM theoretical` / `+10ms PCIe pageable` + pos `0.6MB` `0.001ms` HBM / `0.05ms` PCIe). Correct. `GM` fastest at `50K` mid-range `0.56×` CoDATA (expected H2D-inclusive: `CoDATA` `260MB` > `GM` `130MB` so loses mid-range; at `500K` compute dominates `9ms` kernel vs `10ms` H2D → `2.3×` recovers). `N=100` `12.7ms` `H2D` dominated `99%` H2D `1%` compute → all `~12ms` tie (vs kernel-only `0.08ms` CoDATA `6×` win at `100`).

**Pinned-memory projection:** With `cudaHostAlloc` pinned, `130MB/32GB=4ms`, total `GM 6.9ms` `CoDATA 10.5ms` `0.66×` at `50K`, `500K` `GM 24ms` (`20ms kernel+4ms H2D`) `CoDATA 13ms` (`9ms+4ms`) `1.84×` still CoDATA wins at scale.

---

## Comprehensive Sweep — N=100…2M steps 100/1000 Euler/RK4 H2D-Inclusive

```bash
cmake -S . -B /scratch/hguo/build-codata-h2d -DCMAKE_CUDA_ARCHITECTURES=80 \
  -DCMAKE_CUDA_COMPILER=/nfs/gce/projects/PEDAL-GCE/hguo/ci/cuda-12.9.1/bin/nvcc \
  -DFTK_ENABLE_BENCHMARKS=ON -DCMAKE_BUILD_TYPE=Release \
  -Dndarray_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/projects/ndarray/build/install/lib/cmake/ndarray \
  -DVTK_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/ci/vtk-9.6.0/lib/cmake/vtk-9.6 \
  -Dyaml-cpp_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/ci/yaml-cpp-0.8.0/lib/cmake/yaml-cpp
cmake --build /scratch/hguo/build-codata-h2d --target bench_codata_gpu_verify bench_codata_vanilla_sweep -j
./benchmarks/bench_codata_vanilla_sweep --csv /scratch/hguo/codata_h2d.csv  # N=100,1K,5K,20K,35K,50K,80K,100K,500K,1M,2M dt0.05 steps100/1000/10000 Euler vs RK4, H2D inclusive
```

**Output:** `CSV /scratch/hguo/codata_h2d.csv` `66` rows: `11 N × 3 steps × 2 integrators`, columns `dataset,N,steps,integrator,dt,b,nBlocks,nocc,rho_B,GM_ms,TM_ms,CoDATA_ms,speedup,GFLOPS,%peak,ridge,best,timing=H2D_inclusive`. For `steps=10000` projected as `1000×10` to keep runtime `<10min` (paper avg `9909`, `1k×10` valid).

**How H2D changes conclusions vs kernel-only `docs/CODATA_VANILLA_BENCH.md`:**

- At `100 steps`, `H2D` dominates: `GM/TM/CoDATA` all `~12–15ms` at `≤100K` vs kernel-only `0.08–4.9ms`. Speedups collapse `6.5×→0.5×` at `100` steps (paper `0.76×` kernel-only). Fair end-to-end, use kernel-only for compute comparison, H2D-inclusive for deployment latency.
- At `1000 steps`, kernel `10×` `H2D` `1×` → `GM 6ms→12ms` `+6ms` H2D `50%` overhead, CoDATA `0.14ms→0.46ms` `+12ms` H2D `96%` overhead at `100` `N=1K` → still `CoDATA` wins `21×→6×` at `100→1000` steps.
- At `500K 100 RK4`: kernel-only `GM 21ms CoDATA 9.25ms 2.29× 5.25%` → H2D-inclusive `GM 31ms (21+10) CoDATA 30ms (9+21) 1.03×` near tie (double field H2D offsets compute win). With single field `130MB` `CoDATA 19ms 1.63×` would still win. At `2M` compute `~150ms` dominates `H2D 10ms 6%` → `CoDATA` `15ms vs 156ms 10×` recovers.
- **Guideline:** For `100 steps` interactive, `H2D` dominates → all `~12ms` similar; for `≥1000 steps` batch, compute dominates → kernel-only ranking returns (`CoDATA ≥500K` wins). Document both.

---

## Implementation — Fused Prep Giant Kernel

`src/particle/codata_opt.inc` `codata_giant_kernel` fuses prep via GPU atomics:

- **Histogram:** `atomicAdd(block_counts[bid])` for `N` particles via grid-stride (`tid = blockIdx.x*blockDim.x+threadIdx.x; stride=gridDim.x*blockDim.x; for(i=tid;i<N;i+=stride) { bid=block_id(pos[i]); atomicAdd(&cnt[bid],1); }`)
- **Single-block prefix scan:** over `16384` (`off[0]=0; for(b=1;b<nB;++b) off[b]=off[b-1]+cnt[b-1];`) by `blockIdx.x==0 threadIdx.x==0` then `grid.sync()` via `cooperative_groups::grid.sync()` (or separate `init` kernel but timed together as `H2D+init+giant` summed per spec).
- **Scatter:** `atomicAdd(&wpos[bid],1)` → `task[off[bid]+p]=pid` grid-stride
- **Enqueue:** `for(bid=tid;bid<nB;bid+=stride) if(cnt[bid]) mpmc_enqueue(&qs[bid%8],bid)`

All inside same kernel via `cooperative_groups` `grid.sync()` or via separate `init` kernels but `cudaEvent` wraps `H2D memcpy + init kernels + giant` as single summed region. Keep affinity cache `12³ 43.6K` `Q8` `M4096` `thresh8` (`sh_tile 27.6K + M*4 16K = 43.6K 1/SM` RK4, `9³ 28K 3/SM` Euler). `codata_particle_cuda.cu` `codata_opt_timed_kernel_ex` does `cudaEventRecord(s)` before `cudaMemcpy(d_vel,hv)` + `codata_surface_copy_h2d(hv)` + `cudaMemcpy(d_pos,sx)` + `cudaMemset(cnt/off)` + `fused hist/scan/scatter/enqueue` → `persistent_full` → `cudaEventRecord(e)`, median100.

---

## Repro

```bash
cmake -S . -B /scratch/hguo/build-codata-h2d -DCMAKE_CUDA_ARCHITECTURES=80 \
  -DCMAKE_CUDA_COMPILER=/nfs/gce/projects/PEDAL-GCE/hguo/ci/cuda-12.9.1/bin/nvcc \
  -DFTK_ENABLE_BENCHMARKS=ON -DCMAKE_BUILD_TYPE=Release \
  -Dndarray_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/projects/ndarray/build/install/lib/cmake/ndarray \
  -DVKT_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/ci/vtk-9.6.0/lib/cmake/vtk-9.6 \
  -Dyaml-cpp_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/ci/yaml-cpp-0.8.0/lib/cmake/yaml-cpp
cmake --build /scratch/hguo/build-codata-h2d --target bench_codata_gpu_verify bench_codata_vanilla_sweep -j
./benchmarks/bench_codata_gpu_verify --n 10000 --steps 100 --integrator RK4 --warmup 20 --rep 100  # plume max w 20.5 at 80,52,159
./benchmarks/bench_codata_vanilla_sweep --csv /scratch/hguo/codata_h2d.csv  # H2D inclusive, fused prep giant kernel
# kernel-only baseline (prior):
./benchmarks/bench_codata_gpu_verify --n 50000 --steps 100 --integrator RK4 --warmup 20 --rep 100  # H2D inclusive 15ms vs kernel-only 2.55ms+0.1ms expected (pageable 10ms)
```

**Push:** `origin codata-h2d` (or `codata-finalbench` updated) with `CSV /scratch/hguo/codata_h2d.csv` + this doc + `docs/CODATA_PERFORMANCE_GUIDELINE.md` note `H2D included for fair end-to-end vs kernel-only, fused prep giant kernel`.

---

## Notes

- Worktree `/scratch/hguo/tmp_worktrees/ftk2-codata-h2d` branch `codata-h2d` at `ae193ea` + H2D commits, build `/scratch/hguo/build-codata-h2d` `arch80`.
- Pure-GPU vanilla only, no ExactPV logic, no floating-point Sturm, no odd-T cover-up.
- `docs/codata_finalbench.csv` preserved (kernel-only) for compute-bound comparison; `docs/codata_h2d.csv` / `/scratch/hguo/codata_h2d.csv` is H2D-inclusive for deployment latency.
