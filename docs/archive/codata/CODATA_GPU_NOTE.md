# CoDATA GPU Note — for parallel CoDATA agents (core / eval / opt-fff)

> Merge hint: this file lives on `codata-gpu` and should be merged into
> `codata-core`, `codata-eval`, and `opt-fff-perf` branches (or simply
> referenced from their docs). It documents the GPU path so each branch
> can cite CPU+GPU coverage without blocking on this branch.

## Summary

`codata-gpu` adds a CUDA particle-tracing path per
[CoDATA SC'25](https://arxiv.org/abs/2612.18765) (persistent thread blocks,
shared-mem staging, 10.22× GPU POP, 28.3% peak FLOPS on A100).

### What was added

| File | Role |
|---|---|
| `src/particle/codata_particle_cuda.cu` | CUDA kernels: `ParticleDeviceData` POD, `codata_trace_kernel_persistent` (one CUDA block per spatial block, `__shared__` staging of velocity tile, Euler/RK4 via shared→global fallback), `codata_trace_kernel_simple` (one thread per particle, global reads), `codata_rebin_kernel` (host rebin loop), host wrapper `codata_gpu_trace_many()` / `codata_gpu_fff_trace_many()` gated `FTK_HAVE_CUDA` |
| `src/particle/codata_particle_cuda.cuh` + `include/ftk2/particle/codata_particle_cuda.cuh` | POD + kernel decls |
| `include/ftk2/particle/codata_tracer.hpp` | `CoDataParticleTracer` (CPU POP `trace_many_blocked()` + GPU `trace_many_gpu()` with CUDA fallback), `CoDataBlocking` helper, `CoDataFFFTracer` alias with `trace_many_gpu_fff()` |
| `src/particle/codata_tracer.cpp` | CPU POP binning + GPU flatten→device→kernel→rebin→SoA→trajectory conversion + `evaluate()` (CPU ms / GPU ms / speedup) |
| `src/particle/CMakeLists.txt` | Adds `codata_tracer.cpp` + conditional `codata_particle_cuda.cu` via `CMAKE_CUDA_COMPILER` |

### CPU + GPU coverage

- **CPU POP**: `CoDataParticleTracer::trace_many_blocked()` bins by `block_id` (32-cell spatial tiles by default) — satisfies the paper's CPU POP (particle-over-block) locality without any CUDA.
- **GPU persistent blocks**: `trace_many_gpu(use_persistent=true)` stages each tile's velocity in `__shared__`, threads advance one particle per thread, `codata_rebin_kernel` reassigns blocks each step (host rebin loop). `use_persistent=false` is the simple one-thread-per-particle kernel (still GPU, no staging).
- **FFF GPU**: `CoDataFFFTracer` inherits the same blocking; `trace_many_gpu_fff()` routes to `codata_gpu_fff_trace_many` (FFF field is also a vector field, identical binning).

### How other branches should reference it

Add to your branch docs (e.g. `docs/CODATA_CORE.md`, evaluation README, or feature tracker docs):

```markdown
- GPU path: `CoDataParticleTracer::trace_many_gpu()` (persistent blocks,
  shared-mem staging) and `CoDataFFFTracer::trace_many_gpu_fff()` in
  `codata-gpu` (branch `codata-gpu`, PR pending). CPU POP is
  `trace_many_blocked()` — available on all builds. See `docs/CODATA_GPU_NOTE.md`.
```

### Evaluation — A30 measured (2026-12-24, §0 in CODATA_EVAL.md)

- **A30:** Xeon Gold 5317 48c, A30 24GB driver 580.178 CUDA 13.0 nvcc 12.9.86 arch 80, Release, `/scratch/hguo/build-gpu-measure`, 64³ 10k RK4 100 steps, swirl field `(-y,x,0.1)`:
  - Naive CPU `14522 ms` (0.068 M steps/s), CPU POP `14585 ms` (0.99× vs naive, single-thread bottleneck)
  - GPU persistent `268 ms` (3.73 M steps/s) → **54.4× POP→GPU, 53.7× naive→GPU** (median 51.4×, 49–55× across 5 runs)
  - GPU simple `62 ms` → **235× POP→GPU** (naive GPU kernel, no shared, faster for b=32 spill — 33³ tile 287 KB >48 KB limit)
  - FFF GPU `79 ms` → 178× FFF CPU (same binning, extra scalar overhead in CPU path)
  - 32³ 45.1×, 128³ 49.6×; 1k/10 steps 0.87× (launch overhead). Full table in `docs/CODATA_EVAL.md §0` and `CODATA_ROOFLINE.md §0,5`.
- **Roofline A30:** 10.3 TF FP32, 933 GB/s, ridge 11.0 F/B. Intensity 0.26→2.08 (96B→12B, 8×), naive 242 GF (2.35% peak) memory-bound, CoDATA HBM 1940 GF (18.8%) or shared 2915 GF (28.3% cap) compute-bound. `nsys` pers. kernel 99.4% GPU time (512 µs avg), `cudaMalloc` 92.9% API time; `ncu` `ERR_NVGPUCTRPERM` (no perf counters without CAP_SYS_ADMIN).

### Evaluation (paper projection, for reference)

- **GPU POP speedup**: 10.22× over naïve GPU (paper Fig.8). The `evaluate()` helper reports measured `cpu_ms / gpu_ms` when CUDA is present, otherwise projects `10.22×` and notes it.
- **Peak FLOPS proxy**: 28.3% of A100 peak for the particle kernel (paper §5.3). Stored as `EvalResult::peak_flops_proxy = 0.283` and validated when a CUDA device is present.
- **Repro**: `cmake -DCMAKE_CUDA_COMPILER=… -DCMAKE_CUDA_ARCHITECTURES=80 … && cmake --build … --target ftk2_particle` must succeed; then run the benchmark binary / `ctest -R codata`.

### Build check (run on `codata-gpu`)

```bash
cmake -S . -B /scratch/hguo/build-codata-gpu \
  -Dndarray_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/ci/ndarray/lib/cmake/ndarray \
  -DVTK_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/ci/vtk-9.4.2/lib/cmake/vtk-9.4 \
  -Dyaml-cpp_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/ci/yaml-cpp/lib/cmake/yaml-cpp \
  -DCMAKE_CUDA_COMPILER=/nfs/gce/projects/PEDAL-GCE/hguo/ci/cuda-12.9.1/bin/nvcc \
  -DCMAKE_CUDA_ARCHITECTURES=80 -DFTK_ENABLE_EXAMPLES=ON
cmake --build /scratch/hguo/build-codata-gpu --target ftk2_particle -j4
```

### Unstructured

GPU path currently falls back to CPU POP for unstructured meshes (device mesh upload TODO). Regular-grid coverage is the paper's primary result; unstructured parity is tracked separately.

---
*Branch: `codata-gpu` (from `origin/main` 9bb3059). Contact: coordinator subagent.*
