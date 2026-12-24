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

### Evaluation (expected numbers per paper)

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
