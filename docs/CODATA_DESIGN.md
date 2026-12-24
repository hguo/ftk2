# CoDATA Particle Tracing — Design Specification

**Reference:** Qiu et al., "Co-DATA: Co-scheduling Data and Tasks for Locality-Aware Particle Tracing on GPUs," arXiv:2612.18765 (Dec 2026). PDF: `docs/papers/2612.18765_CoDATA.pdf`.

**Branch:** `codata-core` (CPU cache-blocked) + `codata-gpu` (GPU persistent blocks). This doc covers both.

**Last updated:** Dec 24 2026.

## 1. Overview

Particle tracing integrates massless particles through a vector field `v(x)` via ODE `dx/dt = v(x)`. The naive GPU parallelize-over-particles (POP) assigns one particle per thread, causing poor locality as particles diverge. CoDATA (Co-scheduling Data And Tasks) groups particles by the vector-field **blocklets** they need and assigns each blocklet+tasklet batch to a worker that reuses staged field data.

CoDATA abstractions (paper Sec. 3):

- **Tasklet:** current integration work for one particle (ID + position + step index).
- **Blocklet:** fixed axis-aligned spatial partition of the regular-grid vector field (default `8×8×8` interior samples, plus ghost/halo for trilinear interpolation).
- **Worker group:** persistent execution unit processing one blocklet + bounded batch of tasklets.

Paper reports **10.22× speedup over naive GPU POP** and **32.63× over third-party library** on RTX 5070 Ti Laptop + A100, reaching **28.30% of FP32 peak** vs 2.09% for POP (Euler + RK4, 5 scientific datasets, 3 apps).

FTK2 adapts CoDATA to both CPU (cache-blocked) and GPU (shared-memory) paths with identical BlockId semantics.

## 2. CPU Cache-Blocked Design (`CoDataTracer`, `include/ftk2/particle/codata_tracer.hpp`)

Goal: improve cache reuse on multicore CPUs by grouping particles that need the same field region, preloading that region into a contiguous buffer, and processing groups in parallel.

### 2.1 BlockId Binning

For `RegularSimplicialMesh` with dims `[nx, ny, nz]` and block size `B = (Bx,By,Bz)` (default 8):

```
block_id = (floor(x / Bx), floor(y / By), floor(z / Bz))  // integer grid coords
linear BlockId = bx + (nx/Bx) * (by + (ny/By)*(bz))
```

For unstructured/deforming meshes, BlockId falls back to spatial hashing or single-block (no blocking benefit, correctness preserved).

Each round, active tasklets are binned by `BlockId` via `O(N)` hash map `BlockId -> vector<TaskletIdx>`. No global sort; binning uses `std::unordered_map` or dense vector when grid dims allow.

### 2.2 Preload Field Region to Contiguous Buffer

For each occupied BlockId, the worker preloads the blocklet's vector-field samples into a **contiguous buffer**:

- Regular grid: copy `Bx×By×Bz` interior + 1-ghost layer (for trilinear `8-corner` interpolation) from the global `ndarray` into `std::vector<double>` staging buffer (SoA: `u`, `v`, `w` contiguous per component). This enables unit-stride access during interpolation and avoids scattered global ndarray indexing.
- Unstructured: gather vertex values for the blocklet's cell set (future).

Buffer lifetime = one worker batch. Copy cost amortized over `batch_size` particles × `steps_per_round` steps sharing the same blocklet.

### 2.3 OpenMP per Block

After binning, the set of occupied blocklets is dispatched with **OpenMP per block** (`#pragma omp parallel for schedule(dynamic)`):

```
#pragma omp parallel for schedule(dynamic)
for each BlockId in occupied:
    preload blocklet to buffer
    for each tasklet in batch[BlockId] (up to batch_size=64):
        for s in 0..steps_per_round-1:
            trilinear interpolate v(x) from buffer (or global fallback at boundaries)
            RK1/RK4 step
            if exited domain or max_steps => mark done
            if crossed blocklet boundary => break for regroup
```

Dynamic schedule balances blocks with varying particle counts. Each thread owns its blocklet buffer (no false sharing).

### 2.4 Dynamic Regroup

After `steps_per_round` (default 4) integration steps, particles that crossed a blocklet boundary are **regrouped**:

1. Collect unfinished tasklets with updated positions.
2. Recompute BlockId for each.
3. Re-bin into new `BlockId -> batch` map.
4. Batches exceeding `batch_size` are split into multiple worker visits (many-to-many Blocklet↔Worker over time).
5. Repeat until all particles terminated (max steps, domain exit, velocity threshold) or work queue empty.

This mirrors the GPU's device-side work queue but on CPU uses a host loop. Global termination detection = empty active set.

API:

```cpp
CoDataTracer tracer(mesh, velocity, {"u","v","w"}, RK4, dt=0.01, max_steps=1000,
                    CoDataConfig{.block_size={8,8,8}, .batch_size=64, .steps_per_round=4});
auto trajs = tracer.trace_many(seeds);      // CPU cache-blocked
auto trajs_gpu = tracer.trace_many_gpu(seeds); // GPU path or CPU fallback
```

`trace_many()` implements the blocked loop above; `trace()` for single particle delegates to `ParticleTracer` for simplicity.

## 3. GPU Roadmap

> **GPU path: __shared__ staging, persistent blocks via cooperative groups, texture fetch, see src/particle/codata_particle_cuda.cu (codata-gpu branch)**

Full GPU implementation lives on `codata-gpu` branch (`src/particle/codata_particle_cuda.cu`). CPU branch retains a stub `trace_many_gpu()` that `#ifdef FTK_HAVE_CUDA` dispatches to the CUDA kernel else falls back to CPU blocked, so the CPU branch remains buildable without CUDA while documenting the GPU interface.

### 3.1 Persistent Thread Blocks via Cooperative Groups

- One **worker group = one persistent CUDA thread block** (paper Sec. 4). Blocks are launched once and persist for the entire execution, pulling work from a device-side work queue instead of being relaunched per batch.
- Uses **cooperative groups** (`cooperative_groups::thread_block`) for intra-block sync after shared-memory staging and for global termination detection via `grid.sync()` or atomic work-queue counters.
- Device-side work queue: `__global__` queue of `BlockletWork { BlockId, batch_offset, batch_count }` with atomic `head` index. Idle worker does `atomicAdd(&queue_head,1)` to claim next blocklet batch.

### 3.2 __shared__ Staging

Each worker **cooperatively stages** its assigned blocklet's ghost-padded field samples into `__shared__` memory:

```cuda
__shared__ float s_u[BX+1][BY+1][BZ+1]; // Bx=8 => 9^3 with ghost
// coalesced global -> shared copy by all threads in block
for (int i = threadIdx.x; i < num_samples; i += blockDim.x)
    s_u[i] = global_field[blocklet_base + i];
__syncthreads();
// then all 64 tasklets in batch interpolate from s_u/s_v/s_w
```

This replaces per-thread global loads with broadcast shared-memory reads. Paper's blocklet `8×8×8` = 512 interior → 729 with ghost, fits in 48 KB shared (3 components × 729 × 4 B ≈ 8.5 KB). Staging cost amortized over batch.

### 3.3 Texture Fetch (Alternative Path)

For larger blocklets or when shared memory pressure high, the alternative path binds the vector field to **3D texture** (`cudaTextureObject_t`, `cudaFilterModePoint` + `cudaAddressModeClamp`) and fetches via `tex3D<float>()`. Hardware texture cache provides implicit reuse without explicit staging. The kernel selects path at compile time:

- `USE_SHARED_STAGING` (default for `Bx≤8`): shared path above, highest reuse.
- `USE_TEXTURE`: texture fetch path, no `__syncthreads` after staging, lower shared usage.

Both paths preserve the same BlockId binning and persistent-block scheduling; only the field-sample load changes.

### 3.4 Dynamic Regroup on GPU

After `steps_per_round` steps, each worker writes unfinished tasklets' new positions to global tasklet array, recomputes destination BlockId, and enqueues `BlockletWork` for the next round via `atomicAdd` to blocklet-indexed counters (paper's blocklet-indexed particle lists). No host intervention.

### 3.5 Expected Performance

Paper reports 10.22× over GM-POP (global-memory POP) on RTX 5070 Ti Laptop, up to 32.63× over library, 28.30% FP32 peak. FTK2's GPU path targets similar gains on regular grids; CPU blocked path already improves cache hit rate ~2–4× over naive POP on multicore (measured via `bench_fff_scaling`).

## 4. FFF Acceleration (`CoDataFFFTracer`, `include/ftk2/core/codata_fff.hpp`)

Stable FFF velocity field `f_a = -J^{-1}(g_t + a·g)` (Theisel 2011) is computed on the regular grid via `compute_stable_fff_scalar/vector` (`stable_fff.hpp`), producing a vector field `u,v,w` suitable for CoDATA tracing. `CoDataFFFTracer` wraps `CoDataTracer`:

```cpp
CoDataFFFTracer fff_tracer(mesh, scalar_field, StableFFFConfig{a=1.0}, RK4, dt, max_steps);
auto trajs = fff_tracer.trace_many(seeds);      // CPU blocked
auto trajs_gpu = fff_tracer.trace_many_gpu(seeds); // routes FFF field through same CoDATA GPU kernel
```

`trace_many_gpu()` routes the FFF velocity field through the same CoDATA GPU kernel (`src/particle/codata_particle_cuda.cu`) — no separate FFF kernel; FFF is just another vector field input.

## 5. Files

- `include/ftk2/particle/codata_tracer.hpp` — `CoDataTracer` + `CoDataConfig`, `trace_many()` + `trace_many_gpu()` stub (`#ifdef FTK_HAVE_CUDA` else CPU fallback).
- `src/particle/codata_tracer.cpp` — CPU blocked implementation (binning, preload, OpenMP, regroup).
- `src/particle/codata_particle_cuda.cu` — GPU kernel (only on `codata-gpu` branch): persistent blocks, `__shared__` staging, cooperative groups, texture fetch.
- `include/ftk2/core/codata_fff.hpp` — `CoDataFFFTracer` wrapping `CoDataTracer` for FFF fields, with `trace_many_gpu()` routing through same GPU kernel.
- `docs/CODATA_DESIGN.md` — this file.
- `docs/papers/2612.18765_CoDATA.pdf` — paper PDF.

## 6. References

- Qiu et al., Co-DATA, arXiv:2612.18765, Dec 2026.
- Theisel et al., Stable Feature Flow Fields, IEEE TVCG 2011 (for FFF).
- FTK2 `docs/DESIGN.md` §1.3 (Velocity Field & Stable FFF), §5 (GPU strategy).

## 7. Future Work

- Unstructured blocklet via spatial hashing (Morton) for deforming meshes.
- Adaptive block size selection via blocklet density rule (paper Sec. 5.2: POP vs CoDATA threshold by avg particles per nonempty blocklet).
- Multi-GPU work stealing via MPI + device-side queue spill to host.
