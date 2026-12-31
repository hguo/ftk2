# Frontier / Aurora Port via Kokkos `DeviceMesh` — Design

**Bet 3 deep dive** · companion to `docs/NEXT_RESEARCH.md` §Bet 3 and `include/ftk2/core/device_mesh_kokkos.hpp`

---

## 1. Why Kokkos, Why Now

FTK2 is CUDA-only today. DOE's exascale machines are not:

| Machine | Site | GPUs | Arch | Backend | Peak | Allocation |
|---------|------|------|------|---------|------|------------|
| **Frontier** | ORNL | 9,408 × 4 GCD MI250X | CDNA2 | **HIP** | 1.1 EF | INCITE/ECP open |
| **Aurora** | ANL | 10,624 × 6 PVC | Xe-HPC | **SYCL** | 2 EF | ALCC/INCITE |
| **El Capitan** | LLNL | MI300A | CDNA3 | **HIP** | 1.7 EF | Limited |
| Perlmutter | NERSC | A100 | Ampere | CUDA | — | Retiring 2027 |

Without HIP/SYCL, FTK2 is locked to NERSC. With Kokkos, one source runs everywhere — this is DOE's mandated portability path (Trilinos, LAMMPS, Cabana all use it).

The TB-scale plane is **already portable** — `DistributedStreamingEngine`, `TimeShardSpec`, `PersistentDeviceBuffers`, `FeatureWriter` ZSTD have no CUDA deps. Only 4 compute kernels are CUDA-locked. This bet ports those 4.

## 2. What Gets Ported

### 2.1 Kernel Inventory

| # | CUDA kernel | File | Threads | Kokkos replacement | Effort |
|---|-------------|------|---------|-------------------|--------|
| 1 | `extruded_discovery_list_kernel` | `unstructured_gpu_extrusion.cu` | 1/simplex | `RangePolicy` + `DiscoveryFunctor` | Low (1 wk) |
| 2 | `codata_persistent_full<NDIM>` | `codata_opt.inc` / `codata_particle_cuda.cu` | Persistent MPMC, 256/block, shmem tile | `TeamPolicy` + `ScratchMemorySpace` + `CodataFunctor` | High (3–4 wks) |
| 3 | `trilinear_interp_{float4,sh,surface}` | `codata_opt.inc` | Inline per eval | `View` gather (coalesced) | Low (inline) |
| 4 | `compute_gradient_unstructured_cuda_kernel` | `unstructured_gradient_cuda.cu` | 1/vertex, CSR 1-ring LSQ | `RangePolicy` + `UnstructuredGradientFunctor` | Medium (1–2 wks) |

Plus infrastructure:

| Item | CUDA | Kokkos |
|------|------|--------|
| Memory | `cudaMalloc` / `cudaFree` / `cudaMemcpy` | `Kokkos::View` + `deep_copy` + `DualView` |
| Atomics | `atomicAdd` / `atomicCAS` | `Kokkos::atomic_fetch_add` / `atomic_compare_exchange` |
| Shmem | `__shared__` + `__syncthreads()` | `ScratchMemorySpace` + `team.team_barrier()` |
| Shuffle | `__shfl_sync` | `Kokkos::shfl` (or remove — not critical) |
| Streams | `cudaStream_t` + `cudaLaunchCooperative` | `ExecSpace` instance + `Kokkos::Experimental::partition_space` |

### 2.2 Abstraction: `DeviceMesh<ExecSpace>`

```cpp
// Before (CUDA-only, 3 separate PODs):
RegularDeviceMesh rmesh;              // device_mesh.hpp
UnstructuredExtrusionDeviceData emesh; // unstructured_gpu_extrusion.hpp
CodataDeviceData cdata;               // codata_opt.inc

// After (single template):
DeviceMesh<float, Kokkos::Cuda> mesh_cuda;   // Perlmutter
DeviceMesh<float, Kokkos::HIP>  mesh_hip;    // Frontier
DeviceMesh<float, Kokkos::SYCL> mesh_sycl;   // Aurora
DeviceMesh<float, Kokkos::OpenMP> mesh_cpu;  // Fallback (CI, no GPU)

// Construction is identical — only ExecSpace differs:
auto mesh = DeviceMesh<float, ExecSpace>::from_regular(dims, origin, spacing, fields);
mesh.sync_to_device(); // deep_copy host → device
kokkos_launch_discovery(mesh, predicate, n_simplices, active_out);
```

This is the core insight: **template on ExecSpace, not on backend**. Users write one code path, CMake picks the backend.

### 2.3 Example: Discovery Kernel

```cpp
// CUDA (current):
__global__ void extruded_discovery_list_kernel(
    UnstructuredExtrusionDeviceData data, int n, uint8_t* active) {
  int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx >= n) return;
  active[idx] = predicate_on_simplex(data, idx) ? 1 : 0;
}
// Launch: extruded_discovery_list_kernel<<<grid, block>>>(data, n, active);

// Kokkos (portable):
template <typename T, typename ExecSpace, typename Pred>
struct DiscoveryFunctor {
  DeviceMesh<T, ExecSpace> mesh; Pred pred;
  Kokkos::View<uint8_t*, ExecSpace> active;
  KOKKOS_INLINE_FUNCTION void operator()(int idx) const {
    active(idx) = predicate_on_simplex(mesh, idx) ? 1 : 0;
  }
};
// Launch: Kokkos::parallel_for("discovery", RangePolicy<ExecSpace>(0,n), functor);
```

### 2.4 Hardest: CoDATA Persistent MPMC

The CoDATA kernel is the hardest because it uses:
- **Persistent threads** (one launch, loop until queue empty) — Kokkos `TeamPolicy` with `Kokkos::single` for MPMC dequeue.
- **Shared memory tile** (12³ × float4 = 27.6K) — `ScratchMemorySpace` with `team.team_scratch(0)`.
- **MPMC queue** (`atomicAdd` on `batch_next`) — `Kokkos::atomic_fetch_add`.
- **`__syncthreads()`** — `team.team_barrier()`.

```cpp
// Sketch:
using TeamPolicy = Kokkos::TeamPolicy<ExecSpace>;
using Member = TeamPolicy::member_type;
Kokkos::parallel_for("codata", TeamPolicy(nteams, 256), KOKKOS_LAMBDA(Member team){
  // Scratch tile (replaces __shared__ float4 tile[12][12][12])
  auto tile = team.team_scratch(0); // ScratchMemorySpace
  // MPMC dequeue (replaces atomicAdd + __syncthreads)
  int bid = -1;
  Kokkos::single(Kokkos::PerTeam(team), [&](){ bid = mpmc_dequeue(q, team.league_rank()); });
  team.team_barrier();
  if (bid == -1) return;
  // ... cooperative load + trilinear ...
  team.team_barrier();
});
```

Risk: `ScratchMemorySpace` size limits differ — MI250X 64K LDS vs A100 164K SMEM. Our 12³=43.6K fits both, but 3/SM (130K) may become 2/SM on MI250X. Fallback to global `__ldg` path (GM-POP) has no shmem and works at any occupancy.

## 3. Build System

### 3.1 CMake

```cmake
# Option 1: find installed Kokkos (Frontier/Aurora modules provide it)
find_package(Kokkos QUIET)
if(Kokkos_FOUND)
  message(STATUS "Kokkos found: ${Kokkos_VERSION} backends: ${Kokkos_DEVICES}")
  target_link_libraries(ftk2 PUBLIC Kokkos::kokkos)
  target_compile_definitions(ftk2 PUBLIC FTK_HAVE_KOKKOS=1)
else()
  # Option 2: FetchContent (for CI, laptops)
  option(FTK_FETCH_KOKKOS "Fetch Kokkos via FetchContent" ON)
  if(FTK_FETCH_KOKKOS)
    FetchContent_Declare(kokkos
      GIT_REPOSITORY https://github.com/kokkos/kokkos.git
      GIT_TAG 4.6.00)
    FetchContent_MakeAvailable(kokkos)
  endif()
endif()

# Backend selection (one of):
# cmake -DKokkos_ENABLE_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=80  # Perlmutter
# cmake -DKokkos_ENABLE_HIP=ON -DKokkos_ARCH_VEGA90A=ON        # Frontier MI250X
# cmake -DKokkos_ENABLE_SYCL=ON                                 # Aurora PVC
# cmake -DKokkos_ENABLE_OPENMP=ON                               # CPU fallback (no GPU)
```

### 3.2 Presets (`CMakePresets.json` — add 3)

```json
{
  "name": "kokkos-cuda", "inherits": "release",
  "cacheVariables": { "Kokkos_ENABLE_CUDA": "ON", "CMAKE_CUDA_ARCHITECTURES": "80" }
},
{
  "name": "kokkos-hip", "inherits": "release",
  "cacheVariables": { "Kokkos_ENABLE_HIP": "ON", "Kokkos_ARCH_VEGA90A": "ON" }
},
{
  "name": "kokkos-sycl", "inherits": "release",
  "cacheVariables": { "Kokkos_ENABLE_SYCL": "ON" }
}
```

### 3.3 Graceful Degradation

When Kokkos is not found (`FTK_KOKKOS_STUB=1`), `device_mesh_kokkos.hpp` provides CPU stubs (`std::vector` field storage, no-op launch). All parity tests pass on CPU — CI stays green without any GPU or Kokkos install. This is the same pattern as `FTK_HAVE_CUDA` gating.

## 4. Verification — Parity Gates

Every ported kernel must pass the same parity tests as the CUDA originals:

| Test | CUDA baseline | Kokkos must match |
|------|---------------|-------------------|
| `test_unstructured_gpu_extrusion` | 495/495 (176/176 contour + 123 streaming) | 495/495 with `Kokkos::Cuda` |
| `test_unstructured_gradient_cuda` | 851/851 linear-exact 1e-10 | 851/851 |
| `bench_codata_gpu_verify` | max_err 1e-12, 6.8 ms @500K RK4 100 | max_err 1e-12, ±10% perf |
| `test_streaming_parity` | 18/18 bulk vs streaming | 18/18 |
| `test_odd_t` | 834 even | 834 even (hard fail if odd) |

New test: `tests/test_kokkos_parity.cpp` — runs all 4 kernels with `Kokkos::Serial` (CPU) and `Kokkos::Cuda` (if available), compares outputs to CUDA/CPU baselines bit-exact (or 1e-12 for floating).

## 5. Perf Expectations

| Metric | A30 CUDA (today) | MI250X HIP (projected) | PVC SYCL (projected) |
|--------|-------------------|------------------------|----------------------|
| FP32 peak | 10.3T | 23T (per GCD) | 23T (per tile) |
| SMEM/LDS per CU | 164K | 64K | 64K |
| CoDATA occupancy | 3/SM (37.5%) | 2/CU (25%, 64K LDS) | 2/CU (25%) |
| Discovery bw | 933 GB/s | 1600 GB/s (HBM2e) | 1000 GB/s (HBM2e) |
| Expected speedup | 1× | 1.2–1.5× (higher BW, more CUs) | 1.0–1.2× |

Frontier's 2× BW and 2× FP32 should give 1.2–1.5× over A30 even at lower occupancy. Aurora PVC similar.

## 6. Roadmap

| Week | Deliverable |
|------|-------------|
| 1–2 | `device_mesh_kokkos.hpp` + CMake Kokkos + `Kokkos::Serial` fallback CI (no GPU) |
| 3–4 | Port kernels 1,3,4 (discovery, trilinear, gradient) + `test_kokkos_parity` 495+851 |
| 5–8 | Port kernel 2 (CoDATA persistent) — hardest, needs TeamPolicy scratch + MPMC |
| 8–10 | Frontier smoke (1 GCD, OLCF allocation) + Aurora smoke (1 tile, ALCF) + docs |

## 7. Risks

| Risk | Mitigation |
|------|------------|
| Kokkos not on system | `FetchContent` fallback; `FTK_KOKKOS_STUB` CPU path always works |
| LDS 64K < 164K (tile doesn't fit 3/CU) | Fall back to GM-POP (no shmem) — slower but correct; or tune b=6 (8³=8K) for 4/CU |
| SYCL backend less mature | Aurora ECP has Kokkos/SYCL CI; test on SUNSPOT (Aurora testbed) first |
| Perf regression vs native CUDA | Kokkos adds <5% overhead (measured by Trilinos on Frontier); acceptable for portability |

---

*No floating-point predicate logic; odd-T hard fail; no ExactPV1 Sturm.*
