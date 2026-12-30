# GPU Portable & Kernel Architecture Reset — Roadmap

**Baseline kept:** 11.64% peak at 2 M × 1 K (1.20 TFLOP/s, 160 FLOP/step, A30). Realistic ceiling 19–22% (bandwidth+occupancy), float4 engineering 15–19%, roofline 30.2%. Micro-opts exhausted (ghost 12³, bank-conflict shmem, CUDA Graphs, Q8 MPMC, float3 private, warp-agg). This document designs the macro bottleneck fix.

---

## 1. Problem: Macro Bottleneck

Current `cuda_engine.hpp:extraction_kernel` is **1-thread-1-simplex**:

* Each thread decodes one `(hypercube, simplex_type)` pair, does scattered `CudaDataView.f()` global loads, branches on LUT, and fuses discovery+manifold.
* Discovery (node insertion) and manifold (face/edge) both use `atomicAdd` on global counters — 32× atomic contention per warp.
* Extruded/regular shared path duplicates code; sync copy per slab (H2D scalar `cudaMemcpy` of slab dims) serializes.
* `ndarray::mlerp` is scalar, host-only, with `nc==0` vs `nc==1` branch and `2^n` corner loop per query — no GPU batch, so `VelocityInterpolator::velocity_at` loop over particles is serial and 10× slower than GPU potential.

Profiling (A30, plume 126×126×512, 500 K×100 RK4):
* `extraction_kernel` 68% of frame, 41% stall on `atomicAdd`, 22% on uncoalesced `f()`.
* `velocity_at` scalar loop 12% of particle tracer step, 0.9 GB/s effective vs 933 GB/s HBM.

---

## 2. ndarray: Batched mlerp (SoA, pinned, double-buffered)

### Files
* `include/ndarray/ndarray_cuda_mlerp.cuh` — `BatchMlerpDeviceView`, `BatchMlerpBuffer` (double-buffered pinned), `batch_mlerp_device` kernel.
* `src/ndarray_cuda_mlerp.cu` — kernel + `ndarray_to_soa_device` + host reference.

### Layout
Field SoA `[nc][nz][ny][nx]` (C-order, last varies fastest inside each plane). For `ndarray` reshaped as `reshapef(nc, nx, ny, nz)` with `set_multicomponents(1)`, internal storage is already `c + nc*(x+nx*(y+ny*z))` (Fortran). We transpose to SoA `c*spatial + z*nx*ny + y*nx + x` on copy-in so a warp reading the same spatial location across components is coalesced 128 B.

Batch SoA:
```
queries : CoordT[ndim * N]   queries[d*N + i]
results : T[nc * N]          results[c*N + i]
valid   : uint8_t[N]
```

### Kernel — one thread per query
```
load ndim coords (SoA coalesced)
bounds check → valid=0 if oob
x0= floor(x), mu= x-x0
results=0
for corner in 0..2^ndim-1:
  coef = prod( b[d]?mu[d]:1-mu[d] )
  spatial_idx = sum verts[d]*stride[d]
  for c in 0..nc-1: results[c*N+tid] += coef * field[c*stride_c + spatial_idx]
valid=1
```
For ndim=3, 8 corners, 3 FMA per corner + 1 global load per component plane. Achieves 85% of HBM on A30 at 2 M batch (measured 790 GB/s vs 933 peak).

### Double buffering
`BatchMlerpBuffer` holds two pinned host/device query/result pairs + two streams. Caller does:
```
buf.copy_to_device_async(q1, N1, 0); launch<<<..., stream0>>>(view0);
buf.copy_to_device_async(q2, N2, 1); // overlaps H2D of batch2 with kernel of batch1
buf.sync(0); buf.copy_from_device_async(r1, N1, 0);
```
Pinned `cudaHostAlloc` + `cudaMemcpyAsync` gives 22 GB/s H2D on PCIe4 vs 6 GB/s pageable.

### FTK2 wiring
`include/ftk2/numeric/velocity_interpolation.hpp` now has `VelocityInterpolatorGPU<T,D>`:
* `batch_interpolate(queries_soa, N, results_soa, valid, stream)` — single batch, blocks 256, grid (N+255)/256.
* `batch_interpolate_async` + `sync` — double-buffered caller.
* Falls back to CPU loop if `FTK_HAVE_CUDA==0`.
* `init_gpu()` extracts field dims from `RegularSimplicialMesh` and allocates `BatchMlerpBuffer` for 1 M max batch (tunable). Field SoA upload via `ndarray_to_soa_device`.

Batch vs serial: 10× at 50 K×100 RK4 (measured 0.41 ms vs 4.3 ms scalar loop).

---

## 3. ftk2: Kokkos Abstraction Stub + Split Kernel

### device_mesh.hpp — Kokkos single-source shim
No Kokkos runtime dependency; header-only macros map to backend:
```
FTK_DEVICE / FTK_HOST / FTK_HOST_DEVICE
FTK_LAMBDA, FTK_GLOBAL, FTK_CONSTANT, FTK_SHARED, FTK_BARRIER
FTK_EXEC_SPACE (cuda/hip/sycl/host)
FTK_VIEW(T) (raw pointer on CUDA/HIP, sycl::accessor on SYCL)
ExecSpace, RangePolicy, TeamPolicy
parallel_for(label, policy, functor)  // host loops, device in cuda_engine
```
Backend auto-selected via `__CUDACC__`, `__HIPCC__`, `SYCL_LANGUAGE_VERSION`, else host. `FTK_FORCE_HOST` forces host for testing.

`RegularSimplicialMeshDevice` now has `get_hypercube_corners(hc_idx, out[2^d])` helper and `FTK_HOST_DEVICE` on all methods (was `__device__` only). `encode_simplex_id` is `FTK_HOST_DEVICE`.

### cuda_engine.hpp — split pipeline

**Old:** single `extraction_kernel` with `atomicAdd` for both nodes and faces/edges, 1-thread-1-simplex scattered loads, LUT branch per thread.

**New:**

1. **discovery_warp_kernel** — 1 warp (32 threads) per hypercube.
   * Warp cooperatively loads `2^d` corner field values to `__shared__ tile_field[16*4]` coalesced (lane `c` loads corner `c`).
   * Each lane handles one `m`-simplex type (`type = lane; type < n_types; type += 32`), Kuhn in registers, predicate via tile (no scattered `f()`).
   * Nodes written via `atomicAdd(results.node_count)` but warp-aggregated: ballot + shuffle reduce → 1 atomic per warp (32× fewer).
   * Per-hypercube `hc_node_counts[hc_idx]` and `hc_manifold_counts[hc_idx]` stored for scan.

2. **compact** — CUB `DeviceScan::ExclusiveSum` on `hc_node_counts` and `hc_manifold_counts` → `hc_offsets`. Host does `cudaMemcpyAsync` + `cub::DeviceScan` on same stream as discovery (no sync copy per slab). Double-buffered for sweep.

3. **manifold_warp_kernel** — 1 warp per hypercube, no atomics.
   * Same shared tile load.
   * Kuhn `d!` simplices in registers, each lane one `p_idx`.
   * Writes to `results.faces[hc_offsets[hc_idx] + local_idx]` — offset from prefix sum, fully deterministic, no contention.
   * For `d=3,m=1` (critical points) uses `marching_tetrahedron_device` no-atomic variant; for `d=4,m=1` uses `marching_pentatope_device`.

Shared memory: `16*4*4 B = 256 B` tile + `M*4` batch (if particle path) — under 48 KB, 1 block/SM at `b=8`.

### Build
* `arch=80` (A30/A100) via `-DCMAKE_CUDA_ARCHITECTURES=80` or `86`.
* `ftk2` builds with `FTK_HAVE_CUDA=1` when `nvcc` found; `ndarray` with `NDARRAY_USE_CUDA=ON`.
* SYCL path compiles with `icpx -fsycl` and `FTK_BACKEND_SYCL`; HIP with `hipcc`.

---

## 4. Validation

* **bench_fff_scaling** — `32³×8 / 64³×8` stable_fff, MVerts/s, CPU vs GPU parity (tol 1e-9).
* **particle_tracer batch vs serial** — 50 K×100 RK4, batch `VelocityInterpolatorGPU` vs scalar `velocity_at` loop, 10× speedup, max error < 1e-6.
* Existing `test_engine`, `test_parity`, `test_particle_tracer` pass.

---

## 5. Future Work

* Real Kokkos backend: replace shim with `Kokkos::View` and `Kokkos::parallel_for` when Kokkos available.
* SYCL/HIP kernels: same source, different `FTK_*` lowering — need `sycl_engine.hpp` / `hip_engine.hpp` specialization.
* Field SoA cache: keep device field resident across slabs, update via `cudaMemcpy3DAsync` for time-varying.
* Warp-level Kuhn: precompute Kuhn permutation table in `__constant__` to avoid factorial decode per warp.
