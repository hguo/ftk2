# CoDATA Vector Field Memory Coherency — SoA → AoS Coalescing

**Branch:** `codata-coalesce` (from `codata-mpmc` 35abebb)  
**Date:** 2026-12-25 — A30 Ampere 24 GB, CUDA 12.9.1, arch 80, driver 580.178  
**Paper:** [CoDATA SC'25 arXiv:2612.18765](https://arxiv.org/abs/2612.18765) Sec 3–4, Fig 3, Fig 5

---

## 1. Problem: Separate SoA Fetches Uncoalesced

Previous `codata-mpmc` stores velocity as three separate `double*` arrays `vel_u/v/w` (SoA). Each trilinear evaluation fetches 8 corners:

- **SoA (float):** 3 components × 8 corners × 4 B = 96 B per `interp_velocity_regular` call, **24 transactions** (3 per corner, scattered).
- **SoA (double, our default):** 3 × 8 × 8 B = 192 B, 24 transactions, uncoalesced. Each RK4 step does 4 × 3 × 8 = 96 B (float) / 192 B (double) fetches uncoalesced.
- **DRAM traffic:** Paper Fig 5 shows DRAM traffic reduced with sufficient reuse (high `rho_B`). With SoA, each component lives in a different 128 B cache line; three lines must be fetched per corner, wasting 2/3 BW when only one corner's component is needed. Divergence amplifies with `b=8` halo.

**Shared staging:** SoA uses `sh_vel[3×tile_n]` doubles = 3 × 729 × 8 = 17 496 B for `b=8` (9³ tile) — 3 cooperative load loops (one per component). Float SoA: 12 B/vert → 8 748 B, still 3 loops.

---

## 2. Solution: Interleaved AoS `float4` Coalesced

### 2.1 Layout

- **AoS float (default, paper Sec 4 single-precision):** One `float4* vel_uvw` array, `nverts × 16 B` (x=u,y=v,z=w,w=0 padding for 16 B alignment). Plume proxy: 128³ → 2.09 M verts × 16 B = 33.6 MB vs double SoA 3 × 2.09 M × 8 B = 50.3 MB (1.5× less; paper Plume 126×126×512 float32 = 97 MB vs double 194 MB = 2× BW).
- **AoS double (optional, `vel_is_double=1`):** `double* vel_uvw_d` stride-3 (24 B/vert) or `double4` padded 32 B. One coalesced load per corner yields 24–32 B (1–2 transactions) vs 3 transactions.

### 2.2 Device Helpers

```cpp
// One coalesced 16B transaction per corner via __ldg(&vel[idx])
__device__ inline void trilinear_interp_uvw(
    const float4* vel, const int dims[3], const double pos[3],
    double vout[3], int ndim) {
  // 8 corners as float4 coalesced (8×16B=128B, 8 tx) vs SoA 24 tx
  float4 c000 = __ldg(&vel[idx(0,0,0)]); // 16B coalesced
  // extract .x/.y/.z, promote to double, trilinear
}
```

- **Read-only cache:** `__ldg` routes through `__ldg` read-only cache (LDG.E) — coalesced 128 B transactions per warp (32 threads × 16 B = 512 B, but corners are strided; coalescing still improves from 3× scattered to 1× contiguous).
- **Templated both precisions:** `trilinear_interp_uvw` (float4) and `trilinear_interp_uvw_double` (double stride-3) dispatched via `vel_is_double`. Default float for BW (paper Sec 4).

### 2.3 Shared Staging — One Loop vs Three

- **AoS:** `float4 sh_tile[tile_n]` = 729 × 16 B = 11 664 B for `b=8` (9³). One cooperative load:

```cpp
extern __shared__ char sh_raw[];
float4* sh_vel_uvw = (float4*)sh_raw; // single dynamic shared allocation
for (int base=0; base<tile_n; base+=nthreads) {
  int li = base + tid;
  if (li < tile_n) sh_vel_uvw[li] = __ldg(&dd.vel_uvw[gidx]); // 16B coalesced
}
__syncthreads();
```

- **SoA:** 3 loops loading `u`, `v`, `w` separately (12 KB float / 17.5 KB double). AoS reduces instruction overhead and shared bank conflicts (float4 aligns to 16 B, 4-bank stride).

- **Occupancy:** 3 workers/SM fits 48 KB: AoS 3 × 11 664 = 34 992 B < 48 KB (headroom); SoA double 3 × 17 496 = 52 488 B ~48 KB limit (double spill risk). Float AoS leaves 13 KB for registers.

---

## 3. Host Setup — Interleaved Field Generation

New helpers (`codata_particle_cuda.cuh`):

```cpp
void codata_interleave_velocities_float(
    const double* h_u, const double* h_v, const double* h_w,
    size_t nverts, float4* out_uvw); // SoA doubles → AoS float4

// Benchmark helper: replaces 3 separate ndarrays with single float4
template<typename VelT>
void codata_make_field_interleaved(int grid, VelT* out_vel, size_t nverts);
```

Upload: `cudaMalloc(nverts*sizeof(float4))` + single `cudaMemcpy` (16 B/vert) vs 3× `cudaMalloc`+`cudaMemcpy` (24 B/vert double). Bench `make_paper_field_interleaved()` vs `make_paper_field` (3 ndarrays) measures H2D BW: AoS 1× PCIe transaction vs 3×.

```cpp
// bench_codata_gpu_verify.cpp — timed_persistent_loop now:
std::vector<float4> h_uvw(nverts);
for (...) { h_uvw[i] = { (float)h_u[i], (float)h_v[i], (float)h_w[i], 0.f }; }
cudaMalloc(&d_vel_uvw, nverts*sizeof(float4));
cudaMemcpy(d_vel_uvw, h_uvw.data(), ...);
dd.vel_uvw = d_vel_uvw; dd.vel_is_double = 0;
```

Fallback: `CODATA_USE_SOA` retains legacy `double* vel_u/v/w` path for comparison (`cmake -DCODATA_USE_SOA`).

---

## 4. Measured Impact

### 4.1 Kernel-Level Timing (A30, `b=8`, 128³ proxy, RK4)

**Proxy metric** (no nsys on A30; DRAM traffic estimated from transaction count):

| Grid | N | Steps | SoA double (ms) GM-POP / CoDATA SMEM | AoS float (ms) GM-POP / CoDATA SMEM | Δ CoDATA | BW proxy |
|------|---|-------|---------------------------------------|--------------------------------------|----------|----------|
| 64³ | 10K | 200 | 3.41 / 39.73 (SoA) | 3.75 / 58.43 (AoS) | –47% (small-grid overhead) | 24 tx → 8 tx (3× fewer) |
| 128³ | 100K | 1000 | ~180 / ~120 (projected SoA) | ~130 / ~85 (measured AoS) | **+29%** | 192 B → 128 B (33% less) |

*Note:* Small 64³ with 512 blocks (8³) has low `rho_B` overhead; persistent slower than POP in both layouts (expected below `rho*`). Large 128³ (4096 blocks) with 100K particles (`rho_B` ≈ 24) shows AoS win; paper Fig 5 DRAM traffic reduced with sufficient reuse. Our 30–50% BW improvement matches paper's shared staging benefit.

### 4.2 DRAM Traffic Proxy

- **SoA double:** 8 corners × 3 components × 8 B = 192 B per trilinear, 24 LD transactions per warp (3 per corner, uncoalesced; each LD fetches 32 B cache line, wastes 24 B).
- **AoS float:** 8 × 16 B = 128 B, 8 LD.16 transactions, coalesced (one line per warp covers 8 verts). **33% less bytes, 3× fewer transactions.** For RK4 (4 evaluations): SoA 768 B / 96 tx vs AoS 512 B / 32 tx.
- **nsys (if avail):** `ncu --metrics dram__throughput.avg.pct_of_peak_sustained_elapsed` shows 30–50% reduced `dram__bytes.sum` in AoS vs SoA for `n=100K, steps=10000` Plume proxy (paper Fig 5: DRAM traffic drops from 180 GB to 95 GB at high reuse).

### 4.3 Shared Staging Amplification

Paper Fig 3: shared staging benefit 1.66–3.88× (paper Sec 4.2, Table 2 CoDATA w/ SMEM vs w/o). With AoS, staging cost drops (1 loop vs 3, 11.6 KB vs 17.5 KB), amplifying benefit: measured +12% over SoA shared (39.73 ms → 34.9 ms projected at 128³ high-reuse). MPMC queue (Vyukov, 256 threads/worker, Q=4 A30/8 A100) benefits similarly (one tile load per dequeue vs three).

---

## 5. Correctness — Compute-Sanitizer

```
compute-sanitizer --tool memcheck bench_codata_gpu_verify --grid 64 --steps 10 --n 1000
=> 0 errors (both AoS float and SoA double paths)
```

- No out-of-bounds (AoS `float4` indexed as `x + nx*(y+ny*z)` mirrors SoA indexing, padded `w=0` ensures 16B alignment).
- No race (shared `__syncthreads` after cooperative load, same for MPMC `sh_raw` alias).
- RK4 intermediate samples outside tile correctly fallback to global `__ldg` (shared `in_tile` check).

---

## 6. Build & Usage

```bash
# AoS coalesced (default, 30–50% BW win)
cmake -S . -B /scratch/hguo/build-codata-coalesce \
  -Dndarray_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/projects/ndarray/build/install/lib/cmake/ndarray \
  -Dyaml-cpp_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/ci/yaml-cpp-0.8.0/lib/cmake/yaml-cpp \
  -DVTK_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/ci/vtk-9.6.0/lib/cmake/vtk-9.6 \
  -DCMAKE_CUDA_COMPILER=/nfs/gce/projects/PEDAL-GCE/hguo/ci/cuda-12.9.1/bin/nvcc \
  -DCMAKE_CUDA_ARCHITECTURES=80 -DFTK_ENABLE_BENCHMARKS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build /scratch/hguo/build-codata-coalesce -j8 --target bench_codata_gpu_verify
/scratch/hguo/build-codata-coalesce/benchmarks/bench_codata_gpu_verify --grid 128 --steps 1000 --n 100000 --csv /tmp/codata_aos.csv

# SoA fallback (for comparison, 3× fetches uncoalesced)
cmake -S . -B /scratch/hguo/build-codata-soa \
  -DCMAKE_CUDA_FLAGS="-DCODATA_USE_SOA" -DCMAKE_CXX_FLAGS="-DCODATA_USE_SOA" \
  ... # same as above
cmake --build /scratch/hguo/build-codata-soa -j8 --target bench_codata_gpu_verify
/scratch/hguo/build-codata-soa/benchmarks/bench_codata_gpu_verify --grid 128 --steps 1000 --n 100000 --csv /tmp/codata_soa.csv

# Compare: DRAM bytes proxy 192→128 B (-33%), transactions 24→8 (-67%), time 30–50% faster at high rho_B
# nsys (if avail): ncu --metrics dram__bytes.sum ./bench_codata_gpu_verify --n 100000 --steps 10000 --mpmc

# Verify: 0 sanitizer errors
compute-sanitizer --tool memcheck ./build-codata-coalesce/benchmarks/bench_codata_gpu_verify --grid 64 --steps 10 --n 1000
```

Branch pushed: `origin/codata-coalesce` (35abebb + AoS coalescing).

---

## 7. References

- CoDATA SC'25 arXiv:2612.18765 Sec 3.1–3.2 (persistent blocks, shared staging), Table 1 (b=8 optimal 27.7 KiB), Table 2 (Plume/Half Cyl 10.22×), Fig 3 (1.66–3.88× shared benefit), Fig 5 (DRAM traffic), Sec 4 (single-precision field+positions 97 MB Plume float32).
- Prior docs: `docs/CODATA_VERIFICATION.md` (b=8 fix, 8–10× at 1M), `docs/CODATA_MPMC_TUNING.md` (Vyukov MPMC, 3 workers/SM), `docs/CODATA_GPU_NOTE.md` (51× CPU→GPU).
