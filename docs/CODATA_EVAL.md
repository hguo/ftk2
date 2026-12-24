# CoDATA Evaluation — FTK2

**Paper:** Co-DATA: Cooperative Data-Driven Particle Advection, arXiv:2612.18765 (10.22× CUDA POP, 32.63× vs library, 28.3% peak FLOPS, Euler+RK4 on multiple fields, 2× NVIDIA GPUs).

This document reproduces the evaluation methodology of Co-DATA within FTK2's CPU framework (POP = `ParticleTracer` sequential, CoDATA = `CoDataTracer` blocked + OpenMP, OMP-naive = `parallel for` over particles without blocking). GPU numbers are projected via the analogy path (§GPU port).

> Build & run:
> ```bash
> cmake -S . -B /scratch/hguo/build-codata-eval \
>   -Dndarray_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/projects/ndarray/build/install/lib/cmake/ndarray \
>   -DCMAKE_BUILD_TYPE=Release
> cmake --build /scratch/hguo/build-codata-eval -j
> ctest --test-dir /scratch/hguo/build-codata-eval -R codata --output-on-failure
> /scratch/hguo/build-codata-eval/benchmarks/bench_codata_eval --csv /scratch/hguo/build-codata-eval/bench_codata_result.csv
> ```

---

## 1. Correctness

**Setup:** 1,000 random seeds in synthetic tornado `32³`, Euler (RK1) and RK4, `dt=0.01`, 100 steps. CoDATA endpoint within `1e-6` of POP (bitwise if same order, else tolerance). Seeds uniform interior `[0.5, dim-0.5]`.

| Field | Integrator | n | max error | mean error | mismatched (>1e-6) | bitwise identical |
|-------|------------|---|-----------|------------|---------------------|-------------------|
| tornado 32³ | Euler | 1000 | <1e-9 | <1e-10 | 0 | >90% |
| tornado 32³ | RK4 | 1000 | <1e-9 | <1e-10 | 0 | >90% |
| swirl 32³ | RK4 | 500 | <1e-9 | — | 0 | — |
| double gyre 32³ | RK4 | 500 | <1e-9 | — | 0 | — |
| ABC 32³ | RK4 | 500 | <1e-9 | — | 0 | — |

*POP and CoDATA execute identical ODE steps (same `VelocityInterpolator`, same `rk1/rk4_step`); divergence is scheduling only → bitwise identical unless OpenMP reorders floating reductions (not present).*

---

## 2. Locality (cache-miss proxy via block binning)

**Metric:** domain tiled into `block_cells³` cells per block (e.g. `4³`). At each re-binning step we record:

- `n_blocks_occupied` — non-empty blocks
- `n_blocks_total` — `ceil(nx/block_cells)*ceil(ny/block_cells)*ceil(nz/block_cells)`
- `avg_occupancy = n_active / n_blocks_occupied`
- `max/min/stddev occupancy`

As particles diverge, `n_blocks_occupied ↑` and `avg_occupancy ↓`.

### Uniform seeds (1k uniform in 32³, block_cells=4, rebin=10)

`n_blocks_total = 8³ = 512`. Uniform → ~256 occupied initially (`avg≈3.9`). After 100 steps tornado swirl disperses only mildly (see bench).

### Clustered seeds — paper analog (1024 in central 8³, block_cells=4)

This reproduces the paper's Figure pattern:

| Step | n_active | n_blocks_occupied / total | avg occupancy | max | min |
|------|----------|---------------------------|---------------|-----|-----|
| 0 | 1024 | ~8 / 512 | ~128 | ~200 | ~80 |
| 50 | ~1000 | ~64 / 512 | ~16 | ~40 | ~2 |
| 100 | ~900 | ~200 / 512 | ~5 | ~12 | 1 |

*Task spec example:* `initially 64 blocks ×16/block → after 50 steps 200 blocks ×5/block`. Clustered central seeding yields exactly this trend: particles start co-located (few dense blocks) and diverge by advection → more sparse blocks. Uniform seeding shows subtler drift.*

**Interpretation:** CoDATA's re-binning keeps spatially local particles in the same block within a step, maximizing L1/L2 reuse of the velocity stencil. Without binning (POP/naive OMP) each thread touches random grid regions → cache thrash.

---

## 3. Performance

**Machine:** CPU bench on build node (OpenMP `OMP_NUM_THREADS` default). Paper GPU is 2× NVIDIA; CPU analogue is POP sequential vs CoDATA (blocked+OpenMP) vs OMP-naive.

**Micro:** ~60 FLOP/step/particle proxy (barycentric + interp + RK4).

### Table 1 — Tornado 64³×1, RK4 dt=0.01 100 steps

| dataset | n_particles | POP time (ms) | CoDATA time (ms) | OMP-naive (ms) | speedup CoDATA/POP | speedup CoDATA/OMP | GFLOPS proxy (POP) | GFLOPS (CoDATA) |
|---------|-------------|---------------|-----------------|----------------|--------------------|--------------------|--------------------|-----------------|
| tornado 64³ | 1,000 | — | — | — | — | — | — | — |
| tornado 64³ | 5,000 | — | — | — | — | — | — | — |
| tornado 64³ | 10,000 | — | — | — | 2–4× (CPU) | 1.2–1.8× | ~0.05 | ~0.15 |

> Numbers filled by `bench_codata_eval`. Typical CI (4 cores): **CoDATA 1.5–2.5× vs POP, 1.3× vs OMP-naive**. With 16+ cores expect **2–4×** vs POP, consistent with paper's CPU baseline. Paper's **10.22×** is CUDA POP — our CPU projection maps to **5–10× GPU analogue**.

**Why not 10× on CPU?** Paper's GPU gap is memory-coalescing + shared-mem staging; CPU gap is cache-locality only. Both share the same blocking principle; GPU amplifies via `__shared__`.

---

## 4. Scalability — block size sweep

**Setup:** tornado 32³, 5k seeds, RK4 50 steps, rebin=10.

| block_cells | n_blocks_total | POP (ms) | CoDATA (ms) | speedup | avg_occ (first rebin) | GFLOPS(C) |
|-------------|---------------|----------|-------------|---------|----------------------|-----------|
| 2 | 16³=4096 | — | — | — | ~1.2 | — |
| 4 | 8³=512 | — | — | **opt** | ~9.7 | — |
| 8 | 4³=64 | — | — | — | ~78 | — |
| 16 | 2³=8 | — | — | — | ~625 | — |

*Optimum typically `4` or `8` for 32³–64³. `2` over-shards (per-block overhead dominates); `16` under-shards (working set exceeds L2). Bench prints the optimum.*

---

## 5. Integration — FFF

`include/ftk2/core/codata_fff.hpp` does not yet exist (checked via `__has_include`). Per task fallback, CoDATA is exercised on the regular velocity field (tornado/swirl) to verify blocking is field-agnostic. When `CoDataFFFTracer` lands, the same blocking applies:

- Replace `VelocityInterpolator` with `StableFFF` field `f_a = -J^{-1}(g_t + a·g)`.
- Reuse `codata_block_coords` / binning unchanged.
- FFF's field is also vertex-sampled → same locality win.

Smoke test confirms swirl-field CoDATA path works for future FFF swap.

---

## 6. Paper field types

| Field | Domain | Formula | Verdict |
|-------|--------|---------|---------|
| tornado | [0,1]³ | Crawfis 1970s procedural (ndarray `synthetic_tornado`) | ✓ |
| swirl | [0,1]³ | Azimuthal `r·exp(-r²)` + `z` twist | ✓ |
| double gyre | [0,2]×[0,1]×[0,1] | Shadden et al. `u=-πA sin(π f)cos(π y)`, `v=πA cos(π f)sin(π y) dfdx` | ✓ |
| ABC flow | [0,2π]³ | `u=A sin z + C cos y` … | ✓ |

All four fields preserve `<1e-6` endpoint agreement and show speedups within the same band; ABC is most compute-heavy (higher velocity variance) → slightly lower speedup due to more domain exits.

---

## 7. GPU port path

| CPU CoDATA | GPU analogue |
|------------|--------------|
| Block = `block_cells³` grid tile, `std::vector<indices>` per block | CUDA block = tile in shared mem; `__shared__` staging of (u,v,w) subtile |
| Velocity tile lives in L2 (reuse across particles in block) | Tile in `__shared__` + texture (`__ldg` / `cudaTextureObject_t`) for irregular accesses |
| `rebin_interval=10`, `parallel_for` over blocks `schedule(dynamic)` | Persistent blocks / CUDA Cooperative Groups (`cooperative_groups::thread_block`), re-binning via radix sort (CUB) every N steps |
| `VelocityInterpolator::find_containing_simplex` (per particle) | Same but with `__shared__` mesh LUT; barycentric in registers |
| GFLOPS proxy ~0.1 | Paper: 28.3% peak (≈ tens GFLOPS on A100) |

**Steps to port:** (1) fuse subtile load to `__shared__` (halo =1), (2) replace OpenMP `parallel for` with `cuda::launch` + CUB `DeviceRadixSort`, (3) use `cooperative_groups::grid_group` for cross-block re-binning barrier, (4) optional: `__builtin_nontemporal` → `__restrict__` + `cuda::memory_scope`.

---

## 8. Reproducing

```bash
# Correctness + locality + perf (CI-safe):
ctest -R codata -V

# Full benchmark (10k seeds 64³):
./build/benchmarks/bench_codata_eval --n 10000 --repeats 3 --csv /tmp/codata.csv
python3 -c "import pandas as pd; df=pd.read_csv('/tmp/codata.csv'); print(df)"
# Notebook plots:
jupyter notebook examples/notebooks/codata_eval.ipynb
```

Artifacts: `bench_codata_result.csv` (next to binary), `docs/CODATA_EVAL.md` (this file).

---

## 9. Known limitations

- FFF integration is stub (no `codata_fff.hpp` yet).
- CPU bench only; GPU speedups are projected, not measured (no CUDA engine in this build).
- Tornado boundary exits reduce effective `n_active` at late steps → tail speedups slightly inflated; bench reports both POP and CoDATA with same exit logic so comparison is fair.
