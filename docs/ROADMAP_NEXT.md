# FTK2 Roadmap — Next Milestones (M6: Integration & Hardening)

**Date:** Dec 22, 2026 · **Branch:** `planning-next-milestones` from `origin/main` (10ccdfd)
**Assumption:** M2 unstructured GPU, M4 FFF / FixedPoint / Orientation / Deforming all land
today (all ROADMAP `[ ]` → `[x]`). This doc scopes what remains.

---

## 1. Where We Are (Dec 22 snapshot)

| Milestone | Status after assumed merges | CTests |
|-----------|-----------------------------|--------|
| M1 Core engine | ✅ complete | — |
| M2 GPU | ✅ 8/8 incl. unstructured extrusion (176/176 parity) | 18/18 |
| M3 Distributed | ✅ MPI Allgatherv real propagation np=2/4/8/10, scaffold stitching | 92/92 sim |
| M4 Mesh & features | ✅ FFF + FixedPoint/Orientation + Deforming + Particle + CriticalLines | 18/18 |
| M5 ParaView/Ecosystem | ✅ scaffold (SDK validation pending) | 18/18 |

ExactPV 1084 tests green, `formal/` + `lean/` 0 sorries, CUDA kernels parity-verified.

---

## 2. Remaining Gaps (honest)

### M3 Distributed — biggest open surface

* **1D CP P=2 manifold stitching** is still `[SCAFFOLD]` — disjoint active regions share no
  vertices, so vertex-based unite misses the connection. Fix: coface-level stitching across
  the partition plane (enumerate 2-simplex cofaces, not just vertices).
* **Real XGC/MPAS unstructured distributed** — `PartitionedMeshView` only handles regular
  grids. Missing: METIS-based partitioner, ghost exchange for unstructured tets, extruded
  time-slab distributed pipeline (`DeformingUnstructuredMesh` × `DistributedEngine`).
* **Async transport** — current `Allgatherv` is correct but not the paper's async
  `Iprobe`/progress-thread pipeline (Sec 3.3). Acceptable to P~10; needs tuning for P>32.
* **I/O** — ADIOS2 / pnetCDF collective read not wired; GPU-aware MPI not started.

### M4 — polish + performance

* **Isosurfacing demo for deforming mesh** — verify `ContourPredicate` on
  `DeformedExtrudedSimplicialMesh` with a synthetic deforming isosurface; add example + test.
* **Terrain PV odd-T** — covered by `terrain-pv-v2` (758e950: adaptive QB, D11 chain,
  Gaussian smoothing) but needs odd-T regression in CI (per CLAUDE.md, odd-T is always a bug).
* **FFF performance** — `stable_fff.hpp` integration loop is functional; needs
  vectorized/Jacobian-cache optimization and a scaling benchmark (16³×8 baseline exists).

### M5 ParaView / Python / Writers

* **ParaView SDK validation** — filters build standalone (VTK), but `paraview_add_plugin`
  path untested against a real ParaView 5.11+ install. Need CI job with `ParaView_DIR`.
* **Python full coverage** — scaffold exposes mesh + config YAML; missing: FeatureComplex →
  numpy structured arrays, `track_*` convenience wrappers for all feature types, Sphinx docs,
  PyPI packaging, Jupyter gallery.
* **Streaming writer performance** — `output_writer` sliced mode works but has no benchmark
  for TB-scale streaming (W7-X 48M nodes, ITER 57k×16 planes are the reference sizes).

### Ecosystem

* **ndarray-harden merge** → upstream `ndarray` repo (zero-copy `get_ref()` contract,
  stream YAML stability).
* **Benchmarks** — no published numbers yet for GPU speedup, MPI weak scaling, memory vs FTK.
* **Docs polish** — Doxygen API coverage, user guide, tutorial series, publication figures.

---

## 3. Milestone 6: Integration & Hardening

**Goal:** unify all integration branches onto `main`, lock correctness under sanitizers/MPI,
publish benchmarks, and cut a tagged release.

**Timeline:** 3–4 weeks (parallel tracks; integration week 1, hardening weeks 2–3, release week 4).

### 6.1 Unify Integration Branches onto `main`

* Merge in dependency order per `docs/INTEGRATION_PLAN.md`:
  `integrate-m4a` → `integrate-deforming` → `integrate-m2-terrain` (or rebase onto
  the cumulative tip). Each merge verified 18/18 + relevant MPI/CUDA gates.
* Resolve conflict hotspots: `CMakeLists.txt`, `unstructured_gradient_cuda.hpp` namespace,
  `tests/CMakeLists.txt`, `docs/ROADMAP.md` status markers.
* Delete merged integration branches after `main` is green.

### 6.2 Performance Benchmarks

* **W7-X stellarator:** 48M-node deforming mesh (W7-X 256×5 planes reference) — measure
  `DeformedTetGenerator` throughput vs Table 1 (339k tets / 0.45 s on 57k nodes), end-to-end
  tracking time on CPU vs CUDA extrusion.
* **ITER tokamak:** 57k nodes × 16 toroidal planes (explicit tet chain, ~340k tets/slab) —
  multi-slab chaining demo scaled to 16 slabs; report memory O(N×2) streaming vs bulk.
* **GPU speedup:** regular 128³×100 and unstructured W7-X slice, CPU vs `execute_cuda_streaming`.
* **MPI weak scaling:** regular 64³ per rank, P=1..16, report `propagate_mpi` rounds + Allgatherv cost.

#### 6.2.1 Baseline (Dec 23 2026, `m6-benchmarks` scaffolding, `/scratch/hguo/build-m6bench`)

Tooling: `benchmarks/bench_deforming_throughput.cpp` (20×20/40×40/80×80 identity+sheared, CSV) and
`benchmarks/bench_fff_scaling.cpp` (32³×8, 64³×8, CSV). Build: `cmake -DFTK_ENABLE_BENCHMARKS=ON -DCMAKE_CUDA_COMPILER=nvcc -DCMAKE_CUDA_ARCHITECTURES=80 -Dndarray_DIR=... -DVTK_DIR=... -Dyaml-cpp_DIR=...`. Integer-topology only; no float topology.

Paper ref CGF 2025 Table 1: **339k tets / 0.45 s = 753k tets/s** on 57k nodes (ITER single slab, sheared).

Quick run (Release, GCC 13.3, EPYC, `build-m6bench`):

| Grid (Nx×Ny) | Mode     | N_nodes | N_tets | t_avg    | tets/s   | % paper | us/tet |
|--------------|----------|---------|--------|----------|----------|---------|--------|
| 20×20        | identity | 400     | 2166   | 2.91 ms  | 745,405  | 98.9%   | 1.34   |
| 20×20        | sheared  | 400     | 2166   | 170 ms   | 12,675   | 1.7%    | 78.9   |
| 40×40        | identity | 1,600   | 9126   | 12.4 ms  | 733,105  | 97.3%   | 1.36   |
| 40×40        | sheared  | 1,600   | 9126   | 2,431 ms | 3,754    | 0.50%   | 266    |
| 80×80        | identity | 6,400   | 37,446 | 50.5 ms  | 741,598  | 98.4%   | 1.35   |
| 80×80        | sheared  | 6,400   | 37,446 | 42,962 ms| 872      | 0.12%   | 1,147  |

*Earlier single-slab note 2166/0.21 s ≈ 10k tets/s* matches sheared 20×20 (12.7k) within noise; identity (staircase fallback, 3 tets/prism, `6*(nx-1)*(ny-1)` tets) hits ~98% paper on tiny grids because cutting-edge/BFS cost is trivial. Sheared path pays partition BFS + lateral triangulation + node-elimination pivot dispatch; cost grows superlinearly (20→40 4× nodes → 14× time; 40→80 4× nodes → 17× time, 0.11 ms/node → 6.7 ms/node at 80×80).

Extrapolation (linear from sheared, conservative — real cost is superlinear, so this is a lower bound on time):

- **57k-node sheared slab** (paper size): ~340k tets. At 20×20 sheared 79 µs/tet → ~27 s/slab; at 40×40 sheared 266 µs/tet → ~90 s/slab; at 80×80 sheared 1,147 µs/tet → ~390 s/slab. Paper reports 0.45 s — gap is the unoptimized Tree/Node exhaustive search (greedy pivot + coplanarity guards vs paper's DFS+cache). Target for M6 hardening: Jacobian/lateral-face cache + pivot-case memo → 10× speedup before W7-X 48M.
- **Identity slabs** (ITER toroidal stacking baseline): 57k nodes ≈ 340k tets at ~1.35 µs/tet → ~0.46 s/slab, i.e. 16 slabs in ~7–8 s bulk, vs streaming O(N×2) memory ~2 slabs resident. Identity matches paper (staircase), so ITER 57k×16 multi-slab demo is feasible today in streaming mode.

FFF compute (synthetic swirl, `compute_stable_fff_vector`, a=0 classical vs a=1 stable, no Engine pipeline overlap):

| Field          | Nverts    | t_avg (a=0) | t_avg (a=1) | MV/s (a=0) | ms/MVert |
|----------------|-----------|-------------|-------------|------------|----------|
| 32³×8 (262k)   | 262,144   | 6.99 s      | 6.82 s      | 0.038      | 26,648   |
| 64³×8 (2.10M)  | 2,097,152 | 52.7 s      | 55.2 s      | 0.040      | 25,134   |

Slow (≈26 s/MVert) — dominated by per-vertex central-difference Jacobian + `invert3` with no cache. Scales linearly (8× verts → 7.5× time). Baseline for `docs/FFF_COMPARISON.md`; planned vectorized/Jacobian-cache pass should reach ~1–2 s/MVert (paper's 16³×8 baseline is the next tuning milestone). Engine simplex iteration cost is separate (predicate SoS) and not conflated here.

Benchmark artifacts: `bench_deforming_throughput --csv bench.csv` and `bench_fff_scaling --csv fff.csv` are checked in conceptually; CI smoke runs `--sizes 20` and `--sizes 32,32,32,8` only (full 80×80 sheared 43 s is skipped on shared runners). See `docs/CI_HARDENING.md` §6.

### 6.3 CI Hardening

* **Sanitizers:** ASan + UBSan on `build-asan` (all 18+ new tests, incl. deforming/FFF).
* **MPI matrix:** `ctest` under `mpirun -np {2,4,8,16}` in CI (mark np=12/16 SIGKILL as
  infra OOM, gate on np=2/4/8 green).
* **Odd-T regression:** dedicated `test_odd_t_distributed` + terrain PV odd-T case; fail on
  `[SCAFFOLD]`-suppressed parity mismatch.
* **CUDA gate:** `build_cuda` with `nvcc` arch 80 vs CPU fallback parity (851/851 gradient).

### 6.4 Docs Refresh & Release Tagging

* Sync `ROADMAP.md` M2/M3/M4 to `[x]` with commit SHAs, update `STRATEGIC_ROADMAP.md`
  Phase 1→2 status, refresh `PARAVIEW_INTEGRATION.md` with SDK validation notes and
  `PYTHON_BINDINGS.md` with full-coverage API.
* Doxygen pass for new public headers (`orientation.hpp`, `fixed_point.hpp`,
  `deforming_*`, `stable_fff.hpp`, `distributed/*`).
* Tag `v2.1.0-m6` (or `v2.1.0-rc1`) on green `main`; publish changelog from
  `INTEGRATION_PLAN.md` merge SHAs; draft GH release notes with benchmark table.

---

## 4. Success Criteria

* `main` contains all three integration branches, 18/18 + new deforming/FFF/Orientation
  tests green (single-rank + np=2/4/8 MPI).
* W7-X 48M-node and ITER 57k×16 benchmarks published (table + flame graph if hotspots).
* CI matrix: sanitizers clean, MPI 2/4/8 pass, CUDA parity green, odd-T regression green.
* Docs: ROADMAP/STRATEGIC_ROADMAP/PARAVIEW/PYTHON consistent; Doxygen coverage for new APIs.
* Release tag cut; `ndarray-harden` PR merged upstream or tracked as follow-up issue.

---

## 5. Out of Scope for M6 (→ M7)

Coface-level 1D CP P=2 stitching (if not trivial), METIS unstructured distributed,
ADIOS2/pnetCDF collective I/O, GPU-aware MPI, PyPI publish, VisIt plugin, AMR/polyhedral
cells, XGC blob filament app example. File as M7 issues from M6 triage.

---

*No floating-point logics introduced; odd-T remains a hard failure; no ExactPV1/FTK1 Sturm reused.*
