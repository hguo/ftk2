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
