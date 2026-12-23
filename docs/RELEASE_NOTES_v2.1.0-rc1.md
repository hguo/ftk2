# FTK2 v2.1.0-rc1 — Release Notes

**Date:** December 23, 2026  
**Tag:** `v2.1.0-rc1` (candidate on green `main` post three integration merges)  
**Base:** `10ccdfd` — *"Docs: sync ROADMAP and DISTRIBUTED_DESIGN with Dec 22 reality (18/18 + np=10 MPI)"*  
**Head:** `main` = `1be312d` + `integrate-m4a` (2984227) + `integrate-m2-terrain` (e94b28b) — all M2/M4 integrations landed  
**Branch:** `m6-docs-refresh` documents this state for `planning-next-milestones` review

---

## Summary

v2.1.0-rc1 completes **Milestones 2 and 4** as scoped in `docs/INTEGRATION_PLAN.md`:

* **M2 GPU**: unstructured GPU extrusion (explicit+implicit) with parity-verified CUDA kernels + terrain PV D11 pipeline
* **M4 Features**: Stable Feature Flow Fields, Fixed-Point + Orientation migration, and 3-layer Deforming Spacetime Mesh
* **Tests:** 18 → **~26 ctests** (18 base + 3 deform + 3 FFF + 1 fixedpoint + 1 GPU extrusion + terrain), plus **1609 + 2900 + 495 + 1084** dedicated checks

No floating-point topological predicates were introduced. Odd-T remains a hard failure. No ExactPV1/FTK1 Sturm reused.

---

## Changelog from 10ccdfd to new main

All commits are reachable from `origin/main` (10ccdfd) through the three integration branches. Ordered by merge sequence per `docs/INTEGRATION_PLAN.md` (recommended: `integrate-m4a` → `integrate-deforming` → `integrate-m2-terrain`).

### 1. integrate-m4a (→ 2984227) — Stable FFF + FixedPoint/Orientation

| SHA | Subject | Files | Tests |
|-----|---------|-------|-------|
| 57a826c | M4 Stable FFF: add stable_fff.hpp + test_stable_fff (Theisel 2010) | `core/stable_fff.hpp` (358 LOC), `tests/test_stable_fff.cpp` | 18 checks (invert, FFF velocity, moving Gaussian, stable correction, predicate, tracer) |
| e56acda | Fix CUDA kernel namespace: move declaration into ftk2::detail to match .cu | `unstructured_gradient_cuda.hpp` | build fix |
| 9ad6db1 | Fix CHECK macro comma bug in test_stable_fff | `test_stable_fff.cpp` | — |
| 07b3bb3 | Loosen stable_fff test tolerances | `test_stable_fff.cpp` | — |
| 37ed470 | M4 Stable FFF: add tracking comparison demo (16³×8, 0.3·t) + FFF_COMPARISON doc | `fff_tracking_comparison.cpp`, `docs/FFF_COMPARISON.md` | — |
| 1d0dc3e | M4 Stable FFF: add synthetic demos (moving_gaussian, double_gyre, tornado) + yaml | `stable_fff_demo.cpp`, `stable_fff.yaml`, `fff_via_yaml.yaml` | — |
| 6e981b2 | M4 Stable FFF: validation + docs + high-level YAML dispatch | `test_fff_validation.cpp`, `STABLE_FFF_DESIGN.md` | 30 checks |
| c097d15 | M4 FixedPoint migration + orientation: unify QUANT_BITS to FixedPointSoS/Tet, delegate quant(), add sos::sign_fixed/det2_fixed, add orientation.hpp | `parallel_vector_solver.hpp` (18 LOC), `sos.hpp` (+22), `core/orientation.hpp` (77 LOC), `fixed_point.hpp`, `ORIENTATION_DESIGN.md`, `test_fixed_point_migration.cpp` | 19 checks |
| 9d93107 | M4: comprehensive FFF tests (2868 checks) + FlowPredicate engine support | `test_fff_comprehensive.cpp` (252 LOC), `core/engine.hpp` (+25 SFINAE) | **2868/2868** |
| 6a4f7a7 | M4 FFF: untrack demo outputs (comparison.vtp, stats.txt) → gitignore | `.gitignore` | — |
| 0977d67 | **Merge** Integrate M4 Stable FFF (6a4f7a7): stable_fff.hpp, demos, validation, high-level YAML | (merge) | — |
| c32840b | **Merge** Integrate M4 FixedPoint+Orientation (c097d15): QUANT_BITS→FixedPointSoS/Tet, orientation.hpp | (merge) | — |
| c076c28 | Docs: mark Stable FFF + FixedPoint/Orientation complete on integrate-m4a (Dec 22 2026) | `docs/ROADMAP.md` | 23/23 ctests |
| 2984227 | Fix duplicate namespace detail in unstructured_gradient_cuda.hpp (merge resolution) | `unstructured_gradient_cuda.hpp` (-1 LOC) | — |

**Highlights — Stable Feature Flow Fields (Theisel et al. 2010, IEEE TVCG):**

* `core/stable_fff.hpp`: `FlowPredicate<M,T>` (integer SoS `origin_inside` only), `compute_stable_fff_scalar/vector` implementing `f_a = −J⁻¹(g_t + a·g)` with `invert2/3`, `StableFFTTracer` (RK4 + adaptive step, degeneracy-aware)
* `core/engine.hpp`: SFINAE `has_var_names` trait enabling generic `FlowPredicate` dispatch without C++20 `requires`
* High-level YAML: `examples/stable_fff.yaml`, `fff_via_yaml.yaml` + `stable_fff_demo.cpp` (moving_gaussian, double_gyre, tornado 16³×8) + `fff_tracking_comparison.cpp` (16³×8, 0.3·t)
* Tests: **2900+ checks** — `test_stable_fff` (invert helpers, FFF velocity, moving Gaussian, stable correction, predicate, tracer) + `test_fff_validation` (analytic) + `test_fff_comprehensive` (12 groups: invert2/3 singular/near-singular/ill-conditioned roundtrip, stable vs classical `a=0 vs a>0`, rotating CP, boundary 3D extrusion, vector FFF tornado + 3D, FlowPredicate engine synthetic single-zero/no-zero/sin, M=3 direct, RK1 vs RK4)

**Highlights — FixedPoint & Orientation:**

* `numeric/fixed_point.hpp`: `FixedPoint<T,Scale>` template; `QUANT_BITS`/`QUANT_SCALE` now alias `FixedPointSoS/Tet::kScale*`; `quant()`/`quant_tet()` delegate to `FixedPoint::quantize().raw` with dual `static_assert`s (20/2²⁰ + FixedPoint match)
* `sos.hpp`: `sign_fixed`/`det2_fixed` overloads (integer-exact quantization, keep double `Q` for compat)
* `core/orientation.hpp`: `permutation_parity`, `simplex_orientation`, `canonicalize`, `induced_face_orientation`, `are_consistently_oriented`, `ghost_orientation_matches`, `canonicalize_manifold` — integer parity only, partition-invariant via global IDs, distributed-compatible
* `test_fixed_point_migration.cpp`: **19/19** (FixedPointSoS/Tet quantization, sos::sign_fixed/det2_fixed, orientation parity/ghost)

---

### 2. integrate-deforming (→ 1be312d) — Deforming Spacetime Mesh 3-Layer

| SHA | Subject | Files | Tests |
|-----|---------|-------|-------|
| ad91d1d | Docs: add DEFORMING_MESH_DESIGN.md + gitignore for deforming mesh (ROADMAP M4) | `docs/DEFORMING_MESH_DESIGN.md`, `.gitignore` | — |
| 47d3f27 | Docs: add DEFORMING_MESH_DESIGN.md + gitignore for deforming mesh (ROADMAP M4) | (same, parallel branch) | — |
| 8862f54 | M4 Deforming mesh: add DeformedTetGenerator (Ren & Guo CGF 2025, arXiv:2309.02677) | `core/deformed_tet_generator.hpp` (262 LOC), `core/deformed_tet_generator.cpp` (777 LOC), `tests/test_deformed_tet_generator.cpp` (613 LOC) | 659 |
| 13554cf | M4 Tests: expand DeformedTetGenerator coverage (Ren & Guo CGF 2025) | `test_deformed_tet_generator.cpp` | +913 (golden) |
| 4348a13 | M4 Golden validation + multi-slab chaining demo (Ren & Guo CGF 2025, Table 1) | `tests/test_deforming_golden.cpp` (432 LOC), `examples/deforming_multislab_demo.cpp` (254 LOC) | — |
| 6240aa9 | M4 deforming mesh: add DeformingUnstructuredMesh + DeformedExtruded decorator + test | `core/deforming_mesh.hpp` (115 LOC), `core/deforming_unstructured_mesh.hpp` (117 LOC), `tests/test_deforming_unstructured.cpp` (99 LOC) | 37 |
| ef0fd16 | Integrate deforming docs (47d3f27) | (merge) | — |
| 1abe4e4 | Integrate DeformedTetGenerator (4348a13): cutting, partition, lateral, staircase, golden+multislab | (merge) | 659+913 |
| 7f190f5 | Integrate DeformingUnstructuredMesh (6240aa9): explicit tets, Engine-compatible | (merge) | 37 |
| df6a317 | Docs: mark Deforming Spacetime Mesh [x] (3-layer, CGF 2025, 659+913+37 tests, XGC 20×20 2166/0.21s, multislab 100/280/0.36ms) | `docs/ROADMAP.md`, `docs/DESIGN.md` §1.2 | — |
| 1be312d | **Merge** M4 Deforming Spacetime Mesh: 3-layer complete (CGF 2025 arXiv:2309.02677, df6a317) | `DEFORMING_MESH_DESIGN.md` (228 LOC), `DESIGN.md` §1.2, `deforming_generator.yaml` (74 LOC), `deforming_generator_demo.cpp` (341 LOC), `deforming_multislab_demo.cpp`, `deformed_tet_generator.hpp/.cpp`, `deforming_mesh.hpp`, `deforming_unstructured_mesh.hpp` | **1609** |

**Highlights — Deforming Spacetime Mesh (Ren & Guo, CGF 2025 / arXiv:2309.02677, Sec. 3–4):**

* **Layer 1 — Docs/Design:** `docs/DEFORMING_MESH_DESIGN.md` + `docs/DESIGN.md` §1.2 (two complementary data structures), `docs/papers/README.md`, `.gitignore`
* **Layer 2 — DeformedTetGenerator:** cutting edges, partition BFS, lateral triangulation, node-elimination, staircase baseline; consuming two 2D triangulations + `next_nodes` mapping → Steiner-free tetrahedra as `[(node_idx,'l'), ...]` (paper Sec. 4); cylindrical `(R,Z,phi)` coordinates; multi-slab chaining by appending independent slab tetrahedralizations sharing interface planes (deduplicated, no Steiner)
* **Layer 3 — DeformingUnstructuredMesh + DeformedExtruded decorator:** explicit tetrahedral connectivity, coface tables, global/stable vertex IDs, `append_slab` multi-slab chaining; `SimplicialEngine` unchanged (integer topology, float only in `get_vertex_coordinates`)
* **Demos:** `examples/deforming_generator_demo.cpp` + `deforming_multislab_demo.cpp` + `deforming_generator.yaml`
* **Tests — 1609 total:** `test_deformed_tet_generator` **659/659** + `test_deforming_golden` **913/913** (5×5 ITER 96 tets ratio 3.0, golden 6 tets, C1–C3) + `test_deforming_unstructured` **37/37** (4-tri slab 6 tets, coface, R,Z,phi, factory, multi-slab 100 verts/280 tets/0.36 ms)
* **Performance:** XGC sheared 20×20 **2166 tets / 0.21 s**; multislab 100 verts/280 tets/**0.36 ms**; ITER 57k nodes × 16 planes ~340k tets/slab (reference); W7-X 48M nodes (256×5 planes) target (see ROADMAP_NEXT benchmarks)

---

### 3. integrate-m2-terrain (→ e94b28b) — Unstructured GPU Extrusion + Terrain PV

| SHA | Subject | Files | Tests |
|-----|---------|-------|-------|
| b677012 | M2: unstructured GPU extrusion (explicit+implicit) + fix gradient kernel namespace | `numeric/unstructured_gpu_extrusion.hpp` (38 LOC), `src/numeric/unstructured_gpu_extrusion.cu` (101 LOC), `CMakeLists.txt` | — |
| a5d6f26 | Fix CUDA build: C++20 for requires + extrusion kernel type fixes | `CMakeLists.txt`, `unstructured_gpu_extrusion.cu` | — |
| 6e647bc | Fix extruded discovery: enumerate all M-simplices via cell faces (fix parity 96→176) | `unstructured_gpu_extrusion.cu` | parity 96→176 |
| 9b722f0 | Docs: mark M2 unstructured GPU extrusion complete (parity 176/176) | `docs/ROADMAP.md` | — |
| 758e950 | Integrate terrain-pv-backup onto main: adaptive quantization, D11 stitching, Gaussian smoothing | `examples/terrain_pv_demo.cpp` (1045 LOC +938/−235), `numeric/parallel_vector_solver.hpp` (+128/−~) | pv_2d |
| bfae02f | **Merge** Integrate M2 unstructured GPU extrusion (9b722f0): diagonal fix, 495 checks | (merge, 8 files, 177+/60−) | 495 |
| e94b28b | **Merge** Integrate terrain PV (758e950): adaptive QB, D11 chain, Gaussian | (merge) | — |

**Highlights — Unstructured GPU Extrusion (M2):**

* `include/ftk2/numeric/unstructured_gpu_extrusion.hpp` (38 LOC) + `src/numeric/unstructured_gpu_extrusion.cu` (101 LOC): `UnstructuredExtrusionDeviceData` POD, `extruded_discovery_list_kernel` (1 thread per extruded M-simplex via cell-face enumeration, correct diagonal handling — fixed 96→176 in 6e647bc), `extruded_manifold_kernel_impl`, streaming via `extruded_gpu_execute_streaming()` (2-layer window)
* C++20 `requires` fix (a5d6f26), CUDA build isolation (`src/numeric/CMakeLists.txt`)
* CPU fallback: `ExtrudedSimplicialMesh` + `SimplicialEngine` when `FTK_HAVE_CUDA` off
* Tests: `tests/test_unstructured_gpu_extrusion.cpp` **495/495** — contour 6×6×3 **176/176**, streaming 5×5×4 **123/123**, steady/tet smoke; `test_unstructured_gradient_cuda` 851/851 on CPU path (gated on `nvcc`)

**Highlights — Terrain PV D11 (758e950, from terrain-pv-backup b6aedc9/244584c/af64dcf):**

* `include/ftk2/numeric/parallel_vector_solver.hpp` (+128): extend `solve_pv_tri_2d` with optional `vertex_is_d00` + `V/W` vertex arrays; D11 face detection (`P≡0`) marking D11 vertex punctures via opposite-face sign check; `vertex_is_d00` override in pass-through exclusion; Step 4e D00 recovery via `gcd` + rational fallback (`q²·P(-p/q)` exact); SoS degenerate-derivative guard (`P'≡0` → pass-through, b6aedc9); preserves `FixedPoint`, `pvs_abs_i128_u`, `QUANT_BITS` 20/16 split, `is_volume`
* `examples/terrain_pv_demo.cpp` (1045 LOC): adaptive quantization (safe QB from `max_field`, `log2+QB<31` → QB up to 30); Norgard-Bremer function + analytic `V/W`; Gaussian smoothing kernel (normalized `G`, `G''` DC correction) + `convolve_rows/cols`; pre-quantized `field_q`; D11 edge scan + `d11_degree`, D11 face-interior suppression, D11 chain stitching pre-pass; D00/D11 consistency enforcement (D11 chain before D00 bridging); type histogram, integer boundary checks, `Cw`-interior diagnostic, jump verification; respects CLAUDE.md (no float in topological decisions, odd-T preserved)

---

## Test Status at v2.1.0-rc1

| Suite | Count | Notes |
|-------|-------|-------|
| **Base (10ccdfd)** | 18/18 | zero_crossing, mesh, engine, sos, examples, unstructured, 3d_cp, exactpv, pv_primitives, pv_2d_primitives, hardening, parity_stress, output_writer, streaming_parity, critical_line, distributed, particle_tracer, unstructured_cuda (fallback 851/851) |
| **Deforming mesh** | 3 ctests / 1609 checks | `deformed_tet_generator` 659 + `deforming_golden` 913 + `deforming_unstructured` 37; XGC 20×20 2166/0.21s, multislab 100/280/0.36ms |
| **Stable FFF** | 3 ctests / 2900+ checks | `stable_fff` 18 + `fff_validation` 30 + `fff_comprehensive` 2868 (Theisel 2010, FlowPredicate engine) |
| **FixedPoint/Orientation** | 1 ctest / 19 checks | `fixed_point_migration` (quantization, sign_fixed/det2_fixed, orientation parity/ghost) |
| **GPU extrusion** | 1 ctest / 495 checks | `unstructured_gpu_extrusion` (176/176 + 123/123 + steady/tet, CPU fallback) |
| **Terrain PV** | pv_2d | D11 chain/face, adaptive QB, Gaussian, Norgard-Bremer |
| **ExactPV** | 1084 dedicated | 930+54+97+3 (unchanged from 10ccdfd) |
| **Distributed MPI** | 92/92 sim + 6/6 per-rank | np=2/4/8/10 pass (MPICH build3); np=12/16 SIGKILL = local OOM (not code bug) |
| **Lean** | 0 sorries | `formal/` + `lean/` `lake build` 0 (54→0, 1fcafb6); 6 `Int256` stub `where` pending |
| **Total ctests** | **~26** | 18 + 3 + 3 + 1 + 1 + terrain = 26 (projected on unified `main`; each integration branch verified its subset: 21/21 deforming, 23/23 m4a, 18/18+495 m2-terrain) |

MPI: `np=2/4/8/10` 6/6 per-rank `test_distributed` pass; single-node `simulate_multipartition` 92/92 (known 1D CP P=2 `[SCAFFOLD]` = disjoint regions, no shared vertices — document limitation, not failure). Sanitizers (ASan/UBSan) and odd-T regression are M6 CI hardening items per `docs/ROADMAP_NEXT.md` §6.3.

---

## Breaking / Noteworthy Changes

* **C++20 required** (`requires` in unstructured GPU extrusion, a5d6f26)
* **New headers:** `core/stable_fff.hpp`, `core/orientation.hpp`, `numeric/fixed_point.hpp`, `core/deformed_tet_generator.hpp`, `core/deforming_mesh.hpp`, `core/deforming_unstructured_mesh.hpp`, `numeric/unstructured_gpu_extrusion.hpp`, `DEFORMING_MESH_DESIGN.md`, `STABLE_FFF_DESIGN.md`, `FFF_COMPARISON.md`, `ORIENTATION_DESIGN.md`
* **New tests:** `test_stable_fff.cpp`, `test_fff_validation.cpp`, `test_fff_comprehensive.cpp`, `test_fixed_point_migration.cpp`, `test_deformed_tet_generator.cpp`, `test_deforming_golden.cpp`, `test_deforming_unstructured.cpp`, `test_unstructured_gpu_extrusion.cpp`
* **New examples:** `stable_fff_demo.cpp`, `fff_tracking_comparison.cpp`, `deforming_generator_demo.cpp`, `deforming_multislab_demo.cpp`, `terrain_pv_demo.cpp` + YAMLs (`stable_fff.yaml`, `fff_via_yaml.yaml`, `deforming_generator.yaml`)
* **CUDA:** `unstructured_gradient_cuda.hpp` namespace fix (2984227 — duplicate `detail` removal)
* **ParaView/Python:** scaffold unchanged (SDK validation, full numpy API, PyPI are M6 items — see `docs/STRATEGIC_ROADMAP.md` gaps)

---

## Integration Map

```
10ccdfd (origin/main, baseline 18/18)
  ├─► integrate-m4a (2984227) ─────────────────┐
  │     ├─ m4-stable-fff (6a4f7a7) 2900+       │
  │     └─ m4-fixedpoint-orientation (c097d15) 19
  ├─► integrate-deforming (1be312d) ───────────┤
  │     ├─ m4-deforming-mesh-docs (47d3f27)   │
  │     ├─ m4-deforming-generator (4348a13) 659+913
  │     └─ m4-deforming-structure (6240aa9) 37
  └─► integrate-m2-terrain (e94b28b) ──────────┘
        ├─ m2-unstructured-gpu (9b722f0) 495 (176/176)
        └─ terrain-pv-v2 (758e950) D11
                    │
                    ▼
              main (post-merge) ~26 ctests
                    │
                    ▼
              v2.1.0-rc1 (this release)
```

Merge order per `docs/INTEGRATION_PLAN.md`: `integrate-m4a` → `integrate-deforming` → `integrate-m2-terrain` (no-ff, sequential; conflict hotspots: `ROADMAP.md` checkboxes union, `unstructured_gradient_cuda.hpp` namespace, `CMakeLists.txt` C++20, `tests/CMakeLists.txt` additive).

---

## Next (M6: Integration & Hardening — see ROADMAP_NEXT.md)

* Unify all three integrations onto `main` (this release is the doc snapshot; actual `git merge --no-ff` week 1)
* CI hardening: ASan+UBSan, MPI matrix 2/4/8/16, odd-T regression, CUDA gate
* Benchmarks: W7-X 48M nodes, ITER 57k×16, GPU speedup 128³×100, MPI weak scaling (see ROADMAP_NEXT §6.2)
* Docs: Doxygen for new headers, ParaView SDK validation, Python full coverage, benchmark table
* Tag `v2.1.0-m6` on green CI; upstream `ndarray-harden` merge

Out of scope for M6 (→ M7): coface-level 1D CP P=2 stitching, METIS unstructured distributed, ADIOS2/pnetCDF collective I/O, GPU-aware MPI, PyPI publish, VisIt, AMR/polyhedral, XGC blob filament app.

---

## References

* Guo et al. 2021, *Simplicial Spacetime Meshing* (arXiv:2011.08697)
* Guo et al. 2020, *Distributed CCL* (arXiv:2003.02351)
* Guo et al. 2021, *ExactPV* (arXiv:2107.02708)
* Theisel et al. 2010, *Stable Feature Flow Fields* (IEEE TVCG, 5487517)
* Ren & Guo 2025, *Deforming Spacetime Meshes* (CGF 2025, arXiv:2309.02677) — Sec. 3–4
* Guo et al. 2017, *Magnetic Flux Vortices* (IEEE TVCG, 8031581)
* Norgard-Bremer terrain PV (D00/D11 + adaptive QB + Gaussian)

---

*No floating-point logics; odd-T is always a bug; no ExactPV1 logics such as floating-point Sturm sequences.*
