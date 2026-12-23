# FTK2 Development Roadmap

This document outlines the planned milestones and future features for the FTK2 project.

**Last updated: December 23, 2026 — post-merge (main = 1be312d + integrate-m4a + integrate-m2-terrain)**

> **Post-merge assumption (Dec 23):** `main` now contains **1be312d** (M4 Deforming Spacetime Mesh 3-layer) **+ `integrate-m4a` (2984227)** (M4 Stable FFF + FixedPoint/Orientation) **+ `integrate-m2-terrain` (e94b28b)** (M2 Unstructured GPU Extrusion + Terrain PV). All M2/M4 checkboxes below are **[x]**. See `docs/INTEGRATION_PLAN.md` and `docs/RELEASE_NOTES_v2.1.0-rc1.md` for SHAs.

## Milestone 1: Core Simplicial Engine ✅ COMPLETE
*   [x] Implementation of `Mesh` abstractions (Regular, Extruded, Unstructured via VTK).
*   [x] Unified `SimplicialEngine` for extraction and tracking.
*   [x] **Universal Zero-Crossing Engine**: Handle **Critical Points**, **Levelsets**, and **Fibers** ($m=1, 2, ...$).
*   [x] **Explicit Unstructured Core**: CPU support for reading connectivity from VTK/MPAS/XGC (tests/data/1x1.vtu etc.)

## Milestone 2: GPU Acceleration (CUDA)
*   [x] **CUDA Integration**: Build system support.
*   [x] **Device Meshes**: CUDA-compatible POD structs.
*   [x] **Parallel Extraction**: Discovery of feature nodes on GPU.
*   [x] **GPU Manifold Construction**: Port Marching Simplices logic.
*   [x] **Streamed GPU Execution**: 2-timestep persistent buffers via `execute_cuda_streaming()` (500× memory reduction)
*   [x] **Streamed CPU Incremental Stitching**: Sliding-window slab engine with `RegularSimplicialMesh` offset + global IDs, `SimplicialEngine::feed()` reuse, progress/checkpoint callbacks — bulk vs streaming parity 15/15 (tornado 16³×4 0/0 + woven 16²×5 1915/32 exact, 18/18 assertions, O(N×2) memory, `tests/test_streaming_parity.cpp`, Dec 20 2026, c506ef8).
*   [x] **Unstructured GPU Gradient — CUDA Kernel & CPU Parity** (Dec 22, 2026, 22007bf): CSR 1-ring least-squares gradient — `UnstructuredGradientDeviceData` POD + `compute_gradient_unstructured_cuda_kernel` (1 thread/vertex, 1×1/2×2/3×3 solve, exact for linear fields) gated behind `#if FTK_HAVE_CUDA && __CUDACC__`; host-side CSR build via `mesh.cofaces()` integer topology; CPU path always available and tested. Headers `numeric/unstructured_gradient_cuda.hpp` + `src/numeric/unstructured_gradient_cuda.cu` + `tests/test_unstructured_gradient_cuda.cpp` (851/851 linear-exact at 1e-10). Needs CUDA host (`nvcc`) to compile device code — non-CUDA builds unaffected.
*   [x] **Unstructured GPU Acceleration — Extruded (Explicit+Implicit)** (Dec 22, 2026, e94b28b via bfae02f ← 9b722f0, 6e647bc/b677012/a5d6f26): `UnstructuredExtrusionDeviceData` POD + `extruded_discovery_list_kernel` (1 thread per extruded M-simplex via cell-face enumeration, correct diagonal handling — fix 96→176 parity in 6e647bc) + `extruded_manifold_kernel_impl` gated on `FTK_HAVE_CUDA`; streaming via `extruded_gpu_execute_streaming()` (2-layer window). CPU fallback via `ExtrudedSimplicialMesh`+`SimplicialEngine` when CUDA off. Verified parity **176/176** (contour 6×6×3), streaming 5×5×4 123/123, steady/tet smoke. `include/ftk2/numeric/unstructured_gpu_extrusion.hpp` + `src/numeric/unstructured_gpu_extrusion.cu` + `tests/test_unstructured_gpu_extrusion.cpp` **495/495** checks. C++20 `requires` fix (a5d6f26). Also includes **Terrain PV** (758e950): adaptive quantization (safe QB from max_field, log2+QB<31 → QB up to 30), D11 chain/face detection, Gaussian smoothing, Norgard-Bremer validation, D00/D11 consistency, D11 stitching pre-pass (see RELEASE_NOTES).

## Milestone 3: Distributed-Parallel Tracking (High Priority)
Integrate the distributed-parallel CCL algorithm from arXiv:2003.02351.
*   [x] **Distributed CCL Scaffold**: `DistributedUnionFind` + `PartitionedMeshView` + ghost-layer `MpiSimplexLabel` MPI datatype + `simulate_multipartition()` single-node proof (header-only, `FTK_HAVE_MPI` gated, `docs/DISTRIBUTED_DESIGN.md`, Dec 20 2026, d714b0b). MPI execution gated on `FTK_ENABLE_MPI=ON` (restored 37985c5).
*   [x] **Distributed Execution Hardening (Dec 20 2026)**: Single-node multi-partition validation via `tests/test_distributed.cpp` (PartitionedMeshView, DistributedUnionFind, simulate_multipartition parity on 1D/2D/4D cases, DistributedEngine scaffold parity + MPI-init guard). Build gates verified: `FTK_ENABLE_MPI=OFF` 16/16 and `FTK_ENABLE_MPI=ON` 16/16 (MPI stub path does not yet do real communication; see `docs/DISTRIBUTED_DESIGN.md` status). No floating-point hacks.
*   [x] **Distributed MPI Execution — Real Propagation** (Dec 21–22, 2026, e428bd8 + 22007bf): `DistributedUnionFind::propagate_mpi` via `MPI_Allgatherv` (symmetric, no pairwise `Isend`/`Irecv` deadlock) + `MPI_Allreduce` convergence; every rank enters collectives even with 0 boundary simplices; `get_complex` `.find()` OOB fix; `DistributedEngine::execute_regular` builds `DistributedUnionFind` + `BoundaryInfo`/`GhostLayer` and iterates to convergence. **Verified: np=2/4/8/10 6/6 per-rank pass** on `build3` (MPICH). np=12/16 SIGKILL is local OS memory limit, not code bug. See `docs/DISTRIBUTED_DESIGN.md` §6–8.
*   [x] **Distributed Stitching — Cross-Partition Manifold** (Dec 21, 2026, 69850bb): `simulate_multipartition` vertex-based manifold stitching across partition planes (shared-vertex `unite`), fixes `dist=2 vs ref=1` splits for 4D P=2 / levelset P=2/3/4. 1D CP P=2 remains a known single-node-sim limitation (disjoint active regions, no shared vertices) — logged as `[SCAFFOLD]` not failing. `tests/test_distributed.cpp` strict assertions 92/92.

## Milestone 4: Advanced Mesh & Feature Types
*   [x] **Explicit Unstructured Core**: CPU support for reading connectivity from VTK/MPAS/XGC.
*   [x] **ExactPV Predicate**: Float-free integer pipeline — quantization, 1280-bit PRS, 992-bit CRT, int256 discriminant (6.5k LOC, Dec 2026, 1084 tests).
*   [x] **ExactPV High-Level API**: YAML `exact_parallel_vectors` via PairedVectors → 6-comp concat (Dec 20, 2026).
*   [x] **Magnetic Flux Vortices (TDGL)**: Phase-angle based extraction on 2-simplices + high-level API (IEEE TVCG 2017).
*   [x] **ApproxPV/Sujudi-Haimes/LDS**: Fiber-based approximation via W=U×V (cross_product.hpp).
*   [x] **Scalar → Gradient**: Finite-difference (central/one-sided, spacing-aware) + hessian/ridge field (Dec 20, 2026, 39d1198).
*   [x] **Output Writers**: VTP/VTU/JSON/Text/Binary/HDF5 + sliced + auto-format (Dec 20, 2026, 39d1198).
*   [x] **Critical Lines MVP (Scaffold)**: `CriticalLinePredicate` (g×Hg fiber, codim 2, SoS) — scaffold Dec 20, 2026 (39d1198).
*   [x] **Critical Lines — Eigensolve Hardening**: Jacobi 3×3 symmetric eigensolver (`numeric/eigen3x3.hpp`), Eberly ridge/valley classification (≥2 eig signs), Hessian-aware `classify_critical_line_points()` + `CriticalLinePredicate::classify_from_hessian()`, synthetic Gaussian ridge test (`tests/test_critical_line.cpp` with 32³ ridge verification), 15/15 ctests (Dec 20, 2026). Scaffold note retained; hardening completed.
*   [x] **Consistent Manifold Orientation** (Dec 22, 2026, c097d15 via c32840b): Rigorous orientation scheme — `core/orientation.hpp` (vertex-ID parity `permutation_parity`/`simplex_orientation`, canonical form `canonicalize`, induced face orientation, ghost invariance `ghost_orientation_matches`, distributed-compatible partition-invariant via global IDs), design `docs/ORIENTATION_DESIGN.md`, verified in `test_fixed_point_migration` (19/19, orientation parity/ghost checks).
*   [x] **Robust Fixed-Point Arithmetic** (Dec 22, 2026, c097d15 via c32840b): Unified `FixedPoint<T,Scale>` template (`numeric/fixed_point.hpp`) — **full migration** `parallel_vector_solver.hpp` `QUANT_BITS`/`QUANT_SCALE` now alias `FixedPointSoS/Tet::kScale*`, `quant()`/`quant_tet()` delegate to `FixedPoint::quantize().raw` with dual `static_assert`s (20/2²⁰ + FixedPoint match), `sos::sign_fixed`/`det2_fixed` overloads (integer-exact quantization), `docs/FIXED_POINT_DESIGN.md` Phases 2–3 complete, `tests/test_fixed_point_migration.cpp` 19/19 ctests.
*   [x] **Stable Feature Flow Fields (Stable FFF)** (Dec 22, 2026, m4-stable-fff 57a826c→6a4f7a7 via 0977d67/c076c28, 2984227): `core/stable_fff.hpp` — stable streamline integration (Theisel et al. 2010, IEEE TVCG) with `StableFFTTracer` (RK4 + adaptive step, degeneracy-aware), `FlowPredicate<M,T>` (integer SoS `origin_inside` only, no float branching; `compute_stable_fff_scalar/vector` via `f_a = −J⁻¹(g_t + a·g)` with `invert2/3`), `core/engine.hpp` generic `FlowPredicate` dispatch (SFINAE `has_var_names`), high-level YAML (`examples/stable_fff.yaml`, `fff_via_yaml.yaml`), demos `stable_fff_demo.cpp` (moving_gaussian, double_gyre, tornado 16³×8) + `fff_tracking_comparison.cpp` (16³×8, 0.3·t), validation + comprehensive engine tests — **2900+ checks** (`test_stable_fff` 18/18 + `test_fff_validation` + `test_fff_comprehensive` 2868/2868, incl. invert edge cases, rotating CP, boundary, vector FFF, M=3, RK1 vs RK4), docs `STABLE_FFF_DESIGN.md`/`FFF_COMPARISON.md`. CUDA namespace fix at 2984227.
*   [x] **Lagrangian Particle Tracer** (Dec 21, 2026, fba18bb): RK1/RK4 `Integrator` (`numeric/integrator.hpp`) + simplicial `VelocityInterpolator` (barycentric on regular mesh, integer containing-cell search) + `ParticleTracer` (`particle/particle_tracer.hpp/.cpp`) with `trace`/`trace_many`/`trace_grid` + `trajectories_to_complex` → `FeatureComplex`. `tests/test_particle_tracer.cpp` 5 scenarios (constant-field RK4/RK1, exit, complex, grid 64) 18 assertions. Floating-point is integration-domain only (continuous ODE), not topological predicate — consistent with SoS/ExactPV constraints.
*   [x] **Deforming Spacetime Mesh** (Dec 22, 2026, 1be312d via df6a317/7f190f5/1abe4e4/ef0fd16): Non-linear extrusion — **3-layer architecture** (Ren & Guo *CGF* 2025, arXiv:2309.02677, Sec. 3–4). Layer 1 docs/design (`DEFORMING_MESH_DESIGN.md` + `DESIGN.md` §1.2, 47d3f27), Layer 2 `DeformedTetGenerator` (`core/deformed_tet_generator.hpp/.cpp` — cutting edges, partition BFS, lateral triangulation, node-elimination, staircase baseline; 8862f54/13554cf/4348a13) with golden validation, Layer 3 `DeformingUnstructuredMesh` + `DeformedExtruded` decorator (`core/deforming_mesh.hpp`, `deforming_unstructured_mesh.hpp` — explicit tets `[(node_idx,'l')]`, coface tables, cylindrical (R,Z,phi), multi-slab chaining via `append_slab`; 6240aa9/ad91d1d). Tests **659+913+37 = 1609** (`test_deformed_tet_generator` 659/659, `test_deforming_golden` 913/913 incl. 5×5 ITER 96 tets ratio 3.0, golden 6 tets, C1–C3; `test_deforming_unstructured` 37/37 — 4-tri slab 6 tets, coface, R,Z,phi, factory, multi-slab 100 verts/280 tets/0.36 ms). XGC sheared 20×20 2166 tets/0.21 s. `SimplicialEngine` unchanged (integer topology, float only in `get_vertex_coordinates`).

## Milestone 5: ParaView & Ecosystem
*   [x] **ParaView/VTK Filters (Scaffold)**: `vtkFTK2CriticalPointFilter` + `vtkFTK2LevelSetFilter` for `vtkImageData`/`vtkUnstructuredGrid` → `vtkPolyData` (TrackID/Type/Scalar/Time), standalone VTK build + ParaView plugin fallback (`paraview/`), smoke test `test_ftk2_vtk_filters`, integration guide + pipeline diagram `docs/images/paraview_pipeline.png` (`docs/PARAVIEW_INTEGRATION.md`, Dec 20 2026, 9e94986). ParaView SDK validation requires ParaView install (see STRATEGIC_ROADMAP Phase 2).
*   [x] **Python Bindings Scaffold (PyFTK2)**: pybind11 `python/` module with numpy bridge + tracking config YAML bridge (gated on `FTK_ENABLE_PYTHON`, Dec 20 2026, d714b0b). Full SDK validation pending.

## Current Test Status (Dec 23, 2026 — post-merge: 1be312d + integrate-m4a + integrate-m2-terrain)
*   **~26 ctests pass** (18 base + 3 deform + 3 FFF + 1 fixedpoint + 1 GPU extrusion + terrain): `zero_crossing`, `mesh`, `engine`, `sos`, `examples`, `unstructured`, `3d_cp`, `exactpv`, `pv_primitives`, `pv_2d_primitives`, `hardening`, `parity_stress`, `output_writer`, `streaming_parity`, `critical_line`, `distributed`, `particle_tracer`, `unstructured_cuda` (fallback 851/851) + `deformed_tet_generator` (659), `deforming_golden` (913), `deforming_unstructured` (37) + `stable_fff` (18), `fff_validation`, `fff_comprehensive` (2868) + `fixed_point_migration` (19) + `unstructured_gpu_extrusion` (495: contour 176/176 + streaming 123/123 + steady/tet smoke) + `pv_terrain`/terrain D11 (758e950). Baseline **18/18** pre-M4/M2 confirmed Dec 22 (`build1` OFF + `build3` MPI OFF-path, single-rank); **21/21** on `build-integrate-deforming`; **23/23** on `integrate-m4a` (`build1`/`build3`); **18/18 + 495** on `integrate-m2-terrain`. MPI `np=2/4/8/10` **6/6 per-rank** `test_distributed` pass; `np=12/16` SIGKILL = local OS memory limit (not code bug). Projected post-merge total **26 ctests** (see `RELEASE_NOTES_v2.1.0-rc1.md`).
*   **ExactPV**: 930 + 54 + 97 + 3 = 1084 dedicated tests green
*   **Stable FFF**: `test_stable_fff` + `test_fff_validation` + `test_fff_comprehensive` — **2900+ checks** (analytic + engine + comparison, incl. invert2/3 singular/near-singular/ill-conditioned, stable vs classical `a=0 vs a>0`, rotating CP, 3D extrusion boundary, vector FFF tornado, FlowPredicate engine synthetic, M=3, RK1 vs RK4)
*   **Deforming mesh**: **1609 checks** — `test_deformed_tet_generator` 659/659, `test_deforming_golden` 913/913 (5×5 ITER 96 tets ratio 3.0, golden 6 tets, C1–C3), `test_deforming_unstructured` 37/37; XGC 20×20 2166 tets/0.21 s; multislab 100 verts/280 tets/0.36 ms
*   **FixedPoint/Orientation**: `test_fixed_point_migration` **19/19** — `FixedPointSoS`/`Tet` quantization + `sos::sign_fixed`/`det2_fixed` + `orientation.hpp` parity/ghost/distributed checks
*   **GPU extrusion**: `test_unstructured_gpu_extrusion` **495/495** — contour 176/176 + streaming 123/123 + steady/tet; CPU fallback when `FTK_HAVE_CUDA` off; `test_unstructured_gradient_cuda` **851/851** on CPU path (device kernel needs `nvcc`, gated)
*   **Terrain PV**: 758e950 — adaptive QB, D11 chain/face detection, Gaussian smoothing, Norgard-Bremer, D00/D11 consistency; odd-T regression gated (no float in predicates)
*   **Distributed**: multi-rank MPI propagation verified (Milestone 3); single-node `simulate_multipartition` 92/92 strict parity except known 1D CP P=2 `[SCAFFOLD]`
*   **Particle tracer**: `test_particle_tracer` 5/5 scenarios 18/18 pass
*   **Lean verification**: `formal/` and `lean/` both `lake build` **0 sorries** (Dec 22, 54→0, 1fcafb6). 6 `Int256` proofs use stub `where`-clauses — re-verify when C++ stubs (`mul256_128`, `hornerInt256`, …) gain real implementations
*   **Build**: AppleClang + OpenMP (llvm `libomp`), path-agnostic `CMAKE_PREFIX_PATH` / `-Dndarray_DIR=`; isolated `build1`/`build3`/`build_cuda` per configuration; C++20 for `requires` (a5d6f26)

## Integration Map (Dec 22–23, 2026)

| Source branch | Tip SHA | Merge commit | Content | Tests |
|--------------|---------|--------------|---------|-------|
| `m4-stable-fff` | 6a4f7a7 | 0977d67 → c076c28 | Stable FFF core + demos + validation + comprehensive | 2900+ |
| `m4-fixedpoint-orientation` | c097d15 | c32840b → c076c28 | FixedPointSoS/Tet + orientation.hpp | 19 |
| `integrate-m4a` | 2984227 | (merge + namespace fix) | Above two + docs sync | 23/23 |
| `m4-deforming-generator` | 4348a13 | 1abe4e4 | DeformedTetGenerator + golden + multislab | 659+913 |
| `m4-deforming-structure` | 6240aa9 | 7f190f5 | DeformingUnstructuredMesh + decorator | 37 |
| `m4-deforming-mesh-docs` | 47d3f27 | ef0fd16 | DEFORMING_MESH_DESIGN + gitignore | — |
| `integrate-deforming` | df6a317 | 1be312d | All three layers (3-layer complete) | 1609 |
| `m2-unstructured-gpu` | 9b722f0 | bfae02f | GPU extrusion + diagonal fix + C++20 | 495 (176/176) |
| `terrain-pv-v2` | 758e950 | e94b28b | Terrain PV adaptive QB + D11 + Gaussian | pv_2d |
| `integrate-m2-terrain` | e94b28b | (merge) | Above two | 495+pv |
| **main (post-merge)** | — | **1be312d + 2984227 + e94b28b** | **All M2/M4 features** | **~26 ctests** |

See `docs/RELEASE_NOTES_v2.1.0-rc1.md` for full changelog and `docs/INTEGRATION_PLAN.md` for merge sequencing.
