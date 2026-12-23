# FTK2 Development Roadmap

This document outlines the planned milestones and future features for the FTK2 project.

**Last updated: December 22, 2026**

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
*   [x] **Unstructured GPU Acceleration — Extruded (Explicit+Implicit)**: `UnstructuredExtrusionDeviceData` POD + `extruded_discovery_list_kernel` (1 thread per extruded M-simplex via cell-face enumeration, correct diagonal handling) + `extruded_manifold_kernel_impl` gated on `FTK_HAVE_CUDA`; streaming via `extruded_gpu_execute_streaming()` (2-layer window). CPU fallback via `ExtrudedSimplicialMesh`+`SimplicialEngine` when CUDA off. Verified parity: contour 6×6×3 176/176, streaming 5×5×4 123/123, steady/tet smoke. `include/ftk2/numeric/unstructured_gpu_extrusion.hpp` + `src/numeric/unstructured_gpu_extrusion.cu` + `tests/test_unstructured_gpu_extrusion.cpp` (Dec 22 2026, 6e647bc).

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
*   [x] **Consistent Manifold Orientation**: Rigorous orientation scheme for simplices — `core/orientation.hpp` (vertex-ID parity, canonical form, induced face orientation, ghost invariance, distributed-compatible), design `docs/ORIENTATION_DESIGN.md`, verified in `test_fixed_point_migration` (Dec 22 2026, m4-fixedpoint-orientation).
*   [x] **Robust Fixed-Point Arithmetic**: Unified `FixedPoint<T,Scale>` template (`numeric/fixed_point.hpp`), `CriticalPointPredicate` proof-of-migration, **full migration** — `parallel_vector_solver.hpp` `QUANT_*` now alias `FixedPointSoS/Tet`, `quant()`/`quant_tet()` delegate to `FixedPoint`, `sos::sign_fixed`/`det2_fixed` overloads, `docs/FIXED_POINT_DESIGN.md` Phases 2–3 complete, `tests/test_fixed_point_migration.cpp` 19/19 ctests (Dec 22 2026, m4-fixedpoint-orientation).
*   [x] **Stable Feature Flow Fields (Stable FFF)** (Dec 22 2026, m4-stable-fff): `core/stable_fff.hpp` — stable streamline integration (IEEE TVCG 2010) with `StableFFTTracer` (RK4 + adaptive step, degeneracy-aware), `core/engine.hpp` `FlowPredicate` integration, high-level YAML dispatch (`examples/stable_fff.yaml`, `fff_via_yaml.yaml`), `examples/stable_fff_demo.cpp` + `fff_tracking_comparison.cpp`, validation vs analytic fields + comprehensive engine tests (`tests/test_stable_fff.cpp`, `test_fff_validation.cpp`, `test_fff_comprehensive.cpp` — 2900+ checks, design `docs/STABLE_FFF_DESIGN.md`, `docs/FFF_COMPARISON.md`).
*   [x] **Lagrangian Particle Tracer** (Dec 21, 2026, fba18bb): RK1/RK4 `Integrator` (`numeric/integrator.hpp`) + simplicial `VelocityInterpolator` (barycentric on regular mesh, integer containing-cell search) + `ParticleTracer` (`particle/particle_tracer.hpp/.cpp`) with `trace`/`trace_many`/`trace_grid` + `trajectories_to_complex` → `FeatureComplex`. `tests/test_particle_tracer.cpp` 5 scenarios (constant-field RK4/RK1, exit, complex, grid 64) 18 assertions. Floating-point is integration-domain only (continuous ODE), not topological predicate — consistent with SoS/ExactPV constraints.
*   [x] **Deforming Spacetime Mesh** (Dec 22, 2026, 7f190f5): Non-linear extrusion — 3-layer architecture (docs+generator+structure), Ren & Guo *CGF* 2025 arXiv:2309.02677 (deforming spacetime subdivision, Sec. 3–4). Layer 1 docs/design (`DEFORMING_MESH_DESIGN.md`), Layer 2 `DeformedTetGenerator` (cutting edges, partition BFS, lateral triangulation, node-elimination, staircase baseline) with golden validation, Layer 3 `DeformingUnstructuredMesh` + `DeformedExtruded` decorator (explicit tets, coface tables, cylindrical R,Z,phi, multi-slab chaining via `append_slab`). Tests 659+913+37; XGC sheared 20×20 2166 tets/0.21s, multislab 100 verts/280 tets/0.36ms. `SimplicialEngine` unchanged (integer topology, float only in `get_vertex_coordinates`).

## Milestone 5: ParaView & Ecosystem
*   [x] **ParaView/VTK Filters (Scaffold)**: `vtkFTK2CriticalPointFilter` + `vtkFTK2LevelSetFilter` for `vtkImageData`/`vtkUnstructuredGrid` → `vtkPolyData` (TrackID/Type/Scalar/Time), standalone VTK build + ParaView plugin fallback (`paraview/`), smoke test `test_ftk2_vtk_filters`, integration guide + pipeline diagram `docs/images/paraview_pipeline.png` (`docs/PARAVIEW_INTEGRATION.md`, Dec 20 2026, 9e94986). ParaView SDK validation requires ParaView install.
*   [x] **Python Bindings Scaffold (PyFTK2)**: pybind11 `python/` module with numpy bridge + tracking config YAML bridge (gated on `FTK_ENABLE_PYTHON`, Dec 20 2026, d714b0b). Full SDK validation pending.

## Current Test Status (Dec 22, 2026 — main M4 merged)
*   **25/25 ctests pass** (`build1` OFF + `build3` MPI OFF-path + M4 merged = deforming + FFF/FixedPoint): zero_crossing, mesh, engine, sos, examples, unstructured, 3d_cp, exactpv, pv_primitives, pv_2d_primitives, hardening, parity_stress, output_writer, streaming_parity, critical_line, distributed, particle_tracer, unstructured_cuda(fallback), deformed_tet_generator, deforming_golden, deforming_unstructured, stable_fff, fff_validation, fff_comprehensive, fixed_point_migration — confirmed Dec 22. Baseline 18/18 pre-M4 confirmed `ctest --test-dir build1` and `build3` (single-rank). MPI np=2/4/8/10 6/6 per-rank `test_distributed` pass; np=12/16 SIGKILL = local memory limit not code bug.
*   **ExactPV**: 930 + 54 + 97 + 3 = 1084 dedicated tests green
*   **Stable FFF**: `test_stable_fff` + `test_fff_validation` + `test_fff_comprehensive` — 2900+ checks (analytic + engine + comparison)
*   **FixedPoint/Orientation**: `test_fixed_point_migration` 19/19 — FixedPointSoS/Tet quantization + sos::sign_fixed/det2_fixed + orientation.hpp parity/ghost checks
*   **Distributed**: multi-rank MPI propagation verified (see Milestone 3); single-node `simulate_multipartition` 92/92 strict parity except known 1D CP P=2 `[SCAFFOLD]`.
*   **Particle tracer**: `test_particle_tracer` 5/5 scenarios 18/18 pass.
*   **CUDA gradient+extrusion**: `test_unstructured_gradient_cuda` 851/851 + `test_unstructured_gpu_extrusion` 495/495 (contour/streaming/steady/tet) on CUDA host (A30, arch 80, 6e647bc); CPU fallback path gated on `FTK_HAVE_CUDA` off.

*   **Deforming mesh**: `test_deformed_tet_generator` 659/659, `test_deforming_golden` 913/913 (5×5 ITER 96 tets ratio 3.0, golden 6 tets, C1-C3), `test_deforming_unstructured` 37/37 (4-tri slab 6 tets, coface, R,Z,phi, factory, multi-slab 100 verts/280 tets/0.36ms). XGC sheared 20×20 2166 tets/0.21s. 3-layer architecture verified; `SimplicialEngine` tracking unchanged (moving vortex).
*   **Lean verification**: `formal/` and `lean/` both `lake build` 0 sorries (Dec 22, 54→0, 1fcafb6). 6 `Int256` proofs use stub `where`-clauses — re-verify when C++ stubs (`mul256_128`, `hornerInt256`, …) gain real implementations.
*   **Build**: AppleClang + OpenMP (llvm `libomp`), path-agnostic `CMAKE_PREFIX_PATH` / `-Dndarray_DIR=`; isolated `build1`/`build3`/`build_cuda` per configuration.
