# FTK2: Technical Design Specification

This document provides a deep dive into the engineering principles and algorithmic strategies of FTK2.

**Last updated: December 23, 2026 — post-merge (1be312d + 2984227 + e94b28b); reflects Deforming 3-layer + Stable FFF velocity field**

## 1. The Unified Mesh Interface (`Mesh`)

The `Mesh` class is the foundational topological abstraction of FTK2. It defines the "Space" in which features live, regardless of the underlying grid type.

### 1.1 Regular Simplicial Mesh (Implicit)
For regular hypercubic grids, we implement an implicit simplicial subdivision based on Kuhn's Triangulation.
*   **Implicit Connectivity**: Vertices, edges, and faces are computed using bitwise operations and permutations of grid indices.
*   **Memory Efficiency**: Zero bytes are stored for the mesh topology; it is entirely algorithmic.
*   **Dimensionality**: Supports $n$-dimensional grids ($d$) plus a temporal dimension ($+1$).

### 1.2 Extruded & Deforming Simplicial Mesh — 3-Layer Architecture

For unstructured meshes (e.g., VTK tetrahedra, XGC, MPAS), FTK2 uses a hybrid explicit-implicit approach.
*   **Explicit Spatial Topology**: The base mesh stores raw connectivity and coordinate tables.
*   **Implicit Temporal Extrusion**: Spacetime connectivity is computed on-the-fly to minimize memory overhead. A spatial $d$-simplex is extruded into $d+1$ spacetime $(d+1)$-simplices.
*   **Unstructured GPU Strategy**: CUDA kernels utilize Read-Only caches for spatial connectivity while performing temporal extrusion entirely in-thread. M2 GPU extrusion (`numeric/unstructured_gpu_extrusion.hpp`, 2984227/e94b28b) adds `UnstructuredExtrusionDeviceData` POD + `extruded_discovery_list_kernel` (1 thread per extruded M-simplex via cell-face enumeration, correct diagonal handling, parity 176/176) + `extruded_manifold_kernel_impl` + `extruded_gpu_execute_streaming()` (2-layer window); C++20 `requires` (a5d6f26); 495 checks (`test_unstructured_gpu_extrusion`).
*   **Deforming Spacetime — 3-layer architecture** (Ren & Guo, CGF 2025 / arXiv:2309.02677, 1be312d df6a317):
    *   *Layer 1 — Docs/Design* (`DEFORMING_MESH_DESIGN.md`, `DESIGN.md` §1.2, 47d3f27/ef0fd16): paper Sec. 3–4 mapping of deforming space = series of 2D triangulations along `phi` with next-node connectivities approximating magnetic field lines; multi-slab chaining concept (shared interface planes, deduplication, Steiner-free).
    *   *Layer 2 — DeformedTetGenerator* (`core/deformed_tet_generator.hpp/.cpp`, 8862f54/13554cf/4348a13): divide-and-conquer tetrahedralization consuming two 2D triangulations + `next_nodes` mapping → Steiner-free tetrahedra as `[(node_idx,'l'), ...]` (paper Sec. 4). Implements cutting edges, partition BFS, lateral triangulation, node-elimination, staircase baseline (6 tets golden). Tests 659 (`test_deformed_tet_generator`) + 913 golden (`test_deforming_golden`: 5×5 ITER 96 tets ratio 3.0, golden 6 tets, C1–C3). Performance: XGC sheared 20×20 2166 tets/0.21s.
    *   *Layer 3 — DeformingUnstructuredMesh + DeformedExtruded decorator* (`core/deforming_mesh.hpp` 115 LOC, `core/deforming_unstructured_mesh.hpp` 117 LOC, 6240aa9/7f190f5/ad91d1d): **arbitrary-topology** explicit tetrahedral mesh (every tet explicit), coface tables, global/stable vertex IDs; cylindrical `(R,Z,phi)` where `phi` is toroidal/extruded axis; `DeformingUnstructuredMesh` for true XGC/MPAS multi-slab (topology may change between layers) vs `DeformedExtrudedSimplicialMesh` for regular/fixed-topology (ITER tokamak identical mesh per plane — topology = `ExtrudedSimplicialMesh` Kuhn prism, only geometry deforms). Multi-slab chaining via `append_slab` (independent slab tetrahedralizations sharing interface planes); 37 checks (`test_deforming_unstructured`: 4-tri slab 6 tets, coface, R,Z,phi, factory, multi-slab 100 verts/280 tets/0.36ms).
    *   **Feature tracking on deforming mesh**: Topology is **fixed (integer)** — global/stable IDs, cell adjacency coface tables — while geometry deforms per-layer. `SimplicialEngine` tracks features (critical points `m=2`, isosurfaces `m=1`, flux surfaces Psi colored by delta_Phi as in Sec. 5) unchanged: integer topology, float only in `get_vertex_coordinates()`. The tetrahedral mesh provides fast invertible linear interpolation inside tets, replacing expensive field-line-following interpolation. See `DEFORMING_MESH_DESIGN.md` for full design.

### 1.3 Velocity Field & Stable Feature Flow Fields (Stable FFF)

FTK2 v2.1.0-rc1 couples the simplicial engine to a **continuous velocity field** for robust feature tracking in noisy or under-resolved data (Milestone 4, Theisel et al. 2010, IEEE TVCG 5487517; `core/stable_fff.hpp`, 57a826c→6a4f7a7 via 0977d67/c076c28).

*   **VelocityInterpolator** (`numeric/integrator.hpp` + particle layer): barycentric interpolation on regular simplicial mesh with integer containing-cell search; provides `v(x,t)` inside any spacetime simplex. Used by both `ParticleTracer` (fba18bb) and `StableFFTTracer`.
*   **ParticleTracer** (`particle/particle_tracer.hpp/.cpp`, fba18bb): RK1/RK4 `Integrator` + `trace`/`trace_many`/`trace_grid` + `trajectories_to_complex` → `FeatureComplex` (5 scenarios, 18/18 in `test_particle_tracer`). Floating-point is **integration-domain only** (continuous ODE), not topological predicate — consistent with SoS/ExactPV constraints (CLAUDE.md).
*   **Stable FFF velocity field** (`core/stable_fff.hpp`): given scalar field `g(x,t)` and its spatio-temporal derivatives (`∇g`, `H`, `g_t`), the stable feature flow field is `f_a = −J⁻¹(g_t + a·g)` where `a` is the stabilization strength (Theisel Eq. 6). Implemented as `compute_stable_fff_scalar/vector` with `invert2/3` (analytic 2×2/3×3). Classical FFF (`a=0`) recovers the standard feature flow; stable `a>0` converges toward true features even when perturbed.
*   **FlowPredicate<M,T>** (`core/engine.hpp` via 9d93107): integer SoS `origin_inside` only (no float branching) — the predicate's `operator()` checks `f_a` zero-crossing on `k`-simplices; `SimplicialEngine` dispatches via SFINAE `has_var_names` trait (generic fallback for predicates with `var_names[M]`). YAML high-level API: `examples/stable_fff.yaml`, `fff_via_yaml.yaml` → `feature: stable_fff` through `PairedVectors` path.
*   **StableFFTTracer**: wraps `ParticleTracer`/RK4 with adaptive step and degeneracy-aware `StableFFFIntegrator`; drives `test_stable_fff` (invert helpers, FFF velocity, moving Gaussian, stable correction, predicate, tracer) + `test_fff_validation` + `test_fff_comprehensive` (12 groups: invert2/3 singular/near-singular/ill-conditioned roundtrip, stable vs classical `a=0 vs a>0`, rotating CP, boundary 3D extrusion, vector FFF tornado, FlowPredicate engine synthetic single-zero/no-zero/sin, M=3 direct, RK1 vs RK4) — **2900+ checks**.
*   **Demos:** `examples/stable_fff_demo.cpp` (moving_gaussian, double_gyre, tornado 16³×8) + `fff_tracking_comparison.cpp` (16³×8, 0.3·t vs classical); docs `STABLE_FFF_DESIGN.md` + `FFF_COMPARISON.md`.

### 1.4 Fixed-Point & Orientation (Robustness)

*   **FixedPoint** (`numeric/fixed_point.hpp`, c097d15/c32840b): `FixedPoint<T,Scale>` template unifying quantization — `parallel_vector_solver.hpp` `QUANT_BITS`/`QUANT_SCALE` now alias `FixedPointSoS/Tet::kScale*` (20/2²⁰ + 16/2¹⁶ split), `quant()`/`quant_tet()` delegate to `FixedPoint::quantize().raw` with dual `static_assert`s; `sos::sign_fixed`/`det2_fixed` integer-exact overloads (keep double `Q` compat); Phases 2–3 in `FIXED_POINT_DESIGN.md` complete; `test_fixed_point_migration` 19/19.
*   **Orientation** (`core/orientation.hpp`, c097d15): `permutation_parity`, `simplex_orientation`, `canonicalize`, `induced_face_orientation`, `are_consistently_oriented`, `ghost_orientation_matches`, `canonicalize_manifold` — integer parity only via vertex-ID parity (no geometry), partition-invariant via global IDs, distributed-compatible; design `ORIENTATION_DESIGN.md`; verified in `test_fixed_point_migration`.

## 2. The Unified Simplicial Engine

The engine unifies extraction and tracking into a single pass that transforms a **Spacetime Mesh ($M$)** into a **Feature Simplicial Complex ($C$)**.

### 2.1 Tracing Intersections in Any Dimension
Features are defined by a set of $m$ equations. The engine searches for these features in all $m$-dimensional simplices.

| Feature Type | Plain Language | Equations ($m$) | Spacetime Dim ($d+1$) | Manifold Dim ($k = d+1-m$) | Resulting Track |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **Critical Point** | Zeros of a vector field | $d$ | $d+1$ | 1 | **1D Curve (Line)** |
| **Levelset** | Points where field = constant | 1 | $d+1$ | $d$ | **$d$-D Manifold** |
| **Fiber** | Intersection of two levelsets | 2 | $d+1$ | $d-1$ | **$(d-1)$-D Manifold** |

**Specific Examples:**
*   **2D Levelset Track**: A moving curve in 2D space traces a **2D Surface** in 3D spacetime.
*   **3D Levelset Track**: A moving surface in 3D space traces a **3D Volume** in 4D spacetime.
*   **3D Fiber Track**: The intersection of two moving surfaces in 3D (a moving curve) traces a **2D Surface** in 4D spacetime.

### 2.2 Connecting Features Across Spacetime
*   **Extraction ($m$):** Nodes are extracted from all $m$-dimensional simplices of the mesh.
*   **Manifold Construction ($m+1, m+2, ...$):** Feature nodes are connected to form edges, triangles, and higher-order simplices based strictly on the topology of the mesh.
*   **Distributed Parallelism**: `DistributedUnionFind` + `PartitionedMeshView` + `propagate_mpi` via `MPI_Allgatherv` + `MPI_Allreduce` convergence (M3, e428bd8/22007bf/69850bb) — **verified np=2/4/8/10 6/6 per-rank pass** (MPICH, `build3`); `simulate_multipartition` vertex-based stitching (92/92, known 1D CP P=2 `[SCAFFOLD]` limitation — disjoint active regions, no shared vertices — logged not failing). See `DISTRIBUTED_DESIGN.md` §6–8. Future: async `Iprobe` pipeline for P>32 (ROADMAP_NEXT).

## 3. Predicate Layer (Mathematical Kernels)

### 3.1 Universal Zero-Crossing Solver
Solves $f(x)=0$ on a $k$-simplex using linear interpolation and robust **Simulation of Simplicity (SoS)** tie-breaking. Extended with `sos::sign_fixed`/`det2_fixed` fixed-point overloads (c097d15) for integer-exact quantization.

### 3.2 Exact Analytical Parallel Vectors (ExactPV)
Analytical cubic rational solver for exact parallel vector tracking (arXiv:2107.02708). Quantization now delegates to `FixedPoint` (no float logic); 1084 tests.

### 3.3 Stable Feature Flow Fields — Velocity Field Predicate
Stable streamline integration (`stable_fff.hpp`, Theisel 2010): `f_a = −J⁻¹(g_t + a·g)` with `invert2/3`, `FlowPredicate` (integer SoS `origin_inside`), `StableFFTTracer` (RK4 adaptive, degeneracy-aware). See §1.3 and `STABLE_FFF_DESIGN.md`. 2900+ checks.

### 3.4 Deforming Mesh Predicates
Predicates operate unchanged on deforming meshes — topology is integer; `get_vertex_coordinates()` supplies deforming geometry per-layer; linear interpolation inside tets. See §1.2 and `DEFORMING_MESH_DESIGN.md`. 1609 checks.

## 4. Data Abstraction Layer (`ndarray`)
Zero-copy data flow leveraging `ftk::ndarray_stream`. YAML-driven `ndarray` streams (NetCDF/HDF5/ADIOS2/VTK) + `get_ref()` zero-copy contract; VTU unstructured + deforming multi-slab via `DeformingUnstructuredMesh`. Sliding-window streaming: `SimplicialEngine::feed()` with `RegularSimplicialMesh` offset + global IDs, `execute_cuda_streaming()` 2-step buffers (500× memory reduction), `extruded_gpu_execute_streaming()` for unstructured GPU.

## 5. GPU Acceleration Strategy
Static polymorphism and lightweight device-mesh structs for CUDA/HIP.
*   **Regular GPU**: discovery + marching simplices + streamed execution (`execute_cuda_streaming`).
*   **Unstructured GPU**: 1-ring least-squares gradient (`UnstructuredGradientDeviceData`, 851/851) + extrusion explicit+implicit (`UnstructuredExtrusionDeviceData`, parity 176/176, 495 checks) — both gated on `FTK_HAVE_CUDA && __CUDACC__` with CPU fallback. C++20 `requires`, `nvcc` arch 80.

## 6. Slicing and Visualization
*   **Slicing**: Intersection of spacetime manifolds with $t=T$.
*   **ParaView Integration**: Export to `.vtu` and `.vtp` files. `vtkFTK2CriticalPointFilter` + `vtkFTK2LevelSetFilter` (`paraview/`), smoke `test_ftk2_vtk_filters`, `PARAVIEW_INTEGRATION.md` + `images/paraview_pipeline.png`. SDK validation pending (ParaView 5.11+, M6 CI item).
*   **Output Writers**: VTP/VTU/JSON/Text/Binary/HDF5 + sliced + auto-format (`output_writer`, 2026).
