# Deforming Spacetime Mesh — Design Document

**Milestone 4.2: Advanced Mesh Support — Deforming Spacetime Meshes**
**Status:** Design phase (Dec 2026) · Three-layer architecture, parallel implementation in progress
**References:** [arXiv:2309.02677](https://arxiv.org/abs/2309.02677) (non-linear extrusion), Ren et al. *CGF* 2025 (deforming unstructured spacetime subdivision), [Guo et al. TVCG 2021](https://arxiv.org/abs/2011.08697) (simplicial spacetime framework)

---

## 1. Motivation

Real-world scientific datasets often live on grids whose geometry evolves over time:

- **Fusion / XGC:** blob filaments are tracked on a field-aligned mesh whose flux surfaces deform.
- **Climate / MPAS-Ocean:** moving fronts and eddies on an unstructured spherical mesh.
- **ALE simulations:** the spatial mesh itself is remapped or advected each timestep.

FTK's original model — a single static spatial mesh extruded linearly in time — cannot represent these cases. The deforming spacetime extension fixes the *topology* (cell connectivity) and lets the *geometry* (vertex coordinates) vary per timestep, producing spacetime cells that are no longer simple prisms.

```
Linear extrusion:          Non-linear (deforming) extrusion:

  t+1  o----o               t+1  o----o  <- displaced
        |    |                      \    \   (faces are
  t    o----o                 t    o----o     non-planar)
```

---

## 2. Core Principle: Decouple Topology from Geometry

All three layers share one invariant (arXiv:2309.02677, S3):

> **Topology is integer; geometry is float. Topological decisions never branch on floating-point values.**

Concretely:

| Concern              | Representation          | Decides                          |
|----------------------|-------------------------|----------------------------------|
| Simplex identity      | `uint64_t` vertex IDs   | `iterate_simplices`, `cofaces`   |
| Coface / face lookup  | sorted `Simplex` + LUTs | manifold stitching, `UnionFind`  |
| Vertex position       | `double` coordinates    | `get_vertex_coordinates()` only  |
| Field values          | `ftk::ndarray` scalars  | predicates via SoS / FixedPoint  |

A mesh that violates this separation can produce odd-T counts or spurious holes. Deforming geometry may warp where a feature lands numerically, but it must never change *which* simplex claims the feature (SoS tie-breaking) or *which* cofaces exist.

---

## 3. Three-Layer Architecture

### Layer 1 — Simple Decorator (regular grids)

**File:** `include/ftk2/core/deforming_mesh.hpp`
**Class:** `DeformedExtrudedSimplicialMesh` (decorator / wrapper around a base spatial mesh)
**Branch:** `m4-deforming-mesh` (scaffold — deferred to let Layers 2/3 land first)
**Status:** Design only; no committed code on `main` or `m4-deforming-mesh`

*What it is:*

- Wraps any `std::shared_ptr<Mesh>` base (typically `RegularSimplicialMesh`) plus per-timestep vertex displacements.
- Takes `displacements[t][v] -> R^d` (one `double[d]` per spatial vertex per time layer).
- Implements the full `Mesh` interface:
  - `get_spatial_dimension()` / `get_total_dimension()` / `get_num_vertices()` — from base + layer count.
  - `iterate_simplices(k, cb)` — delegates to `ExtrudedSimplicialMesh` topology (unchanged).
  - `cofaces(s, cb)` — delegates to `ExtrudedSimplicialMesh` topology (unchanged).
  - `get_vertex_coordinates(id)` — returns `base_coords(v) + displacement[t][v]` with an appended time coordinate — the *only* method that touches floats for topology-adjacent callers.
- POD-friendly: displacements are a flat `std::vector<double>` (or `ndarray`) so the mesh can be serialized as base topology + displacement buffer.
- Synthetic test helper: a "moving vortex" displacement field for unit tests (`tests/test_deforming_mesh.cpp`).

*What it is not:*

- It does **not** handle genuinely deforming unstructured cells (where tetrahedron *faces* become bilinear patches). That requires Layers 2-3.
- It does **not** re-triangulate spacetime — connectivity is inherited from the linear extrusion. This is valid when displacements are small relative to cell size (the paper's "small deformation" regime).

*Conflict note:* this file, when eventually landed, will not collide with Layers 2/3 — it lives in `deforming_mesh.hpp` while the unstructured layers use `deforming_unstructured_mesh.hpp` + `deformed_tet_generator.hpp`. The names are intentionally distinct (see S6).

---

### Layer 2 — Generator (unstructured, arbitrary deformation)

**Files:** `include/ftk2/core/deformed_tet_generator.hpp`, `src/core/deformed_tet_generator.cpp`
**Class / namespace:** `DeformedTetGenerator` (stateless utility)
**Origin:** Port of `thirdparty/DeformedSpaceTet_ref/DeformedSpaceTet.py` (Python prototype, reference-only)
**Branch:** parallel agent (generator port, e.g. `m4-deforming-generator`)
**Status:** In progress

*What it does:*

Implements the paper's S4 algorithm for a *single* spacetime tet-prism (one spatial tetrahedron x one time interval `[t, t+1]`):

1. **Cutting edges** — classify which of the 6 prism edges are "cut" by the bilinear side faces (sign test on the Jacobian determinant; integer SoS predicate, not a float threshold).
2. **Patch division** — subdivide each bilinear quadrilateral face into two triangles (diagonal choice is deterministic via vertex-ID parity, so two prisms sharing a face agree).
3. **Node elimination** — resolve interior Steiner points introduced by the patch triangulation.

The output is an explicit list of 4-simplices (pentachora) that fills the deforming prism without gaps or overlaps.

*Inputs:* 8 vertex coordinates (4 base + 4 displaced) + field values.
*Outputs:* `std::vector<Simplex>` (pentachora) + per-simplex orientation signs.

*Why a separate generator:*

- It is a pure function with no mesh state — easy to unit-test against the Python reference's golden outputs.
- The same generator is called once per `(spatial tet, time interval)` pair by Layer 3.

---

### Layer 3 — Unstructured Mesh Structure (explicit tet connectivity + tracking)

**File:** `include/ftk2/core/deforming_unstructured_mesh.hpp`
**Class:** `DeformingUnstructuredMesh : public Mesh`
**Branch:** parallel agent (data structure, e.g. `m4-deforming-structure`)
**Status:** In progress

*What it is:*

- Holds **explicit** tetrahedron connectivity for the spatial base (inherited from `UnstructuredSimplicialMesh` pattern), plus per-layer coordinate buffers `coords[t][v]`.
- On construction (or when `set_time_layer(t, coords)` is called), iterates every `(tet, interval)` pair and invokes Layer 2's generator to materialize the pentachora connectivity into flat arrays `simplices_[k]` / `simplex_id_[k]` / `cofaces_table_[k]` (same pattern as `UnstructuredSimplicialMesh`).
- Exposes the full `Mesh` interface so `SimplicialEngine` can run unchanged — `iterate_simplices` / `cofaces` are table lookups; `get_vertex_coordinates` reads the per-layer coordinate buffer.
- Supports **tracking integration**: the engine's `execute()` path needs no special-casing; the mesh just presents more spacetime simplices covering the same domain.

*Design constraints:*

- `Simplex` vertex IDs remain `uint64_t` — never float-derived.
- `cofaces_table_` is built from sorted `Simplex::operator<` identity, not geometric adjacency.
- `get_vertex_coordinates` is the sole float outlet; predicates read field data via `ndarray`, not coordinates.
- GPU path is deferred — Layer 3 is CPU-only initially; `UnstructuredSimplicialMeshDevice` / extrusion kernels are a follow-on.

---

## 4. Interaction Diagram

```
                    +-------------------------+
  Regular grid -->  |  Layer 1: Decorator     |  (small displacements,
                    |  DeformedExtruded       |   regular topology)
                    |  SimplicialMesh         |
                    +------------+------------+
                                 |  (shares Mesh API)
                    +------------v------------+
  Python ref   -->  |  Layer 2: Generator     |  (one prism -> pentachora)
  DeformedSpace     |  DeformedTetGenerator   |   stateless, tested vs ref
  Tet.py            +------------+------------+
                                 |  called per (tet, interval)
                    +------------v------------+
  Explicit tets --> |  Layer 3: Mesh          |  (full deforming spacetime
  + per-layer       |  DeformingUnstructured  |   mesh for tracking)
  coords            |  Mesh : public Mesh     |
                    +------------+------------+
                                 |
                    +------------v------------+
                    |  SimplicialEngine       |  (unchanged)
                    |  + SimplexFactory / SoS |
                    +-------------------------+
```

---

## 5. File & Branch Map

| Artifact | File(s) | Branch | Owner |
|----------|---------|--------|-------|
| Layer 1 scaffold | `include/ftk2/core/deforming_mesh.hpp`, `tests/test_deforming_mesh.cpp` | `m4-deforming-mesh` (deferred) | coordination agent |
| Layer 2 generator | `include/ftk2/core/deformed_tet_generator.hpp`, `src/core/deformed_tet_generator.cpp`, `tests/test_deformed_tet_generator.cpp` | `m4-deforming-generator` | generator-port agent |
| Layer 3 mesh | `include/ftk2/core/deforming_unstructured_mesh.hpp`, `src/core/deforming_unstructured_mesh.cpp`, `tests/test_deforming_unstructured_mesh.cpp` | `m4-deforming-structure` | data-structure agent |
| Python reference | `thirdparty/DeformedSpaceTet_ref/` (gitignored) | -- (local only, not committed) | -- |
| This design doc | `docs/DEFORMING_MESH_DESIGN.md` | `m4-deforming-mesh-docs` (this branch) | coordination agent |

All three layers target `main` via separate PRs. Merge order: Layer 2 -> Layer 3 -> Layer 1, with each PR rebased on its predecessor's `main` merge.

---

## 6. Naming & Conflict Avoidance

To prevent header / symbol collisions between parallel agents:

| Layer | Header | Primary symbol | Test file |
|-------|--------|---------------|-----------|
| 1 | `deforming_mesh.hpp` | `DeformedExtrudedSimplicialMesh` | `test_deforming_mesh.cpp` |
| 2 | `deformed_tet_generator.hpp` | `DeformedTetGenerator` | `test_deformed_tet_generator.cpp` |
| 3 | `deforming_unstructured_mesh.hpp` | `DeformingUnstructuredMesh` | `test_deforming_unstructured_mesh.cpp` |

- No two branches create the same file. If a name conflict is detected during rebase, the later PR renames.
- `MeshFactory` will gain two new creators only after all three layers land:
  ```cpp
  static std::unique_ptr<Mesh> create_deformed_extruded_mesh(
      std::shared_ptr<Mesh> base, uint64_t n_layers);
  static std::unique_ptr<Mesh> create_deforming_unstructured_mesh(
      int spatial_dim, int cell_dim,
      const std::vector<double>& coords_per_layer, // flat [layer][vertex][dim]
      const std::vector<uint64_t>& cells,
      uint64_t n_layers);
  ```
  Until then, callers construct the concrete mesh types directly.

---

## 7. Non-Goals (this milestone)

- **Adaptive remeshing** (vertices appearing / disappearing) — topology is fixed across time; handling refinement/coarsening is a separate AMR milestone (ROADMAP Phase 4.2 "Arbitrary Polyhedral Cells & AMR").
- **Recursive extrusion** (2-D XGC poloidal -> 3-D toroidal -> 4-D spacetime) — deferred to its own milestone.
- **GPU deforming kernels** — `UnstructuredSimplicialMeshDevice` extrusion currently assumes `coords` is time-invariant; lifting that is a follow-on after CPU correctness is validated.
- **Floating-point Sturm / exact roots on deforming cells** — the predicate layer already handles arbitrary pentachora via SoS; no new solver is needed.

---

## 8. Validation Plan

| Check | How | Gating |
|-------|-----|--------|
| Reference fidelity (Layer 2) | Golden-file comparison vs `DeformedSpaceTet.py` on a corpus of random tet-prisms (with and without cutting edges) | Generator PR must pass before Layer 3 merges |
| Manifold invariant | No odd-T counts; `cofaces`/`faces` round-trip is involutive; `simplex_id_` is bijective | Every PR, CPU `ctest` (non-CUDA path) |
| Static regression | A deforming mesh with zero displacement produces identical trajectories to `ExtrudedSimplicialMesh` | `test_deforming_mesh.cpp` / `test_deforming_unstructured_mesh.cpp` |
| Synthetic vortex | Moving-vortex displacement field; verify track count / connectivity matches linear reference within tolerance | Layer 1 & Layer 3 tests |
| Build | `cmake --build build -- -j4` and `ctest --test-dir build` green for non-CUDA | Every PR |

`thirdparty/DeformedSpaceTet_ref/` is **not** committed — it is local reference material. CI validates only the ported C++ generator, not the Python source.

---

## 9. References

1. Hanqi Guo et al., "Feature Tracking in Deforming Spacetime Meshes via Non-Linear Extrusion," *arXiv:2309.02677*, 2023.
2. Ren et al., "Deforming Unstructured Spacetime Subdivision" (working title), *Computer Graphics Forum* (CGF) 2025 — the student's paper that generalizes the arXiv preprint to arbitrary unstructured tets (cutting-edge classification + patch division + node elimination).
3. Hanqi Guo et al., "FTK: A Simplicial Spacetime Meshing Framework for Robust and Scalable Feature Tracking," *IEEE TVCG* 2021 ([arXiv:2011.08697](https://arxiv.org/abs/2011.08697)).
4. Edelsbrunner & Mucke, "Simulation of Simplicity," *ACM ToG* 1990 ([arXiv:math/9410209](https://arxiv.org/abs/math/9410209)) — SoS guarantees.

---

*Document owner: coordination agent (ses_d5f5fcd94ffe4sC9icrDUMbS4N) on `m4-deforming-mesh-docs`, derived from STRATEGIC_ROADMAP.md Phase 4.2 and DESIGN.md. Parallel agents: generator-port and data-structure.*
