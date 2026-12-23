# Deforming Mesh Validation Notebook

This directory contains a Jupyter notebook and companion script that demonstrate FTK2's **Deforming Spacetime Mesh** generator (Ren & Guo, *CGF* 2025, arXiv:2309.02677) on the **same base mesh as the paper**, plus defect validation (no Steiner, no holes, no overlaps).

## Paper base mesh

| Paper | Nodes | Planes | Mesh |
|-------|-------|--------|------|
| **ITER tokamak** (Fig. 1) | 57k | 16 poloidal | identical Delaunay annulus per plane |
| **W7-X stellarator** (Fig. 2) | 48M | 256 × 5 periods | varying Delaunay per plane (helical shaping) |

The exact XGC HDF5 is **not vendored** (`thirdparty/` is gitignored). This demo uses a **scaled-down isomorphic mesh** with the same topology class (unstructured triangulated annulus `r ∈ [0.5,1.5]`, `θ ∈ [0,2π)`) and identical constraints:

- **C1** — input simplices included without Steiner points
- **C2** — next-node edges included
- **C3** — output purely tetrahedral

Default demo: `nr=10` × `ntheta=20` → **200 nodes, 360 tris, 1080 tets** (`n_tets = 3·n_tris` staircase). Interactivity vs full-scale.

## Files

- **`deforming_mesh_validation.ipynb`** — Notebook: base mesh viz, next-node mapping, generation (Python staircase fallback + `DeformedSpaceTet.py` hook), 3D wireframes, validation (Steiner / degenerate / duplicate / face balance / volume sign / lateral matching), histograms, C++ demo instructions.
- **`validate_deforming_mesh.py`** — Standalone script with identical checks; prints PASS/FAIL tables. No notebook needed.
- **`README.md`** — This file.

## Run the notebook

```bash
pip install matplotlib numpy jupyter
# optional: pip install pyvista h5py  # for VTU rendering / HDF5

jupyter notebook examples/notebooks/deforming_mesh_validation.ipynb
# or
jupyter lab examples/notebooks/deforming_mesh_validation.ipynb
```

Required deps: `numpy`, `matplotlib` (with `mpl_toolkits.mplot3d`). Optional: `pyvista`/`vtk`, `h5py`, `scipy`.

The notebook falls back to pure `matplotlib` 3D if `pyvista` is absent, and to Python staircase if `DeformedSpaceTet.py` is not vendored.

## Run the standalone validator

```bash
python3 examples/notebooks/validate_deforming_mesh.py
python3 examples/notebooks/validate_deforming_mesh.py --nr 10 --ntheta 20
python3 examples/notebooks/validate_deforming_mesh.py --nr 12 --ntheta 24 --hist  # needs matplotlib
```

Expected output (default `10×20`):

```
[Case A] ITER-like annulus identity: 200 nodes, 360 tris -> 1080 tets
  ...
  Overall: PASS

[Case B] W7-X-like annulus perturbed (5 periods, amp 0.05): 200 nodes, 360 tris -> 1080 tets
  ...
  Overall: PASS

[Case C] test1-like fallback: lower 4 nodes/2 tris, upper 3 nodes/1 tris
  ...
  Overall: PASS

[Summary] XGC annulus: n_nodes=200, n_tris=360, n_tets=1080
          W7-X perturbed: n_nodes=200, n_tris=360, n_tets=1080
```

All three cases must show **PASS** (C1–C3 satisfied). Failures indicate mesh defects that would violate paper Sec. 4 guarantees.

## What validation guarantees

For each generated deforming mesh (lower `z=0` + upper `z=1`):

- **No Steiner** — all tet vertex IDs `∈ [0, N_L+N_U)`; vertex positions are only from input planes.
- **No degenerate tets** — 4 distinct IDs per tet.
- **No duplicate tets** — each sorted quad appears once.
- **No holes** — face balance: boundary faces appear once, interior faces appear twice, no face appears >2 (watertight).
- **No overlaps** — no zero-volume tets (`|6·vol| < 1e-12`), all volumes same sign (positive orientation for CCW base tris).
- **Lateral matching** — cutting edges (`lower edge (a,b)` where `next(a)` and `next(b)` are upper-connected or coincident) partition validation.

Histograms show volume distribution (`6·vol`); annulus prisms have non-uniform volumes due to radial spacing (vs uniform `1.0` for regular grid).

## Full-scale C++ demo

```bash
cmake -B build -DFT K_ENABLE_EXAMPLES=ON  # requires VTK
cmake --build build -j

./build/ftk2_deforming_generator_demo --mode synthetic_3x3 --verbose   # 3×3 baseline, 24 tets
./build/ftk2_deforming_generator_demo --mode xgc_sheared --verbose     # 20×20 sheared 2166 tets / 0.21s
./build/ftk2_deforming_generator_demo --mode test1h5 --verbose         # degenerate tri2edge/tri2node

paraview deforming_demo_3x3.vtu  # Layer + VertexID point/cell data
```

C++ throughput (see `docs/DEFORMING_MESH_DESIGN.md`):
- XGC sheared `20×20` → **2166 tets / 0.21s** (~10k tets/s)
- Multislab `100 verts / 280 tets / 0.36ms`

## 3-layer architecture

See `docs/DEFORMING_MESH_DESIGN.md` and `include/ftk2/core/deformed_tet_generator.hpp`:

1. **Decorator** (`deforming_mesh.hpp`) — regular grids + displacements, delegates topology.
2. **Generator** (`deformed_tet_generator.hpp`) — cutting edges, partitions, lateral triangulation, node elimination (cases 0–8).
3. **Structure** (`deforming_unstructured_mesh.hpp`) — explicit tets + `Mesh` interface for `SimplicialEngine`.

Design: topology is integer (`uint64_t` IDs, coface LUTs); geometry (`double`) only for `get_vertex_coordinates` and coplanarity epsilon checks.
