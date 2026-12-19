# [ARCHIVED] ExactPV Implementation Status (pre-27ecbd7)

> **Archived 2026-12-18.** This document reflects the state at commit ff78491 (2026-02-26)
> before the ExactPV2 hardening work (march–dec 2026). It is preserved for historical
> context only. The authoritative status is in `EXACTPV_STATUS.md` at the repository root.
> The git history (march–dec 2026) is the authoritative record; do not reintroduce claims
> from this snapshot without verification.

---

# ExactPV Implementation Status

**Date**: 2026-02-26
**Latest Commit**: ff78491
**Status**: ✓ Stitching algorithm implemented and working
           ✗ Field creates multiple PV curves (needs redesign)
**See**: EXACTPV_STITCHING_STATUS.md for stitching details

---

## Latest Update: Stitching Implementation (ff78491)

**Stitching algorithm implemented** (see EXACTPV_STITCHING_STATUS.md):
- ✓ Connects punctures through tetrahedra
- ✓ Handles 2-puncture tets (unambiguous)
- ✓ Handles >2-puncture tets using solver-based pairing
- ✓ Builds connectivity graph and extracts components

**Problem diagnosed**:
- Field creates **multiple PV curves** (29 components), not single curve
- Evidence: 18 tets with 1 puncture, 10 tets with 3 punctures (ODD counts)
- For single curve: all tets must have EVEN puncture counts (0, 2, 4)

**Next**: Redesign field to create exactly ONE closed curve.

---

## What Works ✓

1. **Triangle extraction (puncture points)**
   - Successfully extracts PV puncture points from 2-simplices
   - Manifold stitching connects adjacent puncture points
   - VTK output via `exactpv_punctures.vtp`

2. **Tetrahedron extraction (interior curves)**
   - Successfully extracts parametric PV curves from 3-simplices
   - Correctly identifies non-degenerate curves (≥2 non-zero barycentric coords)
   - VTK output via `exactpv_curves.vtp`
   - Curves are sampled at 20 points per segment for visualization

3. **VTK output fixes**
   - Fixed Time field bug: no longer uses z-coordinate for 3D spatial meshes
   - Proper handling of 3D spatial vs 4D spacetime meshes
   - Only writes curves file when non-degenerate curves exist

4. **Integration with SimplicialEngine**
   - ExactPVPredicate properly integrated with engine
   - Multi-component field mode working (6-component [ux,uy,uz,vx,vy,vz])
   - Physical coordinates correctly computed for curve visualization

---

## Current Test Case (`exact_pv_simple.cpp`)

**Field Design**:
```
U = radial field (dx/r, dy/r, z/N)
V = U + perpendicular perturbation
Perturbation = (dy·(r²-1)·0.1, -dx·(r²-1)·0.1, 0)
```

**PV Locus**: Circle at radius ~1 in x-y plane

**Results**:
- Mesh: 6×6×6 regular simplicial
- Puncture points: 223
- Non-degenerate curves: 6 out of 14 total
- Connected components: 45

---

## Critical Issue ✗

**Problem**: Does NOT produce a single closed curve

The current implementation finds multiple curve fragments instead of one continuous closed curve.

**Root Cause**:
- Field design produces fragmented PV locus, not single clean curve
- Regular simplicial mesh triangulation causes geometric PV features (lines, circles) to intersect tet faces/edges preferentially over interiors
- Simple geometric curves (e.g., vertical line at x=1.6, y=1.6) pass through tet boundaries, not interiors

---

## Best Result Achieved (N=16 mesh)

- Mesh: 16×16×16 regular simplicial (10,656 tets)
- Field: Synthetic circular PV locus with distance-based perturbation
- Circle: radius = N/3 ≈ 5.33, center offset (0.1, 0.1) from grid

**Results**:
- 327 puncture points, 322/324 curves through tet INTERIOR (99.4%)
- 32 disconnected components (not single curve — stitching needed)

---

## Critical Fix (Commit 48e69d5)

- Corrected definition: non-degenerate = all 4 barycentric coords > 0 at some point
- Corrected results: 322/324 curves (99.4%) truly pass through tet interiors

---

## Next Steps (Required for Validation)

1. Implement curve stitching (done in ff78491)
2. Use unstructured mesh or synthetic straight-line PV locus
3. Add analytical verification

---

## Technical Details

### File Locations
- Main example: `examples/exact_pv_simple.cpp`
- ExactPV predicate: `include/ftk2/core/predicate.hpp`
- Parallel vector solver: `include/ftk2/numeric/parallel_vector_solver.hpp`
- VTK utilities: `include/ftk2/utils/vtk.hpp`
- TODO/research questions: `TODO_EXACTPV.md`

### Key Data Structures
```cpp
struct PVCurveSegment {
    std::array<Polynomial<double, 3>, 4> P;  // Barycentric coords μᵢ(λ)
    Polynomial<double, 3> Q;                  // Common denominator
    std::array<std::array<double, 3>, 4> tet_vertices;
    double lambda_min, lambda_max;
    int simplex_id;
};
```

### Degeneracy Detection
Curves with <2 non-zero P polynomials are degenerate.

---

## References

- Peikert & Roth (1999) - "The Parallel Vectors Operator"
- Sylvian determinant + cubic polynomial solver

---

**To continue work**: Start with field design to create one single closed PV curve.
