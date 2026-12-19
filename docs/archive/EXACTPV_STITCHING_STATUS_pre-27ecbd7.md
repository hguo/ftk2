# [ARCHIVED] ExactPV Stitching Implementation Status (pre-27ecbd7)

> **Archived 2026-12-18 — SUPERSEDED.** The per-triangle stitching approach described
> here was replaced by the float-free ExactPV2 combinatorial pipeline (pure-integer
> PRS/resultant pairing, RP1 infinity handling, D12 zero-face detection). The
> per-triangle stitching code remains in `examples/exact_pv_stitching.cpp` for reference
> but is no longer the supported extraction path. See `docs/exactpv2.md` and
> `EXACTPV_STATUS.md` for the current pipeline.

---

# ExactPV Stitching Implementation Status

**Date**: 2026-02-26
**Latest Commit**: ff78491
**Status**: Stitching algorithm implemented ✓, Problem diagnosed ✓

---

## Implementation Complete ✓

### Stitching Algorithm (Commit 3edaa65, ff78491)

1. Extract punctures from 2-simplices (triangles)
2. Foreach tetrahedron: find punctures on its 4 faces
3. If 2 punctures: connect directly (297 tets)
4. If >2 punctures: use ExactPV solver, project punctures onto curve by λ, sort and pair (12 tets)
5. Build connectivity graph and trace connected components

### Code Files

- `examples/exact_pv_stitching.cpp` - Full implementation
- `examples/check_punctures.cpp` - Analysis tool

---

## Problem Diagnosed ✓

Field creates MULTIPLE PV curves (29 components, not 1). Evidence: 18 tets with 1 puncture, 10 with 3 (odd counts violate single closed-curve topology).

---

## Current Field Configuration (Has Multiple Curves)

Distance-based circular PV locus + perturbations → 0 degenerate punctures but 29 components.

---

## Next Steps — Handled by ExactPV2

Field single-curve concern is no longer blocking: ExactPV2's combinatorial classifier
handles all (T, Q, D, C, B, F) categories regardless of whether the global PV locus
is one or many curves. Per-tet pairing is correct even with multiple loci.

---

## Build & Run

```bash
cd build && cmake .. && make ftk2_exact_pv_stitching -j8
./examples/ftk2_exact_pv_stitching
```

---

**Ready to continue on another machine.** Repository: https://github.com/hguo/ftk2, Branch: main, Latest commit: ff78491
