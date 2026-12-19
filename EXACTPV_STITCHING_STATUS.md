# ExactPV Stitching Status — SUPERSEDED

> **Superseded 2026-12-18 by the ExactPV2 combinatorial pipeline and hardened in 27ecbd7.**
> The per-triangle puncture-stitching approach described in the archived document produced
> correct connectivity for its demo field but has been replaced. The current pipeline does
> all pairing inside `solve_pv_tet_v2` via exact integer PRS/resultant/RP1 arithmetic with
> D12 zero-face handling and CRT resultants. Historical details preserved in
> `docs/archive/EXACTPV_STITCHING_STATUS_pre-27ecbd7.md`. Do not use this document as a
> spec for new work — see `docs/exactpv2.md` and `EXACTPV_STATUS.md`.

**Archived to**: `docs/archive/EXACTPV_STITCHING_STATUS_pre-27ecbd7.md`
**Superseded since**: march–dec 2026 (ExactPV2 float-free pipeline); hardened 27ecbd7
**Current solver**: `include/ftk2/numeric/parallel_vector_solver.hpp::solve_pv_tet_v2`
**Current doc**: `docs/exactpv2.md` §9 (hardening addendum)

The example `examples/exact_pv_stitching.cpp` remains in-tree for reference but is not the
supported extraction path. Curve assembly now consumes `ExactPV2Result::{n_punctures,n_pairs,pairs}`
directly; RP1 infinity punctures and D12 zero-face duplicates are handled in the solver.
