# ExactPV Status (authoritative — post-27ecbd7) — SUPERSEDED, see docs/exactpv2.md §9

**Date**: 2026-12-18 (superseded 2026-12-19 by docs/techrep_combinatorial_pv_tracking.md §9 — single source)
**Latest harden commit**: 27ecbd7 — *Harden ExactPV2 integer arithmetic and D12 zero-face handling*
**March–Dec 2026 git history is authoritative**; this document is a summary. Field-redesign
narrative from ff78491/2026-02-26 is stale and has been archived to `docs/archive/`.

---

## TL;DR — what's true after 27ecbd7

- **Pipeline**: ExactPV2 float-free combinatorial PV (all topological decisions in integer arithmetic; floats only for spatial output). ExactPV-v1 code paths have been removed (`d7d561c`).
- **Per-tet solver**: `solve_pv_tet_v2(Q,P)` / `solve_pv_tri_2d` — barycentric validity + classification + pairing purely via PRS / resultant / GCD. GPU-ported.
- **Hardening (27ecbd7)**:
  - **1280-bit big-int PRS**: `PVS_BIG_LIMBS=20` (20×64 = 1280 bit signed-magnitude) `prem_i128` with per-step content reduction; `PVS_POLY_ERROR = -1` sentinel when the primitive remainder is not representable as `__int128` (callers must check).
  - **CRT resultant**: 6×6 Sylvester determinant via 32 × 31-bit primes → modulus M = 2^992 > 2·Hadamard (Hadamard bound 917 bits for this determinant). Replaces `__int128` Bareiss which overflowed on large inputs.
  - **RP1 infinity fix**: `sign_at_inf_i128` + explicit handling so punctures at λ = ∞ are not dropped by affine-only sign tests.
  - **D12 zero-face fix**: `solve_pv_tet_v2` detects `P[k] ≡ 0` (PV curve lies on a face), runs explicit edge detection on that face, and suppresses duplicate pairings. Verified seeds 8 and 100012 now pass (`T2_Q3-_D12`).
  - **INT128_MIN safety**: `pvs_abs_i128_u` / `pvs_gcd_u128` in unsigned arithmetic; `pvs_abs128` saturates `INT128_MIN` (2^127) to `INT128_MAX`; `gcd_i128`, `content_reduce_i128`, and `discriminant_sign_i128` handle it correctly.
- **Other march–dec fixes now in main**: D01/D11/D12/D22 coverage, 2D/3D `lam_compat` unification, RP1 `pair_punctures_rp1` refactor (277b380, 47 tests), Cw2 tangency-at-infinity and waypoint isolation fixes (4f11593), float removal, and 100+ new structural cases.
- **Tests (27ecbd7 baseline)**: `tests/test_pv_primitives.cpp` + `tests/test_pv_2d_primitives.cpp` cover ~930+ assertions across primitives, exhaustive structural categories (T/Cw/Cv/B/SR/ISR/TN/D01/D11/D22/D33/D12), 2D classification, and stitching regressions. Run `make check` / `ctest`; the git log is the source of truth for counts — do not hard-code a stale total here.
- **Topology invariant**: Odd-T (odd number of curve segments through a tet) is always a bug. ExactPV2 enforces even degree per tet via exact pairing; see verified seeds.

---

## Verified topology samples

- Seed 8 (`T2_Q3-_D12`, `V={{-2,-2,2},{-3,0,3},{1,2,-1},{3,-3,-2}}`, `W={{2,0,-2},{0,-2,0},{0,-1,0},{1,1,1}}`): 2 punctures / 1 pair, even-T.
- Seed 100012 (`T2_Q3-_D12`, `V={{-2,-2,2},{-3,0,3},{1,2,-1},{6,-5,-3}}`, `W={{2,0,-2},{0,-2,0},{0,-1,0},{2,3,1}}`): same topology.
- Full coverage (as of 27ecbd7): `tests/test_pv_primitives.cpp:test_d_cases_3d`, `test_constructed_cases`, plus diverse sweeps in `59a642f`/`277b380`.

---

## Where to look

- Solver: `include/ftk2/numeric/parallel_vector_solver.hpp` (big-int helpers, CRT resultant, `solve_pv_tet_v2`)
- Classification/visualization: `include/ftk2/numeric/pv_tet_classify.hpp`, `ftk2/utils/pv_tet_classify.hpp`
- Tests: `tests/test_pv_primitives.cpp`, `tests/test_pv_2d_primitives.cpp`
- Design doc: `docs/exactpv2.md` (§9 addendum for hardening)
- Archive: `docs/archive/EXACTPV_STATUS_pre-27ecbd7.md`, `docs/archive/EXACTPV_STITCHING_STATUS_pre-27ecbd7.md`

---

## Historical (pre-27ecbd7) — field-redesign era (ff78491, 2026-02-26)

> **Stale — retained only for history. The field-redesign narrative below no longer applies**: ExactPV2's per-tet classifier/pairing is correct regardless of whether the global PV locus is one or many curves. March–dec 2026 replaced per-triangle stitching with the combinatorial pipeline.
>
> At ff78491 the stitching demo (`examples/exact_pv_stitching.cpp`) used a hand-crafted circular field on a 16³ regular simplicial mesh (10,656 tets, 326 punctures, 29 components, 28 tets with odd puncture counts). The author correctly diagnosed that that synthetic circular field produced multiple PV loci — that was a property of the *demo field*, not a bug in the stitching logic. The stitching code was then superseded; the "redesign the field to get one curve" TODO is closed as obsolete (see archived docs for the full original text and test-case details).

---

## Do not reintroduce stale claims

- "29 components / 45 components / N=16 best result / 322/324 interior" are ff78491 demo-field measurements, not pipeline metrics.
- "N_k degree-4 polynomial / Sturm + Higham + SoS" is ExactPV1 — removed.
- Per-triangle puncture stitching is no longer the supported extraction path.
