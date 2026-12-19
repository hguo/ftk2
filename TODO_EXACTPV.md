# ExactPV TODO — refreshed 2026-12-18 (post-27ecbd7)

> Git history march–dec 2026 is authoritative. Items marked ✓ are done; stale pre-27ecbd7
> narrative about "redesign the field to get one curve" is archived in `docs/archive/`.

---

## Completed ✓ (march–dec 2026)

- [x] **ExactPV2 float-free pipeline** — remove all floats from topological decisions; delete ExactPV-v1 thresholds/Sturm/SoS paths (`d7d561c`). Files: `include/ftk2/numeric/parallel_vector_solver.hpp`, `include/ftk2/numeric/pv_tet_classify.hpp`.
- [x] **1280-bit big-int PRS** — `PVS_BIG_LIMBS=20`, `prem_i128` with per-step content reduction, `PVS_POLY_ERROR=-1` sentinel for unrepresentable remainders (`27ecbd7`).
- [x] **CRT resultant** — 32 × 31-bit primes, modulus M=2^992 > 2·Hadamard (917-bit bound), exact Sylvester determinant sign (`27ecbd7`, replaces overflowing Bareiss).
- [x] **INT128_MIN safety** — `pvs_abs_i128_u`/`pvs_gcd_u128` in unsigned arithmetic, `pvs_abs128` saturation, fixed `gcd_i128`/`content_reduce_i128`/`discriminant_sign_i128` (`27ecbd7`).
- [x] **RP1 infinity-puncture fix** — `sign_at_inf_i128` and RP1 pairing so λ=∞ punctures participate in topology (`27ecbd7`, `277b380`, `4f11593`).
- [x] **D12 zero-face handling** — detect `P[k]≡0`, run edge detection on that face, suppress duplicate pairings; verified seeds 8 & 100012 (`T2_Q3-_D12`, `27ecbd7`, `aca4d76`).
- [x] **D01/D11/D22/D33 high-dimensional degeneracies** — detection, tagging, and visualization (`59a642f`, `b6cb2df`, `a25c436`, `80ae67f`).
- [x] **Cw/Cw2 and waypoint correctness** — tangency-at-infinity, waypoint isolation, seed replay v2 (`4f11593`), Cv/Cw critical segments.
- [x] **2D RP1 unification** — unified `pair_punctures_rp1` + interval arithmetic extracted to shared primitives (`2955dea`, `277b380`, 47 tests).
- [x] **CUDA / GPU integration** — pure-integer solver and classifier ported to device code.
- [x] **Coverage & regressions** — `tests/test_pv_primitives.cpp` + `tests/test_pv_2d_primitives.cpp` (≈930+ primitive/classification assertions, 109 diverse categories, constructed degenerates, 2D suites). Run `make check`/`ctest`; counts live in the test files and git log, not in this doc.
- [x] **Odd-T invariant enforced** — exact pairing guarantees even degree per tet; odd-T is always a bug (`4f11593`).

## Active / research (open)

- [ ] **4D PV (spacetime) surfaces** — `examples/exact_pv_4d_tracking` demo exists; needs broader validation, performance profiling, and output-format stabilization. *Note: not blocking the 3D pipeline.*
- [ ] **Large-mesh performance** — benchmark pure-integer batch path on ≥ 10M tets; profile CRT vs PRS hot spots; vectorize/memoize Sylvester primes.
- [ ] **Stitching at scale** — distributed/global curve assembly from per-tet pairs (MPI / out-of-core). Per-tet results are correct; global assembly is the open engineering task.
- [ ] **Visualization polish** — bubble/ring annotations, `is_edge`/`is_vertex` JSON, color contracts for degenerate bands (ongoing churn in `v18`/`v19` figure suites).
- [ ] **Degeneracy taxonomy extensions** — Tn (multi-root tangency) subcases and rare Q2± / ISR interactions that still lack constructed seeds.
- [ ] **Documentation & API** — stabilize `docs/exactpv2.md` as the spec; high-level `ftk2` API bindings for ExactPV2 results (Python / VTK pipeline).

### Explicitly closed as obsolete (do not reopen)

- [x] ~~Redesign the synthetic circular field to produce exactly one closed curve~~ — obsolete; ExactPV2 classifies correctly for any field, single- or multi-locus.
- [x] ~~Per-triangle stitching algorithm (`ff78491`) as the primary extraction path~~ — superseded by per-tet combinatorial pairing.

---

## Old notes (pre-27ecbd7, retained for context)

### Degeneracy research questions (now largely answered)

- Volumetric/surface/isolated degeneracy taxonomy is now encoded as Dnm/B/Q/T/Cv/Cw/SR/ISR/TN categories in the classifier.
- Reporting is via `ClassifiedCase::{category,n_punctures,n_pairs}` and per-simplex tags; degenerate regions are not silently dropped.

### Framework naming

- `Predicate<M,T>` uses `M` for "number of data components" (historical "codimension" misnomer) — unchanged, low priority.

---

- First working ExactPV integration: 2025-01
- Example: `examples/exact_pv_simple.cpp` (original demo, retained for reference)
- March–dec 2026 hardening: `git log --oneline --since="2026-03-01"` is the record.
