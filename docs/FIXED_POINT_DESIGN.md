# Fixed-Point Arithmetic — Design & Migration Plan

**Milestone 4 · Robust Fixed-Point Arithmetic** — full migration phase (Dec 22 2026)

## 1. Motivation

The codebase currently scatters quantization logic across three sites:

| Site | Scale | Form |
|------|-------|------|
| `core/sos.hpp` — `sign/det2/det3/origin_inside` default `Q=1e6` | `1e6` (decimal) | `double Q` param, `int128(q(v)*Q)` |
| `core/predicate.hpp` — `Predicate::sos_q = 1e6` | `1e6` | `double` member threaded to SoS |
| `numeric/parallel_vector_solver.hpp` — `QUANT_BITS=20, QUANT_SCALE=1<<20` | `2^20 = 1,048,576` | `int64_t QUANT_SCALE`, `quant()` |

Problems with the status quo:
- Two notations for the same ~1e6 regime (`1e6` vs `2^20`) with no single source of truth.
- SoS uses a `double Q` that is multiplied then rounded — floating-point in the quantization step itself.
- No shared overflow analysis; each site re-derives bounds.
- Tet path needs `2^16` — a third ad-hoc constant.

## 2. Design

### 2.1 `FixedPoint<T, ScaleBits>`

Header: `include/ftk2/numeric/fixed_point.hpp` — header-only, `FTK_HOST_DEVICE`.

```
FixedPoint<Storage, ScaleBits>
  Storage   : signed integer (int32_t / int64_t / __int128)
  ScaleBits : fractional bits, scale = 2^ScaleBits
  raw       : Storage — the quantized integer (real_value * 2^ScaleBits)
```

Key properties:
- **Power-of-two scale only.** Division/multiplication by scale is a bit shift; no floating division in predicates.
- **Explicit quantize/dequantize boundary.** `quantize(double) → FixedPoint` and `dequantize() → double` are the only float touchpoints; predicates operate on `raw` integers.
- **Integer-only sign/comparison.** `sign()`, `sign_sos(index)`, `det2_sign()` use `__int128` intermediates, never float thresholds.
- **No floating-point logic.** Predicates branch on `raw` comparisons; `to_double()` is for I/O and debugging only.

### 2.2 Aliases

```cpp
using FixedPointSoS = FixedPoint<int64_t, 20>; // SoS + ExactPV tri  (was Q=1e6 / QUANT_SCALE)
using FixedPointTet = FixedPoint<int64_t, 16>; // ExactPV tet        (was QUANT_SCALE_TET)
using FixedPoint32  = FixedPoint<int32_t, 16>; // compact (future)
```

`1e6 ≈ 2^20` (error 4.8%); the 5% difference is below quantization noise and does not affect SoS tie-breaking (which only cares about sign, not magnitude). Unifying on `2^20` makes int→float conversion exact and removes the `double Q` param.

### 2.3 Arithmetic stubs

- `+`, `-`, `sign`, comparisons — done (exact, same scale).
- `widened_product()` → `__int128` in `scale^2` units — done.
- `mul()` — rescaled with round-to-nearest — done (scaffold).
- Division / `sqrt` / `det3/det4` — TODO (need `__int256` or CRT for 3×3+ dets; defer to full migration).

## 3. Inventory of Quantization Sites

| # | File | Symbol | Scale | Action |
|---|------|--------|-------|--------|
| 1 | `core/sos.hpp:14` | `sign(Q=1e6)` default | 1e6 | Replace `double Q` param with `FixedPointSoS`; keep overload for compat |
| 2 | `core/sos.hpp:24` | `det2(Q=1e6)` default | 1e6 | Same — use `FixedPointSoS::det2_sign` |
| 3 | `core/sos.hpp:74` | `det3(Q=1e6)` default | 1e6 | Same — `FixedPointSoS` 3×3 det path |
| 4 | `core/sos.hpp:206/215/226/238` | `origin_inside::check(Q=1e6)` | 1e6 | Template on `FixedPoint` type |
| 5 | `core/predicate.hpp:25` | `Predicate::sos_q = 1e6` | 1e6 | Add `fixed_scale()` accessor; migrate call-sites to `FixedPointSoS::kScale` |
| 6 | `core/predicate.hpp:66` | `CriticalPointPredicate::extract_it` | 1e6 | **Done (scaffold):** `origin_inside_fixed()` + `use_fixed_point` flag |
| 7 | `numeric/parallel_vector_solver.hpp:667` | `QUANT_BITS/QUANT_SCALE` | 2^20 | Now `static_assert` vs `FixedPointSoS`; `quant()` delegates to `FixedPointSoS::quantize` (next step) |
| 8 | `numeric/parallel_vector_solver.hpp:709` | `QUANT_BITS_TET/QUANT_SCALE_TET` | 2^16 | Same vs `FixedPointTet` |
| 9 | `numeric/pv_tri_classify_2d.hpp` etc. | similar | — | Audit and unify |

## 4. Migration Plan (incremental, build stays green)

### Phase 1 — Scaffold (this patch) ✅
- [x] Create `numeric/fixed_point.hpp` with `FixedPoint` template, aliases, helpers.
- [x] `Predicate` exposes `fixed_scale()` / `fixed_scale_bits()`.
- [x] `CriticalPointPredicate` gains `use_fixed_point` + `origin_inside_fixed()` as proof.
- [x] `parallel_vector_solver.hpp` asserts `QUANT_* == FixedPoint*::kScale`.

### Phase 2 — SoS unification
- [ ] Add `FixedPoint`-based overloads to `sos::sign/det2/det3/origin_inside` (keep `double Q` overloads, mark deprecated).
- [ ] Migrate `ContourPredicate`, `FiberPredicate`, `CriticalLinePredicate`, `TDGLVortexPredicate` to call `FixedPoint` path.
- [ ] Remove `Predicate::sos_q` (or make it `[[deprecated]]`).

### Phase 3 — ExactPV integer pipeline
- [ ] `quant()` / `quant_tet()` delegate to `FixedPointSoS::quantize().raw` / `FixedPointTet`.
- [ ] `quantize_field_3x3` / `quantize_field_4x3_tet` become `FixedPointSoS::quantize_field` helpers.
- [ ] Characteristic polynomial and PRS/CRT code consume `FixedPointSoS::raw` directly.

### Phase 4 — Cleanup
- [ ] Delete `QUANT_*` constants (replaced by `FixedPoint*::kScale`).
- [ ] Delete `double Q` params from SoS.
- [ ] Add `static_assert` that no `1e6` / `1000000` literal remains in predicate/SoS code.
- [ ] Document overflow bounds once in `fixed_point.hpp` (remove duplicates).

## 5. Non-Goals / Constraints

- No floating-point Sturm sequences (ExactPV1 path) — discriminants stay integer.
- Odd-T count is always a bug; FixedPoint does not paper over it.
- `FixedPoint` never silently widens or truncates; `mul()` rounding is explicit.
- GPU compat: all ops `FTK_HOST_DEVICE`; no `<cmath>` `llround` on device.

## 6. Testing

- Scaffold must keep `12/12` ctests green (no behavior change; new code opt-in via `use_fixed_point`).
- Future: add `test_fixed_point.cpp` covering quantize round-trip, sign_sos parity, det2, overflow, and predicate parity (`use_fixed_point` vs legacy produces identical results on existing synthetic cases).
