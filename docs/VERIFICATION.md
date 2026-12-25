# Verification — ExactPV Integer Arithmetic Invariants

Single Lean verification track in `formal/` (11 modules).  Neither track
modifies the C++ solver.

## Layout

| Location | `formal/` (11 modules, ~4.5k lines) |
|----------|-------------------------------------|
| Scope | Quantization → `det3_i128` → 1280-bit PRS → 992-bit CRT → `int256` → Qred/RP1 → Even-T → G_P 1-manifold |
| Toolchain | `formal/lean-toolchain` `leanprover/lean4:v4.22.0`, `elan` + `lake` |
| Dependencies | Std only (offline); Mathlib optional |
| Check | `formal/formal_check.sh` — `lake build FormalCore` + `lake build Formal` + sorry/line report |

### Modules

**Verified core (3 modules) — `lake build FormalCore` must pass (0 errors):**

- **`Det3`** — `det3` multilinearity (add/smul per row) & antisymmetry (swap
  negates, duplicate ⇒ 0).  Leibniz 6-term formula matching
  `parallel_vector_solver.hpp:det3_i128`.
- **`QuantBounds`** — int128 overflow-free: scale 1e6 (≈ 2²⁰) / coords
  [−1e4,1e4] ⇒ `|quant|<2³⁴`, `|det3|<2¹²⁷`; tet path (2¹⁶, edge-diffs 2²³)
  tighter.  Pure `decide` + triangle-inequality axiom.
- **`PRS`** — remainder degree-drop invariant; 1280-bit
  (`PVS_BIG_LIMBS=20`) capacity lemma; `PVS_POLY_ERROR` totality.

**In-progress (8 modules) — tracked in `formal/ROADMAP.md`:**

- **`ArithModel`** — 1280-bit/992-bit/CRT/Hadamard/quant bounds (carry-chain
  invariants, 2^1151<2^1280, 2^917<2^992)
- **`Int256`** — int256_t arithmetic model with carry lemmas
- **`QuadDisc`** — quad_disc + sign_poly_at_rational via int256 Horner
- **`PremCRT`** — 1280-bit prem + 992-bit CRT resultant
- **`CRT`** — 992-bit CRT reconstruction uniqueness (M=∏pᵢ, M>2·H, 75-bit margin,
  signed recovery; now with concrete 32-prime list)
- **`QredRP1`** — Qred=Q/h, n_qr, RP1 intervals 0∼n_qr, perfect matching
- **`EvenT`** — even-T invariant (Finset double-count)
- **`GP`** — G_P degree-2 and disjoint cycles (1-manifold) in pentatope

### History

Previously two tracks existed: `formal/` (7 modules, vacuous `lake build`
due to missing `roots` in `lakefile.lean`) and `lean/FTK2/ExactPV/` (4
modules).  They have been unified into the single `formal/` track; the 4
arithmetic kernels (Det3, QuantBounds, PRS, CRT) were migrated with
corrections (axiomatized ring identities, concrete prime list, non-vacuous
build).  The former `lean/` directory is retained as a legacy shim.

## Principles

- No floating-point logic in any verification file.
- Odd-T count is always a bug — never masked as degeneracy.
- No ExactPV1 floating-point Sturm sequences.

## C++ source of truth

`include/ftk2/numeric/parallel_vector_solver.hpp` (~6.5k LOC) — quantization,
`det3_i128`, `PVS_BIG_LIMBS=20` 1280-bit PRS, 992-bit CRT resultant, `int256`.

Design document: `docs/exactpv2.md`.

## Running checks

```bash
# Verified core (must pass)
cd formal && lake build FormalCore

# Full track (surfaces in-progress errors — non-vacuous)
cd formal && lake build Formal

# CI script: both checks + sorry/line report
cd formal && ./formal_check.sh
```
