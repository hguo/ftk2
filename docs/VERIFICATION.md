# Verification — ExactPV Integer Arithmetic Invariants

Single Lean verification track in `formal/` (11 modules).  Neither track
modifies the C++ solver.

## Layout

| Location | `formal/` (11 modules, ~4.5k lines) |
|----------|-------------------------------------|
| Scope | Quantization → `det3_i128` → 1280-bit PRS → 992-bit CRT → `int256` → Qred/RP1 → Even-T → G_P 1-manifold |
| Toolchain | `formal/lean-toolchain` `leanprover/lean4:v4.22.0`, `elan` + `lake` |
| Dependencies | Mathlib v4.22.0 (`lake update` + cache; `lake build Formal` 0 errors) — was Std-only |
| Check | `formal/formal_check.sh` — `lake build FormalCore` + `lake build Formal` + sorry/line report |

### Modules

**Verified core (3 modules) — `lake build FormalCore` must pass (0 errors, 0 sorry, 0 axiom stubs in Det3/QuantBounds):**

- **`Det3`** — `det3` multilinearity (add/smul per row) & antisymmetry (swap
  negates, duplicate ⇒ 0).  13 ring identities proved via `simp [det3]; ring`
  with Mathlib — was axiomatized stubs.
- **`QuantBounds`** — `|det3|≤6M³` triangle bound proved via Leibniz + `Int.natAbs`
  inequalities; `det3Int_abs_le_6_M3` is now a theorem (was axiom).
- **`PRS`** — remainder degree-drop invariant; 1280-bit
  (`PVS_BIG_LIMBS=20`) capacity lemma; `PVS_POLY_ERROR` totality (9 axioms).

**In-progress (8 modules) — `lake build Formal` now passes (0 errors); 14 sorry + 138 axioms remain, tracked in `formal/ROADMAP.md`:**

- **`ArithModel`** 609 (2 sorry limb carry/mul, 28 axioms)
- **`CRT`** 304 (0 sorry, 6 axioms) — concrete 32-prime list, signed recovery, 75-bit margin
- **`Int256`** 404 (9 sorry ℤ-preservation, 9 axioms: overflow-free)
- **`QuadDisc`** 222 (3 sorry disc/Horner, 7 axioms)
- **`PremCRT`** 363 (0 sorry, 11 axioms: pvs_big prem/CRT invariants)
- **`QredRP1`** 552 (0 sorry, 37 axioms: poly GCD/RP1 pairing oracle)
- **`EvenT`** 181 (0 sorry, 12 axioms: closed-complex double-count oracle)
- **`GP`** 204 (0 sorry, 19 axioms: degree-2→cycles oracle)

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
