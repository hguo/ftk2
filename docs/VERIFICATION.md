# Verification — ExactPV Integer Arithmetic Invariants

This is the entry-point for formal verification of the ExactPV float-free
pipeline.  Two complementary tracks exist; neither modifies the C++ solver.

## Tracks

### 1. `lean/` — integer arithmetic scaffold (new, this task)

| Location | `lean/FTK2/ExactPV/` (4 modules) |
|----------|----------------------------------|
| Scope | Quantization → `det3_i128` → 1280-bit PRS → 992-bit CRT → `int256` |
| Toolchain | `lean/lean-toolchain` `leanprover/lean4:v4.22.0`, `elan` + `lake` |
| Dependencies | Std only (offline); Mathlib optional (`lakefile.lean:require`) |
| Build | `cd lean && lake build` — checkable stubs, not full proofs |

Modules — see `lean/README.md` for proof plan:

- **`Det3`** — `det3` multilinearity (add/smul per row) & antisymmetry (swap
  negates, duplicate ⇒ 0).  Matches `parallel_vector_solver.hpp:det3_i128`
  Leibniz formula.
- **`QuantBounds`** — int128 overflow-free: scale 1e6 (≈ 2²⁰) / coords
  [−1e4,1e4] ⇒ `|quant|<2³⁴`, `|det3|<2¹²⁷` (conservative); tet path
  (2¹⁶, edge-diffs 2²³) tighter.
- **`PRS`** — remainder degree-drop invariant skeleton; 1280-bit
  (`PVS_BIG_LIMBS=20`) capacity lemma; `PVS_POLY_ERROR` totality.
- **`CRT`** — 992-bit CRT reconstruction uniqueness skeleton (`M=∏pᵢ`,
  `M>2·H`, Hadamard 917 vs 992, 75-bit margin).

Each `sorry` carries a `TODO` with the intended tactic (`ring`/`grind`/
`decide`/Mathlib CRT).

### 2. `formal/` — combinatorial corpus (pre-existing)

| Location | `formal/` (6 files, ~3.2k lines) |
|----------|----------------------------------|
| Scope | Even-T, G_P 1-manifold, ArithModel, Int256, PremCRT, Qred/RP1 |
| Toolchain | `formal/lean-toolchain` `leanprover/lean4:v4.22.0` |
| Corpus | `EvenT.lean` `GP.lean` `QuadDisc.lean` `Int256.lean` `PremCRT.lean` `QredRP1.lean` `ArithModel.lean` |
| Check | `formal/formal_check.sh` — `lake build` or sorry count |

Detailed in `formal/README.md` and `formal/ROADMAP.md` (6-step plan to
zero `sorry`).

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
# Scaffold track
cd lean && lake build                    # 4 modules, warnings for sorry stubs

# Full combinatorial track
cd formal && ./formal_check.sh           # lake build + sorry/line report
```
