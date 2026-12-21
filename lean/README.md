# Lean4 Verification — ExactPV Integer Arithmetic Invariants

This directory is the **checkable scaffold** for the ExactPV float-free
pipeline (`include/ftk2/numeric/parallel_vector_solver.hpp`, ~6.5k LOC).
It provides Lean4 modules that state and partially prove the four
families of integer invariants described below.  All theorems are
type-checked by `lake build`; `sorry` stubs mark obligations whose
closing proofs are future work (each carries a `TODO` with the proof
strategy).

No floating-point logic appears.  Odd-T count is always treated as a bug.

## Modules

| Module | Claim | Status |
|--------|-------|--------|
| `FTK2.ExactPV.Det3` | `det3` is multilinear (add/smul per row) and alternating (swap negates, duplicate ⇒ 0) — the structural identities that sign derivations depend on | Definitions + theorem statements; ring identities are `sorry` with `ring`/`grind` sketch |
| `FTK2.ExactPV.QuantBounds` | Quantization at scale 1e6 (≈ 2²⁰) with coords in [−1e4,1e4] keeps `|quant| < 2³⁴` and `|det3| < 2¹²⁷`, so `__int128` never wraps; tet path (2¹⁶, edge-diffs 2²³) proved tighter | Nat bounds `decide`-checked; ℤ `det3` triangle bound is `sorry` |
| `FTK2.ExactPV.PRS` | Each `prem` step strictly drops degree (or zeroes it); per-step content reduction preserves the root set / GCD; 1280-bit capacity (`PVS_BIG_LIMBS=20`) suffices; `PVS_POLY_ERROR` sentinel is total | Degree-drop & capacity lemmas `decide`-checked; PRS chain lemmas `sorry` |
| `FTK2.ExactPV.CRT` | CRT reconstruction from 32 distinct 31-bit primes is unique (pairwise coprime ⇒ `x ≡ y mod M`); with `log₂ M=992 > 2·H=2⁹¹⁸` the balanced residue recovers the exact Sylvester determinant and its sign | `M > 2·H`, margins `decide`-checked; Garner uniqueness & sign recovery `sorry` |

Re-exports: `FTK2.lean` / `FTK2/ExactPV.lean` (umbrella).

## Build

```bash
# Requires elan + Lean 4.22.0 (see lean-toolchain)
elan toolchain install leanprover/lean4:v4.22.0
lake build          # scaffold: succeeds with warnings (sorry stubs)
lake build FTK2     # build the library specifically
```

`lake build` in this directory currently succeeds (exit 0) with
`sorry` warnings — the scaffold is checkable but not yet fully proved.
Full closure (zero `sorry`, Mathlib `ring`) is tracked in
`../formal/ROADMAP.md`.

## Proof plan

1. **Det3** — enable `Init.Grind.Ring.Basic` (`grind`) or Mathlib (`ring`)
   to close the 10 ring-identity `sorry`s; add `Matrix.det` equivalence
   (`det3_eq_matrix_det`).
2. **QuantBounds** — discharge `det3Int_abs_le_6_M3` via `Int.natAbs` lemmas
   (triangle inequality over 6 Leibniz terms).
3. **PRS** — formalize `prem` as polynomial division in `ℤ[X]`; prove
   `prs_degree_drop` from leading-coefficient cancellation; close chain
   length / termination by well-founded induction on degree.
4. **CRT** — verify the concrete 32-prime list (`decide` + `Nat.Prime`),
   derive pairwise coprimality, prove CRT uniqueness via
   `ZMod.chineseRemainder` (Mathlib) or direct Nat CRT, then close
   `crt_signed_correct` / `crt_resultant_exact`.

## Relation to `formal/`

The pre-existing `formal/` directory (tracked separately) contains the
6-file `ArithModel`/`Int256`/`PremCRT`/`QredRP1`/`EvenT`/`GP` corpus for
the full ExactPV2 combinatorial invariants.  `lean/FTK2/ExactPV/` is the
new, self-contained integer-arithmetic track requested in the scaffold
task; it is intentionally small (4 modules, std-only, no Mathlib fetch)
so it builds offline.  A future consolidation may merge the two tracks.

No `formal/` logic was modified; see `../docs/VERIFICATION.md` for the
cross-link.

## Mathlib

Mathlib is optional.  To enable it, uncomment the `require mathlib` line
in `lakefile.lean`, ensure `lean-toolchain` matches `mathlib4`'s
toolchain, and run `lake update && lake build`.  All `sorry` stubs that
are pure ring identities then close with `ring`; `Nat.Prime` /
`Nat.Coprime` / `List.prod` / `ZMod.chineseRemainder` become available.

## References

- `include/ftk2/numeric/parallel_vector_solver.hpp` — C++ implementation
- `docs/exactpv2.md` — ExactPV2 design (PRS/resultant/CRT/GCD)
- `docs/VERIFICATION.md` — verification entry-point (this scaffold + `formal/`)
- `formal/README.md` / `formal/ROADMAP.md` — broader combinatorial track
