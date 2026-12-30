# Formal Verification — ExactPV Integer Arithmetic & Topology

Single Lean4 verification track for ExactPV2 (`formal/`, 11 modules, ~4.5k
lines).  Previously two tracks (`formal/` 7 + `lean/FTK2/ExactPV/` 4) were
unified here (2026-12-25); the build is now non-vacuous (`roots` in
`lakefile.lean`) and surfaces real errors.

## Verified core — `lake build FormalCore` (0 errors, must pass)

- `Det3.lean` — det3 multilinearity & antisymmetry (axiomatized ring identities)
- `QuantBounds.lean` — int128 overflow-free (decide + triangle bound axiom)
- `PRS.lean` — PRS degree-drop & 1280-bit capacity

## In-progress — tracked in `ROADMAP.md`

- `ArithModel.lean` — 1280-bit/992-bit/CRT/Hadamard/quant bounds (697 lines)
- `Int256.lean` — int256_t arithmetic model (418 lines)
- `PremCRT.lean` — 1280-bit prem + 992-bit CRT resultant (371 lines)
- `QredRP1.lean` — Qred=Q/h, RP1 intervals, perfect matching (637 lines)
- `EvenT.lean` — even-T invariant (344 lines)
- `GP.lean` — G_P 1-manifold (539 lines)
- `QuadDisc.lean` — quad_disc + sign_poly_at_rational (253 lines)
- `CRT.lean` — 992-bit CRT uniqueness with concrete 32-prime list (315 lines)

## Running

```bash
cd formal && lake build FormalCore   # verified core (must pass)
cd formal && lake build Formal       # full track (in-progress modules surface errors)
cd formal && ./formal_check.sh       # CI: both + sorry/line report
```

## Principles

- No floating-point logic.  Odd-T is always a bug.  No ExactPV1 Sturm.
- See `docs/VERIFICATION.md` (entry-point) and `ROADMAP.md` (6-step plan).
