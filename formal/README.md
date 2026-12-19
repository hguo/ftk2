# Formal Verification Outline — Even-T and G_P 1-Manifold

This directory sketches Lean4 formalization for ExactPV2 invariants.
Full machine-checked proofs are future work; this commit provides
definitions, theorem statements, and proof structure with `sorry`.

- `EvenT.lean` — even-T invariant: sum of punctures over closed 3-complex even (243 lines, closed 0/2 incidence, min-face owner)
- `GP.lean` — G_P degree-2 and disjoint cycles (1-manifold) in pentatope (215 lines, 10/5 incidence, fan(C) disk)
- `QuadDisc.lean` — first verified kernel: `quad_disc_sign` + `sign_poly_at_rational` via `int256_t` (35 lines)
- `Int256.lean` — int256_t arithmetic model with carry lemmas (415 lines, val=hi*2^128+lo)
- `PremCRT.lean` — 1280-bit prem + 992-bit CRT resultant (371 lines, PVS_BIG_LIMBS=20, M=2^992>2·H)
- `QredRP1.lean` — Qred=Q/h, n_qr, RP1 intervals, perfect matching per interval, odd-T impossible (637 lines)
- `ArithModel.lean` — 1280-bit/992-bit/quant overflow-free axioms (40 lines)
- `ROADMAP.md` — 6-step plan to zero sorry (Int256→Prem→CRT→Qred/RP1→EvenT→G_P)
