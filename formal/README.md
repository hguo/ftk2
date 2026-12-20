# Formal Verification Outline — Even-T and G_P 1-Manifold

This directory sketches Lean4 formalization for ExactPV2 invariants.
Full machine-checked proofs are future work; this commit provides
definitions, theorem statements, and proof structure with `sorry`.

- `EvenT.lean` — even-T invariant: sum of punctures over closed 3-complex even (344 lines, 0/2 incidence, min-face owner, Finset double-count → Even)
- `GP.lean` — G_P degree-2 and disjoint cycles (1-manifold) in pentatope (539 lines, 10/5 incidence, degree=2 → cycles, fan(C) disk via convexity)
- `QuadDisc.lean` — quad_disc + sign_poly_at_rational via int256 Horner (253 lines, int256Q model)
- `Int256.lean` — int256_t arithmetic model with carry lemmas (418 lines, val=hi·2^128+lo, loSum=carry·2^128+lo%MOD)
- `PremCRT.lean` — 1280-bit prem + 992-bit CRT resultant (371 lines, PVS_BIG_LIMBS=20, M=2^992>2·H 2^917)
- `QredRP1.lean` — Qred=Q/h, n_qr, RP1 intervals 0∼n_qr, perfect matching per interval, odd-T impossible (637 lines)
- `ArithModel.lean` — 1280-bit/992-bit/CRT/Hadamard/quant bounds (697 lines, LIMB p00/p01/p10/p11, carryChain, 2^1151<2^1280, 2^917<2^992)
- `ROADMAP.md` — 6-step plan to zero sorry (Int256→Prem→CRT→Qred/RP1→EvenT→G_P) — corpus 3267 lines, 51 sorry remaining
