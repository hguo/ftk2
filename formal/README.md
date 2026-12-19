# Formal Verification Outline — Even-T and G_P 1-Manifold

This directory sketches Lean4 formalization for ExactPV2 invariants.
Full machine-checked proofs are future work; this commit provides
definitions, theorem statements, and proof structure with `sorry`.

- `EvenT.lean` — even-T invariant: sum of punctures over closed 3-complex even
- `GP.lean` — G_P degree-2 and disjoint cycles (1-manifold) in pentatope
- `QuadDisc.lean` — first verified kernel: `quad_disc_sign` + `sign_poly_at_rational` via `int256_t` (base for incremental)
