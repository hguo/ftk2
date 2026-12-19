# Formal Verification Roadmap to Final

Current status: 6 Lean files with structure + sorry stubs (ArithModel, Int256, QuadDisc, PremCRT, EvenT, GP).  Full machine-checked closure requires eliminating all sorry.

## Steps to Final (in order)

1. **Int256 kernel** — prove `val = hi*2^128+lo`, `add`/`mul256_128`/`horner` preserve ℤ value under overflow-free precondition `|field|<5e6`.  Tests: exhaustive int128 vs int256 for 930+97 cases.

2. **Prem 1280-bit** — prove `pvs_big` per-step content reduction preserves pseudo-remainder sign and root set; `PVS_POLY_ERROR=-1` sentinel handled.

3. **CRT resultant** — prove 32 primes distinct, product M=2^992, Hadamard 917b < 992b, reconstruction `x if x<M/2 else x-M` yields signed Sylvester determinant, no floats.

4. **Qred/RP1 pairing** — prove `h=gcd(P0..P3)` factoring, `Qred=Q/h` intervals, `sign_at_inf`, `RP1` 0∼n_qr merging gives perfect matching.

5. **Even-T** — close `finset_double_count` + `incidentTets_card_closed` + `owner_unique` → `Even totalTetPunctures`.

6. **G_P manifold** — close `GP_degree_two` (rank=3 generic) → `IsDisjointUnionOfCycles`, `fan_is_disk` convexity.

## Current Progress

- Steps 1-2 outline with axioms, 3-4 theorem statements with sorry
- Steps 5-6 combinatorial structure fleshed out, arithmetic leaves as sorry

## Next Commits

Each step will be pushed as Lean file with reduced sorry count, validated against `tests/test_pv_primitives` 930/930 oracle.

Full final = zero sorry, `lake build` passes.
