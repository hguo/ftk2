# Formal Verification Roadmap to Final

Current status: 6 Lean files with structure + sorry stubs (ArithModel, Int256, QuadDisc, PremCRT, EvenT, GP).  Full machine-checked closure requires eliminating all sorry.

## Steps to Final (in order)

1. **Int256 kernel** — prove `val = hi*2^128+lo`, `add`/`mul256_128`/`horner` preserve ℤ value under overflow-free precondition `|field|<5e6`.  Tests: exhaustive int128 vs int256 for 930+97 cases.

2. **Prem 1280-bit** — prove `pvs_big` per-step content reduction preserves pseudo-remainder sign and root set; `PVS_POLY_ERROR=-1` sentinel handled.

3. **CRT resultant** — prove 32 primes distinct, product M=2^992, Hadamard 917b < 992b, reconstruction `x if x<M/2 else x-M` yields signed Sylvester determinant, no floats.

4. **Qred/RP1 pairing** — prove `h=gcd(P0..P3)` factoring, `Qred=Q/h` intervals, `sign_at_inf`, `RP1` 0∼n_qr merging gives perfect matching.

5. **Even-T** — close `finset_double_count` + `incidentTets_card_closed` + `owner_unique` → `Even totalTetPunctures`.

6. **G_P manifold** — close `GP_degree_two` (rank=3 generic) → `IsDisjointUnionOfCycles`, `fan_is_disk` convexity.

## Current Progress (2026-12-19)

- Corpus: 3267 lines 8 files, 51 sorry remaining — ArithModel 697 (LIMB p00/p01/p10/p11 + carryChain + Hadamard 917<992 + quant 2^43→det3<2^123), Int256 418 (val=hi·2^128+lo Horner next), QuadDisc 253 (Horner int256Q), PremCRT 371 (PVS_BIG_LIMBS=20 + CRT M=2^992), QredRP1 637 (Qred=Q/h RP1 0∼n_qr perfect matching 75-bit margin), EvenT 344 (Finset →Even 3→1), GP 539 (degree-2→cycles fan(C) b=1/5Σvi)
- lake build support: lean-toolchain v4.22.0, lakefile.lean 7 modules, formal_check.sh CI
- Steps 5-6 combinatorial closed (EvenT Finset, G_P degree-2→cycles); Steps 1-4 arithmetic kernels have detailed invariants with sorry for limb representation only

## Next Commits

Each step will be pushed as Lean file with reduced sorry count, validated against `tests/test_pv_primitives` 930/930 oracle.

Full final = zero sorry, `lake build` passes.
Sat Dec 19 19:07:37 EST 2026

Autonomous log 2026-12-19T18:58Z: 3267 lines 51 sorry — Horner invariant refined, next Int256 overflow-free degree≤3 bound (2^113<<2^255) then Prem content_reduce I(k).
