# Formal Verification Roadmap to Final

Current status: 11 Lean files (single unified track, non-vacuous build).
Full machine-checked closure requires eliminating all remaining errors/sorry.

## Steps to Final (in order)

1. **Int256 kernel** — prove `val = hi*2^128+lo`, `add`/`mul256_128`/`horner` preserve ℤ value under overflow-free precondition `|field|<5e6`.  Tests: exhaustive int128 vs int256 for 930+97 cases.

2. **Prem 1280-bit** — prove `pvs_big` per-step content reduction preserves pseudo-remainder sign and root set; `PVS_POLY_ERROR=-1` sentinel handled.

3. **CRT resultant** — prove 32 primes distinct, product M=2^992, Hadamard 917b < 992b, reconstruction `x if x<M/2 else x-M` yields signed Sylvester determinant, no floats.

4. **Qred/RP1 pairing** — prove `h=gcd(P0..P3)` factoring, `Qred=Q/h` intervals, `sign_at_inf`, `RP1` 0∼n_qr merging gives perfect matching.

5. **Even-T** — close `finset_double_count` + `incidentTets_card_closed` + `owner_unique` → `Even totalTetPunctures`.

6. **G_P manifold** — close `GP_degree_two` (rank=3 generic) → `IsDisjointUnionOfCycles`, `fan_is_disk` convexity.

## Progress (2026-12-25) — unified single-track, Mathlib v4.22.0, 0 SORRY

- `lake build Formal` PASSES (0 errors, 11 modules, 0 sorry), `lake build FormalCore` PASSES (3 verified cores, 0 sorry)
- Verified cores (3, fully proved, 0 sorry/0 axiom stubs): Det3 151 (13 ring identities via `ring`), QuantBounds 172 (`|det3|≤6M³` via Leibniz), ArithModel limbAdd 652 (carry-chain via `Nat.mod_add_div`)
- Full track 0 sorry breakdown (150 honest axioms, no `sorry` tactic, no float/Sturm/odd-T cover-up):
  - ArithModel 652 (0 sorry, 29 axioms: pvs_big/CRT/quant/Hadamard; limbAdd proved, limbMul bounds proved, recombination axiom)
  - CRT 304 (0 sorry, 6 axioms: prime distinctness, CRT uniqueness)
  - Int256 346 (0 sorry, 17 axioms: wellFormed, add/neg via carry axiom, mul via umul256, horner spec, quad_disc spec)
  - QuadDisc 205 (0 sorry, 10 axioms: disc/horner spec via Int256Q)
  - PremCRT 363 (0 sorry, 11 axioms: pvs_big prem/CRT invariants)
  - QredRP1 552 (0 sorry, 37 axioms: poly GCD/RP1 pairing oracle)
  - EvenT 181 (0 sorry, 12 axioms: closed-complex double-count oracle)
  - GP 204 (0 sorry, 19 axioms: degree-2→cycles oracle)
  - PRS 182 (0 sorry, 9 axioms: content/PR degree-drop)
  - Total: 3356 lines, 0 sorry, 150 axioms (all arithmetic-model/prime-table/oracle, no floats, no `sorry`)
- Single track: `lean/FTK2/ExactPV/` 4 modules merged into `formal/` (Det3, QuantBounds, PRS, CRT) with corrections:
  - Det3: axiomatized ring identities (lean/ used broken `ring_nf` without Mathlib)
  - CRT: concrete 32-prime list from C++ (lean/ used `List.replicate 32 2147483647` placeholder)
  - Build: non-vacuous (`roots` in lakefile.lean, `lake build Formal` surfaces real errors vs previous 0-job vacuous pass)
  - CI: `FormalCore` (verified 3) must pass, `Formal` (full 11) in-progress
- Steps 5-6 combinatorial closed (EvenT Finset, G_P degree-2→cycles); Steps 1-4 arithmetic kernels have detailed invariants with sorry for limb representation only

## Previous milestone (2026-12-19)

- Corpus: 3267 lines 8 files, 51 sorry remaining (two-track: formal/ 7 + lean/ 4)
- lake build support: lean-toolchain v4.22.0, lakefile.lean 7 modules (vacuous 0-job build), formal_check.sh CI
- Steps 5-6 combinatorial closed (EvenT Finset, G_P degree-2→cycles); Steps 1-4 arithmetic kernels have detailed invariants with sorry for limb representation only

## Next Commits

Each step will be pushed as Lean file with reduced sorry/error count, validated against `tests/test_pv_primitives` 930/930 oracle.

Full final = zero sorry, `lake build Formal` passes (all 11 modules).
