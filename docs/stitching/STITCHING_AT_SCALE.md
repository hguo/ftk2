# Stitching at Scale — DSU ComponentId across 10M+ tets

Per-tet `ExactPV2Result::{n_punctures,n_pairs,pairs}` correct (even-T 930+97+3 pass).
Global assembly: D01/D00 min-face ownership, RP1 infinity, D12 zero-face duplicates already handled in solver (27ecbd7).
At scale: MPI partition → DSU `ComponentId` via `form_general_manifold_patches` k=2, boundary `G_P` cycles `∪fan(C)` need cross-rank `UF` merge on shared faces.

Plan: MPI out-of-core, per-rank `UF` then global `MPI_Allreduce` on boundary triangle `(T,root_idx)` keys, min-lex diagonal/fan per pentatope.

Status: stub 2026-12-20, 3 agents parallel with 2+3.

## Boundary Handling

- `D01/D00` min-face: `punctureOwner` via `min?` on `carriers` ensures each `(T,root_idx)` owned by exactly one tet, no duplicate across MPI rank
- `RP1` `0∼n_qr` mergeInfinity via `rp1_arc_is_inside` on ∞ arc, `sameRP1Interval` equiv, `numRP1Intervals` n_qr+1→n_qr
- `G_P` boundary: `GP_V=⋃E_H.dedup` `GP_E=⋃S_H` per pentatope, cross-rank merge on `GP_V` keys `(tri_id,root_idx)` global id
// Agent-2b: D12 zero-face + Q≡0 volume + T4/T6 multipuncture torture
// Seeds 8 (T2_Q3-_D12) and 100012 already verified, add pentatope Q≡0 D34 whole-volume via is_pentatope_whole_volume_i128
// Multipuncture: same triangle multiple (T,root_idx) distinct via Pk cubic 1 vs 3 roots, G_P degree-2 holds
// Benchmark: 16^4 1215000 pentatopes → stress parity even-T, maxT, pair_mismatch via test_parity_stress
