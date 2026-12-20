# Stitching at Scale — DSU ComponentId across 10M+ tets

Per-tet `ExactPV2Result::{n_punctures,n_pairs,pairs}` correct (even-T 930+97+3 pass).
Global assembly: D01/D00 min-face ownership, RP1 infinity, D12 zero-face duplicates already handled in solver (27ecbd7).
At scale: MPI partition → DSU `ComponentId` via `form_general_manifold_patches` k=2, boundary `G_P` cycles `∪fan(C)` need cross-rank `UF` merge on shared faces.

Plan: MPI out-of-core, per-rank `UF` then global `MPI_Allreduce` on boundary triangle `(T,root_idx)` keys, min-lex diagonal/fan per pentatope.

Status: stub 2026-12-20, 3 agents parallel with 2+3.
