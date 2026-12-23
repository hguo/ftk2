# FTK2 Integration Plan (Dec 22 2026)

This doc defines merge order for the three Dec 22 integration branches onto `main`.

## Branches (all from origin/main 10ccdfd)

| Branch | Contents | Tests | Commit |
|--------|----------|-------|--------|
| `integrate-m4a` | Stable FFF (6a4f7a7) + FixedPoint/Orientation (c097d15) | 18/18 + 2900+ FFF + 52 fixedpoint | c076c28 |
| `integrate-deforming` | Deforming docs (47d3f27) + generator (4348a13) + structure (6240aa9) | 659+913+37 | 7f190f5 |
| `integrate-m2-terrain` | Unstructured GPU extrusion (9b722f0) + terrain PV (758e950) | 495 + pv_2d | e94b28b |

## Dependency Graph

```
origin/main (10ccdfd)
    ├─► integrate-m4a
    ├─► integrate-deforming
    └─► integrate-m2-terrain
                  \
                   └─► main (sequential merge, see below)
```

No file-level conflicts between the three branches except:
- `docs/ROADMAP.md` — status checkboxes (union)
- `include/ftk2/numeric/unstructured_gradient_cuda.hpp` — CUDA namespace fix (identical, pick either)
- `CMakeLists.txt` — C++20 requires (pick newer)
- `tests/CMakeLists.txt` — additive (union)

## Merge Sequence (recommended)

1. `git checkout main && git merge --no-ff integrate-m4a` — validates FFF+FixedPoint; ROADMAP M4 FFF/Orientation/ FixedPoint → [x]
2. `git merge --no-ff integrate-deforming` — adds 3 deforming layers; ROADMAP M4 Deforming → [x]
3. `git merge --no-ff integrate-m2-terrain` — completes M2 GPU; ROADMAP M2 → [x] (already [x] in integrate-m2t, keep)
4. Final ROADMAP sync: all M4 [x], M2 [x], bump Current Test Status to 22+ tests (18 base + 4 new).

Each step: isolated build + `ctest --test-dir build -j` + MPI np=2/4 smoke.

## Alternative: Squash

If linear history preferred, `git merge --squash` each then single commit per milestone, but lose SHAs; no-ff preferred for traceability.

## NFS Worktree Isolation

All integrations used `git worktree add /tmp/ftk2-integrate-*` to avoid main worktree contention on NFS. Keep pattern for future parallel merges.

## Post-Merge

- Push `main`, tag `v2.1.0-rc1` on green CI.
- Delete remote integration branches after 1 week: `git push origin --delete integrate-m4a integrate-deforming integrate-m2-terrain`
- Merge `planning-next-milestones` docs separately (no code deps).
