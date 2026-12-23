# FTK2 Integration Plan — Merge Order to `main`

**Date:** Dec 22, 2026 · **Base:** `origin/main` (10ccdfd) · **Planning branch:** `planning-next-milestones`

This doc defines how the three active integration branches land on `main` for M6,
their dependencies, conflict hotspots, and verification gates. All work uses isolated
git worktrees to avoid NFS contention on shared `build*/`.

---

## 1. Branch Inventory

| # | Integration branch | Tip | Contents | Origin branches folded |
|---|-------------------|-----|----------|------------------------|
| A | `integrate-m4a` | 0977d67 | M4 Stable FFF (Theisel 2010) + demos + YAML dispatch + tests | `m4-stable-fff` (6a4f7a7, incl. 1d0dc3e, 37ed470, 9d93107) |
| B | `integrate-deforming` | 1abe4e4 | Deforming tet generator (Ren & Guo CGF 2025) + golden validation + multi-slab chaining | `m4-deforming-generator` (4348a13, 8862f54, 13554cf) + `m4-deforming-mesh-docs` (47d3f27) |
| C | `integrate-m2-terrain` | e94b28b | M2 unstructured GPU extrusion (explicit+implicit, diagonal fix) + terrain PV fixes | `m2-unstructured-gpu` (9b722f0, 6e647bc, b677012) + `terrain-pv-v2` (758e950: adaptive QB, D11 chain, Gaussian smoothing) |

Deferred (already on `main` or to be folded separately):

* `m4-fixedpoint-orientation` (c097d15) — FixedPoint migration + `orientation.hpp` (vertex-ID parity). Merge as prerequisite to A or cherry-pick before A if rebase needed.
* `m4-deforming-structure` (6240aa9) — `DeformingUnstructuredMesh` + `DeformedExtruded` decorator. Lands via B's successor (or as B2 if B is generator-only).
* `m4-deforming-mesh` (10ccdfd alias) / docs-only (47d3f27) — no-op if `main` already has it.

---

## 2. Dependency Graph

```
origin/main (10ccdfd)
    │
    ├─► [optional] c097d15 FixedPoint/Orientation ─┐
    │                                               │
    ├─► A: integrate-m4a (FFF) ─────────────────────┼─► A' (main+A [+c097d15])
    │                                               │         │
    │         B: integrate-deforming (generator) ───┼────────►├─► B' (main+A+B)
    │                                               │         │         │
    │         C: integrate-m2-terrain (GPU+terrain) ┘         └────────►├─► C' (main+A+B+C) = M6 tip
    │
    └─► independent: none — all three touch distinct subsystems
```

* **A** has no hard dependency on B/C (stable_fff is solver-level; deforming is mesh-level).
* **B** is mesh/topology only; safe after A.
* **C** touches `CMakeLists.txt` + `poly_solver` + GPU kernels; merge last to absorb conflicts.
* If `c097d15` not yet on `main`, cherry-pick it before A to avoid `unstructured_gradient_cuda.hpp` namespace churn in A+B+C.

Textual DAG (for `dot` if needed):

```
digraph { rankdir=LR;
  main -> A; main -> c097d15 -> A;
  A -> B; A -> C; B -> C;
  C -> M6;
}
```

---

## 3. Final Merge Sequence (onto `main`)

Execute from `planning-next-milestones` worktree or a fresh `main` worktree.
Each step: `git merge --no-ff <branch>`, resolve, `cmake --build` + `ctest`.

### Step 0 — Pre-flight (origin/main)

```bash
git worktree add /tmp/ftk2-m6-main -b m6-main origin/main
cd /tmp/ftk2-m6-main
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DFTK_ENABLE_EXAMPLES=ON
cmake --build build -j8 && ctest --test-dir build -j4   # 18/18 on 10ccdfd
```

### Step 1 — FixedPoint/Orientation (if not on main)

```bash
git cherry-pick c097d15   # or: git merge --no-ff m4-fixedpoint-orientation
cmake --build build -j8 && ctest --test-dir build -j4
# gate: test_fixed_point_migration + 18/18
```

### Step 2 — A: Stable FFF

```bash
git merge --no-ff integrate-m4a -m "M6 Step 2: Integrate M4 Stable FFF (0977d67)"
cmake --build build -j8 && ctest --test-dir build -j4   # 21/21 incl. test_stable_fff, test_fff_comprehensive
```

*Expected conflicts:* `tests/CMakeLists.txt` add order, `docs/ROADMAP.md` M4 checkboxes,
`unstructured_gradient_cuda.hpp` 3-line namespace line (trivial).

### Step 3 — B: Deforming Generator

```bash
git merge --no-ff integrate-deforming -m "M6 Step 3: Integrate Deforming Generator (1abe4e4)"
cmake --build build -j8 && ctest --test-dir build -j4   # + test_deformed_tet_generator, test_deforming_golden (913 checks)
./build/examples/deforming_multislab_demo  # 5x5x3 ~0.54ms, 100 verts 280 tets
```

*Expected conflicts:* `examples/CMakeLists.txt` (demo targets), `tests/CMakeLists.txt`,
`src/core/CMakeLists.txt` vs `src/numeric/CMakeLists.txt` (new .cpp).

### Step 4 — C: M2 GPU Extrusion + Terrain PV

```bash
git merge --no-ff integrate-m2-terrain -m "M6 Step 4: Integrate M2 GPU Extrusion + Terrain PV (e94b28b)"
cmake --build build -j8 && ctest --test-dir build -j4
cmake -S . -B build_cuda -DFTK_ENABLE_EXAMPLES=ON -DFTK_HAVE_CUDA=ON  # if nvcc available
# gates: test_unstructured_gpu_extrusion 495/495, test_unstructured_gradient_cuda 851/851 (CPU fallback)
```

*Expected conflicts:* `CMakeLists.txt` CUDA C++20 flag, `parallel_vector_solver.hpp` quantization
vs `fixed_point.hpp` alias, `docs/ROADMAP.md` M2 status.

### Step 5 — Push to `main`

```bash
git push origin m6-main:main   # or: merge m6-main into planning-next-milestones then PR
git tag v2.1.0-m6 -m "M6 Integration & Hardening tip (A+B+C)" && git push origin v2.1.0-m6
```

If using GitHub PR: `gh pr create --base main --head m6-main --title "M6: Integrate FFF + Deforming + M2 GPU/Terrain"`.


---

## 4. Worktree Isolation (NFS Contention Avoidance)

* **One worktree per integration branch** — already in use: `/tmp/ftk2-m4-stable-fff`,
  `/tmp/ftk2-deforming-generator`, `/tmp/ftk2-integrate-m2t`, `/tmp/ftk2-planning`.
* **Build dirs are worktree-local** (`build/`, `build1/`, `build3/`, `build_cuda/` inside each
  worktree). Never share `build/` across worktrees on NFS — concurrent `ninja`/`make` corrupts
  `CMakeCache.txt` and object files.
* **NFS-safe pattern:** `cmake -S . -B build -DCMAKE_BUILD_TYPE=Release` per worktree; `ctest`
  runs single-threaded per worktree, parallel across worktrees is OK if build dirs are distinct.
* **Cleanup:** `git worktree remove /tmp/ftk2-m4-stable-fff --force` after merge; remove `build*`
  dirs before worktree removal to avoid NFS stale-handle.

---

## 5. Conflict Hotspots & Resolution Notes

| File | Branches touching | Resolution |
|------|-------------------|------------|
| `CMakeLists.txt` | A (no), B (src/core), C (CUDA C++20, src/numeric) | Accept both `add_subdirectory` entries; keep `cmake_minimum_required 3.15`, `C++20` for CUDA |
| `include/ftk2/numeric/unstructured_gradient_cuda.hpp` | A (namespace detail), B (include guard), C (kernel decl) | Keep `namespace ftk2::detail` for kernel; deduplicate include |
| `tests/CMakeLists.txt` | A (+3 tests), B (+2 tests), C (+1 test) | Union of all `add_executable` + `add_test` lines; sort alphabetically |
| `examples/CMakeLists.txt` | A (+3 examples), B (+2 examples) | Union; guard CUDA examples on `FTK_HAVE_CUDA` |
| `docs/ROADMAP.md` | A, B, C all mark `[ ]`→`[x]` | Union of all newly-checked items; preserve commit SHAs per item |
| `include/ftk2/numeric/parallel_vector_solver.hpp` | C (terrain PV QUANT), c097d15 (FixedPoint alias) | Keep `FixedPointSoS::kScale` alias + terrain adaptive QB; add `static_assert` both match |
| `.gitignore` | A (comparison.vtp) | Union |

No code in `formal/` or `lean/` is touched by A/B/C; Lean 0-sorries invariant preserved.

---

## 6. Verification Checklist (per merge)

* [ ] `cmake --build build -j8` clean (no warnings promoted to errors).
* [ ] `ctest --test-dir build -j4` 18/18 + new tests (expected 21–23 total after C).
* [ ] `mpirun -np 2/4/8 ./build/tests/ftk2_test_distributed` 6/6 per-rank (if MPI available).
* [ ] `ctest -R odd_t` / terrain PV odd-T case does not hit `[SCAFFOLD]`-suppressed failure.
* [ ] `lake build` in `formal/` and `lean/` still 0 sorries.
* [ ] `docs/ROADMAP.md` reflects merged SHAs; no duplicate `[x]` entries.

---

## 7. Rollback

Each step is a `--no-ff` merge commit. To revert a step without rewriting history:

```bash
git revert -m 1 <merge-commit-SHA>   # revert the merge
```

To reset `m6-main` to `origin/main`:

```bash
git reset --hard origin/main && git push --force-with-lease origin m6-main:main
```

---

*ExactPV predicate stays integer-only; odd-T failures are surfaced, not patched; no float hacks.*
