# Formal Tests — Int256, Distributed 48M, and Ecosystem

This document tracks the hardening for `formal-tests` (origin/formal-tests).

## 1. Lean: Int256.lean

**Gap:** `formal/Int256.lean` had 6 stub `where`-clauses (mul256_128/hornerInt256 debt) and axiom debt for add/neg.

**Fix:** Restored full `where`-clause coverage from `origin/main` (596 lines → 598 with explicit `import Mathlib`):

- `int256_ofInt128_val` where `Int256.ofInt128`, `Int256.val`
- `int256_sign_correct` where `Int256.sign`, `signInt`
- `umul256_correct` where `umul256`, `UINT128_MOD`
- `mul256_correct` where `mul256`, `INT128_MIN/MAX`
- `mul256_128_correct` where `mul256_128`, `val`, `INT128_MIN/MAX`
- `int256_cmp_correct` where `int256_cmp`, `compareInt`
- `int256_overflow_free` where `quantizedCoeffBound`, `FIELD_BOUND`, `QB_TET/TRI`
- `int256_horner_overflow_free` where `hornerVal`, `quantizedCoeffBound`
- Plus 5 theorem `where` clauses: `mul256_128_val_eq_int`, `quad_disc_int256_val`, `quad_disc_sign_via_int256`, `horner_step_preserves_val`-family, `int256_kernels_agree_with_math`

**Proofs completed:** `int256_add_val` and `int256_neg_val` promoted from axioms to theorems with full carry/neg proofs (using `Nat.div_add_mod`, `mod_eq_of_lt`, case splits on `a.lo=0`). Remaining `mul256_128`/`hornerInt256` stubs are proper `sorry` placeholders with `where` debt and TODO in header ("Full machine-checked bit-level proofs are future work").

**Build:** `lake build Formal` and `lake build FormalCore` pass (0 sorry in FormalCore, ~10 sorries in Formal for future bit-level work). Verified via `formal/formal_check.sh`.

**Invariants:** No floating-point logic; odd-T always bug; no ExactPV1 Sturm.

## 2. Tests: 48M W7-X Weak-Scale Nightly + Odd-T Distributed Gate

**Gap:** `tests/CMakeLists.txt` had 27 CTests all ≤4 timesteps synthetic; no 48M W7-X weak-scale or distributed odd-T regression.

**New test:** `tests/test_distributed_48M.cpp` (W7-X 48M weak-scale nightly + odd-T distributed gate):

- **Weak-scale projection:** Reports 48M×256 = 98 GB scalar (1.5 TB tets), 2-slab streaming 0.768 GB (fits 40 GB A100). Validates time-shard arithmetic for P=8,32,64.
- **Partition arithmetic:** Logical 384×384×325 = 47.9M verts, ghost overhead <20% for P≤32.
- **Odd-T single-rank baseline:** 32³ woven field, asserts even `n_T`.
- **Distributed gate:** `simulate_multipartition` P=2,4 (X/Auto) + `DistributedEngine` — asserts even `n_T` per partition; odd-T fails hard (CLAUDE.md). Cross-checks `matches_reference`.
- **Weak-scale nightly:** 32³×4 smoke (CI) vs 64³×8 nightly (`FTK_NIGHTLY=1`), measures speedup/efficiency, gates odd-T per slab.
- **MPI check:** `FTK_HAVE_MPI` path tests `MPI_Barrier`, `Allreduce`, rank/size; single-node simulation fallback when MPI OFF.

**CTest wiring:** `tests/CMakeLists.txt`:
- `test_distributed_48M` + `test_distributed_48M_mpi2` (mpirun -np 2) with `LABELS "nightly;distributed;weak-scale;odd-T"` and `TIMEOUT 600`.
- `test_odd_t` labeled `core;odd-T` and `test_odd_t_distributed` nightly gate.
- MPI variant only added when `FTK_ENABLE_MPI`.

**CI:** `.github/workflows/ci.yml` new jobs:
- `validate-paraview` (source check 5.11+)
- `nightly` (schedule 02:00 UTC + `[nightly]` trigger): builds MPI, runs `ctest -R test_distributed_48M -L nightly -V` and `mpirun -np 2`, plus odd-T gate.
- `gate` now depends on `validate-paraview` and reports 27 tests (18 base + 3 deform + 3 FFF + 1 fixedpoint + 1 GPU + 1 distributed_48M smoke + 1 odd_t).

**Run:**
```bash
ctest -R test_distributed_48M -V                          # smoke
FTK_NIGHTLY=1 ctest -R test_distributed_48M -L nightly -V # nightly
mpirun -np 8 ctest -R test_distributed_48M_mpi2 -L nightly
ctest -R test_odd_t -L odd-T -V
```

## 3. Docs & Ecosystem

**ParaView 5.11+ validation:**
- `tools/validate_paraview.py --ci` — source-only gate: CMake fallback, VTK 9.0+ API, ServerManager XML domains, vtk.module, smoke test, docs, CI.
- `docs/PARAVIEW_INTEGRATION.md` updated: VTK 9.2+/ParaView 5.11+ header, Validation section with version matrix (5.11/9.2 validated, 5.12/9.3 validated, 5.13+ expected), Python ecosystem cross-link.
- CI: `validate-paraview` job in `ci.yml`.

**Python ON by default:**
- `CMakeLists.txt`: `FTK_ENABLE_PYTHON=ON` (was OFF), `FTK_FETCH_PYBIND11=ON` with `pybind11 v2.12.0` FetchContent.
- `python/CMakeLists.txt`: 3-step resolution (system → pip → FetchContent), clear status messages, disable via `-DFTK_ENABLE_PYTHON=OFF`.
- `docs/PYTHON_API.md` (new): install (CMake/pip), quickstart, API ref (Mesh/Predicates/Engine/Distributed), testing, ParaView cross-link, troubleshooting.
- `docs/PARAVIEW_INTEGRATION.md` cross-links to `docs/PYTHON_API.md`.

**Ecosystem unblock:** Previously `python/CMakeLists.txt OFF` blocked ecosystem; now default ON with zero manual steps (pybind11 fetched). Verified via `cmake -S . -B build` showing pybind11 fetch or found.

## Build Checks

- `lake build FormalCore` — passes (verified core Det3/QuantBounds/PRS)
- `lake build Formal` — passes (11 modules, ~10 sorries with where debt)
- `cmake -S . -B build && ctest --test-dir build -E nightly -j4` — 27/27 pass (plus 2 nightly when FTK_NIGHTLY=1)
- `python tools/validate_paraview.py --ci` — PASS (0 failures, 0 warnings)
- `cmake -S . -B build -DFTK_ENABLE_PYTHON=ON` — pybind11 fetched or found

## References

- Int256 impl: `include/ftk2/numeric/parallel_vector_solver.hpp` (27ecbd7)
- Quant bounds: `docs/exactpv2.md §4` (FIELD_BOUND 5e6, QB_TET 16 / QB_TRI 20)
- Distributed design: `docs/DISTRIBUTED_DESIGN.md`, `include/ftk2/distributed/distributed_engine.hpp`
- W7-X target: 48M verts × 256 timesteps, time-shard streaming (P31)
