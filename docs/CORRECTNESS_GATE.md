# Correctness Gate — ExactPV2 / CoDATA

**Branch:** `correctness` from `origin/merge-main` (`188ee4f`).  
**Date:** 2026-12-31.  
**Applies to:** every push / PR (via `.github/workflows/correctness.yml`) and nightly (via `tools/correctness_gate.sh`).  
**Baseline that must pass:** `origin/codata-final` — **11.64% at 2M 1K → 1.20 TFLOP** single-prec pure-GPU giant kernel (see `docs/CODATA_BEST.md` §2 and `docs/CODATA_FINAL.md`).  No floating-point logic, odd-T never, no ExactPV1.

> **CLAUDE.md constraints (authoritative):**
> 1. NEVER introduce floating-point logics; floating numbers in the logic is not Kosher.
> 2. Odd-T count is always a bug; do not cover up any of these cases!
> 3. No ExactPV1 logics such as floating-point Sturm sequences.

---

## 1  The four gates

| # | Name | What it checks | Where it runs | On failure |
|---|------|----------------|---------------|------------|
| **1** | **No floating-point logic** | No `double` in device compute; no floating epsilon/threshold branching for topology. Allowed: `float` for interpolation, `float` literals with `f` suffix, `1e-6f` in `clamp_f` geometry. Banned: bare `double` type or `if (x < 1e-*threshold)` deciding parity/ownership. Scope: `src/particle/codata_opt.inc`. | `tools/correctness_gate.sh` § Gate 1 + `correctness.yml` `static-gates` | `::error` — CI blocks merge. |
| **2** | **No ExactPV1 import** | ExactPV1 floating-point Sturm (`SturmSeqDouble`, `build_sturm_double`, `sturm_count_at`, `SturmSeqDeg4`, `build_sturm_deg4`, `sturm_count_d4`, `eval_poly_sturm`, `tighten_root_interval`, `isolate_cubic_roots`) must live inside `EXACTPV1_STURM_GUARD_BEGIN` / `EXACTPV1_STURM_GUARD_END` markers in `include/ftk2/numeric/parallel_vector_solver.hpp`. New Sturm definitions outside the guard are blocked. New `#include` that pulls ExactPV1 paths into ExactPV2 is flagged.  ExactPV1 remains buildable with `-DFTK_ENABLE_EXACTPV1=ON`. | `tools/correctness_gate.sh` § Gate 2 + `correctness.yml` `static-gates` | `::error` — CI blocks merge. |
| **3** | **Odd-T never** | `test_odd_t` — deterministic `8³` woven field via `SimplicialEngine` + `ContourPredicate`; `CHECK(n_T % 2 == 0)` hard assert.  Odd `n_T` is always a bug per `CLAUDE.md`; the test returns non-zero (CI failure) and prints `** ODD-T BUG **`.  Advisory probe `synthetic_woven_2Dt` is documented but not gating.  Label: `odd-T`. | `ctest -R test_odd_t` + `ctest -L odd-T` in `correctness.yml` `build-and-gates` | `ctest` failure — CI blocks merge. |
| **4** | **1e-12 bitwise** | `test_codata_verify` — CPU path: bitwise identity + `max_err < 1e-12` (double) / `1e-6` (float) invariants from `docs/CODATA_BEST.md` §3.  GPU path (nightly): `bench_codata_gpu_verify` `N=10K 100 RK4 warmup20 median100` GM-POP vs CoDATA giant kernel `max_err < 1e-12`.  Pure-CPU `test_codata_verify` runs in every CI job without GPU.  Label: `correctness`, `codata-verify`. | `ctest -R test_codata_verify` + `ctest -L correctness` in `correctness.yml` | `ctest` failure — CI blocks merge. |

All four must be green for the `correctness` job to pass.  The main `ci.yml` `gate` job should `needs: [correctness]` so it is also blocked (see §5).

---

## 2  Gate 1 — no floating-point logic

### 2.1  Why

CoDATA kernels achieve 11.64% of A30 peak (1.20 TFLOP at 2M 1K) because they are single-prec `float` throughout: `float4` AoS (16 B), `__fmaf_rn` lerp, `__ldg`/surface paths.  A stray `double` in device code doubles bandwidth, halves FLOPS, and introduces floating-point branching that violates `CLAUDE.md` (1): topological decisions must be integer.  Geometry (trilinear lerp, `clamp_f`) may use `float`; only *logic* (threshold/epsilon branching for parity) is banned.

### 2.2  What is checked

```bash
# 1a: no `double` type in device code (host interleave helper excluded)
grep -n '\bdouble\b' src/particle/codata_opt.inc | grep -v codata_interleave_velocities_float4
# must produce no output; otherwise CI fails.

# 1b: no bare epsilon/threshold literal in an `if`/assignment (topology must be integer)
grep -nE 'if.*1e-.*threshold|if.*1e-.*eps|threshold.*=.*1e-|eps.*=.*1e-' src/particle/codata_opt.inc
# must produce no output.
```

Allowed exceptions:
- `src/particle/codata_opt.inc:526` `codata_interleave_velocities_float4(const double*,...,float4*)` — host-side `double`→`float` conversion for field ingest (not device).
- `clamp_f(..., -1e-6f)`, `__fmaf_rn`, `float(nx-1)` — geometry with `f` suffix, not threshold branching.
- `__constant__ c_block_meta[16384]` packed ints — integer, not float.

To add a new `double` that is genuinely needed (e.g. a new host helper), annotate it with a `// correctness: double-exempt(reason)` comment and update the gate script.

### 2.3  What to do on failure

```
::error::Gate 1 FAILED — found 'double' in device compute:
42:  double tmp = __fmaf_rn(...);
```

Fix: replace `double` with `float` (and drop `L`/`lf` suffixes).  If the value is geometry, keep `float` + `f`.  If it is topology, it must become integer (`__int128` / `int64_t` with `quant()`).

---

## 3  Gate 2 — no ExactPV1 import

### 3.1  Why

ExactPV1 used floating-point Sturm sequences (`SturmSeqDouble`, `build_sturm_double`, `sturm_count_at`, …) plus Higham certification and SoS threshold branching to decide PV topology.  It was removed in `d7d561c` from the active pipeline and superseded by ExactPV2's integer PRS/resultant/Bareiss-CRT path (`docs/exactpv2.md`).  Reintroducing Sturm (even inadvertently via a new `#include`) would violate `CLAUDE.md` (3) and silently reintroduce floating-point logic.

The legacy Sturm code still ships in `include/ftk2/numeric/parallel_vector_solver.hpp` so old dumps/tests that depend on it remain buildable — but it is quarantined behind markers.

### 3.2  What is checked

```bash
# 2a: guard markers exist
grep -q "EXACTPV1_STURM_GUARD_BEGIN" include/ftk2/numeric/parallel_vector_solver.hpp
grep -q "EXACTPV1_STURM_GUARD_END"   include/ftk2/numeric/parallel_vector_solver.hpp

# 2b: every *definition* of a Sturm symbol is inside a GUARD_BEGIN/END pair
#  Symbols (definitions only): SturmSeqDouble, SturmSeqDeg4, eval_poly_sturm,
#  build_sturm_double, build_sturm_deg4, sturm_count_at, sturm_count_d4,
#  tighten_root_interval, isolate_cubic_roots
#  (Call sites such as `SturmSeqDeg4 seq;` outside the guard are OK.)
```

Markers in `parallel_vector_solver.hpp`:

```cpp
// EXACTPV1_STURM_GUARD_BEGIN — floating-point Sturm is ExactPV1 logic.
struct SturmSeqDouble { ... };
FTK_HOST_DEVICE inline double eval_poly_sturm(...) { ... }
FTK_HOST_DEVICE inline void build_sturm_double(...) { ... }
// ...
// EXACTPV1_STURM_GUARD_END (cubic Sturm region)

// ... RP1 integer pairing (ExactPV2, not guarded) ...

// EXACTPV1_STURM_GUARD_BEGIN (deg-4 Sturm region)
struct SturmSeqDeg4 { ... }
FTK_HOST_DEVICE inline double eval_poly_sturm_deg4(...) { ... }
// ...
// EXACTPV1_STURM_GUARD_END (deg-4 Sturm region)
```

To build ExactPV1 tooling, pass `-DFTK_ENABLE_EXACTPV1=ON`; the flag is advisory (legacy code still compiles without it, but CI verifies the markers exist regardless).

### 3.3  What to do on failure

```
::error::Gate 2 FAILED — Sturm symbol outside GUARD_BEGIN/END (move it inside or remove):
3401:FTK_HOST_DEVICE inline void build_sturm_deg4(...)
```

Fix: move the definition between the nearest `GUARD_BEGIN`/`GUARD_END` pair, or (preferred) replace it with the integer PRS equivalent (`prem_i128`, `sign_at_roots`, `resultant_sign_crt`, …).  If you are adding a new ExactPV2 integer helper that happens to contain `sturm` in its name, rename it.

Also flagged (advisory warning, not failure): any `grep -rn FTK_ENABLE_EXACTPV1 src/ include/` outside `parallel_vector_solver.hpp` — audit it if it appears.

---

## 4  Gate 3 — odd-T never

### 4.1  Why

On a closed regular simplicial mesh (or sufficiently large periodic synthetic field) the number of tets whose parity flips across a level set must be even — an odd `n_T` means a topological inconsistency (missing or duplicate pairing).  `CLAUDE.md` (2): odd-T is always a bug; do not cover up via filtering or `if (n_T%2) n_T--`.

### 4.2  What is checked

```cpp
// tests/test_odd_t.cpp — test_odd_t_woven_8cube()
auto mesh = RegularSimplicialMesh({8,8,8});  // deterministic woven-like sine field
SimplicialEngine<double, ContourPredicate<double>> engine(mesh, pred);
engine.execute(data, {"scalar"});
size_t nT = engine.get_complex().vertices.size();
CHECK(nT % 2 == 0);                          // hard fail on odd
if (nT % 2 != 0)
  std::cerr << "** ODD-T BUG: n_T=" << nT << " is odd **\n";
CHECK(nT > 0);
```

Labels: `core;odd-T;correctness` and nightly `test_odd_t_distributed` (`FTK_ODD_T_DISTRIBUTED=1`).

Run locally:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j --target ftk2_test_odd_t
ctest --test-dir build -R test_odd_t -V
```

Expected: `even T OK: n_T=<even, e.g. 48>` and `2/2 passed` (plus advisory `synthetic_woven_2Dt` probe).

### 4.3  What to do on failure

```
** ODD-T BUG: n_T=37 is odd; this is always a bug per CLAUDE.md **
FAIL nT % 2 == 0 at line 60
```

Do **not** silence the test.  Instead fix the degeneracy/waypoint/stitching bug — see `docs/exactpv2.md` §4–6, the `Cw2`/`D12`/`waypoint` fixes in `4f11593`/`27ecbd7`, and the odd-T gate supplement in `ci.yml` nightly.  If the field is genuinely non-closed (e.g. a cropped sub-volume), add a dedicated test for that geometry; do not weaken this gate.

### 4.4  Trigger test

To verify the gate actually triggers, inject an artificial odd-T:

```bash
# In test_odd_t.cpp, temporarily add before CHECK(nT%2==0):
#   if (nT % 2 == 0) ++nT;   // force odd
cmake --build build -j && ctest --test-dir build -R test_odd_t -V
# must fail; then revert.
```

This is exercised in CI by a manual injection step if `FTK_TEST_ODD_T_INJECT=1` is set (see `correctness.yml` comments).

---

## 5  Gate 4 — 1e-12 bitwise (CoDATA)

### 5.1  Why

`origin/codata-final` (the 11.64% baseline) guarantees `max_err < 1e-12` (double) / `1e-6` (float) between GM-POP and the CoDATA pure-GPU giant kernel (`bench_codata_gpu_verify` `N=10K 100 RK4 warmup20 median100`).  This is the *correctness* counterpart to the *performance* baseline: a CoDATA optimization that regresses `max_err` above `1e-12` is broken even if it is faster.

### 5.2  What is checked

Two layers:

**Always (no GPU needed):** `tests/test_codata_verify.cpp` (`ftk2_test_codata_verify`, labels `core;correctness;codata-verify`)

- `test_bitwise_double_identity` — same analytic trilinear field evaluated twice must be bitwise identical (`double_bits(a)==double_bits(b)`), and `double→float→double` round-trip must stay `< 1e-6`.
- `test_1e12_tolerance_invariants` — the threshold logic itself: `max_err` below/above/at the tolerance must pass/fail accordingly (ensures the check is not swallowed).
- `test_float_roundtrip_bitwise` — `lerp_fma` (`__fmaf_rn`) bitwise stability and `1e-6` against plain lerp.

Run:

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j --target ftk2_test_codata_verify
ctest --test-dir build -R test_codata_verify -V
# expect: 3/3 suites, all CHECKs green
```

**Nightly (GPU required):** `benchmarks/bench_codata_gpu_verify.cpp` (`bench_codata_gpu_verify`) — full `GM-POP vs TM-POP vs CoDATA` H2D-inclusive end-to-end on plume `126×126×512`, reporting `max_err` per version.  The `correctness.yml` nightly job runs it and fails if `max_err ≥ 1e-12` (double path) or `≥ 1e-6` (float path).  On non-GPU runners this step is skipped (the CPU gate above covers correctness).

### 5.3  What to do on failure

```
FAIL max_err=2.3e-12 >= 1e-12 at N=50000 steps=100 RK4
```

Bisect the CoDATA change: `float4` coalescing, `__ldg` vs surface, `__fmaf_rn` vs `lerp`, adaptive `M`, constant memory packing, etc.  Common culprits: `double→float` narrowing that loses `1e-12` headroom, or a stale `__half` path (`Half4`) that was excluded from `codata-final` for `40×` error (`docs/CODATA_WARPFP16.md`).  Do not raise the tolerance.

---

## 6  CI integration

### 6.1  Workflows

| Workflow | Triggers | Jobs | Blocks merge |
|----------|----------|------|--------------|
| `.github/workflows/correctness.yml` (`Correctness Gate`) | push, PR, `workflow_dispatch` | `static-gates` (grep + guard) then `build-and-gates` (odd-T + 1e-12) → `correctness` | Yes — all 4 gates must pass. |
| `.github/workflows/ci.yml` (`CI`) | push, PR, nightly 02:00 UTC | `build` / `asan` / `cuda` / `mpi` / `validate-paraview` / `nightly` → `gate` | Yes — integrate by adding `needs: [correctness]` to the `gate` job (or run `correctness` as a required status check in branch protection). |

Until branch protection is updated, `correctness.yml` runs in parallel with `ci.yml` and both report status checks.

### 6.2  Codata-final must pass

The correctness gate was validated against `origin/codata-final` (`v3.2-codata-final`, `2592629`):

```bash
git worktree add /tmp/ftk2-gate-check -b gate-check-codata-final origin/codata-final
cmake -S /tmp/ftk2-gate-check -B /tmp/build-gate-check -DCMAKE_BUILD_TYPE=Release
bash /tmp/ftk2-gate-check/tools/correctness_gate.sh          # static: PASS
cmake --build /tmp/build-gate-check -j --target ftk2_test_odd_t ftk2_test_codata_verify
ctest --test-dir /tmp/build-gate-check -L correctness -V    # dynamic: PASS
```

Expected on `codata-final`:
- Gate 1: PASS (no device `double`; only host interleave helper uses it)
- Gate 2: PASS (Sturm inside `GUARD_BEGIN/END`)
- Gate 3: PASS (even `n_T` on woven `8³`)
- Gate 4: PASS (CPU 1e-12 bitwise + GPU nightly `max_err < 1e-12`)

If you change a gate rule, re-validate against `origin/codata-final` before pushing.

---

## 7  Local usage

```bash
# Static gates only (no build)
bash tools/correctness_gate.sh

# Dynamic gates (needs build)
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
ctest --test-dir build -L correctness -V   # all 4 gates
ctest --test-dir build -R test_odd_t -V    # just odd-T
ctest --test-dir build -R test_codata_verify -V  # just 1e-12

# Full CI locally (matches GitHub runner)
bash tools/correctness_gate.sh && ctest --test-dir build -L correctness -V
```

---

## 8  References

- `CLAUDE.md` — ExactPV2 constraints (no floating-point logic, odd-T is bug, no ExactPV1 Sturm)
- `docs/exactpv2.md` — ExactPV2 integer PRS/resultant pipeline (single source of truth post-`27ecbd7`)
- `docs/CODATA_BEST.md` §2–3 — consolidated best 11.64% performance + `max_err < 1e-12` correctness
- `docs/CODATA_FINAL.md` — codata-final single source (positive config only)
- `include/ftk2/numeric/parallel_vector_solver.hpp` — guarded Sturm markers
- `src/particle/codata_opt.inc` — float-only device compute
- `tests/test_odd_t.cpp` — odd-T hard gate
- `tests/test_codata_verify.cpp` — 1e-12 bitwise gate
