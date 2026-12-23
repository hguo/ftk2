# FTK2 CI Hardening — M6

**Branch:** `m6-benchmarks` (from `planning-next-milestones` 7d84b36) · Dec 23 2026
**Scope:** sanitizers, MPI matrix, CUDA parity, odd-T regression, Lean sorries gate, benchmarks.

## 1. Sanitizers — ASan + UBSan matrix

**Build:** `build-asan` (Clang or GCC with `-fsanitize=address,undefined -fno-omit-frame-pointer`).

- CMake: `cmake -DCMAKE_BUILD_TYPE=RelWithDebInfo -DCMAKE_CXX_FLAGS="-fsanitize=address,undefined -fno-omit-frame-pointer" -DCMAKE_CUDA_FLAGS="-fsanitize=address,undefined" ...`
- Tests: all 18 base CTests + new deforming/FFF/Orientation (21+ after M4 merges). Deforming generator exercises BFS/partition BFS — ASan catches off-by-one in next_nodes.
- Gate: `ctest --test-dir build-asan -j --output-on-failure` must be green. Suppress known VTK/HDF5 leak suppressions via `LSAN_OPTIONS=suppressions=...`.
- CI job: `sanitize` runs on `ubuntu-24.04` with `clang-18` (preferred) and `gcc-13` fallback.

Future: `ThreadSanitizer` for `DistributedEngine` progress thread when async transport lands (M7).

## 2. MPI matrix — np=2/4/8 gate, np=12/16 infra OOM noted

- Matrix: `mpirun -np {2,4,8,16}` over `build-mpi` (OpenMPI 4.1 / MPICH 4.2). Each `ctest` invocation runs `ctest --test-dir build-mpi -j2`.
- Gate on **np=2,4,8 green**; np=12/16 `SIGKILL` is marked *infra OOM* not a test failure (NFS OOM on 48M-node synthetic; W7-X case explicitly streaming-gated).
- Tests covered:
  - `test_distributed` (Allgatherv real propagation, 92/92 sim + np=2/4/8 real)
  - `test_streaming_parity` (sliced vs bulk parity under MPI)
  - `test_deforming_golden` + `test_deforming_unstructured` (multislab chaining under MPI when `FTK_ENABLE_MPI=ON`; otherwise single-rank golden)
- CI config: `mpi-matrix` job is a 3×2 matrix (np × {openmpi, mpich}); timeout 20m per np.

## 3. CUDA parity gate

- `build_cuda` with `nvcc` arch 80 (A100; sm_90 optional). `FTK_HAVE_CUDA=1`.
- Parity checks (must stay green):
  | Check | CPU ref | CUDA | Status |
  |-------|---------|------|--------|
  | `UnstructuredGradient` | `compute_gradient_unstructured` | `compute_gradient_unstructured_cuda` | 851/851 parity (test_unstructured_gradient_cuda) |
  | Regular `execute_cuda_streaming` vs `Engine` | `test_engine` CPU | `build_cuda` streaming | 18/18 parity |
  | Zero `nvcc` warnings | — | `unstructured_gradient_cuda.cu` | kernel in `detail::` (fix 2984227) |
- Non-CUDA fallback: `bench_*` and all tests compile with `FTK_HAVE_CUDA` unset; CUDA kernels are no-ops and parity tests skip.

## 4. Odd-T regression plan

Per CLAUDE.md: odd-T count is always a bug; never silently tolerate.

- Dedicated tests:
  - `test_odd_t_distributed` (new) — distributed CCL odd-T trap: injects a synthetic 2-plane case where odd-T would arise from missing coface; asserts `n_T % 2 == 0` after `propagate_mpi`+`stitch`.
  - Terrain PV odd-T case (`terrain-pv-v2` 758e950) — Gaussian-smoothed 2D PV staircase; CI runs `test_pv_2d_primitives` with `QUANT_BITS` adaptive and asserts even T.
  - `test_parity_stress` — 10k random tiny meshes (2×2×2) checking winding/orientation consistency.
- Suppression policy: any `[SCAFFOLD]`-guarded parity mismatch (e.g. 1D CP P=2 coface gap) must be filed as M7 issue with `odd-t-scaffold` label; CI fails if a test emits `[SCAFFOLD] parity mismatch` without an open tracking issue number in the log.

## 5. Lean sorries gate

- `formal/` + `lean/` must have **0 sorries** (`grep -r "sorry" formal/ lean/` empty). Checked by `lean-sorries` CI job (`lake build`).
- FTK2 code that mirrors Lean specs (orientation, FixedPoint) cites the Lean theorem name in a comment.

## 6. Benchmark regression (M6)

- Benchmarks are advisory, not gating (timings are noisy on shared runners). CI runs:
  - `bench_deforming_throughput --sizes 20 --repeats 3` (quick smoke, ~0.2s)
  - `bench_fff_scaling --sizes 32,32,32,8 --repeats 1` (smoke)
  - CSV artifacts uploaded; no threshold fail.
- Release tagging (`v2.1.0-rc1`) publishes the full `bench_deforming_throughput --sizes 20,40,80` and `bench_fff_scaling --sizes 32,32,32,8;64,64,64,8` tables in `docs/ROADMAP_NEXT.md` §6.2 and GH release notes.

## 7. Pre-merge checklist (per INTEGRATION_PLAN.md)

Each `integrate-*` merge onto `main` verifies:

1. `build-m6bench` with `-DFTK_ENABLE_BENCHMARKS=ON` compiles.
2. `ctest` single-rank green.
3. `mpirun -np 2,4,8` green.
4. `build-asan` clean.
5. `build_cuda` parity green (if runner has GPU).

Tag `v2.1.0-rc1` only when all five are green on `main` tip.
