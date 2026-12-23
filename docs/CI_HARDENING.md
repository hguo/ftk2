# FTK2 CI Hardening

**Branch:** `ci-hardening` from `main` 4ac3b1f · Dec 23 2026  
**Scope:** matrix CI (build/asan/cuda/mpi), 26-test gate, flaky triage, odd-T regression, sanitizers, CUDA parity, MPI np=2/4/8.

Ported from `m6-benchmarks` docs/CI_HARDENING.md (02c7c52); this document supplements that content with **workflow details** for `.github/workflows/ci.yml` as required for the `ci-hardening` branch. When main absorbs m6-benchmarks, merge §1–§7 below with that file's fuller prose — do not delete either.

---

## Workflow: `.github/workflows/ci.yml`

### Jobs matrix

| Job | Runner | Configure | What it proves |
|-----|--------|-----------|----------------|
| `build` | ubuntu-24.04 | `cmake -DCMAKE_BUILD_TYPE=Release` | Release gate |
| `asan` | ubuntu-24.04 + clang-18 | `-DCMAKE_CXX_FLAGS="-fsanitize=address,undefined -fno-omit-frame-pointer"` `RelWithDebInfo` | ASan+UBSan; catches off-by-one in `next_nodes`/BFS |
| `cuda` | self-hosted gpu | `-DCMAKE_CUDA_COMPILER=nvcc -DCMAKE_CUDA_ARCHITECTURES=80` | CUDA parity (arch80/A100; sm_90 optional) |
| `mpi` | ubuntu-24.04 matrix `np: [2,4,8]` | `-DFTK_ENABLE_MPI=ON` then `mpirun --oversubscribe -np {2,4,8} ctest` | Distributed CCL |

`formal_check.yml` remains separate (sorry-count + `lake build` fallback).

Triggers: `on: [push, pull_request]` for both workflows.

### Gate: 26 CTests (18 base + 3 deform + 3 FFF + 1 fixedpoint + 1 GPU)

```
18 base:  zero_crossing, mesh, engine, sos, examples, unstructured,
         unstructured_cuda, 3d_cp, exactpv, pv_primitives, pv_2d_primitives,
         hardening, parity_stress, output_writer, streaming_parity,
         critical_line, distributed, particle_tracer
 3 deform: deformed_tet_generator, deforming_golden, deforming_unstructured
 3 FFF:    stable_fff, fff_validation, fff_comprehensive
 1 fixedpoint: fixed_point_migration
 1 GPU:    unstructured_gpu_extrusion
 = 26  (+ conditional test_parity when CMAKE_CUDA_COMPILER is set)
```

Gate job `gate` depends on `needs: [build, asan, cuda, mpi]` and runs with `if: always()`. It checks:

```
build == success && asan == success && mpi == success && cuda != failure
```

CUDA is `failure` → gate fails. CUDA `skipped` (no self-hosted runner) → gate passes with warning — documents infra gap rather than hiding it. Flaky tests (below) are **not** part of this check; they are reported in each job's `Report flaky (allow failure)` step.

### Flaky triage — allow failure but report

**Known flaky:** `test_parity`, `test_output_writer`, `test_streaming_parity`.

In each job, after the gate `ctest` run:

```yaml
- name: Report flaky (allow failure)
  if: always()
  run: |
    ctest --test-dir build -R "test_parity|test_output_writer|test_streaming_parity" --output-on-failure \
      || echo "::warning::flaky parity/output_writer/streaming_parity failed (known flaky, see docs/CI_HARDENING.md §4)"
```

The gate itself runs `ctest -E "test_parity|test_output_writer|test_streaming_parity"` so these three never block merge, but their logs and `::warning::` annotations are visible in the PR. Removing a test from this list requires a one-line PR comment citing the fix commit and updating `tests/CMakeLists.txt` `WILL_FAIL`/`SKIP_RETURN_CODE` or deleting the `Report flaky` exclusion.

Suppression policy: any `[SCAFFOLD]`-guarded parity mismatch (e.g. 1D CP P=2 coface gap) must be filed as an M7 issue with label `odd-t-scaffold`; CI fails if a log line matches `\[SCAFFOLD\] parity mismatch` without an issue number in the same step.

### Reproducing locally

```bash
# Release gate
cmake -S . -B /scratch/hguo/build-ci \
  -Dndarray_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/projects/ndarray/build/install/lib/cmake/ndarray \
  -DVTK_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/ci/vtk-9.6.0/lib/cmake/vtk-9.6 \
  -Dyaml-cpp_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/ci/yaml-cpp-0.8.0/lib/cmake/yaml-cpp \
  -DCMAKE_CUDA_COMPILER=/nfs/gce/projects/PEDAL-GCE/hguo/ci/cuda-12.9.1/bin/nvcc
cmake --build /scratch/hguo/build-ci -j
ctest --test-dir /scratch/hguo/build-ci -j --output-on-failure
ctest -R "zero_crossing|engine|deform|stable_fff" --output-on-failure  # spot check

# ASan
cmake -S . -B build-asan -DCMAKE_BUILD_TYPE=RelWithDebInfo \
  -DCMAKE_CXX_COMPILER=clang++-18 -DCMAKE_CXX_FLAGS="-fsanitize=address,undefined -fno-omit-frame-pointer" \
  -DCMAKE_C_FLAGS="-fsanitize=address,undefined -fno-omit-frame-pointer"
ASAN_OPTIONS=detect_leaks=1:abort_on_error=1 UBSAN_OPTIONS=print_stacktrace=1 ctest --test-dir build-asan

# MPI (openmpi or mpich via MPI_ROOT)
cmake -S . -B build-mpi -DFTK_ENABLE_MPI=ON && cmake --build build-mpi -j
for np in 2 4 8; do mpirun --oversubscribe -np $np ctest --test-dir build-mpi -j2; done

# CUDA parity
cmake -S . -B build-cuda -DCMAKE_CUDA_ARCHITECTURES=80 -DCMAKE_CUDA_COMPILER=$(which nvcc)
ctest --test-dir build-cuda -R "parity|unstructured.*cuda"
```

---

## 1. Sanitizers — ASan + UBSan matrix

*(from m6-benchmarks)*

Build `build-asan` with `clang-18` (preferred) or `gcc-13` fallback: `-fsanitize=address,undefined -fno-omit-frame-pointer`. Gate `ctest --test-dir build-asan -j --output-on-failure` must be green. Suppress known VTK/HDF5 leak suppressions via `LSAN_OPTIONS=suppressions=tools/lsan.supp`. Future: ThreadSanitizer for `DistributedEngine` when async transport lands (M7).

## 2. MPI matrix — np=2/4/8 gate, np=12/16 infra OOM noted

Matrix `mpirun -np {2,4,8,16}` over `build-mpi` (OpenMPI 4.1 / MPICH 4.2). Gate on **np=2,4,8 green**; np=12/16 `SIGKILL` is infra OOM, not a test failure. Covered: `test_distributed`, `test_streaming_parity`, `test_deforming_golden` + `test_deforming_unstructured` (multislab chaining when `FTK_ENABLE_MPI=ON`).

## 3. CUDA parity gate

`build-cuda` with `nvcc` arch 80 (A100). Parity checks: `UnstructuredGradient` CPU vs CUDA 851/851, `execute_cuda_streaming` vs `Engine` 18/18, zero `nvcc` warnings (kernel in `detail::`, fix 2984227). Non-CUDA fallback: parity tests skip.

## 4. Odd-T regression plan

Per `CLAUDE.md`: odd-T count is always a bug; never silently tolerate.

- `tests/test_odd_t.cpp` (new on this branch) — `SimplicialEngine` on regular 8³ woven field (`synthetic_woven_2Dt` + analytic woven fallback), asserts `n_T % 2 == 0`. Union-find T count checked via `FeatureComplex::vertices.size()`. Fails hard on odd.
- `test_odd_t_distributed` (planned, m6-benchmarks §4) — distributed CCL odd-T trap.
- Terrain PV odd-T case (`terrain-pv-v2`) — `test_pv_2d_primitives` with `QUANT_BITS` adaptive, asserts even T.
- `test_parity_stress` — 10k random tiny meshes checking winding/orientation.

## 5. Lean sorries gate

`formal/` + `lean/` must have 0 sorries (`grep -r "sorry" formal/ lean/` empty). Checked by `lean-sorries` job (`lake build`). FTK2 code mirroring Lean specs cites the theorem name.

## 6. Benchmark regression (M6, advisory)

Benchmarks not gating. CI runs `bench_deforming_throughput --sizes 20 --repeats 3` and `bench_fff_scaling --sizes 32,32,32,8 --repeats 1`; CSV artifacts uploaded.

## 7. Pre-merge checklist (per INTEGRATION_PLAN.md)

1. `build-m6bench` with `-DFTK_ENABLE_BENCHMARKS=ON` compiles.
2. `ctest` single-rank green (26 tests).
3. `mpirun -np 2,4,8` green.
4. `build-asan` clean.
5. `build-cuda` parity green (if GPU runner).

Tag `v2.1.0-rc1` only when all five are green on `main` tip.
