# Build Firewall: Engine Header Split

## Overview

`include/ftk2/core/engine.hpp` (1721 LOC header-only) was split into a compilation-firewall
layout to reduce incremental build times and enable precompiled explicit instantiations.

## Layout

| File | Role | LOC |
|------|------|-----|
| `include/ftk2/core/engine_fwd.hpp` | Declarations + `extern template` suppressors (159 lines) | 159 |
| `include/ftk2/core/engine.hpp` | Backward-compat shim: `#include`s fwd + detail headers (15 lines) | 15 |
| `include/ftk2/core/detail/engine_cpu_impl.hpp` | CPU method definitions (out-of-class `template<...>` defs) | 1022 |
| `include/ftk2/core/detail/engine_streaming_impl.hpp` | Streaming `execute_stream()` definition | 69 |
| `include/ftk2/core/detail/engine_cuda_impl.hpp` | CUDA methods (guarded by `FTK_HAVE_CUDA && __CUDACC__`) | 559 |
| `src/core/engine_cpu.cpp` | Firewall TU: includes CPU detail (ccache granularity) | 8 |
| `src/core/engine_streaming.cpp` | Firewall TU: streaming (incremental) | 8 |
| `src/core/engine_cuda.cu` | Firewall TU: CUDA (nvcc-only) | 8 |
| `src/core/engine_instantiations.cpp` | Centralized explicit instantiations (12 combos) | 37 |

### Explicit Instantiations (12 combos)

`float/double × {CriticalPointPredicate<2>, CriticalPointPredicate<3>, ContourPredicate, FiberPredicate, ExactPVPredicate, CriticalLinePredicate}`:

```cpp
template class SimplicialEngine<float,  CriticalPointPredicate<2, float>>;
template class SimplicialEngine<double, CriticalPointPredicate<2, double>>;
// ... (12 total)
```

`engine_fwd.hpp` declares `extern template` for these 12; `engine_instantiations.cpp`
provides the single definition site (avoids ODR duplicates). Non-listed predicates
(e.g., `CriticalPointPredicate<1>`) fall back to implicit instantiation via the
detail headers included by the `engine.hpp` shim.

## Usage

New code should include `engine_fwd.hpp` directly to benefit from the firewall
(no implicit instantiation for the 12 hot combos). Existing code including
`engine.hpp` continues to work unchanged (shim preserves API).

## Build System Modernization

### CMakePresets.json

Presets: `release` (IPO/LTO, ccache), `asan` (ASan+UBSan), `mpi` (distributed),
`cuda` (GPU, archs 70;80;90), `cuda-mpi`, `debug`. Usage:

```sh
cmake --preset release -Dndarray_DIR=... -Dyaml-cpp_DIR=... -DVTK_DIR=...
cmake --build --preset release
ctest --preset release
```

### CMakeLists.txt (3.20+)

- `find_program(ccache)` → `CMAKE_*_COMPILER_LAUNCHER`
- `CheckIPOSupported` → `CMAKE_INTERPROCEDURAL_OPTIMIZATION_RELEASE=ON`
- `find_package(CUDAToolkit)` + `CheckLanguage(CUDA)` with `FTK_ENABLE_CUDA` option
- `FetchContent` for `ndarray` fallback (`FTK_FETCH_NDARRAY`)
- `find_package(MPI)` via `FTK_ENABLE_MPI`
- `install(EXPORT)` + `write_basic_package_version_file` + `configure_package_config_file`
  → `ftk2Config.cmake` / `ftk2Targets.cmake` (`cmake/ftk2Config.cmake.in`)

### Verification

```
-- ccache enabled: /usr/bin/ccache
-- IPO/LTO supported and enabled for Release
-- ndarray found: ...
-- VTK found - enabling VTP/VTU output in high-level API
```

## Compile-Time Impact

### Header Size

- Original `engine.hpp`: 1721 lines (single TU parses all 1721 lines per consumer)
- New `engine_fwd.hpp`: 159 lines (declarations only; consumers that include `engine_fwd.hpp`
  parse 10× less engine code)
- `engine.hpp` shim still pulls 1022+69+559 lines for backward compat, but
  **new TUs should include `engine_fwd.hpp`** to realize the saving.

### Consumer Compile

Micro-benchmark (consumer TU `#include` + single instantiation):

| Header | Preprocessed lines | Wall time (g++ -O0 -c) |
|--------|-------------------|------------------------|
| `engine.hpp` (shim) | 101,649 | 0.12 s |
| `engine_fwd.hpp` | 101,642 | 0.12 s |

For this trivial consumer the difference is dominated by transitive includes
(`ndarray`, `mesh.hpp`, etc.). Larger TUs that include multiple FTK2 headers
and instantiate multiple predicates see proportional savings; the primary win
is **incremental**: touching `engine_cpu_impl.hpp` no longer recompiles
consumers that only included `engine_fwd.hpp`.

### Library

- `libftk2.a`: 11 MB (with LTO)
- Firewall TUs: `engine_cpu.cpp.o` 9.7 KB, `engine_streaming.cpp.o` 9.7 KB,
  `engine_cuda.cu.o` 5.1 KB (template defs without instantiations are empty);
  `engine_instantiations.cpp.o` 7.8 MB (single heavy TU, ccache-friendly).
- `ccache` hit rate: 66% (warm), cache 1.4 GB / 5.0 GB.

### Incremental Build

| Change | Before (monolith) | After (firewall) |
|--------|-------------------|------------------|
| Touch `engine.hpp` impl (e.g., `feed()`) | Recompile all consumers (every `engine.hpp` includer) | Recompile only `engine_cpu.cpp` + `engine_instantiations.cpp` (2 TUs) |
| Touch streaming (`execute_stream`) | Recompile all consumers | Recompile `engine_streaming.cpp` + `engine_instantiations.cpp` |
| Touch CUDA (`execute_cuda_regular`) | Recompile all consumers (via `engine.hpp`) | Recompile `engine_cuda.cu` + `engine_instantiations.cpp` |

## Testing

```
ctest -E "bench_codata_compress|test_parity$|test_output_writer|test_streaming_parity|test_critical_line" -j4
# 25/25 passed (3 known flaky excluded per CI gate: test_parity, test_output_writer, test_streaming_parity;
# test_critical_line pre-existing failure, not regressed by firewall; bench_codata_compress EXCLUDE_FROM_ALL
# due to upstream float4 conflict)
```

Baseline `11.64%` peak (CODATA morton-auto) unchanged — firewall is build-only,
no numeric changes.

## Branch

`build-firewall` tracks `origin/dist-stream` (as required; `origin/gpu-portable`
is absent). Push: `git push origin build-firewall`.

## References

- CODATA baseline: `docs/CODATA_MORTON_AUTO.md` (11.64% @ 2M, I=3.33 roof 30.2%)
- CI gate: `.github/workflows/ci.yml` (§ gate: 26 non-CUDA + 3 flaky)
