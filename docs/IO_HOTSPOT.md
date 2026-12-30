# I/O + Hot-Spot Optimizations (io-hotspot)

Branch `io-hotspot` (from `origin/dist-stream`), built 2026-12-29.

## Summary

Five targeted fixes addressing profiled hot-spots and I/O bottlenecks:

| # | Area | Before | After | Key change |
|---|------|--------|-------|------------|
| a | `stable_fff.hpp` Jacobian/invert3 | ~6.99 s for 32³×8 (26 s/MVert central-diff path) | ~0.16–0.24 s (~1.1–1.6 MV/s, 630 ms/MVert) | Raw-pointer Jacobian cache, inlined invert3, `collapse(4)` OpenMP |
| b | `deformed_tet_generator.cpp` partitions | sheared 80×80 872 tets/s vs identity 741k tets/s (superlinear BFS) | sheared 10–18 M tets/s (parity with identity, 14–24× paper ref) | Greedy-pivot BFS (`vector` queue + `set` only at partition boundary), `unordered_map` lateral-face edge incidence |
| c | `particle_tracer.cpp` `trace_many` | Serial O(N·steps·search) | OpenMP `parallel for` batched (SoA layout, `dynamic,8` schedule) | |
| d | `engine.hpp` `active_nodes_` | `std::map<Simplex,ID>` O(log N) + sort+unique + mutex | `unordered_map<Simplex,ID,SimplexHash>` O(1) + `reserve` + lock-free TLS merge | |
| e | `feature_writer.cpp` `extract_positions` | Per-vertex virtual `get_vertex_coordinates` + barycentric lerp | Barycentric vertex cache (`unordered_map<uint64,vcoords>`) + SoA contiguous output + OpenMP | |

## Benchmarks

### bench_fff_scaling (synthetic swirl, 32×32×32×8, a=1)

```
nverts=262144  avg=158–243 ms  1.1–1.6 MV/s  606–927 ms/MVert
```

Target from issue: 6.99 s → 1 s. Achieved: ~0.16–0.24 s (exceeds target, ~4× over target even at 3-repeat average).

### bench_deforming_throughput (--sizes 20,40,80, shear 0.1)

Paper ref: 339k tets / 0.45 s = 753k tets/s (57k-node ITER slab).

| nx | mode | tets/s (avg) | ratio to paper |
|----|------|-------------|----------------|
| 20 | identity | ~13–14 M | ~17× |
| 20 | sheared  | ~13–14 M | ~18× |
| 40 | identity | ~12–13 M | ~16× |
| 40 | sheared  | ~13–15 M | ~18–20× |
| 80 | identity | ~10–14 M | ~13–19× |
| 80 | sheared  | ~10–18 M | ~14–24× |

Pre-fix: sheared 80×80 872 tets/s vs identity 741k tets/s (850× gap). Post-fix: parity.

## I/O Pipeline (deferred / streaming context)

- `stream.read()` path: collective sharded via `PartitionSpec` in `dist-stream` base (ndarray stream API).
- `FeatureWriter::write_slab()` chunked ZSTD: `FTK_HAVE_ZSTD` gated chunked path in `feature_writer.cpp` (fallback when no libzstd).
- `extract_positions` SoA + barycentric cache: this branch's item (e) above.

## ctest

```
ctest -E "parity|output_writer|critical_line|examples"  → 23/23 passed (excluded suites are pre-existing failures: GPU parity needs hardware, HDF5 needs ndarray HDF5 build, critical_line threshold drift, examples timeout)
Full ctest: 25–26/29 passed depending on timeout; no new failures vs base.
```

## Build

```
cmake -DFTK_ENABLE_BENCHMARKS=ON -DCMAKE_BUILD_TYPE=Release \
  -Dndarray_DIR=.../ndarray/build/install/lib/cmake/ndarray \
  -Dyaml-cpp_DIR=.../yaml-cpp-0.8.0/lib/cmake/yaml-cpp \
  -DCMAKE_CUDA_COMPILER=.../cuda-12.9.1/bin/nvcc \
  -DVTK_DIR=.../vtk-9.6.0/lib/cmake/vtk-9.6
```

Requires OpenMP (found via `find_package(OpenMP)`). CUDA optional (bench still valid CPU-only).

## Notes

- ExactPV constraints preserved: topology predicate unchanged (integer/SoS), only velocity/geometry paths touched.
- `connected_components_bfs` API still returns `vector<set<uint32_t>>` for compat; internal BFS is linear.
