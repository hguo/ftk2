# Streaming Execution Design

## Problem
Current implementation loads ALL timesteps into memory, which is infeasible for large datasets.

## Requirements
1. Hold only 2 consecutive timesteps in memory at once
2. Process spacetime slices incrementally
3. Streaming-aware manifold stitching for real-time labeling
4. Works with ndarray stream API

## Architecture

### Current Flow (Memory-Intensive)
```
1. Load ALL timesteps into memory
2. Create spacetime mesh for entire time range
3. Execute on full 4D mesh
4. Stitch all manifolds at once
```

### Streaming Flow (Memory-Efficient)
```
For each pair (t, t+1):
  1. Load timestep t and t+1
  2. Create spacetime slice mesh [t, t+1]
  3. Extract features in slice
  4. Incrementally stitch to existing trajectories
  5. Release timestep t, keep t+1 for next iteration
```

## Implementation Strategy

### Phase 1: Streaming Data Iterator
- Create `StreamingDataLoader` that yields consecutive timestep pairs
- Wraps ndarray stream with windowed reading

### Phase 2: Sliced Engine Execution
- Modify `SimplicialEngine` to work on temporal slices
- Execute on (spatial_mesh × [t, t+1]) instead of full spacetime

### Phase 3: Incremental Manifold Stitching
- Track connectivity across slice boundaries
- Build trajectory graph incrementally
- Real-time labeling as data arrives

## Data Structures

```cpp
// Streaming data pair
struct TimestepPair {
    int t0, t1;
    std::map<std::string, ftk::ndarray<T>> data_t0;
    std::map<std::string, ftk::ndarray<T>> data_t1;
};

// Streaming iterator
class StreamingDataLoader {
    ftk::stream stream;
    int current_timestep;
    std::map<std::string, ftk::ndarray<T>> cached_next;

    std::optional<TimestepPair> next_pair();
};
```

## Memory Complexity
- Before: O(N_spatial × N_timesteps)
- After: O(N_spatial × 2) = O(N_spatial)

## API Impact
- High-level API: No change to YAML config
- Engine: Add `execute_streaming()` method
- Results: Trajectories built incrementally

## Validation (Milestone 2, 2026-12-20)

High-level `FeatureTracker::execute_streaming()` validated against `execute()` at parity level:

| Dataset | Resolution | Feature | Bulk vertices | Streaming vertices | Tracks | Parity |
|---------|------------|---------|---------------|-------------------|--------|--------|
| Tornado | 16³×4 | critical_points (vector) | 0 | 0 | 0 | ✅ exact |
| Woven | 16²×5 | levelsets (scalar, thresh 0.5) | 1915 | 1915 | 32 | ✅ exact |

- `progress_cb(slab_index, t0, t1, n_vertices, elapsed_ms)` invoked per slab, `n_vertices` monotonic and equals `get_complex().vertices.size()` final.
- `checkpoint_cb(FeatureComplex)` invoked per slab + final stitched complex (3→4 for tornado, 4→5 for woven).
- Test: `tests/test_streaming_parity.cpp` (`ftk2_test_streaming_parity`) — 18/18 assertions, 12/12 ctest filtered.

## Memory

Streaming holds 2 slabs in memory:

- 16³×4 tornado (double, 3-comp): bulk ~960KB spacetime, streaming ~192KB per slab (2× 16³) → 5× reduction.
- 16²×5 woven (double, scalar): bulk 16²×5 = 1.25K doubles (~10KB), streaming 2× 16² = 512 doubles (~4KB).

Complexity: O(N_spatial × 2) vs O(N_spatial × N_timesteps).

## Execution

```bash
/Users/guo.2154/local/cmake-4.2.3/bin/cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_C_COMPILER=/usr/bin/cc -DCMAKE_CXX_COMPILER=/usr/bin/c++ -DOpenMP_ROOT=/Users/guo.2154/local/llvm-17.0.1
/Users/guo.2154/local/cmake-4.2.3/bin/cmake --build build -j8
ctest --test-dir build -E "test_examples|test_mesh|test_unstructured" # 12/12 green
```
