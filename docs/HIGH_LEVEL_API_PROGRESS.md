# High-Level API Implementation Progress

## Summary
This document tracks the implementation progress of FTK2's high-level API (Layer 2) - a configuration-driven interface for feature tracking.

## Completed Features

### ✅ Phase 1: Configuration Infrastructure
- **TrackingConfig**: Complete YAML-based configuration system
  - Supports all feature types: critical points, levelsets, fibers
  - Enum conversions with validation
  - Round-trip YAML serialization
  - Inline and external stream configuration support

- **FeatureTracker**: Factory-based tracker implementation
  - Type dispatch based on precision (float/double)
  - Backend selection (CPU/CUDA)
  - Integration with low-level engine

### ✅ Phase 2: Data Sources
- **ndarray stream integration**: Universal I/O for all formats
  - Synthetic data (tornado, moving_maximum, etc.)
  - NetCDF, HDF5, ADIOS2, VTK via ndarray streams
  - Inline YAML configuration support

- **Multi-component array handling**: Automatic decomposition
  - velocity [3, nx, ny, nz, nt] → u, v, w separate arrays
  - Compatibility with existing predicate implementation

### ✅ Auto-Derivation Features
- **Auto-derive mesh dimensions**: No need to specify if in stream
  - Automatically infers [nx, ny, nz] from data shape
  - User can still explicitly override

- **Auto-derive feature dimension**: No need to specify 2D vs 3D
  - Analyzes data shape to determine spatial dimensionality
  - Works with both scalar and vector fields
  - Default dimension = 0 means auto-derive

- **Always spacetime mesh**: Simplified core architecture
  - Even static data gets singleton time dimension
  - Core only handles time-varying fields

### ✅ Streaming Execution Foundation
- **StreamingDataLoader class**: Memory-efficient processing
  - Yields consecutive timestep pairs (t, t+1)
  - Only holds 2 timesteps in memory at once
  - Foundation for incremental manifold stitching
  - Memory: O(N_spatial × 2) instead of O(N_spatial × N_timesteps)

- **Architecture design**: Documented in STREAMING_EXECUTION.md
  - Phase 1: Streaming iterator (DONE)
  - Phase 2: Sliced engine execution (IN PROGRESS)
  - Phase 3: Incremental manifold stitching (TODO)

### ✅ ExactPV High-Level Integration (Dec 20, 2026)
- **FeatureType::ExactParallelVectors**: `exact_parallel_vectors` / `exact_pv` / `epv` / `parallel_vectors`
- **PairedVectors → 6-comp concat**: [3,nx,ny,nz,nt] × 2 → [6,nx,ny,nz,nt] (`uv`)
- **Predicate dispatch**: `execute()` → `ExactPVPredicate<T>` with integer solver
- **Auto-derive**: mesh dims + spatial dims handle 6-component arrays
- **YAML roundtrip**: vector_u/vector_v + output filename serialization
- **Examples**: `exact_pv_highlevel.yaml`, `exact_pv_synthetic_analytical.yaml`, `exact_pv_highlevel_example.cpp`
- **Validation**: low-level 1068 punctures on 16³×3 match; config roundtrip PASS; 12/12 ctests

### 🚧 Phase 2: Output Format Support (IN PROGRESS)
- **Output types enum**: Discrete, Traced, Sliced, Intercepted
- **Output formats**: Auto, Text, VTP, PVTP, JSON, Binary, HDF5
- **OutputConfig updated**: Supports type and format specification

Still needed:
- Implement output type enum conversion functions
- Update YAML parsing for output configuration
- Implement sliced output writer
- Implement binary format writer
- Implement HDF5 output writer

## Examples Working

### Test Files
- `stream_tornado_inline.yaml` - Full inline stream config
- `stream_synthetic_example.yaml` - Moving maximum synthetic
- `stream_tornado_small.yaml` - Fast test (16³ grid, 3 timesteps)
- `high_level_api_demo.cpp` - Configuration validation demo
- `high_level_tracking_test.cpp` - End-to-end tracking test

### Minimal Configuration Example
```yaml
tracking:
  feature: critical_points
  # dimension: auto-derived from data
  # mesh dimensions: auto-derived from data

  input:
    type: vector
    variables: [u, v, w]
    field_type: flow

  data:
    source: stream
    stream:
      dimensions: [32, 32, 32]
      substreams:
        - name: tornado
          format: synthetic
          synthetic:
            name: tornado
            n_timesteps: 5

  execution:
    backend: cpu
    precision: double

  output:
    type: traced
    format: vtp
    filename: results.vtp
```

## Architecture Improvements

### Memory Efficiency
- **Before**: Load all timesteps into memory
- **After**: Stream 2 timesteps at a time
- **Benefit**: Enables large-scale datasets

### User Experience
- **Before**: Must specify dimensions, mesh size
- **After**: Auto-derive from data
- **Benefit**: Minimal YAML configs

### Core Simplification
- **Before**: Handle both static and temporal data differently
- **After**: Always use spacetime mesh
- **Benefit**: Single code path, easier maintenance

## Next Steps (Priority Order)

### Priority 1: Scalar → Gradient (finite differences)
- Central differences on regular grids; mesh-based on unstructured
- Enables `feature: critical_points` with `input: {type: scalar}` (currently throws)
- Add `src/high_level/gradient.cpp` with 2D/3D kernels

### Priority 2: Complete Streaming Execution
1. Implement `execute_streaming()` method (slab-wise engine)
2. Incremental manifold stitching across slabs (union-find merge)
3. Real-time trajectory labeling + checkpointing

### Priority 3: Output Writers
- VTP/PVTP via VTK, sliced output, binary (FTK2 native), HDF5
- Wire through `TrackingConfig::output.{type,format}`

### Priority 4: GPU High-Level Dispatch
- Route `backend: cuda` through `execute_cuda_streaming()` with 2-timestep buffers
- Benchmark vs CPU on 32³×10 tornado

### Deferred
- Multi-component arrays in core: already handled via decomposition + 6-comp ExactPV concat
- Critical Lines / Ridge-Valley: needs new predicate (codim 2 in 3D scalar)

## Documentation
- ✅ STREAMING_EXECUTION.md - Streaming architecture design
- ✅ USER_INTERFACE_LAYERS.md - 5-layer plan
- ✅ HIGH_LEVEL_API_DESIGN.md - Design rationale
- ✅ NDARRAY_INTEGRATION.md - Stream integration
- ✅ FEATURE_GAP_ANALYSIS.md - FTK vs FTK2 features
- ✅ HIGH_LEVEL_API_STATUS.md - Implementation phases
- ✅ This document - Progress tracking

## Commits
1. `961be9d` - Add high-level API with ndarray stream integration
2. `4ba270b` - Simplify: auto-derive dimensions, always use spacetime mesh
3. `8f4312b` - Auto-derive mesh dimensions from data
4. `1a1eaae` - Implement streaming execution foundation and auto-derive dimension
5. (pending) - Add output format support (discrete/traced/sliced)

## Performance Notes
- **32³ × 10 timesteps** (tornado): ~60s on CPU (338k vertices)
- **16³ × 10 timesteps** (small): ~30s on CPU (43k vertices)
- Streaming execution will significantly improve memory footprint
- GPU backend will provide orders of magnitude speedup
