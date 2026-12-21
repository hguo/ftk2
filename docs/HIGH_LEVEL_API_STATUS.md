# FTK2 High-Level API (Layer 2) - Implementation Status

## Overview

This document tracks the implementation status of the High-Level API (Layer 2) for FTK2.

**Goal**: Configuration-driven feature tracking without requiring deep knowledge of simplicial topology.

**Design document**: [HIGH_LEVEL_API_DESIGN.md](HIGH_LEVEL_API_DESIGN.md)

---

## Phase 1: Configuration Infrastructure ✅ **COMPLETE**

**Implementation date**: February 25, 2026

### What's Implemented

#### 1. Configuration Structure (`tracking_config.hpp`)
✅ Complete enum definitions:
- `FeatureType`: CriticalPoints, Levelsets, Fibers
- `InputType`: Scalar, Vector, GradientVector, MultiScalar, Complex
- `DataSourceType`: Stream, Arrays, VTU, Synthetic
- `Backend`: CPU, CUDA, MPI
- `Precision`: Float, Double
- `MeshType`: Regular, Unstructured, Extruded

✅ Configuration structs:
- `InputConfig` - Input data specification
- `DataConfig` - Data source (with inline/external stream support)
- `MeshConfig` - Mesh specification
- `ExecutionConfig` - Backend and precision
- `OutputConfig` - Output files and format
- `FeatureOptions` - Feature-specific parameters
- `TrackingConfig` - Complete configuration

✅ Validation logic for all config structs

#### 2. YAML Serialization (`tracking_config.cpp`)
✅ YAML parsing:
- Load from file: `TrackingConfig::from_yaml(path)`
- Parse from node: `TrackingConfig::from_yaml_node(node)`
- Enum string conversions (case-insensitive)
- Error handling with descriptive messages

✅ YAML writing:
- Save to file: `config.to_yaml(path)`
- Convert to node: `config.to_yaml_node()`

✅ **Inline stream configuration** (user-requested feature):
- External reference: `stream_config: data_stream.yaml`
- Inline config: `stream: { ... ndarray config ... }`

#### 3. FeatureTracker Interface (`feature_tracker.hpp`)
✅ Base class:
- `FeatureTracker::from_yaml(path)` - Factory from YAML
- `FeatureTracker::create(config)` - Factory from config object
- `execute()` - Run tracking
- Abstract interface for polymorphism

✅ Typed implementation:
- `FeatureTrackerImpl<T>` - Template for float/double
- Precision dispatch in factory
- Integration with Layer 1 (SimplicialEngine)

#### 4. Implementation (`feature_tracker.cpp`)
✅ Mesh creation:
- Regular meshes from dimensions
- Unstructured meshes from VTU
- Extruded mesh handling

✅ Feature dispatch:
- Critical points (2D/3D)
- Levelsets
- Fibers

✅ Output writing:
- Text format (temporary)
- JSON statistics
- Placeholder for VTP/HDF5

✅ Progress reporting and error messages

#### 5. Example Configuration
✅ Example YAML (`high_level_example_config.yaml`):
- Shows all configuration options
- Demonstrates inline vs. external stream config
- Comments explaining alternatives

#### 6. Demo Program
✅ `high_level_api_demo.cpp`:
- Loads and validates configuration
- Creates tracker
- Tests round-trip YAML serialization
- Documents missing pieces (data sources, gradient, output writers)

#### 7. Build System
✅ CMake integration:
- `src/high_level/CMakeLists.txt`
- Conditional build (requires yaml-cpp)
- Installation rules
- Example build integration

---

## What Works Right Now (December 20, 2026 — 12/12 ctests, 7 commits since Feb)

### ✅ You Can Do This

```cpp
// 1. Create configuration — all feature types now supported
ftk2::TrackingConfig config;
config.feature = ftk2::FeatureType::CriticalPoints; // also ExactParallelVectors, CriticalLines, TDGL, ApproxPV, etc.
config.dimension = 3;
config.input.type = ftk2::InputType::Vector; // also Scalar (auto-gradient), PairedVectors, Complex
config.input.variables = {"U", "V", "W"};
config.mesh.type = ftk2::MeshType::Regular;
config.mesh.dimensions = {64, 64, 64};
config.execution.backend = ftk2::Backend::CPU;
config.execution.precision = ftk2::Precision::Double;
config.output.filename = "results.vtp"; // OutputWriter auto-detects VTP/JSON/Text/Binary/HDF5/sliced
config.output.format = "vtp";

// 2. Or Scalar → Gradient (finite-difference, central/one-sided, spacing-aware)
config.feature = ftk2::FeatureType::CriticalPoints;
config.input.type = ftk2::InputType::Scalar;
config.input.variables = {"scalar"};

// 3. Or Critical Lines (ridge/valley, g×Hg fiber, codim 2)
config.feature = ftk2::FeatureType::CriticalLines;
config.input.type = ftk2::InputType::Scalar;

// 4. Or ExactPV (PairedVectors → 6-comp concat)
config.feature = ftk2::FeatureType::ExactParallelVectors;
config.input.type = ftk2::InputType::PairedVectors;
config.input.vector_u = "velocity"; config.input.vector_v = "vorticity";

// 5. Validate/save/load/create/execute
config.validate();
config.to_yaml("my_config.yaml");
auto loaded = ftk2::TrackingConfig::from_yaml("my_config.yaml");
auto tracker = ftk2::FeatureTracker::create(config);
auto results = tracker->execute(); // also execute_streaming(progress_cb, checkpoint_cb) scaffold
// also: tracker->execute_streaming() for incremental slab stitching (in progress)
```

### ✅ Example YAML That Parses

```yaml
tracking:
  feature: critical_points
  dimension: 3

  input:
    type: vector
    variables: [U, V, W]
    field_type: flow  # gradient vs flow metadata

  data:
    source: stream
    stream:  # Inline stream config
      path_prefix: /data/simulation
      substreams:
        - name: input
          format: netcdf
          filenames: "timestep_*.nc"
          vars:
            - name: velocity
              components: [U, V, W]

  mesh:
    type: regular
    dimensions: [128, 128, 128]

  execution:
    backend: cuda
    precision: double

  output:
    trajectories: results.vtp
```

---

## What's NOT Yet Implemented (as of Dec 20, 2026)

### ✅ Graduated — Now Implemented (Dec 20, 2026, 39d1198 + af5bea3)

#### ✅ Stream Data Source — DONE
- `data_source.cpp` + `StreamingDataLoader`, ndarray streams, VTU time series, synthetic (woven/tornado), woven format handled; 6/6 test_examples pass
#### ✅ Gradient Computation — DONE
- `numeric/gradient.hpp` + `high_level/gradient.hpp` (2D/3D central/one-sided, spacing-aware), hessian, ridge field g×Hg; scalar→gradient wired in `preprocess_data`
#### ✅ VTU / Synthetic Data Sources — DONE
- `StreamingDataLoader` handles all sources; examples cover each
#### ✅ VTP / HDF5 / All Output Writers — DONE
- `OutputWriter` (VTP/VTU/JSON/Text/Binary/HDF5+sliced, auto-detect, statistics sidecar), wired into `write_results(Mesh&)`; VTU optional on `FTK_HAVE_VTK`
#### ✅ Multi-Scalar, Complex, PairedVectors, Feature Options — DONE
- `ExactParallelVectors` (PairedVectors→6-comp), `CriticalLines` (g×Hg), `TDGL` (Complex winding), ApproxPV/LSFDS; options per feature (w2_threshold, line_type)
- See STRATEGIC_ROADMAP.md Phase 4 + ROADMAP.md Milestone 4 for details

### Phase 4+: Still Pending

#### 🚧 GPU Backend Execution — scaffold exists
- Mesh/predicate ready; `execute_cuda_streaming()` done (500× mem reduction); `backend: cuda` dispatch + benchmarks TODO
#### 🚧 MPI Backend — scaffold planned
- Single-node multi-partition design in progress (Distributed CCL arXiv:2003.02351); agents working on `include/ftk2/distributed/`
#### 🚧 Streaming Incremental Stitching — in progress
- `execute_streaming(progress_cb, checkpoint_cb)` scaffold; slab engine (2 timesteps in memory) + union-find cross-slab merge in progress
#### 🔜 FixedPoint Unification — design in progress
- `include/ftk2/numeric/fixed_point.hpp` scaffold to replace hard-coded SoS 1e6 scale
- See also ROADMAP Milestones 2 (unstructured GPU), 3 (distributed), 4 (Stable FFF, particles, deforming mesh), 5 (ParaView, Python — scaffolds in progress)

---

## Testing Status

### ✅ What's Tested

- [x] Configuration parsing (valid YAML)
- [x] Configuration validation (catches invalid configs)
- [x] Enum conversions (case-insensitive)
- [x] YAML round-trip (save and load)
- [x] Factory dispatch (precision, feature type)

### ❌ What Needs Testing

- [ ] Inline vs. external stream config
- [ ] End-to-end tracking (requires data sources)
- [ ] Error messages (user-friendly?)
- [ ] Performance (config parsing overhead)

---

## Building and Running

### Prerequisites

```bash
# Install yaml-cpp
sudo apt-get install libyaml-cpp-dev  # Ubuntu/Debian
brew install yaml-cpp                 # macOS
```

### Build

```bash
cd /home/hguo/workspace/ftk2
mkdir -p build && cd build
cmake .. -Dndarray_DIR=/home/hguo/local/ndarray-0.0.3-vtk-9.6.0
make ftk2_high_level ftk2_high_level_api_demo
```

### Run Demo

```bash
cd /home/hguo/workspace/ftk2/examples
../build/ftk2_high_level_api_demo high_level_example_config.yaml
```

**Expected output**:
```
=== FTK2 High-Level API Demo ===
Loading configuration from: high_level_example_config.yaml

Configuration loaded successfully!

Configuration summary:
  Feature: critical_points
  Dimension: 3D
  Input type: vector
  Field type: flow
  ...
Configuration saved to: config_roundtrip.yaml

Creating feature tracker...
Tracker created successfully!

=== Configuration Validation Complete ===
```

---

## Next Steps

### Immediate (This Week)

1. **Implement stream data source** (2-3 days)
   - Start with synthetic streams (simplest)
   - Test with `ndarray_stream`

2. **Implement gradient computation** (2-3 days)
   - Regular mesh finite differences
   - Unit tests with known gradients

3. **Implement VTP writer** (1-2 days)
   - Use existing VTK utilities
   - Test with ParaView

### Short-term (Next 2 Weeks)

4. **Complete Phase 2** (data sources + preprocessing)
5. **Complete Phase 3** (output writers)
6. **Integration tests** with real scientific data
7. **Documentation** (API guide, tutorials)

### Medium-term (Next Month)

8. **Layer 3: Executable** (`ftk2` command-line tool)
9. **Layer 4: Python Bindings** (pybind11)
10. **Layer 5: ParaView Plugin**

---

## API Stability

### ✅ Stable (Won't Change)

- Configuration structure (enums, structs)
- YAML format (backward compatible)
- Factory methods (`from_yaml`, `create`)
- `execute()` interface

### ⚠️ May Change

- Internal implementation details
- Output file formats (temporary text format)
- Error messages (will improve)

### ❌ Not Yet Stable

- Data source APIs (still being designed)
- Preprocessing APIs
- Python bindings (not started)

---

## Documentation

### ✅ Available

- [HIGH_LEVEL_API_DESIGN.md](HIGH_LEVEL_API_DESIGN.md) - Complete design
- [USER_INTERFACE_LAYERS.md](USER_INTERFACE_LAYERS.md) - 5-layer plan
- [NDARRAY_INTEGRATION.md](NDARRAY_INTEGRATION.md) - Data I/O integration
- [FEATURE_GAP_ANALYSIS.md](FEATURE_GAP_ANALYSIS.md) - Missing features
- This status document

### ❌ TODO

- [ ] API reference (Doxygen)
- [ ] User guide (how-to tutorials)
- [ ] Example gallery
- [ ] Migration guide (from low-level API)

---

## Questions? Issues?

See [USER_INTERFACE_LAYERS.md](USER_INTERFACE_LAYERS.md) for the complete plan.

**Want to help?** Priority tasks:
1. Stream data source implementation
2. Gradient computation
3. VTP output writer
4. Integration tests
