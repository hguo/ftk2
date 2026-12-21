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

### ✅ Streaming Execution (Dec 20, 2026 — d714b0b + d7d8b37)
- **StreamingDataLoader class**: Memory-efficient processing
  - Yields consecutive timestep pairs (t, t+1)
  - Only holds 2 timesteps in memory at once (O(N×2) vs O(N×T): 32³×10 1.5 MB vs 7.5 MB, 80% saving)
  - Validated via benchmark_zero_copy_timeseries (ndarray dafd676)

- **execute_streaming(progress_cb, checkpoint_cb)**: Sliding-window slab engine
  - Per-slab RegularSimplicialMesh(local=[nx,ny,nz,2], offset=[0,0,0,t0], global=[nx,ny,nz,nt]) with global vertex IDs
  - Single SimplicialEngine reused via feed() for incremental union-find stitching
  - Callbacks now report n_vertices + checkpoint final flush (d7d8b37)

- **Architecture**: Documented in STREAMING_EXECUTION.md + docs/DISTRIBUTED_DESIGN.md
  - Phase 1: Streaming iterator (DONE)
  - Phase 2: Sliced engine execution (DONE — d714b0b)
  - Phase 3: Incremental manifold stitching (DONE — foundation; full parity harness in progress via agent)

### ✅ ExactPV High-Level Integration (Dec 20, 2026)
- **FeatureType::ExactParallelVectors**: `exact_parallel_vectors` / `exact_pv` / `epv` / `parallel_vectors`
- **PairedVectors → 6-comp concat**: [3,nx,ny,nz,nt] × 2 → [6,nx,ny,nz,nt] (`uv`)
- **Predicate dispatch**: `execute()` → `ExactPVPredicate<T>` with integer solver
- **Auto-derive**: mesh dims + spatial dims handle 6-component arrays
- **YAML roundtrip**: vector_u/vector_v + output filename serialization
- **Examples**: `exact_pv_highlevel.yaml`, `exact_pv_synthetic_analytical.yaml`, `exact_pv_highlevel_example.cpp`
- **Validation**: low-level 1068 punctures on 16³×3 match; config roundtrip PASS; 12/12 ctests

### ✅ Output Writers (Dec 20, 2026 — 39d1198) + Validation (Dec 20, 2026)
- **OutputWriter**: `VTP`/`VTU`/`JSON`/`Text`/`Binary`/`HDF5` + sliced (per-timestep `%04d`)
- **Auto-detect** format from extension; fallback text if VTK unavailable
- **Dispatch**: `OutputWriter::write()` handles `OutputType::Sliced` + statistics sidecar
- **Wired** into `FeatureTracker::write_results(Mesh&)` via extruded mesh time handling
- **Examples**: `output_vtp.yaml`, `output_json.yaml`, `output_text.yaml`, `output_sliced.yaml`, `output_writer_roundtrip.yaml` (auto-format demo)

#### Validation (Milestone 4 — ParaView roundtrip)
- **Test**: `tests/test_output_writer.cpp` — 78 assertions, 8 suites
  - Synthetic trajectory complex: 2 tracks × 5 points (10 vertices, 8 line segments) on extruded mesh 8×8×5 (3-D spacetime), barycentric simplex construction
  - Writers exercised: VTP + JSON + Text + Binary + HDF5 (exception path) + sliced (`%04d.vtp` / `%04d.json` / no-pattern fallback) + auto-dispatch + statistics sidecar
  - VTP checks: XML structure (`VTKFile`/`PolyData`/`Points`/`TrackID`) + VTK readback via `vtkXMLPolyDataReader` (point count + `TrackID`/`Type`/`Scalar`/`Time` arrays)
  - JSON checks: `num_vertices` + `vertices` array + `pos`/`track_id` + `connectivity`
  - Text checks: CSV header `id,track_id,type,scalar` + 10 data lines
  - Binary checks: header `nverts=10, tdim=3` roundtrip
  - HDF5: verifies graceful exception when `FTK_HAVE_HDF5` not defined
  - Result: **78/78 PASS** (`./build/tests/ftk2_test_output_writer`)
- **Auto-format**: `examples/output_writer_roundtrip.yaml` — `format: auto` with filename-driven detection (`.vtp`→VTP, `.json`→JSON, `.txt`→Text, `.bin`→Binary, `.h5`→HDF5); sliced variant also auto-detected
- **VTK fallback**: `OutputWriter::write_vtp()` → `VTK not available, falling back to text` when `FTK_HAVE_VTK` absent; `write_vtu()` throws descriptive error; all other writers (JSON/Text/Binary) are VTK-free and always available
- **ParaView load instructions**:
  ```bash
  # 1. Run high-level tracker to produce VTP (auto-format)
  #    Or run the writer test to generate /tmp/ftk2_test_output.vtp (10 verts)
  # 2. Open in ParaView:
  paraview /tmp/ftk2_roundtrip.vtp          # from output_writer_roundtrip.yaml
  paraview /tmp/ftk2_test_output.vtp        # from test_output_writer
  # 3. In ParaView pipeline: Apply → Color by TrackID / Type / Scalar / Time
  # 4. For sliced output: File → Open → select slice-*.vtp → Group Datasets
  ```
  - Alternatively in Python:
  ```python
  import vtk
  r = vtk.vtkXMLPolyDataReader(); r.SetFileName("/tmp/ftk2_test_output.vtp"); r.Update()
  pd = r.GetOutput(); print(pd.GetNumberOfPoints(), pd.GetPointData().GetArray("TrackID").GetRange())
  ```
- **Screenshot placeholder**: `docs/images/paraview_output_writer_roundtrip.png` — *ParaView 5.12 render of 2-track synthetic VTP (10 points, 8 line segments, colored by TrackID; Time array shows 0–4). To reproduce: run test, open `/tmp/ftk2_test_output.vtp`, screenshot pipeline browser + render view.*
- **VTK patterns referenced**: `paraview/vtkFTK2CriticalPointFilter.cxx:FillOutputPolyData` (points + TrackID/Type/Scalar/Time + verts/lines/polys) and `include/ftk2/utils/vtk.hpp:write_complex_to_vtp` (appended binary, no compressor) — output writer matches these conventions
- **Build guarantee**: VTK linked via `find_package(VTK)` in `src/high_level/CMakeLists.txt`; when absent, high-level lib still builds and VTP gracefully degrades — verified by `#ifdef FTK_HAVE_VTK` guards and `test_write_vtp` fallback path

### ✅ Scalar → Gradient (Dec 20, 2026 — 39d1198)
- **Finite differences**: central interior, one-sided boundaries, `mesh.spacing` aware
- **2D/3D dispatch**: `compute_gradient()` auto-detects nd/leading-1; `gradient.hpp` + `numeric/gradient.hpp` (hessian/ridge)
- **Wired** into `preprocess_data(Scalar)` → `result["gradient"]` for `CriticalPointPredicate`
- **Timestep fix**: `num_timesteps` inference mirrors `infer_dimension` (scalar has no component dim)
- **Example**: `critical_point_scalar.yaml` (woven synthetic)

### ✅ Critical Lines / Ridge-Valley MVP (Dec 20, 2026 — 39d1198)
- **Model**: height-ridge `g=∇s`, `H=∇²s`, `W=g×Hg`, codim 2 fiber `W₀=W₁=0` (SoS)
- **Predicate**: `CriticalLinePredicate<T>` (`critical_line_predicate.hpp`, 155 LOC)
- **Ridge field**: `compute_gradient_3d_central` + `compute_hessian_3d_central` + `compute_ridge_field` + `build_ridge_field_map`
- **Config**: `FeatureType::CriticalLines` aliases `ridge`/`valley`/`ridge_valley`
- **Demo**: `critical_line_3d.cpp` (Gaussian ridge, 16³) — builds/runs; O(0) points on coarse grid expected, no crash = PASS
- **Status**: SCAFFOLD/MVP — unstructured gradient, GPU predicate are TODOs (eigensolve hardened Dec 20 2026, see below)

### ✅ Critical Lines — Eigensolve Hardening (Dec 20, 2026)
- **Solver**: `numeric/eigen3x3.hpp` — Jacobi 3×3 symmetric eigensolver (SoS-free, derived-field only; floating-point okay per brief)
  - Tolerance: `eps * max(||A||_F, 1)` with `eps = numeric_limits<T>::epsilon()` — Golub & Van Loan §8.4, no ad-hoc band
  - Max sweeps 50; rotation via `atan2`; verified orthonormal + residual + trace/det invariants
- **Classification**: `classify_hessian_eigen()` — Eberly 1996: ridge ⇔ ≥2 λ<0, valley ⇔ ≥2 λ>0 (≥2 not exactly 2, peaks count as ridge; strict sign, no epsilon band)
  - Wired into `gradient.hpp: classify_hessian_ridge_valley()` (replaces trace heuristic) and `CriticalLinePredicate::classify_from_hessian()` / `classify_critical_line_points()` (Hessian-interpolated `FeatureElement::type`)
- **Ridge map**: `build_ridge_field_map()` now retains `"hessian"` Voigt [6,nx,ny,nz,nt] for post-classification
- **Test**: `tests/test_critical_line.cpp` — 7 eigen unit tests (diagonal, tridiag, identity, zero, repeated, invariants, classify) + 32³ Gaussian ridge synthetic (ridge at x=cx,z=cz, span & distance checks, Hessian eigen at center, ridge/valley counts, 13/13 ctests)
- **Docs**: ROADMAP Milestone 4 updated; scaffold note retained with hardening completed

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

## Next Steps (Priority Order — updated Dec 20, 2026)

### Priority 1: Streaming Execution — Parity Harness (Phase 2-3 hardening)
1. ✅ `execute_streaming()` slab-wise engine (2 timesteps in memory) — d714b0b
2. ✅ Incremental union-find merge across slab boundaries (global IDs + shared engine)
3. ✅ Checkpointing + progress callbacks (`feature_tracker.hpp`: `execute_streaming(progress_cb, checkpoint_cb)` + final flush d7d8b37)
4. ⏳ Parity harness: bulk vs streaming on 16³×4 tornado + 16²×5 woven (agent in progress)

### Priority 2: GPU High-Level Dispatch
- Route `backend: cuda` through `execute_cuda_streaming()` with 2-timestep buffers
- Benchmark vs CPU on 32³×10 tornado; profile GPU manifold kernels

### Priority 3: Critical Lines — Harden MVP
- ✅ Proper 3×3 symmetric eigensolve for ridge/valley classification (replace trace-heuristic) — **DONE Dec 20 2026** (`numeric/eigen3x3.hpp` Jacobi, `tests/test_critical_line.cpp`)
- ⏳ Unstructured-mesh gradient (simplex-based), GPU predicate, FTK reference validation

### Deferred / Done
- ✅ Scalar → Gradient: done (39d1198)
- ✅ Output Writers: done (39d1198)
- ✅ Critical Lines MVP: scaffold done (39d1198)
- ✅ Critical Lines — Eigensolve Hardening: done Dec 20 2026 (Jacobi, Eberly classification, Gaussian ridge synthetic, 13/13 ctests)
- ✅ ExactPV high-level: done (453e45d)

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
5. `453e45d` - Integrate ExactPV into high-level API and stabilize test suite
6. `62d77f4` - Docs: mark ExactPV DONE across all roadmaps
7. `39d1198` - Parallel batch: gradient + critical lines + output writers + streaming scaffold (12/12 ctests)
8. `af5bea3` - Timestep inference fix for scalar fields
9. `3392e90` - FixedPoint scaffold (FixedPoint<T,Scale>, predicate proof, FIXED_POINT_DESIGN.md)
10. `5426462` - Lean4 ExactPV verification scaffold (Det3/PRS/CRT + VERIFICATION.md)
11. `d714b0b` - Streaming incremental + distributed CCL + ParaView/VTK filters + Python bindings scaffold
12. `dafd676` (ndarray) - Zero-copy inventory + 16³×10/32³×10 microbenchmark (50% traffic cut)
13. `d7d8b37` - Streaming final flush + progress vertex counts

## Performance Notes
- **32³ × 10 timesteps** (tornado): ~60s on CPU (338k vertices)
- **16³ × 10 timesteps** (small): ~30s on CPU (43k vertices)
- Streaming execution will significantly improve memory footprint
- GPU backend will provide orders of magnitude speedup
