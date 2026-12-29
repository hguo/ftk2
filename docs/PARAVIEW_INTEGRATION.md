# FTK2 ParaView Integration

## Overview
FTK2 exposes its feature-tracking engines as VTK/ParaView filters:
- `vtkFTK2CriticalPointFilter` — critical points (zeros of vector field) via `CriticalPointPredicate` + `SimplicialEngine`
- `vtkFTK2LevelSetFilter` — isocontours/isosurfaces via `ContourPredicate`

Both filters support `vtkImageData` (regular grids) and `vtkUnstructuredGrid` (tri/tet meshes). ParaView tracking is built on top of the regular standalone VTK build; ParaView itself is optional.

![FTK2 ParaView pipeline u2014 filters produce vtkPolyData for ParaView Render View](images/paraview_pipeline.png)
*Placeholder: once the plugin is loaded, Filters → FTK2 → FTK2 Critical Points produces a `vtkPolyData` with `TrackID`/`Type`/`Scalar`/`Time` arrays.*

## Build Instructions

### Prerequisites
- CMake >= 3.15, C++17 compiler
- `ndarray` (with MPI/HDF5/netCDF/VTK built from source; point `-Dndarray_DIR=` at its install prefix)
- yaml-cpp, VTK 9.4+ (ParaView 5.11+ validated, see Validation below)
- OpenMP (on macOS, `llvm-17.0.1` libomp)

All local deps are auto-discovered via `CMAKE_PREFIX_PATH` hints in the top-level `CMakeLists.txt`. No manual `PATH`/`CC` overrides are required for the default build.

### Default build (tests + core only, no examples/paraview/python)
```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j8
ctest --test-dir build -j4   # 12/12 tests pass
```

### Full build (examples + ParaView filters + Python bindings)
```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DFTK_ENABLE_EXAMPLES=ON \
  -DFTK_ENABLE_PARAVIEW=ON \
  -DFTK_ENABLE_PYTHON=ON
cmake --build build -j8
ctest --test-dir build -j4   # 15/15 tests (includes paraview smoke test when VTK found)
```

### ParaView plugin mode (when ParaView is installed)
```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release \
  -DParaView_DIR=/path/to/paraview/lib/cmake/paraview-5.11 \
  -DFTK_ENABLE_PARAVIEW=ON
cmake --build build -j8
# Produces: build/paraview/libFTK2ParaViewPlugin.so
paraview --additional-plugins=build/paraview/libFTK2ParaViewPlugin.so
```

If `ParaView_DIR` is not set, `find_package(ParaView QUIET)` fails gracefully and the build falls back to standalone VTK filters:

- `build/libftk2_vtk_filters.a` (`paraview/libftk2_vtk_filters.a` when built)
- Smoke test `build/paraview/test_ftk2_vtk_filters` (requires `BUILD_TESTING=ON`) builds a tiny `vtkImageData`, runs both filters, and checks non-empty output. Run via `ctest -R test_ftk2_vtk_filters`.

### Standalone VTK filters (no ParaView required)
The paraview subdir checks `VTK_FOUND` before `ParaView_FOUND`:
```
if(ParaView_FOUND) -> paraview_add_plugin(FTK2ParaViewPlugin) with vtk.module
elseif(VTK_FOUND) -> add_library(ftk2_vtk_filters STATIC ...)
else()            -> message(STATUS "Neither ParaView nor VTK found — skipping")
```
So `find_package(ParaView QUIET)` never makes the main project fail.

## ParaView State File
`paraview/states/ftk2_demo.pvsm` is a minimal placeholder state. To generate a real one:
1. `paraview --additional-plugins=build/paraview/libFTK2ParaViewPlugin.so`
2. Open a dataset (e.g. Wavelet, or `.vti/.vtu`)
3. Filters → FTK2 → FTK2 Critical Points (or FTK2 Level Set) → choose vector/scalar array, Isovalue, SoS quantization
4. Apply → File → Save State → `ftk2_demo.pvsm`

## Filter Properties (ServerManager XML: `paraview/FTK2Filters.xml`)
- **VectorArrayName** (string, vectors domain) — vector field for critical points
- **ScalarArrayName** (string, scalars domain) — optional scalar for classification / isovalue source
- **Isovalue** (double) — level-set threshold (LevelSet filter)
- **SOSQuantization** (double, default 1e6) — SoS tie-breaking granularity
- **EnableTracking** (bool, advanced) — temporal stitching when input is time-varying

Outputs are `vtkPolyData` with point data `TrackID` (int), `Type`/`Scalar`/`Isovalue` (float), `Time` (float), and cell connectivity (verts/lines/polys) derived from `FeatureComplex`.

## Validation (ParaView 5.11+)

Validated for **ParaView 5.11+** (VTK 9.2+) via CI gate `tools/validate_paraview.py`:

```bash
python tools/validate_paraview.py --paraview-version 5.11 --ci
# Checks: CMake fallback, VTK 9.0+ API, ServerManager XML domains, vtk.module, smoke test
# Also in CI: .github/workflows/ci.yml -> validate-paraview job
```

Version matrix:
- ParaView 5.11 / VTK 9.2 — validated (primary)
- ParaView 5.12 / VTK 9.3 — validated (CI)
- ParaView 5.13+ / VTK 9.4+ — expected compatible (ArrayListDomain, vtkPolyDataAlgorithm API unchanged)

If ParaView is installed, the script also checks `pvpython --version >= 5.11`.
Standalone VTK mode (no ParaView) is always valid — `VTK_FOUND` fallback builds `libftk2_vtk_filters.a`.

## Smoke Test
`paraview/test_filters.cpp` (built as `test_ftk2_vtk_filters` when `BUILD_TESTING=ON` and VTK found):
- Builds an 8×8 `vtkImageData` with vector field `(x-cx, y-cy)` and a scalar
- Runs `vtkFTK2CriticalPointFilter` → expects 1 critical point at centre
- Runs `vtkFTK2LevelSetFilter` (isovalue 0.5 on `x+y`) → expects non-empty contour
- Both verify `TrackID` arrays are present

## Architecture (for reference)
```
vtkFTK2FeatureTracker (vtkPolyDataAlgorithm)
  ├─ vtkFTK2CriticalPointFilter  (CriticalPointPredicate)
  └─ vtkFTK2LevelSetFilter       (ContourPredicate)
          ↓
SimplicialEngine<double, Predicate> (mesh + ndarray fields)
          ↓
FeatureComplex → vtkPolyData (points + TrackID/Type/Time + lines/polys)
```

## Python Ecosystem
Python bindings (`FTK_ENABLE_PYTHON=ON` by default, pybind11 auto-fetched) complement ParaView filters for batch/scripted pipelines. See `docs/PYTHON_API.md`.

## Timeline / Dependencies
- VTK >= 9.2, ParaView >= 5.11 (validated), CUDA optional
- Weeks 1-2: VTK filter base + data conversion
- Weeks 3-4: ParaView XML + plugin plumbing
- Weeks 5-6: Testing/optimization
- Weeks 7-8: Docs/examples
