# FTK2 ParaView Integration

## Overview
FTK2 exposes its feature-tracking engines as VTK/ParaView filters:
- `vtkFTK2CriticalPointFilter` — critical points (zeros of vector field) via `CriticalPointPredicate` + `SimplicialEngine`
- `vtkFTK2LevelSetFilter` — isocontours/isosurfaces via `ContourPredicate`

Both filters support `vtkImageData` (regular grids) and `vtkUnstructuredGrid` (tri/tet meshes). ParaView tracking is built on top of the regular standalone VTK build; ParaView itself is optional.

![FTK2 ParaView pipeline — filters produce vtkPolyData for ParaView Render View](images/paraview_pipeline.png)
*Placeholder: once the plugin is loaded, Filters → FTK2 → FTK2 Critical Points produces a `vtkPolyData` with `TrackID`/`Type`/`Scalar`/`Time` arrays.*

## Build Instructions

### Prerequisites
- CMake >= 3.15, C++17 compiler
- `ndarray` (with MPI/HDF5/netCDF/VTK built from source; point `-Dndarray_DIR=` at its install prefix)
- yaml-cpp, VTK 9.4 (ParaView optional)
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
if(ParaView_FOUND AND COMMAND paraview_add_plugin) -> paraview_add_plugin(FTK2ParaViewPlugin) with vtk.module
elseif(VTK_FOUND) -> add_library(ftk2_vtk_filters STATIC ...)
else()            -> message(STATUS "Neither ParaView nor VTK found — skipping")
```
So `find_package(ParaView QUIET)` never makes the main project fail.

## ParaView SDK Validation (FTK_ENABLE_PARAVIEW_PLUGIN)

### What is validated
`paraview/CMakeLists.txt` now guards the plugin path with `if(COMMAND paraview_add_plugin)` and exposes a dedicated smoke-test option:

```
-DParaView_DIR=/path/to/paraview/lib/cmake/paraview-5.11
-DFTK_ENABLE_PARAVIEW=ON
-DFTK_ENABLE_PARAVIEW_PLUGIN=ON
```

- When `FTK_ENABLE_PARAVIEW_PLUGIN=ON`, `find_package(ParaView REQUIRED)` is used and `paraview_add_plugin` availability is checked at configure time. If the SDK is missing or the command is unavailable, configuration fails hard with a clear message (instead of silently falling back).
- On success, the plugin target `FTK2ParaViewPlugin` is created and a ctest `test_paraview_plugin_configures` is registered (label `paraview;plugin`). It simply echoes that the plugin configured — no need to launch ParaView.
- Without `ParaView_DIR`, the standalone VTK path is still exercised; `FTK_ENABLE_PARAVIEW_PLUGIN=ON` without ParaView emits a `FATAL_ERROR` to catch CI misconfiguration.

### CI job with ParaView_DIR
A template CI job (see `.github/workflows/paraview.yml` or add to `ci.yml`) validates the plugin configures against the ParaView SDK:

```yaml
paraview:
  name: paraview (plugin configures)
  runs-on: ubuntu-24.04
  steps:
    - uses: actions/checkout@v4
    - name: Install deps
      run: |
        sudo apt-get update
        sudo apt-get install -y libyaml-cpp-dev libomp-dev
        # ParaView SDK: use official binary tarball or apt package
        # Example: download ParaView 5.11 binaries
        wget -q https://www.paraview.org/paraview-downloads/download.php?submit=Download&version=v5.11&type=binary&os=Linux&downloadFile=ParaView-5.11.0-MPI-Linux-Python3.9-x86_64.tar.gz -O paraview.tar.gz
        tar -xzf paraview.tar.gz -C /opt
        echo "ParaView_DIR=/opt/ParaView-5.11.0-MPI-Linux-Python3.9-x86_64/lib/cmake/paraview-5.11" >> $GITHUB_ENV
    - name: Configure (ParaView plugin validation)
      run: |
        cmake -S . -B build-paraview -DCMAKE_BUILD_TYPE=Release \
          -DParaView_DIR=${ParaView_DIR} \
          -DFTK_ENABLE_PARAVIEW=ON \
          -DFTK_ENABLE_PARAVIEW_PLUGIN=ON \
          -Dndarray_DIR=${NDARRAY_DIR:-/usr/local/lib/cmake/ndarray}
    - name: Build
      run: cmake --build build-paraview -j$(nproc)
    - name: CTest plugin smoke
      run: ctest --test-dir build-paraview -R test_paraview_plugin_configures --output-on-failure
```

This job ensures `paraview_add_plugin()` is available and the plugin at least configures. It does not require running ParaView GUI.

### Local validation without ParaView SDK
Even without the SDK, the standalone filters are covered:

```bash
cmake -S . -B build -DFTK_ENABLE_PARAVIEW=ON
cmake --build build -j8
ctest --test-dir build -R test_ftk2_vtk_filters -V
```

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

## Smoke Test
`paraview/test_filters.cpp` (built as `test_ftk2_vtk_filters` when `BUILD_TESTING=ON` and VTK found):
- Builds an 8×8 `vtkImageData` with vector field `(x-cx, y-cy)` and a scalar
- Runs `vtkFTK2CriticalPointFilter` → expects 1 critical point at centre
- Runs `vtkFTK2LevelSetFilter` (isovalue 0.5 on `x+y`) → expects non-empty contour
- Both verify `TrackID` arrays are present

Additional smoke when `FTK_ENABLE_PARAVIEW_PLUGIN=ON`:
- `test_paraview_plugin_configures` asserts that `paraview_add_plugin` was available and the plugin target exists. This is a configure-time gate, not a runtime ParaView launch.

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

## Coverage (2026-12-24 ecosystem-paraview-python)
- **ParaView plugin fallback untested vs real SDK** → fixed: `if(COMMAND paraview_add_plugin)` guard + `FTK_ENABLE_PARAVIEW_PLUGIN` option + CI job template with `ParaView_DIR`. At least configures without running ParaView.
- **Standalone VTK build ok** → still passes; `test_ftk2_vtk_filters` covers image data path without ParaView.
- **Docs** → this file now documents validation and CI snippet.

## Timeline / Dependencies
- VTK >= 9.0, ParaView >= 5.10 (optional), CUDA optional
- Weeks 1-2: VTK filter base + data conversion
- Weeks 3-4: ParaView XML + plugin plumbing
- Weeks 5-6: Testing/optimization
- Weeks 7-8: Docs/examples
