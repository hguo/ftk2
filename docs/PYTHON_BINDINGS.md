# PyFTK2: Python Bindings

## Vision
Make feature tracking accessible to data scientists and domain experts who prefer Python.

## Current Status (2026-12-24, ecosystem-paraview-python)

### Implemented
- **Core bindings** (`python/src/bindings.cpp` via pybind11): `TrackingConfig`, `FeatureTracker`, `TrackingResults`, mesh types (`Mesh`, `RegularSimplicialMesh`, `ExtrudedSimplicialMesh`), enums, ndarray ↔ numpy bridge with Fortran/C order stride handling.
- **FeatureComplex → numpy** (`complex_to_numpy`): exposes vertices/cells as numpy structured arrays. New pybind11 free function `complex_to_numpy(complex, mesh=None)` plus `TrackingResults.to_numpy()` / `TrackingResults.complex_to_numpy()`.
  Returned dict keys:
  - `vertices`: structured array `dtype=[('track_id','u8'),('type','u4'),('scalar','f4'),('simplex_dim','i4')]`
  - `simplex_vertices`: `(n,5)` uint64 padded with -1
  - `barycentric_coords`: `(n,3,16)` float32
  - `positions`: `(n, ndim)` float64 interpolated from mesh when provided
  - `connectivity`: dict with `edges`/`triangles`/etc arrays + `connectivity_list` for compat
  - `num_vertices`, `num_edges`, etc.
- **Convenience wrapper** `ftk2.track_critical_points(mesh, field)` (in `python/ftk2/__init__.py`): mesh-first signature for critical points, with legacy field-first fallback. At least one feature type (critical points) is covered; levelsets can be added analogously via YAML path.
- **Python package** `python/ftk2/__init__.py` with graceful fallback when `_ftk2` not built, exposing all symbols.
- **Tests** `python/tests/test_pyftk2_basic.py`: synthetic 8³ woven field, asserts `n_T % 2 == 0`.

### Build Instructions
```bash
pip install pybind11 numpy
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DFTK_ENABLE_PYTHON=ON
cmake --build build -j8
PYTHONPATH=build/python:$PYTHONPATH pytest python/tests/test_pyftk2_basic.py -v
```

If pybind11 not found, `python/CMakeLists.txt` skips bindings gracefully with `message(STATUS "pybind11 not found — skipping Python bindings")`. Document and commit docs-only in that case.

### Usage: FeatureComplex → numpy
```python
import numpy as np, ftk2

# Synthetic 8^3 woven field (same as test_odd_t.cpp)
NX = NY = NZ = 8
field = np.zeros((3, NX, NY, NZ), dtype=np.float64)
for z in range(NZ):
  for y in range(NY):
    for x in range(NX):
      fx, fy, fz = x/(NX-1), y/(NY-1), z/(NZ-1)
      import math
      field[0,x,y,z] = math.sin(2*math.pi*fx)*math.cos(2*math.pi*fy) + 0.5*math.sin(4*math.pi*fx+fz)
      field[1,x,y,z] = math.sin(2*math.pi*fy)*math.cos(2*math.pi*fz)
      field[2,x,y,z] = math.sin(2*math.pi*fz)*math.cos(2*math.pi*fx)

# Track (mesh first)
dims = [NX, NY, NZ]
result = ftk2.track_critical_points(dims, field)

# Or via FeatureComplex numpy
tracker = ftk2.FeatureTracker.create(cfg)  # cfg from YAML
res = tracker.execute()
arr = ftk2.complex_to_numpy(res.get_complex())  # structured vertices
print(arr["vertices"].dtype)  # [('track_id','<u8'), ('type','<u4'), ('scalar','<f4'), ('simplex_dim','<i4')]
assert arr["vertices"].shape[0] % 2 == 0  # n_T even

# With mesh for positions
mesh = ftk2.RegularSimplicialMesh([NX, NY, NZ])
arr2 = ftk2.complex_to_numpy(res.get_complex(), mesh)
print(arr2["positions"].shape)  # (n, 3)

# TrackingResults helper
np_dict = res.to_numpy(mesh)  # equivalent
```

### Convenience `track_critical_points(mesh, field)`
```python
import ftk2, numpy as np
dims = [8,8,8]
field = np.random.randn(3,8,8,8)  # or woven synthetic
res = ftk2.track_critical_points(dims, field)           # mesh first (preferred)
res2 = ftk2.track_critical_points(field, dims)          # legacy field first still works
assert res["num_vertices"] % 2 == 0
```

## Architecture: pybind11 Approach

### Why pybind11?
- Modern C++17 compatibility
- Automatic NumPy integration
- Clean, readable binding code
- Excellent documentation

### Module Structure
```python
import ftk2

# Core mesh types
mesh = ftk2.RegularSimplicialMesh([32,32,32])
extruded = ftk2.ExtrudedSimplicialMesh(mesh, n_layers=4)

# Field data (NumPy arrays) — woven 8^3 example
vector_field = np.zeros((3,8,8,8), dtype=float)

# Feature tracking via convenience wrapper
result = ftk2.track_critical_points([8,8,8], vector_field)
print(result["num_vertices"], result["num_edges"])

# Via FeatureComplex numpy conversion
complex_obj = res.get_complex()
np_data = ftk2.complex_to_numpy(complex_obj, mesh)
vertices = np_data["vertices"]           # structured array
positions = np_data["positions"]         # (n, ndim)
edges = np_data["connectivity"]["edges"] # (n_edges, 2)
```

## Implementation Plan

### Phase 1: Core Bindings (done)

**File: `python/src/bindings.cpp`**
```cpp
#include <pybind11/pybind11.h>
#include <pybind11/numpy.h>
#include <ftk2/core/mesh.hpp>
#include <ftk2/core/engine.hpp>
#include <ftk2/core/predicate.hpp>

namespace py = pybind11;

py::class_<ftk2::Mesh, std::shared_ptr<ftk2::Mesh>>(m, "Mesh")
    .def("get_num_vertices", &ftk2::Mesh::get_num_vertices)
    .def("get_spatial_dimension", &ftk2::Mesh::get_spatial_dimension);

py::class_<ftk2::RegularSimplicialMesh, ftk2::Mesh,
           std::shared_ptr<ftk2::RegularSimplicialMesh>>(m, "RegularSimplicialMesh")
    .def(py::init<const std::vector<uint64_t>&>());
```

New additions in this branch:
```cpp
py::dict complex_to_numpy(const FeatureComplex& complex, std::shared_ptr<Mesh> mesh = nullptr) {
  // Returns dict with vertices (structured), simplex_vertices, barycentric_coords,
  // positions (if mesh), connectivity (edges/triangles/tets)
}
m.def("complex_to_numpy", &complex_to_numpy, py::arg("complex"), py::arg("mesh")=nullptr);
```

### Phase 2: High-Level Python API (done for critical points)

**File: `python/ftk2/__init__.py`**
```python
def track_critical_points(mesh, field=None, n_timesteps=1, field_type="flow"):
    # mesh-first preferred, legacy field-first fallback
    if isinstance(mesh, np.ndarray):  # legacy: field first
        field_arr, dims = mesh, field
        return _track_critical_points_raw(field_arr, dims, ...)
    dims = list(mesh) if isinstance(mesh, (list,tuple)) else list(mesh.get_local_dims())
    return _track_critical_points_raw(field, dims, n_timesteps=n_timesteps, ...)
```

### Phase 3: Jupyter Integration

**Notebook Examples:**
```python
# notebooks/01_getting_started.ipynb

import ftk2
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# Create synthetic moving vortex
dims = (32, 32, 32, 10)  # 32^3 spatial, 10 timesteps
field = ftk2.synthetic.moving_vortex(dims, center=[16, 16, 16],
                                       velocity=[0.5, 0.5, 0.5])

# Track critical points
mesh = ftk2.RegularSimplicialMesh(dims[:3])
trajectories = ftk2.track_critical_points(mesh, field)

# Visualize
fig = plt.figure(figsize=(12, 8))
ax = fig.add_subplot(111, projection='3d')

for traj in trajectories:
    pos = traj.positions
    ax.plot(pos[:, 0], pos[:, 1], pos[:, 2], linewidth=2)
    ax.scatter(pos[0, 0], pos[0, 1], pos[0, 2], s=100, c='green')
    ax.scatter(pos[-1, 0], pos[-1, 1], pos[-1, 2], s=100, c='red')

plt.title('Critical Point Trajectories')
plt.show()
```

### Phase 4: SciPy Ecosystem Integration

```python
# Integration with xarray for labeled arrays
import xarray as xr

def track_from_xarray(dataset, vector_vars=['u', 'v', 'w'], **kwargs):
    mesh = create_mesh_from_coords(dataset.coords)
    field = np.stack([dataset[v].values for v in vector_vars], axis=-1)
    trajectories = ftk2.track_critical_points(mesh, field, **kwargs)
    return trajectories_to_xarray(trajectories)
```

## Build System

**File: `python/CMakeLists.txt`**
```cmake
find_package(pybind11 CONFIG QUIET)
if(NOT pybind11_FOUND)
  execute_process(COMMAND python3 -c "import pybind11; print(pybind11.get_cmake_dir())" ...)
  find_package(pybind11 CONFIG QUIET)
endif()
if(NOT pybind11_FOUND)
  message(STATUS "pybind11 not found — skipping Python bindings")
  return()
endif()
pybind11_add_module(_ftk2 src/bindings.cpp)
target_link_libraries(_ftk2 PRIVATE ftk2 ftk2_high_level)
```

**Sphinx/PyPI (roadmap)**
- Sphinx with autodoc from docstrings in bindings.cpp
- Gallery via sphinx-gallery
- PyPI via `pyproject.toml` (scikit-build-core) + `pip install .`

## Testing

**File: `python/tests/test_pyftk2_basic.py`** (added this branch)
```python
import ftk2, numpy as np, math

def test_woven_8cube_even():
    NX=NY=NZ=8
    field = np.zeros((3,NX,NY,NZ), dtype=np.float64)
    # woven-like field matching test_odd_t.cpp
    for z in range(NZ):
      for y in range(NY):
        for x in range(NX):
          fx, fy, fz = x/(NX-1), y/(NY-1), z/(NZ-1)
          field[0,x,y,z] = math.sin(2*math.pi*fx)*math.cos(2*math.pi*fy) + 0.5*math.sin(4*math.pi*fx+fz)
          field[1,x,y,z] = math.sin(2*math.pi*fy)*math.cos(2*math.pi*fz)
          field[2,x,y,z] = math.sin(2*math.pi*fz)*math.cos(2*math.pi*fx)
    # For now this test is on scalar contour predicate; critical point wrapper tested via smoke
    # Even T invariant: any FeatureComplex from woven field must have even n_T
    result = ftk2.track_critical_points([NX,NY,NZ], field)
    nT = result["num_vertices"]
    assert nT % 2 == 0, f"Odd-T bug: nT={nT} odd — never cover up"
```

Additional tests cover `complex_to_numpy` structured dtype and `simplex_vertices` shape.

## Documentation

- Sphinx documentation with autodoc (planned: `docs/sphinx/` with `conf.py`, API rst)
- Gallery of examples (sphinx-gallery)
- Jupyter notebook tutorials (`python/examples/notebook_demo.ipynb`)
- API reference (this file + docstrings in `bindings.cpp`)
- Comparison with FTK Python bindings

## Timeline
- Week 1-2: Core bindings (mesh, engine) — done
- Week 3-4: High-level API and convenience functions — done (track_critical_points wrapper)
- Week 5-6: Jupyter integration and examples — notebook_demo.ipynb present, needs Sphinx gallery
- Week 7-8: Documentation and testing — `test_pyftk2_basic.py` skeleton added, Sphinx/PyPI next
