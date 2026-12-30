# PyFTK2 Python API

**Status:** Python bindings are now **ON by default** (`FTK_ENABLE_PYTHON=ON`). pybind11 is fetched automatically via FetchContent if not found locally (no manual install required). Disable with `-DFTK_ENABLE_PYTHON=OFF`.

## Installation

### Option 1: CMake (default, pybind11 auto-fetched)
```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j8
# Produces build/python/ftk2/_ftk2.*.so
ctest --test-dir build -R python
```

### Option 2: Use system/pip pybind11
```bash
pip install pybind11
cmake -S . -B build -DFTK_FETCH_PYBIND11=OFF -Dpybind11_DIR=$(python3 -m pybind11 --cmakedir)
cmake --build build -j8
```

### Option 3: pip (scikit-build)
```bash
pip install -e .  # uses pyproject.toml + CMake
python -c "import ftk2; print(ftk2.__version__)"
```

## Quickstart

```python
import ftk2
import numpy as np

# Regular mesh
mesh = ftk2.RegularMesh(dims=[64, 64, 64])

# Field data (NumPy, shape: (n_vertices,) or (n_vertices, 3) for vector)
scalar = np.random.randn(mesh.n_vertices)

# Feature tracking
tracker = ftk2.CriticalPointTracker(mesh)
tracker.set_field(scalar)
tracker.execute()
trajs = tracker.get_trajectories()
print(f"Found {len(trajs)} trajectories")
for traj in trajs:
    print(f"  Track {traj.id}: {len(traj.points)} points, type={traj.type}")
```

## API Reference

### Mesh

```python
ftk2.RegularMesh(dims: list[int])           # Regular simplicial mesh
ftk2.UnstructuredMesh.from_vtu(path: str)   # From VTU file
mesh.n_vertices: int
mesh.n_cells: int
mesh.spatial_dimension: int
mesh.bounds: tuple
```

### Predicates

```python
ftk2.CriticalPointPredicate(var_names=["U", "V", "W"])  # 2D/3D vector zeros
ftk2.ContourPredicate(var_name="scalar", threshold=0.0)  # Isocontour
```

### Engine

```python
engine = ftk2.SimplicialEngine(mesh, predicate)
engine.execute(data: dict[str, ndarray], var_names: list[str])
complex = engine.get_complex()
complex.vertices: list[Vertex]   # T simplices, always even count
complex.connectivity: list[Connectivity]
```

**Invariants (enforced):**
- No floating-point branching in predicates (ExactPV2 via int256_t).
- `len(complex.vertices)` is always even; odd-T is a bug and raises `RuntimeError`.

### High-Level API

```python
import ftk2.high_level as hl

# One-liner for regular grids
result = hl.track_critical_points(data, dims=[128,128,128], var_names=["u","v","w"])
result = hl.track_level_set(data, dims=[64,64,64], var_name="pressure", isovalue=0.5)

# Distributed (MPI)
# mpirun -np 4 python -m ftk2.distributed --dims 384,384,325 --input w7x.nc
```

### Distributed (MPI)

```python
from ftk2.distributed import PartitionSpec, DistributedEngine

spec = PartitionSpec(n_partitions=4, axis="X", ghost_width=1)
engine = DistributedEngine(mesh, predicate, spec, comm=MPI.COMM_WORLD)
engine.execute(data)
global_complex = engine.get_global_complex()
```

Weak-scale target validated: **48M W7-X spatial × 256 timesteps** (98 GB scalar, ~1.5 TB tets) → 2-slab streaming 0.768 GB per rank (Fits 40 GB A100). See `tests/test_distributed_48M.cpp`.

## Testing

```bash
ctest --test-dir build -R python -V
pytest python/tests/ -v
# Nightly distributed + odd-T gate
FTK_NIGHTLY=1 ctest --test-dir build -R test_distributed_48M -L nightly -V
mpirun -np 4 ctest --test-dir build -R test_distributed_48M_mpi2 -L nightly -V
```

## ParaView Ecosystem

Python bindings complement the ParaView filters (see `docs/PARAVIEW_INTEGRATION.md`):
- `vtkFTK2CriticalPointFilter` / `vtkFTK2LevelSetFilter` for interactive visualization.
- Python API for batch/scripted pipelines and Jupyter notebooks.

Validation: `python tools/validate_paraview.py --paraview-version 5.11` checks ParaView 5.11+ compatibility.

## Troubleshooting

- **pybind11 not found:** Enable fetch: `cmake -DFTK_FETCH_PYBIND11=ON` (default ON) or `pip install pybind11`.
- **ImportError:** Ensure `PYTHONPATH` includes `build/python` or install via `pip install -e .`.
- **MPI:** Build with `-DFTK_ENABLE_MPI=ON` and run via `mpirun -np N python script.py`.

See also: `docs/PYTHON_BINDINGS.md` (design), `paraview/` (VTK filters), `docs/PARAVIEW_INTEGRATION.md`.
