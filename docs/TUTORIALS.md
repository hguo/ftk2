# FTK2 Tutorials

> **Ecosystem status (formal-tests merge-main):** Python **ON by default** (pybind11 auto-fetched), ParaView **5.11+ validated** via `tools/validate_paraview.py --ci`, 48M W7-X weak-scale nightly + odd-T gate in CI.

These tutorials are the quickest way to hit production datasets from Python or ParaView.

---

## Quick start

```bash
git clone https://github.com/hguo/ftk2.git && cd ftk2
git checkout tutorials  # this branch

# Core (no extra deps): 28 tests incl. odd-T + 48M smoke
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build -j && ctest --test-dir build -E bench -V

# Ecosystem (examples + ParaView fallback + Python ON — zero manual pybind11 install)
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DFTK_ENABLE_EXAMPLES=ON -DFTK_ENABLE_PARAVIEW=ON -DFTK_ENABLE_PYTHON=ON
cmake --build build -j

# Python demos (no build required for pure-Python path)
pip install numpy pytest
python -m pytest python/tests -v                # ecosystem gate
python python/examples/codata_demo.py           # BatchMlerp + distributed streaming demo
jupyter notebook docs/tutorials/                # or: jupyter lab

# ParaView gate 5.11+ (source-only, no install needed)
python tools/validate_paraview.py --ci

# MPI nightly (W7-X 48M + odd-T distributed)
cmake -B build-mpi -DFTK_ENABLE_MPI=ON -DCMAKE_BUILD_TYPE=Release && cmake --build build-mpi -j
ctest --test-dir build-mpi -R test_distributed_streaming -V
FTK_NIGHTLY=1 ctest --test-dir build-mpi -R test_distributed_48M -L nightly -V
mpirun -np 2 ctest --test-dir build-mpi -R test_distributed_48M_mpi2 -L nightly -V
```

---

## Tutorials

### 01 — Plume CoDATA 126×126×512 11.64% demo
**Notebook:** `docs/tutorials/01_plume_codata.ipynb`
**C++:** `include/ftk2/numeric/velocity_interpolation.hpp` → `VelocityInterpolatorGPU<T,D>::batch_interpolate`
**ndarray:** `ndarray_cuda_mlerp.cuh` → `BatchMlerpBuffer<T,T>` + `batch_mlerp_device`
**Python:** `python/ftk2/batch_mlerp.py` → `BatchMlerp` + `plume_synthetic_field`

Plume (Miranda) 126×126×512 = 8128512 verts/timestep ×3×4 B = **97.54 MB** per vector field, **16384 blocks** (16×16×64, b=8). CoDATA baseline **11.64% peak @2 M particles ×1 K steps =1.20 TF on A30** (single-card true 40/160 FLOP, FMA, Morton auto, CUDA Graphs, constant memory).

The notebook builds a plume-like swirling jet, runs SoA `BatchMlerp` (layout `queries_soa[d*N+i]` matches `ndarray::batch_mlerp`), validates integer-grid recovery, double-buffered async, and a CoDATA-style RK1 mini-bench. Native C++ bench: `build/benchmarks/bench_codata --n 2000000 --steps 1000 --grid 126x126x512`.

See also `python/examples/codata_demo.py::demo_batch_mlerp` (same code as importable script).

---

### 02 — W7-X 48M distributed streaming
**Notebook:** `docs/tutorials/02_w7x_distributed.ipynb`
**C++:** `include/ftk2/distributed/distributed_streaming_engine.hpp` (P31 unified Distributed-Streaming-GPU plane)
**Python:** `python/ftk2/distributed_streaming.py` → `TimeShardSpec` + `PersistentDeviceBuffers` + `simulate_distributed_streaming`

W7-X 48 M spatial (384×384×325≈47.9 M native) ×256 = **98 GB scalar** (~1.5 TB tets). 2-slab per rank **0.768 GB** fits 40 GB A100; streaming keeps **O(2)** slabs regardless of Nt. Also covers ITER 5.4 M×200 and 512³×1000=1 TB (2.15 GB 2-slab) projections.

The notebook shows `TimeShardSpec` balanced sharding (`Nt/P + (r<rem?1:0)`, ghost=1), persistent device buffer sizing, a no-MPI `simulate_distributed_streaming` loop, `DistributedStreamingEngine` / `ExtrudedGpuStreamingHelper` for regular and deforming (ITER/W7-X via `DeformedTetGenerator::generate` + `append_slab`), and the `FeatureTracker` YAML auto-select (`MPI_Init`+P>1+Stream → `execute_distributed_streaming_with_predicate`). CI: `test_distributed_streaming` 5/5 single + 5/5 `mpirun -np 2`, `test_distributed_48M` weak-scale nightly.

---

### 03 — ParaView 5.11 FTK2 plugin
**Notebook:** `docs/tutorials/03_paraview_ftk.ipynb`
**C++:** `paraview/vtkFTK2CriticalPointFilter.{h,cxx}` + `vtkFTK2LevelSetFilter.{h,cxx}` → `paraview/CMakeLists.txt` gating + `paraview/FTK2Filters.xml` + `paraview/vtk.module`
**Python VTK:** `paraview/test_filters.cpp` smoke → `test_ftk2_vtk_filters`
**Tools:** `tools/validate_paraview.py --ci` + `docs/PARAVIEW_INTEGRATION.md`

Unified `CMakeLists.txt` gate: `if(ParaView_FOUND)` → `paraview_add_plugin(FTK2ParaViewPlugin)` else `if(VTK_FOUND)` → `add_library(ftk2_vtk_filters STATIC)` else skip (main never fails). Validated **ParaView 5.11 / VTK 9.2 primary**, 5.12/9.3 CI, 5.13+ expected (see `docs/PARAVIEW_INTEGRATION.md` Validation + version matrix).

The notebook runs the 5.11 source gate, inspects `FTK2Filters.xml` (ArrayListDomain 5.11+), checks the `ftk2_demo.pvsm` placeholder, shows `pvpython` `LoadPlugin(.../libFTK2ParaViewPlugin.so)` + GUI Filters→FTK2, and bridges VTK `vtkImageData` → `vtkPolyData` (`TrackID`/`Type`/`Time`) to `ftk2.track_critical_points` with the **even-T invariant** (odd-T is always a bug per `CLAUDE.md`).

---

## Python examples

| Script | What it does |
|---|---|
| `python/examples/codata_demo.py` | Imports new `BatchMlerp` + distributed streaming APIs, runs plume + W7-X demos, plus native `track_critical_points` when built. `python python/examples/codata_demo.py --dims 126 126 512 --n 500000 --steps 1000 --gpu` for full plume. |
| `python/examples/notebook_demo.ipynb` | Original YAML-driven + numpy-direct tracking demo (2D/3D synthetic, matplotlib viz). |

Installed via `python/CMakeLists.txt` → `CMAKE_INSTALL_PREFIX/python/examples` (and `python/ftk2/*.py` package). Disable ecosystem with `-DFTK_ENABLE_PYTHON=OFF`.

---

## Testing

```bash
# Pure-Python (always passes, no native build required — tests fallback mode too)
python -m pytest python/tests -v
# C++ (formal-tests gate + nightly)
ctest --test-dir build -E bench -V                       # 28 inc. odd-T + 48M smoke
python tools/validate_paraview.py --ci                   # 5.11+ source gate
FTK_NIGHTLY=1 ctest --test-dir build-mpi -L nightly -V   # 48M weak-scale + mpi2
```

---

## References

- CoDATA: paper 2612.18765, `docs/CODATA_MORTON_AUTO.md` (11.64%), `docs/PYTHON_API.md`
- Distributed-Streaming-GPU: `docs/DISTRIBUTED_STREAMING_DESIGN.md` (§5 Iprobe + §6 memory table), `docs/STREAMING_EXECUTION.md`, `docs/CUDA_STREAMING.md`, `docs/DISTRIBUTED_DESIGN.md`
- ParaView: `docs/PARAVIEW_INTEGRATION.md` (5.11 Validation), `paraview/` filters, `tools/validate_paraview.py`
- ExactPV2 invariants: `CLAUDE.md` (no floating-point logic, odd-T always bug), `docs/exactpv2.md`, `docs/FORMAL_TESTS.md`

*Branch `tutorials` tracks `origin/merge-main` (formal-tests + 48M nightly + Python ON + ParaView 5.11 validated).*
