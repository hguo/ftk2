# FTK2 Handover Summary — Next Agent

**Date:** Mon Dec 21 2026  
**Repos:** ftk2 (main), ndarray (ftk2-integration)  
**Status:** All builds green, all tests passing, both repos pushed to origin.

---

## 1. Current State

### ftk2 (main) — pushed to origin/main at `fc06f13`
- 8 commits ahead of where work began; all on `main`.
- `git status` clean (no untracked/modified working-tree files).
- 16/16 ctests pass on build1 (default OFF profile).

### ndarray (ftk2-integration) — pushed to origin/ftk2-integration at `d1ffa74`
- 1 commit ahead of `5be9db4`; working tree has untracked `Testing/` (ctest artifacts, safe to ignore).

---

## 2. What Was Done (this session)

### IO layer improvement (commit `fc06f13`) — "improve ndarray, the IO layer for ftk2"
- **New `include/ftk2/io/feature_writer.hpp` + `src/io/feature_writer.cpp`**: `FeatureWriter` class consolidating the two parallel output paths (`OutputWriter` + `FeatureTrackerImpl::write_results()`). Supports text, JSON, binary, VTP/VTU (via VTK), HDF5, NetCDF. Leverages ndarray write capabilities and existing `vtk.hpp` helpers. Supports incremental slab output (`write_slab`) for streaming execution.
- **Replaced HDF5 stub** in `output_writer.cpp` with a real HDF5 writer via `FeatureWriter`.
- **Added NetCDF output format** to `OutputWriter` dispatch.
- **Wired `feature_tracker.cpp`** `write_results()` to use `OutputWriter` (consolidates parallel paths; removes TODO inline text writer).
- **CMake**: new `src/io` subdirectory with optional HDF5/NetCDF detection (`FTK_HAVE_HDF5`, `FTK_HAVE_NETCDF`).
- **Updated `test_output_writer.cpp`** for implemented HDF5 writer (78/78 assertions pass).
- All 16/16 ctests pass on build1.

### Distributed M3 completion (commits `69850bb`, `e428bd8`)
- **Manifold stitching**: `simulate_multipartition` vertex-based stitching connects components straddling partition boundaries.
- **Real MPI label propagation**: `propagate_mpi()` with MPI_Sendrecv + Isend/Irecv + Allreduce convergence.

### Build plumbing against latest ndarray
- ndarray built from `ftk2-integration` into dev prefix with MPI+HDF5+NETCDF+PNETCDF+VTK+YAML.
- Isolated ftk2 builds (default OFF, FULL, MPI ON) — all green.

### Commits on ftk2 main (8 total, all pushed)
| Commit | Summary |
|--------|---------|
| `fc06f13` | IO layer: consolidated feature writer with HDF5/NetCDF output |
| `e428bd8` | Distributed: implement real MPI label propagation (M3) |
| `69850bb` | Distributed: manifold stitching across partition boundaries |
| `28aa992` | Remove hardcoded local paths, env-var prefix discovery |
| `3cdddbb` | Wire ftk2 to ndarray-ftk2-dev + multi-build isolation + .gitignore `build*/` |
| `42b7593` | ParaView smoke fix (3-comp vectors, BUILD_TESTING gate) |
| `057ddb3` | GPU unstructured least-squares gradient + verification test |
| `7a166a6` | Docs: mark streaming/distributed/ParaView/Python done |

### Commits on ndarray ftk2-integration (pushed)
| Commit | Summary |
|--------|---------|
| `d1ffa74` | VTK zero-copy write path (`SetVoidArray`) + lifecycle docs |
| `5be9db4` | Avoid MPI_Init/Finalize in VTK tests (macOS OFI fix) |
| `931cd16` | VTK GetVoidPointer zero-copy fast path + benchmark |

---

## 3. Build Instructions (path-agnostic)

```bash
# 1. Point at ndarray install (built from ftk2-integration, all deps ON)
export FTK2_PREFIX_PATH="/path/to/ndarray-install;/path/to/vtk;/path/to/yaml-cpp;/path/to/hdf5;/path/to/netcdf;/path/to/mpich"
export MPI_ROOT="/path/to/mpich"

# 2. Configure (default OFF profile — CI parity)
cmake -S . -B <build-dir> -DCMAKE_BUILD_TYPE=Release -Dndarray_DIR=/path/to/ndarray-install/lib/cmake/ndarray
cmake --build <build-dir> -j4
ctest --test-dir <build-dir> -j2   # 16/16 pass

# 3. Other profiles — separate build dir per configuration
#    FULL:       -DFTK_ENABLE_EXAMPLES=ON -DFTK_ENABLE_PARAVIEW=ON -DFTK_ENABLE_PYTHON=ON
#    MPI ON:     -DCMAKE_C_COMPILER=mpicc -DCMAKE_CXX_COMPILER=mpicxx -DFTK_ENABLE_MPI=ON
```

Each CMake configuration requires its own build directory.

---

## 4. Next Steps (M2–M5 roadmap)

### Immediate (not blocked)

1. **M4: Stable FFF / particles — not started.** No integrator, no velocity interpolation, no `FlowPredicate`, no `ParticleTracer`. `FeatureType` enum has a `// Particles` comment. `FeatureOptions.integrator="rk4"`, `num_steps`, `dt`, `seeding` are config-only placeholders. Recommended first files:
   - `include/ftk2/numeric/integrator.hpp` — RK1/RK4 stepper
   - `include/ftk2/numeric/velocity_interpolation.hpp` — simplicial velocity interpolation
   - `include/ftk2/particle/particle_tracer.hpp` — `ParticleTracer` class
   - `tests/test_particle_tracer.cpp` — first particle test
   Reuse: `Mesh::cofaces()`/`iterate_simplices()` for containing-simplex lookup, `compute_gradient_unstructured()` for gradient, `FeatureElement` for output.

2. **M2: Unstructured GPU Acceleration** — checkbox still unchecked in ROADMAP.md. CPU unstructured gradient done; GPU unstructured = TODO.

3. **M5: Lean verification — not started.** 54 sorries remaining across formal/ (31) and lean/ (23). Closest to completion: `formal/EvenT.lean` (1 sorry), `lean/QuantBounds.lean` (1 sorry), `formal/GP.lean` (2 sorries). `formal/Int256.lean` (9 sorries) is the foundational kernel that unblocks others. Build with `lake build` in `formal/` or `lean/`.

4. **Distributed true MPI execution testing** — MPI path compiles and is wired up but needs multi-rank testing (mpirun -np 2+).

### Completed
- **IO layer**: FeatureWriter with HDF5/NetCDF, consolidated output paths.
- **Distributed M3**: Manifold stitching + MPI label propagation implemented.
- **Unstructured gradient (M2)**: CPU L2 least-squares, exact for linear, tested (856/856).
- **Push ftk2 main** — done (`fc06f13` pushed).
- **Push ndarray ftk2-integration** — done (`d1ffa74` pushed).

### Roadmap milestones (docs/ROADMAP.md)
- M1 Core Simplicial Engine ✅ complete
- M2 GPU Acceleration (CUDA) ✅ complete (CPU gradient done; unstructured GPU = TODO)
- M3 Distributed-parallel CCL ✅ manifold stitching + MPI propagation implemented
- M4 Stable FFF / particles — not started
- M5 Lean verification — not started

---

## 5. Key Files

| File | Purpose |
|------|---------|
| `CMakeLists.txt` | Path-agnostic build; `FTK2_PREFIX_PATH`, `MPI_ROOT`, `-Dndarray_DIR=` |
| `include/ftk2/io/feature_writer.hpp` | FeatureWriter: text/JSON/binary/VTP/VTU/HDF5/NetCDF output |
| `src/io/feature_writer.cpp` | FeatureWriter implementation |
| `include/ftk2/high_level/output_writer.hpp` | OutputWriter dispatch (now includes NetCDF) |
| `src/high_level/output_writer.cpp` | OutputWriter implementation (HDF5 now real, not stub) |
| `src/high_level/feature_tracker.cpp` | Uses OutputWriter for write_results() |
| `include/ftk2/numeric/unstructured_gradient.hpp` | L2 least-squares unstructured gradient (CPU) |
| `include/ftk2/distributed/distributed_engine.hpp` | Distributed engine with MPI label propagation |
| `include/ftk2/distributed/mpi_union_find.hpp` | Union-find + real `propagate_mpi` with MPI communication |
| `tests/test_output_writer.cpp` | 78 assertions, all pass |
| `tests/test_distributed.cpp` | 92 assertions, scaffold validation |
| `tests/test_unstructured_gradient.cpp` | 303 lines, linear exactness + e2e CP test |
| `docs/ROADMAP.md` | Milestone status |
| `docs/DISTRIBUTED_DESIGN.md` | Distributed design + known limitations |

---

## 6. Constraints (from CLAUDE.md)

- **No floating-point logic in ExactPV** — integer/fixed-point only.
- **Odd-T count is always a bug** — never cover it up.
- **No ExactPV1 Sturm sequences.**
