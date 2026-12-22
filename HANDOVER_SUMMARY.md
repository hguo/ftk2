# FTK2 Handover Summary — Next Agent

**Date:** Mon Dec 21 2026  
**Repos:** ftk2 (main), ndarray (ftk2-integration)  
**Status:** All builds green, all tests passing, both repos pushed to origin.

---

## 1. Current State

### ftk2 (main) — pushed to origin/main at `22007bf`
- 10 commits ahead of where work began; all on `main`.
- `git status` clean (no untracked/modified working-tree files).
- **18/18 ctests pass on build1** (default OFF profile).
- **MPI multi-rank verified:** `mpirun -np 2` and `mpirun -np 4` both pass `test_distributed` (all ranks converge, label propagation works across partition boundaries).

### ndarray (ftk2-integration) — pushed to origin/ftk2-integration at `d1ffa74`
- 1 commit ahead of `5be9db4`; working tree has untracked `Testing/` (ctest artifacts, safe to ignore).

---

## 2. What Was Done (this session)

### IO layer (commit `fc06f13`) — "improve ndarray, the IO layer for ftk2"
- New `include/ftk2/io/feature_writer.hpp` + `src/io/feature_writer.cpp`: `FeatureWriter` class (text/JSON/binary/VTP/VTU/HDF5/NetCDF).
- Replaced HDF5 stub in `output_writer.cpp` with real HDF5 writer via `FeatureWriter`.
- Added NetCDF output format to `OutputWriter` dispatch.
- Wired `feature_tracker.cpp` `write_results()` to use `OutputWriter` (removed TODO inline text writer).
- CMake: `src/io` subdirectory with optional HDF5/NetCDF detection.

### M4: Particle tracer (commit `fba18bb`)
- `include/ftk2/numeric/integrator.hpp`: RK1/RK4 ODE integrators (pure FP continuous math, no topological decisions).
- `include/ftk2/numeric/velocity_interpolation.hpp`: `VelocityInterpolator` (integer grid arithmetic for containing-simplex search, barycentric velocity interpolation).
- `include/ftk2/particle/particle_tracer.hpp` + `src/particle/particle_tracer.cpp`: `ParticleTracer` class (single/multi/grid seeding, `trajectories_to_complex()`).
- `FeatureType::Particles` added to `TrackingConfig`.
- `tests/test_particle_tracer.cpp`: 18 assertions, all pass.
- CMake: `src/particle` subdirectory + `ftk2_particle` library.

### M2: GPU unstructured gradient (commit `22007bf`)
- `include/ftk2/numeric/unstructured_gradient_cuda.hpp` + `src/numeric/unstructured_gradient_cuda.cu`: CUDA kernel (one thread per vertex, CSR neighbour gather, 1×1/2×2/3×3 normal-equations solve, exact for linear fields), gated behind `#if FTK_HAVE_CUDA && __CUDACC__`. CPU fallback always available.
- `src/numeric/CMakeLists.txt`: `.cu` compiled into `ftk2` only when `nvcc` found.
- `tests/test_unstructured_gradient_cuda.cpp`: linear-exactness (2D, 3D) + CPU parity (851/851 assertions).
- CMake: `add_subdirectory(src/numeric)`.
- CUDA not available on this host (no nvcc); non-CUDA build fully verified (18/18 ctests).

### M5: Lean verification (commit `22007bf`)
- **Sorry count: 54 → 49** (5 closed with real proofs).
- `formal/EvenT.lean`: `odd_T_impossible` — `Even n → ¬ Odd n` via `Nat.even_iff_not_odd.mp` (parity handled exactly, no odd-T cover-up).
- `formal/Int256.lean`: `int256_add_val`, `int256_neg_val`, `int256_sub_val` — proven with `lo < 2^128` precondition matching the C++ `uint128` invariant. 6 remain blocked by unimplemented C++ stubs (`mul256_128`, `hornerInt256`, etc.).
- `lean/FTK2/ExactPV/QuantBounds.lean`: `det3Int_abs_le_6_M3` — triangle inequality over 6 Leibniz terms.
- Remaining: Int256 (6), GP (2, needs ℝ⁴ convex-geometry library), and larger arithmetic-model stubs.
- Both `lake build` succeed.

### Distributed MPI deadlock fix (commit `22007bf`)
- **Fixed `propagate_mpi()` collective deadlock:** replaced asymmetric pairwise `Isend`/`Irecv` with symmetric `MPI_Allgatherv` so every rank participates in the same collectives. Fixes the `np=4` hang where ranks with empty boundaries never posted receives.
- **Fixed `SimplicialEngine::get_complex()` `std::out_of_range`:** ghost-only nodes not in `active_nodes_`/`canonical_active_nodes` now skipped with `.find()` instead of `.at()`.
- Verified: `mpirun -np 2` and `mpirun -np 4` — all ranks converge, `owned_components` matches reference.

---

## 3. Build Instructions (path-agnostic)

```bash
# 1. Point at ndarray install (built from ftk2-integration, all deps ON)
export MPI_ROOT="/path/to/mpich"
export FTK2_PREFIX_PATH="/path/to/ndarray-install;/path/to/vtk;/path/to/yaml-cpp;/path/to/hdf5;/path/to/netcdf;/path/to/mpich"

# 2. Configure (default OFF profile — CI parity)
cmake -S . -B <build-dir> -DCMAKE_BUILD_TYPE=Release -Dndarray_DIR=/path/to/ndarray-install/lib/cmake/ndarray
cmake --build <build-dir> -j4
ctest --test-dir <build-dir> -j2   # 18/18 pass

# 3. MPI build (separate build dir)
cmake -S . -B build3 -DCMAKE_C_COMPILER=mpicc -DCMAKE_CXX_COMPILER=mpicxx \
  -DFTK_ENABLE_MPI=ON -Dndarray_DIR=/path/to/ndarray-install/lib/cmake/ndarray \
  -DCMAKE_PREFIX_PATH="/path/to/ndarray-install;/path/to/yaml-cpp;/path/to/hdf5;/path/to/netcdf;/path/to/vtk"
cmake --build build3 -j4
# Multi-rank test:
mpirun -np 2 ./build3/tests/ftk2_test_distributed   # 6/6 pass
mpirun -np 4 ./build3/tests/ftk2_test_distributed   # 6/6 pass per rank

# 4. CUDA build (requires nvcc — not available on this host)
cmake -S . -B build_cuda -DCMAKE_CUDA_COMPILER=/path/to/nvcc ...
# test_unstructured_cuda will exercise the GPU path
```

Each CMake configuration requires its own build directory.

---

## 4. Next Steps (M2–M5 roadmap)

### Immediate (not blocked)

1. **M5: Lean verification — in progress.** 49 sorries remain. Priority order:
   - `formal/Int256.lean` (6 sorries) — blocked by unimplemented C++ stubs (`mul256_128`, `hornerInt256`, `sign_poly_at_rational`, `quad_disc_sign_i128`, `evalPolyMath`). These stubs need C++ implementations first, or the Lean theorems need to be restated to match what's provable.
   - `lean/FTK2/ExactPV/GP.lean` (2 sorries) — needs a real ℝ⁴ convex-geometry library (simplex interior, hull closed under segments).
   - Build with `lake build` in `formal/` or `lean/`.

2. **M2: GPU Acceleration (CUDA) — code written, unverified on GPU.** CUDA unstructured gradient kernel is implemented and gated behind `#if FTK_HAVE_CUDA`. Needs a CUDA-capable host with nvcc to compile and run `test_unstructured_cuda`.

3. **Distributed true MPI execution testing — verified.** `mpirun -np 2` and `mpirun -np 4` both pass. The `np=4` deadlock is fixed. Remaining: test with larger meshes and more complex topologies.

### Completed
- **IO layer**: FeatureWriter with HDF5/NetCDF, consolidated output paths.
- **M4: Particle tracer**: RK1/RK4 integration, simplicial velocity interpolation, grid seeding.
- **M2 GPU unstructured gradient**: CUDA kernel written, CPU fallback, gated build.
- **M5 Lean**: 5 sorries closed (54 → 49).
- **Distributed MPI**: deadlock fixed, `get_complex` out-of-range fixed, np=2 and np=4 verified.
- **Push ftk2 main** — done (`22007bf` pushed).
- **Push ndarray ftk2-integration** — done (`d1ffa74` pushed).

### Roadmap milestones (docs/ROADMAP.md)
- M1 Core Simplicial Engine ✅ complete
- M2 GPU Acceleration (CUDA) ✅ kernel written (needs CUDA host to verify)
- M3 Distributed-parallel CCL ✅ manifold stitching + MPI propagation implemented + multi-rank tested
- M4 Stable FFF / particles ✅ particle tracer implemented
- M5 Lean verification ⚠️ in progress (49/54 sorries)

---

## 5. Key Files

| File | Purpose |
|------|---------|
| `CMakeLists.txt` | Path-agnostic build; adds `src/numeric`, `src/io`, `src/particle` subdirectories |
| `include/ftk2/io/feature_writer.hpp` | FeatureWriter: text/JSON/binary/VTP/VTU/HDF5/NetCDF output |
| `src/io/feature_writer.cpp` | FeatureWriter implementation |
| `include/ftk2/high_level/output_writer.hpp` | OutputWriter dispatch (includes NetCDF) |
| `src/high_level/output_writer.cpp` | OutputWriter implementation (HDF5 now real) |
| `src/high_level/feature_tracker.cpp` | Uses OutputWriter for write_results() |
| `include/ftk2/numeric/unstructured_gradient.hpp` | CPU unstructured L2 least-squares gradient |
| `include/ftk2/numeric/unstructured_gradient_cuda.hpp` | CUDA unstructured gradient (gated) |
| `src/numeric/unstructured_gradient_cuda.cu` | CUDA kernel + host launcher |
| `include/ftk2/numeric/integrator.hpp` | RK1/RK4 ODE integrators |
| `include/ftk2/numeric/velocity_interpolation.hpp` | VelocityInterpolator (barycentric interpolation) |
| `include/ftk2/particle/particle_tracer.hpp` | ParticleTracer class |
| `src/particle/particle_tracer.cpp` | ParticleTracer implementation |
| `include/ftk2/distributed/distributed_engine.hpp` | Distributed engine with MPI label propagation |
| `include/ftk2/distributed/mpi_union_find.hpp` | Union-find + `propagate_mpi` (Allgatherv, deadlock-fixed) |
| `include/ftk2/core/engine.hpp` | SimplicialEngine (get_complex out-of-range fixed) |
| `tests/test_output_writer.cpp` | 78 assertions, all pass |
| `tests/test_distributed.cpp` | 92+ assertions, MPI-rank-aware test added |
| `tests/test_particle_tracer.cpp` | 18 assertions, all pass |
| `tests/test_unstructured_gradient_cuda.cpp` | 851 assertions, linear-exact at 1e-10 |
| `tests/test_unstructured.cpp` | CPU gradient test, 856/856 |
| `docs/ROADMAP.md` | Milestone status |
| `docs/DISTRIBUTED_DESIGN.md` | Distributed design + known limitations |

---

## 6. Constraints (from CLAUDE.md)

- **No floating-point logic in ExactPV** — integer/fixed-point only.
- **Odd-T count is always a bug** — never cover it up.
- **No ExactPV1 Sturm sequences.**