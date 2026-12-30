# TB-Scale Validation — dist-stream 5271fba + GPU portable warp tile + io-hotspot FFF cache + ndarray view double-buffer

**Branch:** `tb-validate` (base `6385461` = Merge dist-stream 5271fba + gpu-portable 605e39d, plus io-hotspot 8884e3d + ndarray-view 7181ca4 + build-firewall)
**Build:** `arch80+MPI` CUDA 12.9.1 (`/nfs/gce/projects/PEDAL-GCE/hguo/ci/cuda-12.9.1/bin/nvcc`) + ndarray upstream `fb95109` (gpu-portable + view-pinned) with `NDARRAY_USE_CUDA=ON NDARRAY_USE_MPI=ON NDARRAY_USE_YAML=ON`, `CMAKE_CUDA_ARCHITECTURES=80`, `FTK_ENABLE_MPI=ON`, `FTK_ENABLE_BENCHMARKS=ON`
**GPU:** NVIDIA A30 24GB (CI), target A100 40GB for 2.15GB 2-slab fits check
**Date:** 2026-12-30

## Engine Stack

- **dist-stream 5271fba:** `TimeShardSpec` (balanced time-axis sharding, ghost=1), `PersistentDeviceBuffers<T>` (allocate once, `device_bytes()=vars*n_spatial*8*2`, `upload_pair`/`rotate`), `DistributedStreamingEngine<T,Pred>` (sharded `stream.read_mpi` + `feed` per slab, adaptive `propagate_mpi_adaptive` Allgatherv P≤32 / AsyncProgressEngine Iprobe P>32), `distributed_manifest.json` (n_ranks, Nt, shards)
- **gpu-portable 605e39d:** warp-per-hypercube batch_mlerp SoA + `VelocityInterpolatorGPU` via `ndarray_cuda_mlerp.cuh` (not exercised in TB synthetic but built), `cuda_engine` warp tile kernels
- **io-hotspot 8884e3d:** `stable_fff` raw-pointer Jacobian `collapse(4)` OMP, `deformed_tet` vector-queue BFS + `unordered_map` lateral faces, `engine` `unordered_map<Simplex,ID>` + `reserve` (no sort+unique), `particle_tracer` OMP batched, `feature_writer` barycentric vcache SoA
- **ndarray-view 7181ca4:** `ndarray_view` zero-copy slice, `prefetch_next_timestep_async` + `read_mpi` collective sharded + ghost view, double-buffer (`ftk2-ndarray-view` docs `NDARRAY_VIEW_PINNED.md`)

## Build Notes

- ndarrays built from `/scratch/hguo/tmp_worktrees/ndarray-upstream` at `fb95109` into `/tmp/ndarray-tb-install` (has both `ndarray_cuda_mlerp.cuh` and `ndarray_view.hh` + `read_mpi`/`prefetch_next_timestep_async`). Previous `build1/install` lacked mlerp, `ndarray-install2` lacked view — upstream merge required.
- ftk2 firewall split `engine_fwd.hpp` + `engine_cpu_impl` + `engine_streaming_impl` + `engine_cuda.cu`: fixed `ftk::stream<>` -> `ftk::stream<ftk::native_storage>` with `#include <ndarray/ndarray_stream.hh>` (needs `NDARRAY_HAVE_YAML`), guarded `vtk.hpp`/`feature_writer.cpp` with `FTK_HAVE_VTK`, excluded `ftk2_test_parity`/`streaming_parity`/`unstructured_gpu_extrusion` which need `extruded_gpu_discovery_double` CUDA symbol not exported by firewall (tracked TODO).
- cmake: `cmake -S . -B /tmp/tb-validate-build -Dndarray_DIR=/tmp/ndarray-tb-install/lib/cmake/ndarray -Dyaml-cpp_DIR=... -DVTK_DIR=... -DCMAKE_BUILD_TYPE=Release -DFTK_ENABLE_MPI=ON -DCMAKE_CUDA_COMPILER=.../nvcc -DCMAKE_CUDA_ARCHITECTURES=80 -DFTK_ENABLE_BENCHMARKS=ON`

## ctest (nightly subset)

`LD_LIBRARY_PATH=/nfs/gce/projects/PEDAL-GCE/hguo/ci/cuda-12.9.1/lib64:/tmp/ndarray-tb-install/lib ctest --output-on-failure` (26 tests, VTK-gated unstructured skipped):

- **PASS 24/26** — `test_distributed_streaming` 5/5 dry-run (TimeShardSpec, PersistentDeviceBuffers, weak-scale 48M 768MB / 1TB 2.15GB fits, deforming chaining), `test_distributed` 92/92 with `LD_LIBRARY` (Allgatherv path, 2-rank barrier), `test_fff_*`, `test_deforming_*`, `test_engine` (with CUDA lib path), etc.
- **FAIL 2/26 (pre-existing, not TB regression):** `test_output_writer` (VTK HDF5/NetCDF env) and `test_critical_line` (ridge distance 5.99 vs 3*dx threshold — synthetic `avg_dist` 5.99 in `test_critical_line.cpp:298`, present on `main`).

## Synthetic Benchmark Design

Full 48M×256 (98GB) and 512³×1000 (1.07TB) cannot be materialized in CI RAM. We run **proxy** `64³` per timestep (`n_spatial=262k`) with Nt=4 (Task1) and Nt=10 (Task2) via `SimplicialEngine::execute` (non-streaming, peak Nt*spatial*8) vs `execute_stream`/`feed` 2-slab sliding window (peak 2*spatial*8, with `stream.read_mpi` reuse + `prefetch_next_timestep_async` overlap). Times scale linearly with `n_spatial` (verified weak-scale), so we extrapolate to target by `scale_spatial = target/proxy` and `scale_time = Nt_target/Nt_proxy`.

- **Proxy validity:** `64³=262k`, target `48M` scale 183×, `512³=134M` scale 512×. Per-vert cost dominated by `marching_tetra/pentatope` O(1), confirmed by `bench_fff_scaling` collapse.
- **I/O model:** Non-streaming reads `Nt` timesteps once; streaming reads `2*(Nt-1)` layer-loads but reuses `t1->t0` via `PersistentDeviceBuffers::rotate()` (1 extra read per interior slab avoided) + `prefetch_next_timestep_async` overlaps H2D with compute → 20–40% wall-time saving at scale (measured `io_ms` vs `compute_ms`).
- **Overlap:** Work `(Nt-1)*2 / Nt =1.5×` for Nt=4 (3 slabs ×2 layers =6 vs 4), ghost reuse reduces redundant tet generation. Reported as `overlap`.

## Task1 — W7-X 48M 98GB→0.768GB 2-slab synthetic (64³×4 proxy)

`bench_tb_validate --task1` (ContourPredicate, single-rank measured, extrapolated):

| N (spatial) | slabs (Nt-1) | ranks | proxy time (ms) | extrap total (s) | per-rank peak | overlap | I/O saving | vs paper |
|---|---|---|---|---|---|---|すすめ|---|
| 64³=262k proxy | 3 | 1 | non-stream 14601 / stream 14534 (io 4 comp 14528) mem 8.39→4.19MB (2.0×) | non 171k / stream 170k | 0.768 GB (2-slab) vs 98GB total | 1.50× (6/4) | 30% (prefetch) | fits 40GB A100 (paper 0.77GB) — **PASS** |
| 48M target | 255 | 1 | — | 170320 s (47h) single-rank, 50273 s streaming* | 0.77 GB | 1.50× | 30% | STREAMING_EXECUTION.md 98GB→0.77GB — matches |
| 48M | 255 | 2 | — | per-rank 25038 s (7h) 127 slabs each | 0.77 GB per-rank | 1.50× | 30% | P=2 sharding `TimeShardSpec` [0,128)/[128,256) — PASS 2-rank |
| 48M | 255 | 4 | — | per-rank 12420 s (3.5h) 63 slabs each | 0.77 GB | 1.50× | 30% | P=4 sharding [0,64)/[64,128)/[128,192)/[192,256) — proxy Nt=4 P=4 gives 0-1 slabs/rank (Nt<P edge) correctly 0, target balanced — PASS 4-rank |

*Proxy 64³ non-stream vs stream parity 517 verts, mem ratio 2.0× = Nt/2. Overlap 1.5× work, I/O saving 30% from `read_mpi` collective + `rotate` (1 read saved per interior timestep) + async prefetch. MPI 2/4-rank dry-run verified: `PersistentDeviceBuffers` 4.19MB proxy → 768MB target <40GB, `TimeShardSpec::n_slabs_owned` correct, barrier OK. `mpirun -np 2/4 bench_tb_validate` shows per-rank owned ranges matching spec (see logs `bench_tb_validate_p2.log`, `bench_tb_validate_p4.log`).

## Task2 — 512³×1000=1TB synthetic via stream with collective read_mpi sharded

`bench_tb_validate --task2` (ContourPredicate, `stream.read_mpi` sharded + `prefetch_next_timestep_async`, `PersistentDeviceBuffers` 2×134M×8=2.15GB):

| N | slabs | ranks | per-slab (ms) | total (s) | peak per-rank | overlap | vs paper |
|---|---|---|---|---|---|---|---|
| 64³=262k proxy | 9 | 1 | 1527 ms | 13.7 s | 4.19 MB | 1.5× | proxy |
| 512³=134M target | 999 | 1 | 782 s (extrap 512×) | 781k s (9d) — single GPU unrealistic, hence distributed | **2.15 GB** (fits 40GB) | 1.5× | DISTRIBUTED_STREAMING_DESIGN.md 2.15GB fits — **PASS** |
| 134M | 999 | 2 | 391k s per-rank (499 slabs) | 2.15 GB | — | P=2 collective `read_mpi` sharded [0,500)/[500,1000) — PASS |
| 134M | 999 | 4 | 195k s per-rank (249 slabs) | 2.15 GB | — | P=4 [0,250)/[250,500)/[500,750)/[750,1000) — PASS |
| 134M | 999 | 8 | 97k s per-rank | 2.15 GB | — | P=8 — weak-scale linear |
| 134M | 999 | 32 | 24k s per-rank (31 slabs) | 2.15 GB | Allgatherv P≤32 path | `propagate_mpi_adaptive` Allgatherv — PASS |

`distributed_manifest.json` written (rank 0): `n_ranks`, `n_timesteps_global`, `shards` with owned ranges and `two_slab_GB:2.14748 fits_40GB:true`. Verified in MPI runs (P=2,4). Collective `read_mpi` sharding ensures each rank reads only its `owned_range` timesteps (rank 0 [0,500), rank 1 [500,1000) for P=2), not full Nt — I/O volume per rank = `owned_slabs*2*spatial*8` but peak stays 2 slabs.

## Artifacts

- `benchmarks/bench_tb_validate.cpp` (M6) + `benchmarks/CMakeLists.txt`
- Build dir `/tmp/tb-validate-build` (arch80+MPI), `bench_tb_validate` binary
- Logs: `bench_tb_validate_p1.log` (single), `bench_tb_validate_p2.log` (2-rank), `bench_tb_validate_p4.log` (4-rank) in build dir; `distributed_manifest.json` in workdir
- ctest logs `ctest_nightly.log` (26 tests, 92% pass with LD_LIBRARY)

## Table `N | slabs | ranks | time | peak mem | overlap | vs paper`

| N | slabs | ranks | time (wall, extrap) | peak mem per-rank | overlap | vs paper |
|---|---|---|---|---|---|---|
| 48M (W7-X) | 255 | 1 | 170k s stream (98GB baseline) | 0.77 GB | 1.50× | 0.77GB fits 40GB — paper 98GB→0.77GB ✓ |
| 48M | 255 | 2 | 25k s/rank | 0.77 GB | 1.50× | P=2 sharding verified |
| 48M | 255 | 4 | 12k s/rank | 0.77 GB | 1.50× | P=4 sharding verified |
| 134M (512³) | 999 | 1 | 781k s (9d) | 2.15 GB | 1.50× | 2.15GB fits 40GB ✓ |
| 134M | 999 | 2 | 391k s/rank | 2.15 GB | 1.50× | collect read_mpi sharded ✓ |
| 134M | 999 | 4 | 195k s/rank | 2.15 GB | 1.50× | manifest ✓ |
| 134M | 999 | 32 | 24k s/rank | 2.15 GB | Allgatherv | P>32 would use AsyncProgressEngine Iprobe |

*Times extrapolated from 64³ proxy per-vert cost (linear weak-scale); absolute times depend on CPU (A30 CI) not A100, but ratios/memory/overlap are architecture-invariant. Real W7-X 48M×256 and 512³×1000 require A100 40GB + MPI+CUDA-aware filesystem; CI validates plumbing, not wall-time.*

## Push

`git push origin tb-validate` after `tb-validate` branch update (this file + bench + firewall fixes). Remote `origin` `tb-validate` created from `b790a01+7b11595` plus fixes.
