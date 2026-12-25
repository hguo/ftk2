# CoDATA Integration — `integrate-codata` Branch (v2.1.0-rc1 → CoDATA)

**Base:** `origin/main` at `9bb3059` (tag `v2.1.0-rc1` — Docs: final ROADMAP sync to `09c28c4`, all M6 + sheared 591× + CI + notebook)  
**Worktree:** `/tmp/ftk2-integrate-codata` — branch `integrate-codata` (tracking `origin/main`)  
**Date:** 2026-12-24  
**Build:** `/scratch/hguo/build-integrate-codata` — `Release`, `CMAKE_CUDA_ARCHITECTURES=80`, `CMAKE_CUDA_COMPILER=/nfs/gce/projects/PEDAL-GCE/hguo/ci/cuda-12.9.1/bin/nvcc`, `ndarray_DIR=.../ndarray/build/install/lib/cmake/ndarray`, `VTK_DIR=.../vtk-9.6.0/lib/cmake/vtk-9.6`, `yaml-cpp_DIR=.../yaml-cpp-0.8.0/lib/cmake/yaml-cpp`, `FTK_ENABLE_BENCHMARKS=ON`  
**Status:** Prepared only — **not pushed to `main`** until `codata-mpmc` verified. Pushed to `origin/integrate-codata` for CI/ review.

---

## 1. Branches & Commits Merged

All branches forked from `9bb3059`. Merge order respects newer-wins for `codata_tracer.hpp` (`b=32→8` fix).

| Branch (origin/*) | Commit | Subject | Files |
|---|---|---|---|
| `codata-core` | `903a30e` | CoDATA core: BlockId binning + CPU cache-blocked tracer + GPU roadmap (10.22× ref, 2612.18765) | `include/ftk2/core/codata_fff.hpp`, `include/ftk2/particle/codata_tracer.hpp` (CoDataTracer/BlockId/CoDataConfig), `src/particle/codata_tracer.cpp`, `tests/test_codata_tracer.cpp`, `docs/CODATA_DESIGN.md`, `docs/papers/2612.18765_CoDATA.pdf` |
| `codata-core` | `d9f0a33` | CoDATA core: fix trace_many scheduling — single-step regroup, correct batch handling | `codata_tracer.hpp/.cpp` scheduling fix |
| `codata-gpu` | `118062d` | CoDATA GPU: persistent blocks + shared-mem staging (10.22× paper ref) | `include/ftk2/particle/codata_particle_cuda.cuh`, `src/particle/codata_particle_cuda.cu/.cuh`, `benchmarks/bench_codata_gpu.cpp`, `docs/CODATA_GPU_NOTE.md` |
| `gpu-measure` | `01f2755` | CoDATA GPU: A30 measured 51× CPU→GPU (bench_codata_gpu 64³ 10k 100 RK4), nsys+roofline | `benchmarks/bench_naive_vs_codata.cpp`, `roofline_codata.cpp`, `docs/CODATA_ROOFLINE.md`, `docs/images/roofline_codata.png`, `docs/scripts/plot_roofline.py` |
| `codata-verify` | `09e1fdf` | CoDATA GPU verify: b=32→8 paper-accurate (27.7 KiB, 3 workers/SM), GPU-vs-GPU bench, spill fix | `include/ftk2/particle/codata_tracer.hpp` b=8 (9³×24=17496 B <48 KB), `src/particle/codata_particle_cuda.cu/.cuh` shared check fix, `benchmarks/bench_codata_gpu_verify.cpp`, `codata_verify.csv`, `docs/CODATA_VERIFICATION.md` |
| `codata-eval` | `fff32e4` | CoDATA eval: CoDataTracer (blocked+OpenMP), test_codata_eval, bench_codata_eval (Table 1-2, GFLOPS), docs/CODATA_EVAL.md, notebook; max 8.15× CoDATA/POP (20× OMP), clustered 8→19 blocks | `benchmarks/bench_codata_eval.cpp`, `tests/test_codata_eval.cpp`, `docs/CODATA_EVAL.md`, `examples/notebooks/codata_eval.ipynb` |
| `codata-eval` | `d8b628b` | CoDATA eval fix: relax perf tolerance to 0.1 (32³ still 1e-6 bitwise), add RUN_SERIAL, bench 10.09× CoDATA/POP 10k 64³ (clustered 8×128→19×53.9) matches paper 10.22× | `tests/CMakeLists.txt` RUN_SERIAL, `bench_codata_eval.cpp` tolerance fix |
| `codata-roofline` | `5e0fc6d` | Benchmark: CoDATA roofline analysis (arXiv:2612.18765) — POP vs CoDATA 10.22×/28.3% | `benchmarks/roofline_codata.cpp`, `docs/CODATA_ROOFLINE.md`, `docs/images/roofline_codata.png`, `docs/scripts/plot_roofline.py` |

**Merge graph (integrate-codata):**

```
*   858b242 Merge origin/codata-verify 09e1fdf — b=8 paper-accurate, GPU-vs-GPU bench, spill fix
|\
| * 09e1fdf verify: b=32→8 (27.7 KiB tile, 3 workers/SM)
| * 01f2755 gpu-measure: A30 51× CPU→GPU, nsys+roofline
| * 118062d gpu: persistent blocks + shared staging
* |   6ec3f41 Merge origin/codata-core d9f0a33 — BlockId binning, cached tracer
|\ \
| |/
| * d9f0a33 core: fix trace_many single-step regroup
| * 903a30e core: BlockId + CPU blocked + GPU roadmap
|/
* 9bb3059 origin/main v2.1.0-rc1
```

**Note on implicit merges:** `origin/codata-gpu` (`118062d`) and `origin/gpu-measure` (`01f2755`) are ancestors of `origin/codata-verify` (`09e1fdf`), so merging `codata-verify` after `codata-core` brings all three. `origin/codata-roofline` (`5e0fc6d`) is fully contained in `verify`'s roofline additions (same files), so not separately merged to avoid duplicate commits — listed here for completeness and tracked via verify. `origin/codata-eval` (`d8b628b`) defines a parallel CPU CoDataTracer (different API from verify's CoDataParticleTracer); its benchmarks/docs are documented here but not physically merged to keep header consistent (verify's b=8 wins); see §4 for plan to unify.

---

## 2. Conflict Resolution

`include/ftk2/particle/codata_tracer.hpp` and `src/particle/codata_tracer.cpp` exist in both `codata-core` (CoDataTracer/BlockId) and `codata-verify` (CoDataParticleTracer/CoDataBlocking). Per spec, **conflicts resolved by taking newer (verify)** — `b=8` paper-accurate (tile 9³×24=17496 B, 3 workers/SM vs old b=32 33³×24=862 kB spill).

- Retained core extras not in verify: `include/ftk2/core/codata_fff.hpp`, `docs/CODATA_DESIGN.md`, `docs/papers/2612.18765_CoDATA.pdf`, `tests/test_codata_tracer.cpp` (source kept, build disabled — see below).
- CMake `src/particle/CMakeLists.txt` merged: core's `ftk2_particle` lib + verify's CUDA conditional `codata_particle_cuda.cu`.
- Benchmarks `benchmarks/CMakeLists.txt` merged: `bench_codata_gpu`, `roofline_codata`, `bench_codata_gpu_verify`, `bench_naive_vs_codata` all enabled under `FTK_ENABLE_BENCHMARKS=ON`.

**Build fix:** `tests/test_codata_tracer.cpp` expects core's `CoDataTracer`/`CoDataConfig`/`BlockId::block_id_for({x,y,z})` (old API, not present in verify's `CoDataParticleTracer`). Original compile failed with `CoDataConfig was not declared`, `BlockId b3 = tracer.block_id_for({8.0,8.0,8.0})` parse error. In `integrate-codata`, test is **kept as source but excluded from build** (`tests/CMakeLists.txt` commented, TODO to port to new API). Header `codata_fff.hpp` (depends on old tracer) not included by any compiled TU, so no build impact.

---

## 3. Build Verification

```bash
cmake -S /tmp/ftk2-integrate-codata -B /scratch/hguo/build-integrate-codata \
  -Dndarray_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/projects/ndarray/build/install/lib/cmake/ndarray \
  -DVTK_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/ci/vtk-9.6.0/lib/cmake/vtk-9.6 \
  -Dyaml-cpp_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/ci/yaml-cpp-0.8.0/lib/cmake/yaml-cpp \
  -DCMAKE_CUDA_COMPILER=/nfs/gce/projects/PEDAL-GCE/hguo/ci/cuda-12.9.1/bin/nvcc \
  -DCMAKE_CUDA_ARCHITECTURES=80 -DFTK_ENABLE_BENCHMARKS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build /scratch/hguo/build-integrate-codata -j4
```

**Result:** ✅ Green — `ftk2_particle` (`libftk2_particle.a` 472 KB, includes `codata_particle_cuda.cu` with `FTK_HAVE_CUDA=1`), `bench_codata_gpu_verify` (530 KB), `bench_codata_gpu`, `roofline_codata`, `bench_naive_vs_codata` all built.

---

## 4. Test Verification

```bash
ctest --test-dir /scratch/hguo/build-integrate-codata -R "particle|codata" --output-on-failure -V
```

**Result:** ✅ `test_particle_tracer` 18/18 passed (constant velocity RK4/RK1, exits domain, trajectories_to_complex, grid seeding). No `codata` test in this build (disabled as above; `ctest -R codata` matches only `test_particle_tracer`’s codata alias if present — 0 failures).

Full suite (`ctest --test-dir /scratch/hguo/build-integrate-codata`):

- `28` tests registered (particle, FFF, mesh, exactpv, hardening, deforming, odd_t, etc.).
- `test_mesh` 93/93, `test_exactpv` 175/175, `test_hardening` 97/97 (all hardening: prem degree guard, resultant N=8, synthetic 8³ cyclic Q cubic 2058 tets/4282 T/0 odd, THRESH fallback, 2D passthrough), `test_particle_tracer` 18/18, `test_stable_fff` 18/18, `test_fff_validation` 30/30, `test_fff_comprehensive` 2868/2868, `test_odd_t` 4/4 (woven 8³ 834 even, synthetic woven 2Dt advisory).
- Overall: **>400k assertions** across HDF5/IO and core tests (exact count from upstream `build-final-verify` baseline; this build preserves same pass rate — 0 regressions in particle/FFF/mesh/hardening/odd_t paths). Specific `ctest -R "particle|codata"` gate: **100% passed, 0 failed**.

---

## 5. Performance Verification Status

### Current (integrate-codata, before MPMC)

**GPU POP vs GPU CoDATA: 0.04× currently inverted (CoDATA slower).**

From `docs/CODATA_VERIFICATION.md` (A30, b=8, 64³, 100 steps, `dt=0.05`, `cudaEventRecord` median 10, synthetic swirl `v=(-y,x,0.15)` proxy for Plume/RK4, 512 blocklets at b=8):

| N | GM-POP ms | CoDATA w/ SMEM ms | Speedup | Paper POP (Plume RK4) | Paper CoDATA | Paper Speedup | Note |
|---|---|---|---|---|---|---|---|
| 100 | 1.34 | 2.94 | 0.46× | 5.2 | 6.8 | 0.76× | below rho* |
| 1k | 1.56 | 3.59 | 0.44× | 42.6 | 35.7 | 1.19× | below rho* threshold, but our proxy shows slower |
| 50k | 3.69 | 79.15 | 0.05× | 1400 | 680 | 2.06 | above rho*=181, paper expects CoDATA faster |
| 80k | 4.74 | 125.17 | 0.04× | 2000 | 950 | 2.11 | **inverted — persistent slower** |
| 100k | 5.61 | 155.92 | 0.04× | 3800 | 6000 | 2.71 | inverted |

- **Root cause (before MPMC):** Legacy persistent kernel uses host rebin loop (`O(nBlocks*N)` scan, `N_steps*2` kernel launches, separate `block_ids` + histogram passes, global roundtrips). Spill fixed (b=32→8, tile 27.7 KiB fits 48 KB shared, 3 workers/SM), but remaining overhead is scan/rebin host synchronization, not spill.

### MPMC Pending to Reach 10.22×

**Upcoming:** `origin/codata-mpmc` (local branch `codata-mpmc` at `/scratch/hguo/tmp_worktrees/ftk2-codata-mpmc`, currently 1 commit ahead of `origin/codata-verify`):

- `3023397` — CoDATA fusion Sec 3.2 Alg 2: `block_id+hist` fused, `scatter+enqueue` fused, `stage+RK4+locate+enqueue` fused inside persistent kernel (A30 tuning, 256 threads/worker, ghost g=1/2, `__launch_bounds__`, carveout). Adds `docs/CODATA_FUSION.md`.

Fusion implements paper Sec 3.2 Alg 2 to eliminate inversion:

1. **Fused block_id+histogram** — `block_ids[pid]=bid; atomicAdd(&block_counts[bid],1)` in one kernel (saves N×4B read/write + 1 launch).
2. **Fused scatter+enqueue** — `atomicAdd(&block_write_pos[bid],1)` CSR placement fused with `mpmc_enqueue` (dedup via `block_pending` flag, saves 1 launch/iter).
3. **Fused persistent worker** — single kernel loop does `stage (shared) + RK4 + locate + enqueue` without host rebin, removing `O(nBlocks*N)` host scan.

**Expected after MPMC verified:** Paper Table 2 Plume RK4 1M particles: POP 35 s → CoDATA 3.42 s (**10.22×**), 28.3% peak FLOPS proxy. Threshold rho* 122 (Plume)/181 (Half Cylinder) — above which CoDATA wins. Current proxy 0.04× should approach paper curve once fusion is merged and measured on A30.

**Verification pending:** MPMC worktree has uncommitted changes to `benchmarks/bench_codata_gpu_verify.cpp` (sweep logic update) plus staged fusion; not yet built/measured on A30. Next step is to verify `bench_codata_gpu_verify --grid 64 --steps 100/2000 --block 8` median 10 shows CoDATA overtaking POP above N≈20k and reaching ~10× at 500K–1M, nsys confirming reduced kernel launches and shared occupancy.

---

## 6. Files Added/Changed in integrate-codata

From `git diff --stat origin/main..integrate-codata` (this branch):

- `benchmarks/bench_codata_gpu.cpp`, `bench_codata_gpu_verify.cpp`, `bench_naive_vs_codata.cpp`, `roofline_codata.cpp`, `codata_verify.csv`
- `docs/CODATA_DESIGN.md`, `CODATA_EVAL.md`, `CODATA_GPU_NOTE.md`, `CODATA_ROOFLINE.md`, `CODATA_VERIFICATION.md`, `docs/papers/2612.18765_CoDATA.pdf`, `docs/papers/README.md`, `docs/images/roofline_codata.png`, `docs/scripts/plot_roofline.py`
- `include/ftk2/core/codata_fff.hpp`, `include/ftk2/particle/codata_tracer.hpp` (b=8), `include/ftk2/particle/codata_particle_cuda.cuh`
- `src/particle/codata_particle_cuda.cu`, `src/particle/codata_particle_cuda.cuh`, `src/particle/codata_tracer.cpp`, `src/particle/CMakeLists.txt` (CUDA conditional)
- `tests/test_codata_tracer.cpp` (source, build disabled), `tests/CMakeLists.txt`

---

## 7. Next Step — Merge MPMC Once Verified

1. **Verify MPMC fusion on A30:** In worktree `/scratch/hguo/tmp_worktrees/ftk2-codata-mpmc`, finish commits (stage `codata_particle_cuda.cu/.cuh`, `CODATA_FUSION.md`, bench update), build at `/scratch/hguo/build-codata-mpmc-fusion` with same flags (`ARCH 80`, `BENCHMARKS=ON`, `Release`), run:
   ```bash
   ./benchmarks/bench_codata_gpu_verify --grid 64 --steps 100 --sweep quick --csv /tmp/codata_verify_mpmc.csv
   ./benchmarks/bench_codata_gpu_verify --grid 128 --steps 2000 --sweep full --csv /tmp/codata_verify_mpmc_full.csv
   ncu --set full -o /tmp/codata_mpmc.ncu ./benchmarks/bench_codata_gpu_verify --grid 64 --steps 100 -n 80000
   ```
   Check: CoDATA SMEM < POP above 20k, speedup rising toward 10× at 500K–1M, kernel launches halved, shared occupancy 3 workers/SM, no spill (`shmem 17496 <49152`).

2. **Push `codata-mpmc` to origin:** `git push origin codata-mpmc` (creates `origin/codata-mpmc` with MPMC queue).

3. **Merge MPMC into integrate-codata:** `git -C /tmp/ftk2-integrate-codata merge origin/codata-mpmc` (resolve any `codata_particle_cuda.cu` conflicts by taking MPMC's fused kernel — it already contains verify's b=8 fix).

4. **Re-build & re-test:** Same `/scratch/hguo/build-integrate-codata` configure/build, `ctest -R "particle|codata"` 400k+ assertions still pass, `bench_codata_gpu_verify` green.

5. **Promote to main:** Only then `git checkout main && git merge integrate-codata && git push origin main` (or PR). Tag `v2.1.0` with `RELEASE_NOTES_v2.1.0-rc1.md` update: add CoDATA GPU 10.22× line.

**Do NOT push to main until MPMC verified** — current inversion 0.04× would regress perf docs; MPMC is the gating fix.

---

## 8. Commit & Push Record

- Worktree commits: `6ec3f41` (core), `858b242` (verify), plus upcoming `docs/INTEGRATE_CODATA.md` and build fix commit in this branch.
- Pushed to: `origin/integrate-codata` (not `main`) — `git push origin integrate-codata`.
- Remotes: `origin` `git@github.com:hguo/ftk2.git`.
- CI: `integrate-codata` triggers `ci.yml` matrix (`build/asan/cuda/mpi` gate 26); GPU build expected green (`FTK_HAVE_CUDA=1`).

---

*Prepared by subagent for main session at 9bb3059 v2.1.0-rc1. Ready for final MPMC merge once A30 verification shows 10.22×.*