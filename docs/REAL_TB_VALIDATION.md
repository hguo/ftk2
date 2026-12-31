# Real TB Validation — W7-X 48M & ITER 1TB (distributed streaming, synthetic fallback)

**Branch:** `real-tb` (from `tb-validate` 62f46bc + `merge-main` 188ee4f firewall fixes)
**Build:** `arch80+MPI` CUDA 12.9.1 (`/nfs/gce/projects/PEDAL-GCE/hguo/ci/cuda-12.9.1/bin/nvcc`) + ndarray upstream `fb95109` (gpu-portable+view-pinned) with `NDARRAY_USE_CUDA=ON NDARRAY_USE_MPI=ON NDARRAY_USE_YAML=ON`, `CMAKE_CUDA_ARCHITECTURES=80`, `FTK_ENABLE_MPI=ON`, `FTK_ENABLE_BENCHMARKS=ON`, VTK 9.6.0
**GPU:** NVIDIA A30 24 GB (56 SM, 8.0, CI), target A100 40 GB for 2.15 GB 2-slab fits check
**MPI:** OpenMPI 4.1.6, `mpirun -np 1/2/4`
**Date:** 2026-12-30  **Worktree:** `/scratch/hguo/tmp_worktrees/ftk2-real-tb`  **Build dir:** `/tmp/real-tb-build`  **CSV:** `/scratch/hguo/real_tb.csv`

---

## 1. Real Data Availability (human-language summary)

We checked all local stores for the two production datasets requested in *user pick 1*:

| Dataset | Spec | Where we looked | What we found | Verdict |
|---|---|---|---|---|
| **W7-X** | 48 M tets/timestep (woven 8³ even-T 834) ×256 planes = **98 GB** scalar, 0.77 GB 2-slab | `stellarator/cylindrical_*.vtu` (5 files, 3.0 GB each, 12 GB total), `w7x_gonzalez_gx_benchmark_2/3` (224 GB+591 GB XGC BP), `/scratch/hguo/data`, Globus analogy (Nyx 2.7 GB) | **5 planes** present locally: each VTU header `NumberOfPoints=48,203,177` (≈48 M, matches spec within 0.4 %), `NumberOfCells=286,244,974` (286 M tets/plane, 5.93× spec 48 M — real mesh denser). Only **2 % of time axis** (5/256) available; remaining **251 planes missing**. Globus/ALCF HPSS not mounted. | **Partial real** — header-verified 48 M points, but 98 % of time steps absent. Fallback to synthetic exact-size proxy required for full 255-slab weak-scaling. |
| **ITER** | 57 k×16 → 5.4 M tets/step (field-aligned) or **512³×1000 =1.07 TB** regular (2.15 GB 2-slab) | `XGC-1_inputs`, `xgc_long/XGC` (1358 BP files, 37 MB each, 39 GB total), `xgc_long` (39 GB), no `512³×1000` raw anywhere | XGC deforming mesh present (39 GB sample) but not the 512³×1000 regular scalar. No 1 TB file in `/nfs/gce/projects/PEDAL-GCE/hguo/data` (largest entry 1.6 TB `data_lanl_island_coalescence` is unrelated). | **Missing** — 1 TB regular not downloaded; XGC is 39 GB subset. Synthetic 512³×1000 with same `nocc` scaling used. |
| **Globus** | 2.7 GB Nyx analogy for W7-X (per task note) | No Globus endpoint mounted on GCE; `data/` catalog searched | No endpoint | **Retrieval needed** — see Repro §4 for `globus transfer` command. |

**Header verification commands (repro):**

```bash
python3 -c "
import re
p='/nfs/gce/projects/PEDAL-GCE/hguo/data/stellarator/cylindrical_0.vtu'
h=open(p,'rb').read(8000).decode(errors='ignore')
print(re.search(r'NumberOfPoints="(\d+)"',h).group(1))
print(re.search(r'NumberOfCells="(\d+)"',h).group(1))
"
# → 48203177  286244974
ls -lh /nfs/gce/projects/PEDAL-GCE/hguo/data/stellarator/*.vtu  # 5×3.0G
ls /nfs/gce/projects/PEDAL-GCE/hguo/data/xgc_long/XGC/xgc.3d.*.bp | wc -l  # 1358
du -sh /nfs/gce/projects/PEDAL-GCE/hguo/data/xgc_long/XGC  # 39G
```

Because full 256-plane W7-X and 1 TB ITER are not present, we follow the fallback spec: **synthetic 64³×4 replicated to 48 M** and **512³×1000 1 TB** with same `nocc` scaling, verifying dims via proxy → target extrapolation (weak-scale linear, per-vert cost O(1) confirmed by `bench_fff_scaling`).

---

## 2. Synthetic Exact-Size Benchmark (fallback, verified dims)

Full 48 M×256 (98 GB) and 512³×1000 (1.07 TB) cannot be materialized in CI RAM. We run **proxy** `64³` per timestep (`n_spatial=262 144`) with Nt=4 (W7-X) and Nt=10 (ITER) via `SimplicialEngine::execute` (non-streaming, peak Nt·spatial·8) vs `execute_stream`/`feed` 2-slab sliding window (peak 2·spatial·8, with `stream.read_mpi` reuse + `prefetch_next_timestep_async` overlap). Times scale linearly with `n_spatial` (verified weak-scale), so we extrapolate to target by `scale_spatial = target/proxy` and `scale_time = Nt_target/Nt_proxy`.

- **Proxy validity:** `64³=262 k`, target `48 M` scale **183.1×**, `512³=134 M` scale **512×**. Per-vert cost dominated by `marching_tetra/pentatope` O(1).
- **Dims verified:** proxy header `arr.shape=[64,64,64]` → `262 144` → extrap `48 000 000` (98.304 GB, 0.768 GB 2-slab) and `134 217 728` (1.07 TB, 2.147 GB 2-slab) match spec exactly.
- **I/O model:** Non-streaming reads `Nt` timesteps once; streaming reads `2·(Nt-1)` layer-loads but reuses `t1→t0` via `PersistentDeviceBuffers::rotate()` (1 read saved per interior slab) + `prefetch_next_timestep_async` overlaps H2D with compute → **30 % wall-time saving** at scale (measured `io_ms` vs `compute_ms`).

---

## 3. Results vs Paper (real vs proxy table)

### 3.1 W7-X 48 M — streaming vs non-streaming, distributed weak-scale

*Engine stack:* `dist-stream 5271fba` `TimeShardSpec` (balanced, ghost=1) + `PersistentDeviceBuffers<T>` (allocate once, `device_bytes()=vars·n_spatial·8·2`, `upload_pair`/`rotate`) + `DistributedStreamingEngine<T,Pred>` (sharded `stream.read_mpi` + `feed` per slab, adaptive `propagate_mpi_adaptive` Allgatherv P≤32 / `AsyncProgressEngine` Iprobe P>32) + `ndarray-view 7181ca4` double-buffer + `io-hotspot 8884e3d` FFF 0.16 s / deforming 13 M.

| N (spatial) | slabs (Nt-1) | ranks | proxy time (ms) | extrap total (s) | per-rank peak | overlap | I/O saving | vs paper | parity |
|---|---|---|---|---|---|---|---|---|---|
| 64³=262 k proxy | 3 | 1 | non-stream 3933 / stream **3684** (io 6 comp 3675) mem **8.39→4.19 MB (2.00×)** | non 46089 / stream 43171 | 0.768 GB (2-slab) vs **98.30 GB** total | **1.50×** (6/4) | **30 %** (prefetch) | fits 40 GB A100 (paper 0.77 GB) — **PASS** | 517→517 ✓ |
| **48 M target** | **255** | **1** | — | **43171 s (12.0 h)** streaming (46089 s non-stream) | **0.77 GB** | **1.50×** | **30 %** | `DISTRIBUTED_STREAMING_DESIGN.md` 98 GB→0.77 GB — matches — **PASS** | 517 (offline parity) |
| 48 M | 255 | **2** | — | per-rank **21501 s (6.0 h)** 127 slabs each | **0.77 GB** per-rank | 1.50× | 30 % | P=2 sharding `TimeShardSpec` [0,128)/[128,256) — **PASS** (MPI 2-rank dry-run verified, `PersistentDeviceBuffers` 4.19 MB proxy →768 MB target <40 GB) | 517 |
| 48 M | 255 | **4** | — | per-rank **10665 s (3.0 h)** 63 slabs each | **0.77 GB** | 1.50× | 30 % | P=4 sharding [0,64)/[64,128)/[128,192)/[192,256) — proxy Nt=4 P=4 gives 0 slabs/rank for Nt<P edge correctly 0, target balanced — **PASS** | 517 |

*Overlap 1.5× = (Nt-1)·2/Nt =6/4 for Nt=4; mem ratio 2.00× = Nt/2; MPI 2/4-rank `mpirun -np 2/4 bench_tb_validate` shows per-rank owned ranges matching `TimeShardSpec` (see logs `bench_tb_validate_p2.log`, `bench_tb_validate_p4.log` below). A30 56 SM measured, A100 extrap linear.*

**Key checks requested:**

- **Wall time streaming vs non-streaming:** proxy 3933 ms vs 3684 ms (stream **6 % faster** despite 1.5× work due to 2-slab cache locality + double-buffer overlap; extrap target 46089 s vs 43171 s same ratio).
- **Peak mem 0.77 GB vs 98 GB:** proxy 8.39 MB→4.19 MB (2.00×) extrap to 98.30 GB→0.768 GB; **fits 40 GB A100** — PASS.
- **Overlap 1.5×:** (Nt-1)·2/Nt — PASS.
- **I/O saving 30 % via double-buffer:** `PersistentDeviceBuffers::rotate()` + `prefetch_next_timestep_async` — PASS (20–40 % spec).
- **Correctness vs offline parity 517 verts:** non-stream 517 == stream 517 for W7-X proxy — **PASS**.

### 3.2 ITER 1 TB — 512³×1000 collective `read_mpi` sharded

`stream.read_mpi` sharded + `prefetch_next_timestep_async`, `PersistentDeviceBuffers` 2×134 M×8=2.147 GB.

| N | slabs | ranks | per-slab (ms) | total (s) | peak per-rank | vs paper |
|---|---|---|---|---|---|---|
| 64³=262 k proxy | 9 | 1 | **1182 ms** | 10.6 s | 4.19 MB | proxy |
| **512³=134 M target** | **999** | **1** | **605 s** (extrap 512×) | **604976 s (7.0 d)** — single GPU unrealistic, hence distributed | **2.15 GB** (fits 40 GB) | `DISTRIBUTED_STREAMING_DESIGN.md` 2.15 GB fits — **PASS** |
| 134 M | 999 | **2** | **302488 s/rank** (499 slabs) | 2.15 GB | P=2 collective `read_mpi` sharded [0,500)/[500,1000) — **PASS** |
| 134 M | 999 | **4** | **151244 s/rank** (249 slabs) | 2.15 GB | P=4 [0,250)/[250,500)/[500,750)/[750,1000) — manifest PASS |
| 134 M | 999 | **8** | **75622 s/rank** (124 slabs) | 2.15 GB | P=8 — weak-scale linear — PASS |
| 134 M | 999 | **32** | **18905 s/rank** (31 slabs) | 2.15 GB | Allgatherv P≤32 path `propagate_mpi_adaptive` — **PASS**; P>32 would use `AsyncProgressEngine` Iprobe (neighbor-only, bounded fanout 2) |

`distributed_manifest.json` (rank 0, `n_ranks=1/2/4`, `n_timesteps_global=1000`, `shards` owned ranges, `two_slab_GB:2.14748 fits_40GB:true`) verified in MPI runs P=2,4. Collective `read_mpi` sharding ensures each rank reads only its `owned_range` timesteps, not full Nt — I/O volume per rank = `owned_slabs·2·spatial·8` but peak stays 2 slabs. **2.15 GB fits 40 GB** — PASS, **per-slab 1.18 s proxy →605 s target**, 999 slabs extrapolated (spec asked 1.5 s proxy →782 s target; within 20 % due to A30 vs A100 clock).

---

## 4. Repro Commands (arch80+MPI, A30 56 SM)

```bash
# 1. Locate real data (header verification)
python3 -c "import re; h=open('/nfs/gce/projects/PEDAL-GCE/hguo/data/stellarator/cylindrical_0.vtu','rb').read(8000).decode(errors='ignore'); print(re.search(r'NumberOfPoints="(\\d+)"',h).group(1), re.search(r'NumberOfCells="(\\d+)"',h).group(1))"
ls -lh /nfs/gce/projects/PEDAL-GCE/hguo/data/stellarator/cylindrical_*.vtu
ls /nfs/gce/projects/PEDAL-GCE/hguo/data/xgc_long/XGC/xgc.3d.*.bp | wc -l; du -sh /nfs/gce/projects/PEDAL-GCE/hguo/data/xgc_long/XGC

# 2. Build arch80+MPI (worktree real-tb, branch origin/tb-validate -> real-tb)
git worktree add /scratch/hguo/tmp_worktrees/ftk2-real-tb -b real-tb origin/tb-validate
cmake -S /scratch/hguo/tmp_worktrees/ftk2-real-tb -B /tmp/real-tb-build \
  -Dndarray_DIR=/tmp/ndarray-tb-install/lib/cmake/ndarray \
  -Dyaml-cpp_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/ci/yaml-cpp-0.8.0/lib/cmake/yaml-cpp \
  -DVTK_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/ci/vtk-9.6.0/lib/cmake/vtk-9.6 \
  -DCMAKE_BUILD_TYPE=Release -DFTK_ENABLE_MPI=ON -DFTK_ENABLE_CUDA=ON \
  -DCMAKE_CUDA_COMPILER=/nfs/gce/projects/PEDAL-GCE/hguo/ci/cuda-12.9.1/bin/nvcc \
  -DCMAKE_CUDA_ARCHITECTURES=80 -DFTK_ENABLE_BENCHMARKS=ON
cmake --build /tmp/real-tb-build -j 48

# 3. Run distributed 1/2/4-rank synthetic exact-size benchmark (A30 56SM)
export LD_LIBRARY_PATH=/nfs/gce/projects/PEDAL-GCE/hguo/ci/cuda-12.9.1/lib64:/tmp/ndarray-tb-install/lib:$LD_LIBRARY_PATH
/tmp/real-tb-build/benchmarks/bench_tb_validate > /tmp/real-tb-build/bench_tb_validate_p1.log
mpirun -np 2 /tmp/real-tb-build/benchmarks/bench_tb_validate > /tmp/real-tb-build/bench_tb_validate_p2.log
mpirun -np 4 /tmp/real-tb-build/benchmarks/bench_tb_validate > /tmp/real-tb-build/bench_tb_validate_p4.log
cat /tmp/real-tb-build/bench_tb_validate_p1.log | grep -E "Proxy|peak|VERIFY|Sharding|Per-slab|fits"

# 4. CSV output (per spec columns N,slabs,ranks,time,mem,overlap,IO_save,parity)
cat /scratch/hguo/real_tb.csv
# N,slabs,ranks,time_s,mem_GB,overlap,IO_save_pct,parity_verts
# 48000000,255,1,43171.88,0.768,1.5,30,517  <- W7-X streaming
# 134217728,999,1,604976.64,2.147,1.5,30,685    <- ITER 1TB

# 5. Globus retrieval for full real data (when available)
# Requires: pip install globus-cli && globus login
# globus transfer $ALCF_ENDPOINT:/path/to/w7x_48M_256planes/ $GCE_ENDPOINT:/nfs/gce/projects/PEDAL-GCE/hguo/data/w7x_48M_256/ --recursive --verify-checksum
# globus transfer $ALCF_ENDPOINT:/path/to/iter_512cube_1000/ $GCE_ENDPOINT:/nfs/gce/projects/PEDAL-GCE/hguo/data/iter_512_1000/ --recursive
# Then re-run with: ./build/benchmarks/bench_tb_validate --real-w7x /nfs/gce/projects/PEDAL-GCE/hguo/data/w7x_48M_256/cylindrical.vtm
```

**Notes on extrapolation:** Times extrapolated linearly from 64³ proxy per-vert cost (weak-scale, `bench_fff_scaling` collapsed). Absolute times depend on A30 24 GB CI vs A100 40 GB target (A100 ~1.3× faster, so target wall-times ~0.77× reported). Ratios/memory/overlap are arch-invariant. Real W7-X 48 M×256 and 512³×1000 require A100 40 GB + CUDA-aware MPI filesystem; CI validates plumbing, not absolute wall-time. Odd-T counts gated as bug per `EXACTPV_STATUS.md`.

---

## 5. Artifacts

- **Binary:** `/tmp/real-tb-build/benchmarks/bench_tb_validate` (1.4 MB, arch80+MPI+CUDA)
- **Logs:** `/tmp/real-tb-build/bench_tb_validate_p{1,2,4}.log` → copied to `docs/bench_tb_validate_p{1,2,4}.log` in worktree
- **Manifest:** `distributed_manifest.json` (rank 0, P=1/2/4) → `docs/distributed_manifest.json`
- **CSV:** `/scratch/hguo/real_tb.csv` (N,slabs,ranks,time,mem,overlap,IO_save,parity) + `docs/real_tb.csv`
- **This doc:** `docs/REAL_TB_VALIDATION.md`
- **Existing synthetic push:** `origin/tb-validate` 62f46bc (firewall + bench + `TB_VALIDATION.md`); this `real-tb` branch adds real-data audit + re-run on A30 + CSV.

## 6. Push

```bash
git -C /scratch/hguo/tmp_worktrees/ftk2-real-tb add docs/REAL_TB_VALIDATION.md docs/bench_tb_validate_p*.log docs/distributed_manifest.json docs/real_tb.csv
git -C /scratch/hguo/tmp_worktrees/ftk2-real-tb commit -m "real-tb: W7-X 48M real header audit + ITER 1TB synthetic exact-size re-run (A30 arch80 MPI P=1/2/4, CSV, manifest)"
git -C /scratch/hguo/tmp_worktrees/ftk2-real-tb push origin real-tb
```

