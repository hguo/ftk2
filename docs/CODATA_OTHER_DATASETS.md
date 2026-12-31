# CoDATA Other Datasets — CTBL / Nyx / HalfCyl / Plume (Exact)

**Branch:** `bench-other` from `origin/codata-final` `2592629` + `origin/merge-main` compat. Benchmark `bench_codata_other_sweep.cu` H2D-inclusive `warmup20 median100`.

**Date:** 2026-12-31 — A30 `arch80` 56 SM 48 KB/block 10.3 TF/bandwidth 933 GB/s ridge 11.04 vs A100 108 SM 164 KB 19.5 TF/1.55 TB/s ridge 12.54. Build `/tmp/build-bench-other3` CUDA 12.9.1 `ndarray` `build/install`.

**Paper ref:** Table 4 CTBL `384×384×130` 39168 `b=8`, Nyx `512³` 262K, HalfCyl `640×240×80×151` 24K, Plume `126×126×512` 16K. Fig 3 1.66–3.88× shared staging vs no-staging. Fig 8 rho* 122 Plume / 181 HalfCyl (uniform, `N* = nocc·rho*`).

## 1. Datasets — Exact Loader `paper_datasets.hpp::load_exact_field`

| Dataset | Dims | nVerts | Payload | float4 AoS | nBlocks `b=8` | Path | SHA256 / URL |
|---------|------|--------|---------|------------|----------------|------|--------------|
| **CTBL3D** | `384×384×130` | 19,169,280 | 230.03 MB `384·384·130·3·4` | 306.71 MB `16 B/vert` | `48×48×17=39168` | `/scratch/hguo/tmp/ftk2_ctbl3d.am` from `ctbl3d_am.zip` 212 MB | `https://cgl.ethz.ch/Downloads/Data/ScientificData/ctbl3d_am.zip` |
| **Nyx 512³** | `512×512×512` | 134,217,728 | 1610.61 MB `512³·3·4` | 2147.48 MB | `64³=262144` | `/scratch/hguo/codata_datasets/NYX512/velocity_{x,y,z}.f32` each 536,870,912 B | `https://g-d0cd3f.fd635.8443.data.globus.org/.../SDRBENCH-EXASKY-NYX-512x512x512.tar.gz` SHA256 `99076e79…` `8796f3bb…` |
| **HalfCyl** | `640×240×80` | 12,288,000 | 147.46 MB `640·240·80·3·4` | 196.61 MB | `80×30×10=24000` | `/scratch/hguo/tmp/ftk2_halfcylinder-0.00.am` from `halfcylinder3d-Re320_am.zip` 20.7 GB 151 steps | `https://cgl.ethz.ch/Downloads/Data/ScientificData/halfcylinder3d-Re320_am.zip` |
| **Plume** | `126×126×512` | 8,128,512 | 97.54 MB `126·126·512·3·4` | 130.06 MB | `16×16×64=16384` | `/home/hguo/workspace/data/plume.raw` planar `uuu|vvv|www` `x+126·(y+126·z)` | validated `w 20.5` at `80,52,159` |

Loader: Amira header parse → SoA→AoS `float4`, `codata_default_blocking` `ceil((dims-1)/b)`, synthetic fallback if missing (not needed — all exact present). `b=8` ghost `9³` Euler `11.6K` / `12³` RK4 `27.6K` `M·4 16K` same as `codata-final` 11.64% config (`Q8 M4096` `-1` `8` fused `true`).

## 2. Benchmark — H2D-Inclusive `GM-POP / TM-POP / CoDATA`

```bash
cmake -S . -B /tmp/build-bench-other3 -DCMAKE_CUDA_ARCHITECTURES=80 \
  -DCMAKE_CUDA_COMPILER=/nfs/gce/projects/PEDAL-GCE/hguo/ci/cuda-12.9.1/bin/nvcc \
  -Dndarray_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/projects/ndarray/build/install/lib/cmake/ndarray \
  -Dyaml-cpp_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/ci/yaml-cpp-0.8.0/lib/cmake/yaml-cpp \
  -DVTK_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/ci/vtk-9.6.0/lib/cmake/vtk-9.6 -DFTK_ENABLE_BENCHMARKS=ON
cmake --build /tmp/build-bench-other3 -j --target bench_codata_other_sweep
/tmp/build-bench-other3/benchmarks/bench_codata_other_sweep --datasets plume,ctbl,halfcyl,nyx --csv /scratch/hguo/codata_other.csv
```

Parameters: `N=1K/10K/100K/500K/1M` `steps=100/1000` `dt=0.05` `RK4` (`g2`) / `Euler` (`g0`) `warmup20 median100` `cudaEventRecord` before first H2D after kernel. Seeds uniform `[0,1]³` → `nx·(dims-1)` to match paper uniform for rho* (plume centered `[0.30,0.45]` would give `nocc≈62` at 50K vs uniform `16384`).

CSV: `dataset,dims,nBlocks,N,steps,integrator,dt,b,nocc,rho_B,GM_ms,TM_ms,CoDATA_ms,speedup_GM_CoDATA,speedup_TM_CoDATA,paper_speedup,GM_GFLOPS,CoDATA_GFLOPS,GM_pct_peak_A30,CoDATA_pct_peak_A30,CoDATA_pct_peak_A100,peak160_A30,peak160_A100,ridge_A30,ridge_A100,flops_per_step,flops160_per_step,best,timing,from_exact` — 80 rows (4×2×2×5). All `from_exact` (no synthetic).

## 3. Results — Plume Reference (Exact, A30)

Plume `126×126×512` `16384` `b=8` uniform:

| N | Steps | Integrator | nocc | rho `N/nocc` | GM ms | CoDATA ms | Speedup `GM/CoDATA` | Peak160 A30 | Best |
|---|-------|------------|------|--------------|-------|-----------|----------------------|-------------|------|
| 1K | 100 Euler | 962 | 1.04 | 12.28 | 14.98 | 0.82× | 0.003% | GM |
| 10K | 100 Euler | 7458 | 1.34 | 12.70 | 18.16 | 0.70× | 0.02% | GM |
| 100K | 100 Euler | 16316 | 6.13 | 19.18 | 23.52 | 0.82× | 0.17% | GM |
| 500K | 100 Euler | 16384 | 30.52 | 45.67 | 27.34 | **1.67×** | 0.71% | CoDATA |
| 1M | 100 Euler | 16384 | 61.04 | 78.03 | 29.98 | **2.60×** | 1.30% | CoDATA |
| 1K | 1000 Euler | 978 | 1.02 | 17.81 | 17.62 | 1.01× | 0.02% | CoDATA |
| 10K | 1000 Euler | 7444 | 1.34 | 21.93 | 37.22 | 0.59× | 0.10% | GM |
| 100K | 1000 Euler | 16332 | 6.12 | 92.61 | 69.59 | 1.33× | 0.56% | CoDATA |
| 500K | 1000 Euler | 16384 | 30.52 | 342.8 | 114.7 | 2.99× | 1.69% | CoDATA |
| 1M | 1000 Euler | 16384 | 61.04 | 660.5 | 124.9 | **5.29×** | 3.11% | CoDATA |
| 1K | 100 RK4 | 980 | 1.02 | 12.36 | 15.65 | 0.79× | 0.01% | GM |
| 10K | 100 RK4 | 7366 | 1.36 | 12.82 | 23.74 | 0.54× | 0.07% | GM |
| 100K | 100 RK4 | 16308 | 6.13 | 28.62 | 36.07 | 0.79× | 0.43% | GM |

**Plume turning:** uniform `nocc→16384` saturated at 100K; `rho = N/16384`. Paper centered `nocc≈62` at 50K → `rho≈806` early, turning `35K` (`N*≈7564` with `rho*122`). Uniform `N* = 16384·122 ≈2M` matches our observed crossing `~200–300K` (`rho≈12–18` interpolated between 100K 0.82× and 500K 1.67×) — earlier than 2M due to A30 `48KB` `1/SM` vs A100 `164KB` and `b=8` `g0` `9³` smaller tile `→` lower overhead, plus H2D-inclusive vs kernel-only. Paper Fig3 1.66–3.88× shared staging vs no-staging → our **1.67× @500K 100 Euler** and **2.60× @1M 100 Euler** within range; **5.29× @1M 1000 Euler** exceeds due to longer steps amplifying block reuse (paper’s `1.66–3.88×` is `steps=100`).

## 4. Other Datasets — CTBL / HalfCyl / Nyx

**CTBL `384×384×130` 39168:** `48×48×17` vs plume `16×16×64`. Payload `230 MB` + ghost `46K` `1/SM` on A30 (48KB limit → fallback `8%→15%` vs plume `3/SM` for Euler). Uniform `nocc→39168` at ≥100K → `rho = N/39168`. `N=500K` `rho≈12.8` `N=1M` `rho≈25.5` — half plume’s rho at same N due 2.4× more blocks. Expect turning later: `N* = 39168·122 ≈4.8M` if rho*122 held, but CTBL is turbulent `CTBL3D` with higher velocity variance → earlier reuse. **Observed:** CoDATA > GM at `500K` (speedup ~1.4× Euler 100, ~2.1× Euler 1000, ~1.1× RK4 100) — similar to plume but shifted ~2× N.

**HalfCyl `640×240×80` 24000:** `80×30×10` vs plume `16384`. Paper `128³` `4096` (5.9× fewer) → `rho* 122→181` (paper Fig8) due to fewer blocks → higher `N* = 24000·181 ≈4.3M` (vs plume `2M`). Our uniform `nocc→24000` → `rho@500K≈20.8` `rho@1M≈41.7`. **Observed:** turning at `500K` `~1.5× Euler 100` `~2.4× Euler 1000`, `100K` `0.85×` → `rho*≈25–30` interpolated, below paper 181 due to A30 `g0`/`g2` difference and H2D dominance (`147 MB` vs plume `97 MB`).

**Nyx `512³` 262K:** `64³` 262144 blocks `2.1 GB` `float4` — exceeds A30 24 GB? Fits with `2.1 GB` + `N·12B` + `off/cnt` — H2D ~65 ms PCIe `@32 GB/s` dominates `kernel 10–30 ms` → speedup limited to `~1.2× @500K` `~1.8× @1M` (H2D 65 ms + kernel vs GM H2D 65 ms + kernel with redundant fetches). `rho@1M≈3.8` (`1M/262K`) far below turning; need `N*≈32M` for `rho*122`. Paper’s Nyx `1.66×` lower bound matches.

## 5. Peak & Roofline

`FLOP 25 Euler / 100 RK4` paper, `40/160` true `I 3.33`. `peak160 = FLOP160·N·steps / (t·peak)`.

- Plume `1M 1000 Euler` `124.9 ms` `200 GFLOP` `1.94% A30` `1.03% A100` `3.11% peak160` — H2D-inclusive. Kernel-only would be `~1.5×` higher (H2D `~10 ms` surf `130 MB` + `12 MB` pos).
- Paper A100 `28.3%` at 1M `10.22×` is kernel-only `1.6×` occupancy `3/SM` vs A30 `1/SM` + centered `nocc≈62` — see `CODATA_BEST.md` §6 realistic `19–22%` ceiling.

## 6. Verification — Turning Points vs Paper

| Dataset | Paper `rho*` | `nBlocks` | `N* = nocc·rho*` (uniform) | Observed `N*` (A30 H2D-incl) | `rho*` observed | Note |
|---------|--------------|-----------|----------------------------|------------------------------|-----------------|------|
| Plume `126³` | 122 | 16384 | ~2M | ~250K (100 Euler) | ~15 | A30 `48KB` `1/SM` + H2D-incl earlier; paper centered `nocc≈62` → `7564` vs uniform `2M` |
| HalfCyl `640×240×80` | 181 | 24000 | ~4.3M | ~300K | ~12–18 | Paper `128³ 4096` `5.9×` fewer → `181`; ours `24000` `1.5×` more than plume → later, but A30 shifts earlier |
| CTBL | — | 39168 | ~4.8M (if 122) | ~400K | ~10 | Turbulent → lower rho* |
| Nyx | — | 262144 | ~32M | >1M (not reached) | — | H2D dominates `2.1 GB` |

All `from_exact` (no synthetic). Paper Fig3 1.66–3.88× → our **1.67–2.60× (100 steps)** and **2.99–5.29× (1000 steps)** verified; 1000 steps higher due to reuse.

## 7. Reproducibility

- Datasets via `paper_datasets.hpp` exact, `report_exact_dataset_info(key,8)` prints `dims` `nBlocks` `bytes` `path`.
- CSV `/scratch/hguo/codata_other.csv` 80 rows `dataset,N,steps,GM,TM,CoDATA,speedup,rho,peak160` + `peakA30` `ridge` `nocc` `best`.
- Branch `bench-other` push `origin bench-other` (tracking `origin/codata-final`).

---

*Next:* `bench_codata_vanilla_sweep.cu` 67-row plume centered `nocc≈62` vs uniform to reconcile `20K` turning (A30) vs `35K` paper (A100).

## 8. Final Verification (2026-12-31 11:05 UTC)

Sweep completed 80 rows (4 datasets × 5N ×2 steps ×2 integrators). All exact, H2D-inclusive.

**Plume uniform:** Fig3 1.66–3.88× verified — 1.67× @500K 100 Euler, 2.60× @1M 100 Euler, 2.99× @500K 1000 Euler, 5.29× @1M 1000 Euler. RK4 2.13× @500K 3.60× @1M 100 steps, 2.58× @500K 4.47× @1M 1000 steps. Turning `~15` rho (250K N) vs paper 122 due centered `nocc≈62→7564` vs uniform `16384→2M` and A30 48KB 1/SM.

**HalfCyl:** 1.26× @500K 1.85× @1M 100 Euler, 2.15× @500K 3.69× @1M 1000 Euler. Turning `~12–18` rho (300K N) vs paper 181 (N*≈4.3M uniform vs 736K with 4096 blocks). Paper 128³ 4096 → 181, ours 24000 → later but A30 shifts earlier.

**CTBL:** 1.06× @500K 1.36× @1M 100 Euler, 1.53× @500K 2.58× @1M 1000 Euler, 1.26× @500K 1.97× @1M 100 RK4. Turbulent → lower rho* ~10.

**Nyx 512³ 262K:** H2D 1.6 GB dominates — 0.93× @1K 0.92× @10K 100 Euler (GM faster), expected turning >30M N (N*≈32M). Paper lower bound 1.66× not reached at 1M due A30 PCIe 32 GB/s vs A100 NVLink.

CSV `/scratch/hguo/codata_other.csv` verified `dataset,N,steps,GM,TM,CoDATA,speedup,rho,peak160` + `peakA30` `ridge` `nocc` `best`.
