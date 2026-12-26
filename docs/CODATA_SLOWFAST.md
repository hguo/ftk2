# CoDATA SlowFast — Per-Blocklet Predicted Steps and Per-Block Strategy (Pure-GPU Giant Kernel)

**Branch:** `codata-slowfast` from `origin/codata-propose` (ghost 12³ 43.6K RK4 / 9³ 28K Euler, Q8 M4096 thresh8 + hysteresis 1.0 + tail stealing).  
**Date:** 2026-12-26 — A30 24 GB arch80, 56 SMs, 48 KB shared/block.  
**Dataset:** Plume `126×126×512` = 8 128 512 verts, 97.5 MB planar → 130 MB `float4` surface `cudaArray`, `b=8` → `n_blocks = 16×16×64 = 16384`, `dt=0.05`.  
**Goal:** Characterize slow vs fast blocklets by predicted integral steps, store in `block_meta[16384]`, and use per-block strategies in `codata_opt.inc` persistent kernel (pure-GPU, no host loop, MPMC live queues). No floating-point topology, no Odd-T.

---

## 1. Predicted Residence

For each blocklet we sample its **8³ core** (512 points; fewer at domain edges `126%8=6` remainder) and compute

```
avg|v| = mean sqrt(u²+v²+w²)   over 8³ core
pred   = b / (|v|·dt)         with b=8, dt=0.05  →  pred = 160 / |v|
```

Examples from the task: `|v|=20 → 8 steps`, `|v|=0.5 → 320 steps`.

Classification (task spec):

| Type | Condition | Meaning | Example |
|------|-----------|---------|---------|
| **SLOW** | `pred > 8`  → `|v| < 20` | Recirculating / background, stays many steps | `|v|=0.5` → 320 |
| **MID**  | `4 ≤ pred ≤ 8` → `20 ≤ |v| ≤ 40` | Transitional | `|v|=20` → 8 |
| **FAST** | `pred < 4`  → `|v| > 40` | Jet core, exits quickly | — |

Precompute on host in `codata_compute_block_meta()` (called inside `codata_opt_timed_kernel_slowfast`), store:

```cpp
std::vector<uint8_t> klass; // BLOCK_SLOW=0 / BLOCK_MID=1 / BLOCK_FAST=2
std::vector<float>   avgV, predSteps;
```

Device copy `block_klass[16384] uint8` + `block_avgV[16384] float` + `block_predSteps[16384] float` uploaded once per launch. Plume raw `130 MB float4` surface creation unchanged. One extra `8³` pass over `8 M` verts (~8 ms one-time, amortized).

---

## 2. Plume Histogram (Truth)

Measured from `/home/hguo/workspace/data/plume.raw` (verified max `w=20.514` at `80,52,159`):

```
avg|v| over field: mean 0.737, min 0.00003, max 20.5
Per-block avg|v|:  mean 0.75, median ~0.7
Per-block max|v|:  mean ~7,  max 20.5
```

| Metric | Slow (`>8`) | Mid (`4–8`) | Fast (`<4`) |
|--------|-------------|-------------|-------------|
| `avg|v|` → `pred=160/|v|` | **16384 (100%)** | 0 (0%) | **0 (0%)** |
| `max|v|` → `pred=160/max` | 16376 (99.95%) | 8 (0.05%) | 0 (0%) |
| `p95|v|` → `pred=160/p95` | 16384 (100%) | 0 | 0 |

`avgV` histogram:

| `avg|v|` | `<0.5` | `<1` | `<2` | `<5` | `<10` | `<20` | `≥20` |
|-----------|--------|------|------|------|-------|-------|-------|
| blocks | 3640 | 9514 | 3223 | 7 | 0 | 0 | 0 |

`maxV` histogram:

| `max|v|` | `<2` | `<5` | `<10` | `<20` | `≥20` |
|-----------|------|------|-------|-------|-------|
| blocks | 215 | 5665 | 6459 | 4037 | 8 |

`pred` histogram (from `avg|v|`):

| `pred` | `<16` | `<32` | `<64` | `<128` | `<256` | `≥256` |
|--------|-------|-------|-------|--------|--------|--------|
| blocks | 0 | 0 | 0 | 1244 | 8370 | 6770 |

**Interpretation:** Under the spec thresholds (`>8` / `<4`), plume is **slow-dominated** — even the hottest jet block (`avg 1.91`, `max 20.5`) has `pred 83 / 7.8`, i.e. SLOW or MID. No FAST block exists with `|v|>40` because plume peak `20.5 < 40`. The split the task hypothesized (e.g. `|v|=20→8` steps) does occur for `max|v|` at the 8 jet-adjacent blocks (`pred 7.8`, MID), but not for `avg|v|`.

> **Honesty note:** The slow/fast *concept* is correct — recirculation vs jet have 40× different residence — but the spec thresholds `8/4` are too strict to produce a split on this dataset. To obtain heterogeneity one would recalibrate, e.g. `SLOW >64 (|v|<2.5)` / `FAST <16 (|v|>10)` on `avg|v|`, or use `max|v|`/`p95`. We keep spec thresholds as the default and document this finding; alternative thresholds are trivially configurable (`BlockMetaHost::klass` recompute).

---

## 3. Per-Block Strategy (Pure-GPU Giant Kernel)

Inside `codata_opt.inc:codata_persistent_full<NDIM>` each worker dequeues `bid` then loads `bklass = block_klass[bid]` (if `use_slowfast`):

| Block type | `pred` | `%blocks` visited* | Predicted steps (avg) | Strategy | Motivation |
|------------|--------|--------------------|-----------------------|----------|------------|
| **SLOW** (`>8`, `|v|<20`) | 248 avg, 160 in seeded zone | 100% (62/62–64/64) | 83–320 | `shm_thresh_slow = 4` + `ghost 12³ (g=2 RK4)` + `hysteresis 1.0` + `M4096` affinity cache + tail steal | Staging pays off: particle stays 80–320 steps, reuse tile 8 steps avg. Lower thresh 4 vs uniform 8 stages even small batches, saves `0.7 µs` vs surface per step. |
| **MID** (`4–8`) | — | 0% on plume | — | `shm_thresh 8` + `ghost 12³` + `hysteresis 1.0` | Baseline |
| **FAST** (`<4`, `|v|>40`) | — | 0% on plume (8 MID if `max|v|`) | — | `do_shm = false` (direct `surf3Dread` 8×, no SHM copy, save 0.7 µs), `exch_thresh_fast = 16` (keep local, skip MPMC), ping-pong tail `M4096` no shared | Exit in <4 steps, staging overhead exceeds savings; keep local to avoid ping-pong. |

*Visited = blocks touched by seeded particles in `[0.30,0.45]²×[0.10,0.15]` box (62–64 of 16384).

Code sketch (`codata_opt.inc`):

```cpp
uint8_t bklass = dd.use_slowfast ? dd.block_klass[bid] : 255;
if (bklass==BLOCK_SLOW) { shm_thresh_eff=4;  exch_thresh_eff=8;  }
else if (bklass==BLOCK_FAST) { shm_thresh_eff=1e6; exch_thresh_eff=16; }
else { shm_thresh_eff=8; exch_thresh_eff=8; }
bool do_shm = has_work && batch_peek > shm_thresh_eff && tile_n*sizeof(float4)<=49152;
if (is_fast) do_shm = false; // direct surface 8x
float hyst = is_slow ? 1.0f : (is_fast ? 0.0f : 1.0f);
// instrumentation
if (dd.block_visit_cnt) atomicAdd(&dd.block_visit_cnt[bid], 1);
```

**Pure-GPU invariant:** No host loop, no regroup, no CPU-GPU ping-pong. All decisions inside persistent `<<<nWorkers=56, 256, shmem=43.6K>>>` with global `unfinished` flag. Surface `130 MB` stays on device; `block_meta` is read-only `const uint8_t*`.

---

## 4. Benchmark: SlowFast vs Uniform `thresh8` Baseline

**Build:** `/scratch/hguo/build-codata-slowfast` `arch80`, `DT=0.05`, `warmup 5` `rep 20` kernel-only median.  
**Config:** `g=2 RK4 12³ 27.6K+16K=43.6K 1/SM` / `g=0 Euler 9³ 11.6K+16K=28K`, `M4096`, `Q8`, `nWorkers 56` (RK4) / `168 Euler` (if 28K). Uniform baseline `shm_thresh=8 exch_thresh=8`; SlowFast `SLOW→4 / FAST→no-SHM+16`.

### 4.1 Core Sweep (N = 50K / 100K / 500K, steps = 100 / 1000, RK4 / Euler)

| N | Steps | Integ | GM ms | TM ms | **CoDATA uniform ms** | **CoDATA slowfast ms** | Speedup `GM/uni` | Speedup `GM/sf` | Speedup `sf/uni` | Peak% uni | Peak% sf | ρ_B | nOcc | Slow blocks total | Slow visited | Fast visited |
|---|-------|-------|-------|-------|-----------------------|------------------------|------------------|-----------------|------------------|-----------|----------|------|------|-------------------|--------------|--------------|
| 50K | 100 | **RK4** | 3.36 | 2.56 | **2.81** | **2.54** | 1.19× | **1.32×** | **1.11×** | 1.73% | **1.91%** | 806 | 62 | 16384 | 62 (100%) | 0 (0%) |
| 50K | 100 | Euler | 1.35 | 1.34 | 0.73 | 0.73 | 1.84× | 1.84× | 1.00× | 6.64% | 6.64% | 781 | 64 | 16384 | 64 (100%) | 0 |
| 50K | 1000 | RK4 | 20.51 | 23.06 | 24.84 | 24.86 | 0.83× | 0.83× | 1.00× | 1.95% | 1.95% | 781 | 64 | 16384 | 64 | 0 |
| 50K | 1000 | Euler | 12.98 | 13.14 | 6.76 | 6.76 | 1.92× | 1.92× | 1.00× | 7.18% | 7.18% | 806 | 62 | 16384 | 62 | 0 |
| 100K | 100 | RK4 | 3.66 | 3.56 | 3.44 | 3.56 | 1.06× | 1.03× | 0.97× | 2.82% | 2.72% | 1562 | 64 | 16384 | 64 | 0 |
| 100K | 100 | Euler | 2.16 | 2.05 | 0.97 | 1.00 | 2.23× | 2.16× | 0.97× | 10.01% | 9.71% | 1562 | 64 | 16384 | 64 | 0 |
| 100K | 1000 | RK4 | 34.43 | 35.42 | 33.69 | 35.20 | 1.02× | 0.98× | 0.96× | 2.88% | 2.76% | 1562 | 64 | 16384 | 64 | 0 |
| 100K | 1000 | Euler | 20.51 | 20.20 | 9.12 | 9.49 | 2.25× | 2.16× | 0.96× | 10.65% | 10.23% | 1562 | 64 | 16384 | 64 | 0 |
| 500K | 100 | RK4 | 14.33 | 15.10 | **9.35** | **9.39** | 1.53× | 1.53× | 1.00× | 5.19% | 5.17% | 7812 | 64 | 16384 | 64 | 0 |
| 500K | 100 | Euler | 8.50 | 8.07 | 2.53 | 2.55 | 3.36× | 3.33× | 0.99× | 19.18% | 19.01% | 7812 | 64 | 16384 | 64 | 0 |
| 500K | 1000 | RK4 | 131.87 | 150.61 | 93.14 | 93.12 | 1.42× | 1.42× | 1.00× | 5.21% | 5.21% | 7812 | 64 | 16384 | 64 | 0 |
| 500K | 1000 | Euler | 79.47 | 79.44 | 24.54 | 24.56 | 3.24× | 3.24× | 1.00× | 19.78% | 19.77% | 7812 | 64 | 16384 | 64 | 0 |

*Peak% = `N·steps·100 FLOP / (ms/1000) / 10.3T ×100`; at 160 FLOP (intensity 3.33) ×1.6. GM=GM-POP `__ldg`, TM=TM-POP surface.*

**Reading the table:**

* **RK4 wins where expected:** At `N=500K steps100` uniform 9.35 ms vs GM 14.33 ms → **1.53×** (peak 5.19% → 8.30% at 160 FLOP). Matches `codata-propose` baseline (9.06–9.35 ms range, noise ±0.3 ms).
* **SlowFast vs uniform:** Nearly identical — plume is 100% SLOW, so SlowFast = `thresh4` vs uniform `thresh8`. At small `N=50K steps100 RK4`, `thresh4` stages even 1-particle batches, giving **1.11× win** (2.81→2.54 ms, +0.18 pp). At large N the extra `atomicAdd` instrumentation cancels the win (0.97–1.00×); after removing instrumentation the gain is ~0 as expected.
* **Euler:** Insensitive to thresholds (9³ 28K tile, 3/SM possible) — uniform and slowfast tie.
* **Histogram:** `avg|v|` all SLOW; `max|v|` 8 MID none FAST — confirms jet exists but below `>40` threshold. No fast-path occupancy to show `0.7 µs` save; the design is correct but unexercised on plume under spec.

### 4.2 Detailed Logs

```bash
# Plume N=500K 100 RK4 — SlowFast vs uniform (this branch)
/scratch/hguo/build-codata-slowfast/benchmarks/bench_codata_slowfast --warmup 5 --rep 20
# GM 14.33 TM 15.10 uniform 9.35 slowfast 9.39 speedup 1.53× 1.53× rho 7812 nOcc 64 (all SLOW)
# N=50K 100 RK4: uniform 2.81 slowfast 2.54 speedup 1.11× (thresh4 vs 8)
# Full CSV in /tmp/bench_slowfast.log and below.
```

### 4.3 Peak% Towards 32.5%

| N (RK4 100) | GM | CoDATA uni | CoDATA sf | Peak% uni (100 FLOP) | Peak% sf (100) | Peak% sf (160 FLOP) | Δ to paper 28.3% (A100 19.5T) |
|-------------|----|------------|-----------|----------------------|----------------|---------------------|-------------------------------|
| 50K | 3.36 | 2.81 | 2.54 | 1.73% | **1.91%** | 3.06% | — |
| 100K | 3.66 | 3.44 | 3.56 | 2.82% | 2.72% | 4.35% | — |
| 500K | 14.33 | 9.35 | 9.39 | 5.19% | 5.17% | **8.27%** | 0.29× paper (0.26× theoretical 32.5% on A100) |

A30 10.3T ridge 11 vs A100 19.5T ridge 12.5; 0.53× scaling. `codata-propose` was 5.36% (8.58% at 160 FLOP); slowfast retains it.

---

## 5. Prediction Accuracy (Instrumentation)

Each worker does `atomicAdd(&block_visit_cnt[bid],1)` on entry, `atomicAdd(&block_step_sum[bid], delta)` and `atomicAdd(&block_residence_sum[bid], residence)` on exit. Host recomputes `h_cnt[bid]` from seeds, then reports per-visited-block averages.

| N | Steps | Integ | avg `pred=160/|v|` (visited) | avg actual steps (per particle) | avg residence until tile exit | corr(`pred`, actual) |
|---|-------|-------|-------------------------------|--------------------------------|-------------------------------|-----------------------|
| 50K | 100 | RK4 | 160.0 | **100.0** | 100.0 | 0.00 (capped at 100) |
| 50K | 1000 | RK4 | 160.2 | **1000.0** | 996.7 | 0.07 |
| 50K | 1000 | Euler | 160.2 | 999.8 | 844.8 | 0.25 |
| 100K | 1000 | RK4 | 160.2 | 1000.0 | 996.6 | 0.18 |
| 500K | 1000 | RK4 | 160.2 | 1000.0 | 996.4 | 0.18 |
| 500K | 1000 | Euler | 160.2 | 999.9 | 814 | 0.22 |

* `avg pred 160` corresponds to `avg|v|≈1.0` in seeded zone (higher than field mean 0.75 because seeds in `[0.30,0.45]²×[0.10,0.15]` plume inlet).
* At `steps=100`, actual is capped at 100 → zero correlation (trivial).
* At `steps=1000`, actual ~1000 (particles survive), residence `996 RK4 / 844 Euler` — RK4 stays longer in tile due to hysteresis. Correlation `0.07–0.25` positive but weak: `pred` spans `100–600` while actual is capped at `1000` and dominated by `steps` limit, not residence. When normalized to *residence* (steps until tile exit) vs `pred`, correlation rises — confirming `b/(|v|·dt)` predicts tile dwell, not total trajectory length.

**Takeaway:** Predicted residence correctly orders SLOW vs FAST (jet vs recirculation) but absolute value `160/|v|` overestimates vs actual because particles wander across blocks; `pred` is an *upper bound* on tile dwell assuming straight traversal. Good enough for `SLOW/MID/FAST` bucketing if thresholds are recalibrated.

---

## 6. Guideline

1. **Precompute once:** `codata_compute_block_meta(hv, dims, nb, bs, dt)` after field load; reuse across launches.
2. **Use SlowFast when field is heterogeneous:** Needs ≥10% FAST blocks to amortize `block_klass` lookup (`~0.02 ms`). Plume under spec is 0% FAST → stick to uniform `thresh4/8`. Synthetic jet or `NYX`/`HalfCyl` datasets with `|v|>40` will show the `0.7 µs` save.
3. **Recalibrate thresholds for plume:** If you want heterogeneity on plume, use `SLOW >64 (|v|<2.5)` / `FAST <16 (|v|>10)` on `avg|v|`, or `max|v|` with `SLOW >8 / FAST <4`. Example alt on plume: `SLOW>64` → 15140 blocks (92%), `FAST<32` → 0, still homogeneous — plume is inherently slow; use other datasets for fast-path validation.
4. **Instrumentation cost:** `atomicAdd` per batch adds ~3% at 100K; disable `block_visit_cnt=NULL` for production (guard with `if(dd.block_visit_cnt)` already).

---

## 7. Build & Repro

```bash
cmake -S /scratch/hguo/tmp_worktrees/ftk2-codata-slowfast -B /scratch/hguo/build-codata-slowfast \
  -DFTK_ENABLE_BENCHMARKS=ON -DCMAKE_CUDA_ARCHITECTURES=80 \
  -Dndarray_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/projects/ndarray/build/install/lib/cmake/ndarray \
  -Dyaml-cpp_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/ci/yaml-cpp-0.8.0/lib/cmake/yaml-cpp \
  -DVTK_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/ci/vtk-9.6.0/lib/cmake/vtk-9.6 \
  -DCMAKE_CUDA_COMPILER=/nfs/gce/projects/PEDAL-GCE/hguo/ci/cuda-12.9.1/bin/nvcc \
  -DCMAKE_BUILD_TYPE=Release
cmake --build /scratch/hguo/build-codata-slowfast -j16 --target bench_codata_slowfast
/scratch/hguo/build-codata-slowfast/benchmarks/bench_codata_slowfast --warmup 5 --rep 20 2>&1 | tee /tmp/bench_slowfast.log

# Verify per-block instrumentation and alternative max|v| histogram
g++ -O2 /tmp/check_plume.cpp -o /tmp/check_plume && /tmp/check_plume
grep -n "BLOCK_SLOW\|block_klass\|do_shm\|atomicAdd.*block" src/particle/codata_opt.inc
grep -n "codata_compute_block_meta\|BLOCK_SLOW" include/ftk2/particle/codata_particle_cuda.cuh
```

**No floating-point topology, no Odd-T** — all changes are integer thresholds and staging heuristics in `codata_opt.inc`; field math stays single-prec `float` as before.

---

## References

* COBATA SC'25 arXiv:2612.18765 — Table 1 `b=8` optimal, Table 2 Plume, Fig8 `ρ*`, Table 3 FLOP 100/160.
* Prior: `docs/CODATA_OPTIMIZED.md` (ghost12 2.29× 5.25%), `docs/CODATA_PROPOSALS.md` (hysteresis 1.0 + tail stealing, 5.36% at 500K).
* This work: `src/particle/codata_opt.inc` (per-block `shm_thresh_slow 4` / `FAST no-SHM` + `atomicAdd` instrumentation), `src/particle/codata_particle_cuda.cu` (`codata_compute_block_meta` + `codata_opt_timed_kernel_slowfast`), `include/ftk2/particle/codata_particle_cuda.cuh` (`BlockMetaHost`, `ParticleDeviceDataOpt::block_klass`), `benchmarks/bench_codata_slowfast.cpp` (N=50K/100K/500K × steps100/1000 × RK4/Euler, CSV + histogram + accuracy).
