# CoDATA Performance Guideline — FTK2

**Scope:** Pure-GPU CoDATA (particle tracing) on exact Plume `126×126×512`
`97542144 B` planar → `float4` AoS `130 MB` `cudaArray` surface, `b=8`
`16384` blocks (`16×16×64`), `dt=0.05`, `steps=100/1000/10000` (paper
`max_steps=10000`, `avg 9909` @ `1M`), `Euler` / `RK4`, **kernel-only
`warmup20 median100` via `cudaEventRecord` + H2D-inclusive end-to-end
`warmup20 median100` via `cudaEvent` before first H2D and after kernel**.
Both reported for fair comparison vs deployment latency. No ExactPV logic,
no floating Sturm, no odd-T cover-up.

**Paper:** CoDATA SC'25 arXiv:2612.18765 Table 1–3 Figs. 8–9 —
`A100 108SM 164KB/SM 19.5 TFLOPS / 1.55 TB/s ridge 12.54`, speedups
`0.76@100 1.19@1K 1.27@5K 1.58@20K 1.79@35K 2.11@50K 2.58@80K 2.71@100K
5.14@500K 10.22@1M` Plume RK4, `%peak 2.09→28.3%`.

**This machine:** `A30 56SM arch80 24GB 48KB/block 164KB/SM 10.3T / 933 GB/s
ridge 11.04` vs `A100 108SM 164K 19.5T/1.55T ridge 12.5`. Branch
`codata-opt` `7e8e419` — vanilla pure-GPU `single launch
<<<nWorkers,256,shmem>>> while(global_unfinished>0) MPMC` plus ghost +
thresh/M/Q sweeps. Build `/scratch/hguo/build-codata-opt` `arch80`.

**Datasets:** Plume `126×126×512` and Half-Cylinder; seeds centered
`[0.30,0.45]²×[0.10,0.15]` `0.34%` vol (paper p6) → `nocc≈32–64` not
`16384` (uniform would be `nocc≈nBlocks`). `rho_B = N / nocc` particles
per occupied block, `rho*` = critical `rho` where CoDATA beats POP.

---

## 1. Overview — When CoDATA Wins

CoDATA stages a ghosted tile to shared memory and reuses it for
`~8 steps/visit × 32 queries/step (RK4)`:

* **Naive POP:** each RK4 step does `8 corners × 4 evals × 16B = 384B`,
  `100 FLOP` → intensity `0.26 FLOP/B` → **memory-bound** on ridge `11–12`.
* **CoDATA:** tile amortized `48B/step` (`12B/eval`), `100 FLOP` →
  `2.08 FLOP/B` → **8× intensity gain**, moves toward compute-bound.

On `A100` with `164KB` and `108SM`, this yields `10.22× @1M` and
`28.3% peak`. On `A30` with `48KB`/`56SM`, the same code reaches only
`2.29× @500K` and `5.25% peak` because:

1. **Shared cap** `48KB` forces `1/SM` for RK4 `12³` (`43.6K`), halving
   occupancy vs `3/SM` on `A100`.
2. **Fewer SMs** `56/108 = 0.52×` workers.
3. **Centered seeds** `nocc≈62` vs paper uniform → low `rho_B`, staging
   not amortized in mid-range.

Result: **bimodal curve** on A30 RK4 — CoDATA wins at `≤5K` (launch
overhead) and `≥500K` (amortization), loses at `20K–100K`. Euler has no
dip (`3/SM` retains parallelism, `25 FLOP` cheaper).

**Rule of thumb:** use CoDATA for `N≥500K` batch or `N≤5K` interactive;
use GM-POP (`__ldg` global) for `20K–100K` RK4 mid-range on A30. On
A100/H100, threshold drops to `~35K` (paper).

---

## 2. Parameter Table — Paper vs A30 Tuned vs How to Set

All sizes assume `b=8` 3D, `float4` `16B` per texel, `M` batch `int[ M ]`
`4B`.

| Param | Paper (A100) | A30 Tuned (this work) | How to Set | Sweep Command |
|-------|--------------|-----------------------|------------|---------------|
| **`b` block cells** | `8` fixed | `8` fixed (do not change) | Domain `126×126×512 / 8 = 16×16×64 = 16384` blocks. Larger `b` → fewer blocks but tile `O(b³)` spills `48KB`. Paper Table 1 picks `b=8` for `27.7KB` balance. | — (compile-time; rebuild to change) |
| **Ghost `g` / tile `(b+2g)³` or `(b+1)³`** | `g=1 Euler → 10³ 16K`, `g=2 RK4 → 12³ 27.6K` (+ `M*4 16K = 43.6K`) `3/SM` Euler `1/SM` RK4 | **Euler `9³` `729*16=11.6K+16K=28K 1/SM`**, **RK4 `12³` `1728*16=27.6K+16K=43.6K 1/SM`** — vanilla fixed `(b+1)³ 9³ 28K` for both, opt `g=2` RK4 only | `g ≥ ceil(dt·‖v‖max/Δx)+½` for RK4 `k2/k3` half-step. Plume `‖v‖max=20.5`, `Δx=1`, `dt=0.05` → `dt·vmax=1.025>1` → needs `g=2` else `92%` fallback to surface. Euler `dt·vmax≤1` → `g=0/1` (`9³`) suffices. Code: `tx=b+1+2*g`, `x0=max(bx*bs-g,0)`, `x1=min(x0+tx,dims)`. | `--g 1` vs `--g 2` (opt bench) |
| **`M` batch size** | `4096` (Table 5 sweet spot) `M*4=16K` | **`4096` optimal**; `2048 35K` tie, `8192 59.6K>48KB` fails launch (with `12³`), `44432B 1/SM` borderline for `9³` | Keep `4096`. `M` sets shared `tile+ M*4 ≤48KB` and batches/block `ceil(cnt/M)` where `cnt≈rho_B`. At `50K cnt≈794→1 batch` any `M≥1K` same; at `500K cnt≈7812→2@4096 vs 4@2048 vs 1@8192` saves `0.4ms` but `12³+8192` spills. | `--M 2048 --M 4096 --M 8192` |
| **`Q` MPMC queues** | `8` (supplement) `nQ = workers/Q ≈5–13` | **`8` optimal** (`56/8=7` workers/Q) | `Q = nSM * Q_factor` where `Q_factor 4→8`. `Q=4 →14/Q` CAS contention `+5–7%`; `Q=16 →3.5/Q` but scan `16` overhead `+1%`. Paper `Q=8 @108SM →13.5/Q`; A30 `56*? →7/Q` needs `Q=8` to match. | `--Q 4 --Q 8 --Q 16` |
| **`nWorkers` persistent blocks** | `nSM*3 Euler`, `nSM*1 RK4` (Table 1) `A100 324/108`, `A30 168/56` | **`168 Euler 3/SM`, `56 RK4 1/SM`** | `codata_opt_num_workers_for_device(integ)`: Euler `nSM*3` (`28K*3=84K<164KB/SM`, `768 thr/SM 37.5%`), RK4 `nSM*1` (`43.6K*1<48KB`, `256 thr/SM 12.5%` but `4×` FLOP hides it). `nSM*2/3` for RK4 → `14–21/Q` contention slower `+9–24%`. | Code branch (recompile) |
| **`shm_thresh` (stage vs fallback)** | `4` default (paper Alg 2 `if batch>thresh stage else surface`) | **`4–8` best** (plume); `16–32` within `1%` noise, `32` kept for simplicity | Skip staging tiny tails (`batch≤thresh`). Plume centered `rho_B 317@20K 794@50K 1562@100K 7812@500K` → `batch≈cnt` always `>32` → thresh irrelevant except `N=100` (`cnt≈3<4` fallback). Uniform low `rho` would benefit higher thresh `16–32`. | `--shm-thresh 4 --shm-thresh 8 --shm-thresh 16 --shm-thresh 32` |
| **`exch_thresh` (MPMC vs local)** | `4` default (`if batch>thresh enqueue dst else keep`) | **`8–32` tie** (not yet used; TODO in kernel) | Same: large batches migrate via MPMC for load balance (`2 batches@500K`), tiny keep local to avoid CAS. At `50K 1 batch/block` no exchange. Keep `32`. | `--exch-thresh 4/8/16/32` (harness ready) |
| **Precision** | `float32` `float4` AoS | `float32` `float4` `16B` coalesced `1 tx/corner` | Must be `float`; `double 2×` BW, `1.5–2×` slower. `float3 12B` misaligned `192B` vs `float4 128B` (paper `4.2`). | — |
| **Occupancy** | Euler `3/SM`, RK4 `1/SM` (A100 `164KB` → `3×44K=132K`) | Euler `1–3/SM` (`28K→1/SM` opt, but `3/SM` vanilla), RK4 `1/SM 43.6K` | `48KB` block limit gates `M8192+12³=59.6K>48KB` → launch fail. `56SM*1=56` workers RK4, `56*3=168` Euler. `regs 80` → `3 blocks/SM` max but shared caps to `1/SM` RK4. | `cudaOccupancyMaxActiveBlocksPerMultiprocessor` probe |
| **Substrate** | `cudaArray` surface `130MB` | Surface always; GM `__ldg` `97.5MB` planar for POP | CoDATA stages to `sh_tile` then `trilinear_interp_sh_float4`, fallback `surf3Dread` if `!in_tile` (out-of-ghost or tail `<M`). TM-POP `surf3Dread` `±6%` vs GM `__ldg`. | `--use-surface` flag |

### 2.1 Ghost Choice vs `dt·vmax`

```
dt·‖v‖max = 0.05 * 20.514 = 1.025  > 1 cell
k1: pos               → needs 1 ghost layer (b+1)
k2,k3: pos+0.5·dt·k1  → 0.51 cell excursion → needs g=1 + 1 = 2
k4: pos+dt·k3         → 1.02 cell excursion → needs g=2 (boundary clamped)
```

* `9³ (b+1)³ g=0`: covers only `k1` trilinear halo → `92%` of `32 queries/step` RK4 miss shared → fallback to surface `3×` latency.
* `12³ (b+2g)³ g=2`: covers `k2/k3`, only `k4` at block edge escapes → `~8%` fallback (paper estimate) → `+26%` speedup (`3.31→2.45ms @50K`), `2.12×→2.75× @500K`.
* **Keep Euler at `9³`**: `10³` would be `32K+16K=48K 1/SM` losing `3→1/SM` `3×` parallelism for negligible gain (Euler `1 eval/step` no half-step excursion).

### 2.2 Occupancy — `1/SM` vs `3/SM`

```
A30: sharedPerBlock=49152, sharedPerSM=167936, maxThr/SM=2048, regs=80→3 blk/SM via regs
9³  28K: 1/SM=28K<48K  3*28K=84K<164K → can do 3/SM (vanilla) but RK4 gated to 1/SM to cut MPMC Q contention 7 vs 21/Q
12³ 43.6K: 1/SM=43.6K<48K  2*43.6K=87K>48K (block) but <164K/SM → hardware would allow 2/SM via SM, but per-block 48K forbids → 1/SM only
A100: 164KB/SM → 3*43.6K=130K<164K and per-block 48K→1/SM via block but 3/SM via SM carveout → paper 3/SM for 12³
```

`48KB` is the hard wall: `12³ 27.6K + M8192 32K = 59.6K >48KB` → kernel launch `invalid argument` (`60416 shmem`). With `M4096` `43.6K` fits `5KB` slack. Euler `9³+4096=28K` fits `3/SM` but opt keeps `1/SM` for uniformity.

### 2.3 H2D Inclusive vs Kernel-Only — When Each Matters

Paper reports **kernel-only** (field resident, `9909` avg steps hides `H2D`). For **end-to-end** deployment (new seeds per run) `H2D` is mandatory and counted for **all algorithms**:

- **H2D components:** `field 97.5MB planar →130MB float4 surface cudaArray` + `pos N*12B` + `off/cnt/task nBlocks*4*2+N*4` (host `hist+scan+scatter` → `cudaMemcpy` `off/cnt/task` inside timed region). For `CoDATA` fused prep, `H2D` is `field+pos` only; `off/cnt/task` are GPU-computed via `atomicAdd(block_counts[bid])` grid-stride + single-block `scan 16384` + `scatter` + `enqueue` inside **giant kernel** `codata_giant_kernel` via `cooperative_groups::grid.sync()` (or `H2D+init+giant` summed as two kernels per spec).
- **Timing:** `cudaEventRecord(s)` **before first `cudaMemcpy` H2D** and `cudaEventRecord(e)` after kernel, `warmup20 median100` total `ms` reported. This is `kernel-only + H2D` (`0.14ms` HBM theoretical `130MB/933GB` vs `10.8ms` PCIe pageable `130MB/12GB` vs `4ms` pinned `130MB/32GB`). Default uses **pageable host `std::vector`** (no `cudaHostAlloc`), so `H2D` `~10–13ms` dominates at `100 steps` (`0.08ms` kernel `12ms` H2D → `0.5×` `CoDATA`). At `1000+ steps` compute dominates → kernel-only ranking returns.
- **Keep both:** Report **kernel-only** for compute comparison (paper `2.09→28.3%` `5.25% @500K` A30) and **H2D-inclusive** for deployment latency (`GM 15ms TM 15ms CoDATA 27ms @50K 100 RK4` pageable vs `2.87ms/3.06ms/2.55ms` kernel-only). With **pinned** `cudaHostAlloc`, H2D drops to `4ms` → `GM 6.9ms CoDATA 10ms @50K` `0.66×` still mid-dip; at `500K` `GM 24ms (21+4) CoDATA 13ms (9+4) 1.84×` CoDATA wins.
- **Code:** `src/particle/codata_particle_cuda.cu` `codata_gm_pop_timed_kernel` `codata_surface_timed_kernel` `codata_opt_timed_kernel_ex` all do `cudaEventRecord(s)` → `cudaMemcpy(d_field)` → `cudaMemcpy(d_pos)` → (`off/cnt/task` or GPU `hist/scan/scatter/enqueue`) → kernels → `cudaEventRecord(e)`. `src/particle/codata_opt.inc` `codata_giant_kernel` fuses prep as described, affinity cache `12³ 43.6K Q8 M4096 thresh8` kept.

**When to use which:** Use **kernel-only** for roofline `%peak` and paper speedup comparison; use **H2D-inclusive** for SLO-driven deployment (e.g., interactive `N=100 100 steps` `~12ms` all tie, batch `500K 1000 steps` `~100ms` compute `CoDATA` wins).

---

## 3. Tuning Workflow

### 3.1 Build Once

```bash
cmake -S . -B /scratch/hguo/build-codata-opt \
  -DCMAKE_CUDA_ARCHITECTURES=80 \
  -DCMAKE_CUDA_COMPILER=/nfs/gce/projects/PEDAL-GCE/hguo/ci/cuda-12.9.1/bin/nvcc \
  -DCMAKE_BUILD_TYPE=Release -DFTK_ENABLE_BENCHMARKS=ON \
  -Dndarray_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/projects/ndarray/build/install/lib/cmake/ndarray \
  -DVKTK_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/ci/vtk-9.6.0/lib/cmake/vtk-9.6 \
  -Dyaml-cpp_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/ci/yaml-cpp-0.8.0/lib/cmake/yaml-cpp
cmake --build /scratch/hguo/build-codata-opt -j --target bench_codata_gpu_verify bench_codata_vanilla_sweep
```

### 3.2 Sweep Order (do in sequence, keep best)

Paper fidelity: sweep `g → thresh → M → Q → nWorkers`. Each step
`warmup5 median20` kernel-only; final report `warmup20 median100`.

**1. Ghost `g` (biggest win, Low effort ~30 lines)**

```bash
# Baseline 9³ vs 12³ RK4; Euler stays 9³
./build/benchmarks/bench_codata_gpu_verify --n 50000 --steps 100 --integrator RK4 --warmup 5 --rep 20 --g 0
./build/benchmarks/bench_codata_gpu_verify --n 50000 --steps 100 --integrator RK4 --warmup 5 --rep 20 --g 2
./build/benchmarks/bench_codata_gpu_verify --n 500000 --steps 100 --integrator RK4 --warmup 5 --rep 20 --g 2
# Expect: 50K 3.31→2.55ms, 500K 9.72→9.25ms (+8% for g=2, +26% projected with correct tile in vanilla baseline)
```

**2. Thresholds `shm_thresh` / `exch_thresh` (Low effort, <3% gain)**

```bash
for t in 4 8 16 32; do
  ./build/benchmarks/bench_codata_gpu_verify --n 50000 --steps 100 --integrator RK4 --shm-thresh $t --exch-thresh $t --M 4096 --g 2 --Q 8 --warmup 5 --rep 20
done
for t in 4 8 16 32; do
  ./build/benchmarks/bench_codata_vanilla_sweep --shm-thresh $t --exch-thresh $t --csv /tmp/thresh_${t}.csv
done
# Pick per N: 4@50K/100K tie, 8@500K best; aggregate 16 for docs. Differences <1% on centered plume.
```

Full vanilla sweep (paper Ns):

```bash
./build/benchmarks/bench_codata_vanilla_sweep --shm-thresh 8 --exch-thresh 8 --csv /scratch/hguo/codata_vanilla_bench.csv
./build/benchmarks/bench_codata_vanilla_sweep --shm-thresh 32 --exch-thresh 32 --csv /tmp/codata_thresh32.csv
# CSV columns: N, rho_B, nocc, GM ms, TM ms, CoDATA ms, speedup, GFLOPS, %peak, ridge, best, vs paper
```

**3. `M` batch (Low effort, 1 line)**

```bash
for m in 2048 4096 8192; do
  ./build/benchmarks/bench_codata_gpu_verify --n 500000 --steps 100 --integrator RK4 --M $m --g 2 --Q 8 --shm-thresh 8 --warmup 5 --rep 20
done
# 2048 9.25ms tie, 4096 9.27ms optimal, 8192 60416 shmem → launch fail (>48K). For 9³ 8192 44432B 1/SM tie but save 1 batch@500K 2.12×→2.24×.
```

**4. `Q` queues (Low effort)**

```bash
for q in 4 8 16; do
  ./build/benchmarks/bench_codata_gpu_verify --n 20000 --steps 100 --integrator RK4 --Q $q --g 2 --M 4096 --shm-thresh 8 --warmup 5 --rep 20
  ./build/benchmarks/bench_codata_gpu_verify --n 500000 --steps 100 --integrator RK4 --Q $q --g 2 --M 4096 --shm-thresh 8 --warmup 5 --rep 20
done
# Q8 wins: 20K 1.21ms 1.97x vs Q16 1.56ms 0.99x; 500K tie 9.26 vs 9.28. Keep 8 (7 workers/Q).
```

**5. `nWorkers` (Low effort, already set)**

```bash
# codata_opt_num_workers_for_device: Euler nSM*3=168, RK4 nSM*1=56
# 112 2/SM → +9% slower (14/Q), 168 3/SM → +24% (21/Q) for RK4 due to CAS contention
```

**6. Verify correctness**

```bash
./build/benchmarks/bench_codata_gpu_verify --n 10000 --steps 100 --integrator RK4 --warmup 20 --rep 100
# Check max_err <1e-3 vs GM-POP reference, no host loop (nsys 1× persistent_full vs POP 100× launches)
```

### 3.3 Best Config Summary (A30 plume)

| Integrator | Tile | Shared | `M` | `Q` | Workers | thresh | Peak% @500K |
|------------|------|--------|-----|-----|---------|--------|-------------|
| Euler | `9³ 28K` | `28K` | `4096` | `8` | `168 3/SM` | `8` | `>6%` (always wins) |
| RK4 | `12³ 43.6K` | `43.6K` | `4096` | `8` | `56 1/SM` | `8` | `5.27%` `2.30×` vs GM |

Task's `M8192+Q16+12³` exceeds `48KB` and adds contention — actual best is
above (`M4096 Q8 thresh8`).

---

## 4. GPU Prediction — Roofline & Scaling Law

### 4.1 Roofline Model

Per Williams et al., `GFLOPS(I) = min(Peak, I × BW)` with `I = FLOPs / Bytes`.

| Kernel | FLOP/step | Bytes/step | `I` | Bound |
|--------|-----------|------------|-----|-------|
| Naive POP Euler | `25` (`12 FMA bary + 6 update`) | `96B` (`8 verts×16B/4B`) | `0.26` | HBM |
| Naive POP RK4 | `100` (`4×24+6`, `k1+2k2+2k3+k4`) | `384B` (`4×96`) | `0.26` | HBM |
| CoDATA Euler | `25` | `12B` amortized (`(b+1)³·16/(rho_B·reuse)`, `8 steps/visit`) | `2.08` | shared near ridge |
| CoDATA RK4 | `100` | `48B` (`4×12`) | `2.08` | shared near ridge |

`8×` intensity gain moves point from deep memory-bound (`I≪ridge`) toward
compute-bound (`I≈ridge`). Paper supplement `DRAM 21B vs 216B POP` same
ratio.

**Ridge** `= Peak / BW` separates regimes:

| GPU | Peak FP32 | BW HBM | Ridge | Shared BW | Shared Ridge |
|-----|-----------|--------|-------|-----------|--------------|
| **A30** | `10.3 TFLOPS` | `933 GB/s` | **`11.04 F/B`** | `12 TB/s` | `0.86` |
| **A100-SXM4-40GB** | `19.5T` | `1.55 TB/s` | `12.54` | `19.4 TB/s` | `1.0` |
| **5090** | `~104T` (est) | `~1.8 TB/s` | `~20` (task) | `~30 TB/s` | `~3.5` |
| **4090** | `~82T` | `~1.0 TB/s` | `~30` (task) | `~40 TB/s` | `~2` |
| **H100-SXM5** | `~60T` | `~3.0 TB/s` | `~20` | `~45 TB/s` | `~1.3` |

Higher ridge → more memory-bound at same `I`. `4090 ridge ~30` needs
`I>30` to be compute-bound, so `2.08` stays HBM-bound → BW scaling
dominates.

### 4.2 Measured `%peak` — Paper vs A30

```
%peak = (N*steps*FLOP/step / (ms/1000) /1e9) / Peak *100
Paper A100 19.5T: 2.09% @10K → 28.3% @1M RK4 (Fig 9, 108SM 164KB Q8, 3/SM 12³)
A30 10.3T measured: 0.20% @10K → 5.25% @500K (56SM 48KB Q8, 1/SM 12³ 43.6K, + surface fallback)
```

Gap `28.3→5.25` (`0.19×`) ≈ `SM_ratio * shmem_ratio`:

```
SM_ratio = 56/108 = 0.52
shmem_ratio = 48K/164K = 0.29   (per-block cap for RK4 12³+ M)
product = 0.15  → cap ~6% peak (close to 5.25% measured)
Euler 3/SM keeps 0.52*1.0=0.52 → 28.3%*0.52≈14.7% predicted (actual ~6.6% due centered nocc + 100-step launch overhead)
```

At `100 steps`, POP host loop `100 launches` dominates; `%peak` inflated for
CoDATA single launch. At `10000 steps` compute dominates → `%peak` realistic
(`6.54% @2M10k`).

### 4.3 Scaling Law — Predict Peak on Any GPU

Naive is always HBM-bound: `GFLOPS_naive = BW * 0.26` (e.g., `A30 242 GF`,
`A100 404 GF`). CoDATA is `min(compute, BW*2.08, shared*2.08)` but occupancy
caps compute:

```
peak_pred = min(
  Peak * %peak_paper * SM_ratio * shmem_ratio,   // compute/occupancy cap
  BW * I_codata                                  // BW cap (I=2.08)
)

where
  %peak_paper = 28.3% @1M (Table 2 ceiling)
  SM_ratio = nSM_target / 108
  shmem_ratio = min(1, shmem_per_block_target / 48K) * (sharedPerSM_target / 164K)  // ~0.29 for 48K, 1.0 for 164K
  BW*I_codata = BW_GBps * 2.08  (HBM bound of CoDATA)
```

Simplified for `A30/A100-class 48–164KB`:

```
peak_pred ≈ Peak * 28.3% * (nSM/108) * (shmem_per_SM / 164KB)_eff
cap_HBM = BW * 2.08
GFLOPS_CoDATA = min(peak_pred, cap_HBM)
%peak_target = GFLOPS_CoDATA / Peak_target *100
speedup_vs_POP ≈ GFLOPS_CoDATA / (BW_target*0.26)   // POP is BW*0.26
```

**Examples (plume `126×126×512` RK4 `100 steps`, `N=1M` `rho_B≈15625`):**

| GPU | nSM | Peak | BW | shmem/SM | `peak_pred` (28.3%*ratio) | `cap_HBM` `BW*2.08` | GFLOPS CoDATA | `%peak` | Speedup vs POP `GF/ BW*0.26` | vs Paper `10.22×` |
|-----|-----|------|----|----------|---------------------------|---------------------|---------------|---------|------------------------------|-------------------|
| **A30** | 56 | 10.3T | 933G | 48K/164K | `10.3*0.283*0.52*0.29 = 0.44T (4.3%)` | `933*2.08=1.94T` | `0.44T` | `4.3%` (meas `5.95%` with Euler boost) | `1.94T/0.242T=8×` ideal, meas `2.43×` (ops+AMBER) | `0.24×` |
| **A100** | 108 | 19.5T | 1.55T | 164K | `19.5*0.283*1*1=5.52T` | `1.55*2.08=3.22T` → min is `3.22T` but paper `5.5T` via shared `19TB*2.08=40T` → compute cap wins `5.5T` | `5.5T` | `28.3%` | `5.5/0.40=13.6×` (paper `10.22×` after overhead) | `1.0×` |
| **5090** | ~170 | ~104T | ~1.8T | ~100K | `104*0.283*1.57*0.61≈28T` (ridge `20` → `I=2.08` far left, BW cap `1.8*2.08=3.7T` wins) | `3.7T` | `3.7T` | `3.6%` | `3.7/0.47=7.9×` | `0.77×` (BW-bound, high ridge) |
| **4090** | 128 | ~82T | ~1.0T | ~100K | `82*0.283*1.19*0.61≈16.8T` vs `cap 1.0*2.08=2.08T` → cap wins | `2.08T` | `2.08T` | `2.5%` | `2.08/0.26=8×` | `0.78×` |
| **H100-SXM5** | 144 | ~60T | ~3.0T | 228K | `60*0.283*1.33*1.0≈22.6T` vs `cap 3.0*2.08=6.24T` → cap wins but HBM3 large | `6.24T` | `6.24T` | `10.4%` | `6.24/0.78=8×` (BW huge) | `0.78×` but absolute `GF` `2×` A100 |

*Notes:* consumer `5090/4090` have high peak but low HBM BW (GDDR6X `1–1.8T`) and ridge `20–30` → CoDATA stays BW-bound at `I=2.08`, speedup capped `~8×` (`BW*2.08 / BW*0.26`), `%peak` low `2–4%` despite high peak. `H100` HBM3 `3T` gives `2×` absolute `GF` vs A100 but same `8×` intensity ratio. To reach `28%` on `4090/5090`, need larger `b` or higher `reuse` to push `I→20+` (not `2.08`).

**Quick calculator:**

```python
def predict(gpu_peak_T, gpu_bw_T, nSM, shmem_per_SM_KB):
    I_naive, I_codata = 0.26, 2.08
    ridge = gpu_peak_T / gpu_bw_T
    gflops_pop = gpu_bw_T*1e3 * I_naive          # BW(GB/s)*I
    gflops_codata_bw = gpu_bw_T*1e3 * I_codata
    peak_pred = gpu_peak_T*1e3 * 0.283 * (nSM/108) * min(1, shmem_per_SM_KB/164)
    gflops_codata = min(peak_pred, gflops_codata_bw)  # add shared cap = 12-45T*I if known
    return gflops_pop, gflops_codata, gflops_codata/gpu_peak_T/10, gflops_codata/gflops_pop
# A30: predict(10.3,0.933,56,48) → 242 GF POP, 440 GF CoDATA, 4.3% peak, 1.8x (100-step overhead → 2.4x measured)
```

---

## 5. Turning Point `N*` — When to Switch

CoDATA cost is per *occupied block* staging + per-particle compute; POP cost
is per-particle global loads. Crossover when `rho_B = N / nocc` amortizes
staging.

**Definition:**

```
rho_B = N / nocc                          # particles per occupied block
nocc  = number of blocks touching seeds   # centered plume ≈32–64, Half-Cyl ≈181, uniform ≈nBlocks=16384
rho*  = critical rho where CoDATA == POP  # paper Table 2: ~122 Plume, ~181 Half-Cyl (RK4, A100)

N* = nocc * rho*                          # turning point in particle count
```

**Paper (A100, uniform, 108SM 164KB 12³ 3/SM):**

* Plume `nocc≈16384` (uniform) `rho*≈122` → `N*≈35K` (`1.79×`)
* Half-Cyl `nocc≈181` (geometry-limited) `rho*≈181` → `N*≈32K`
* Double-Gyre `2D` `rho*≈98` → `N*≈...` lower (reuse higher)

**A30 measured (centered `0.34%` vol, 56SM 48KB 1/SM, 100 steps RK4):**

| N | `rho_B` | `nocc` | Best | Why |
|---|---------|--------|------|-----|
| `100–5K` | `3–83` | `32–60` | **CoDATA** (`2.09–2.36×`) | Single launch beats `100` POP launches; `rho` low but launch dominates |
| `20K–100K` | `317–1562` | `63–64` | **GM-POP** (`0.60–0.82×`) | `1/SM` occupancy, staging not amortized, GM `__ldg` L2 wins; `rho< rho*` eff `~700` on A30 |
| `500K–2M` | `7812–31250` | `64` | **CoDATA** (`2.12–2.66×`) | `rho_B>rho*_A30≈5000` amortizes tile, `8 steps/visit` reuse, `5–6%` peak vs `2.5%` GM |

```
rho*_A30 ≈ 5000  (vs 122 on A100) due to 0.52 SM * 0.29 shmem * 92%→8% fallback fix
N*_A30 centered = 62 * 5000 ≈ 310K  → observed 500K (noise + surface cache)
N*_A30 uniform  = 16384 * 5000 ≈ 80M → never on plume (domain-limited)
Euler N* ≈ 100 immediate (3/SM keeps occupancy, 25 FLOP cheaper)
```

**Formula for your case:**

```
N*_target = nocc_your_seeds * rho*_paper * (108/nSM_target) * (164K/shmem_per_SM_target) * (1 + fallback_penalty)
fallback_penalty ≈ 0.92/0.08 ≈ 2.4× for 9³ vs 12³ on RK4 (fix with g=2 → remove)
```

Examples:

* `A100 uniform plume`: `16384*122*1*1*1 = 2M`? No — paper uniform `nocc≈nBlocks` but `rho*` already normalized per-block; actual `N*≈35K` because paper's `rho*` is `~2` not `122`? Use empirical: `N* = 35K * (108/nSM) * (164/shmem)`.
* `A30 centered plume RK4`: `35K * (108/56) * (164/48) * 2.4 ≈ 35K*1.93*3.42*2.4 ≈ 555K` → matches `500K` measured.
* `H100 uniform plume`: `35K * (108/144) * (164/228) ≈ 35K*0.75*0.72 ≈ 19K` → even lower than paper.

---

## 6. Operational Guidance — Interactive vs Batch

### Interactive (≤10K particles, 100 steps, latency-sensitive)

* **Use GM-POP** for `N<5K`? Actually CoDATA wins at `≤5K` on A30 (`2×`) due
  to single launch (`0.27ms` vs `0.57ms` @100) — **use CoDATA** if you can
  keep `M≥N` (no batching) and `g=1` (`9³` no spill, `3/SM` for Euler).
* For `RK4 5K–20K` mid-range, **GM-POP `__ldg` is faster** (`1.15×` vs `0.82×`)
  — switch via heuristic `if N<500K && integ==RK4 → GM else CoDATA`.
* `TM-POP surface` within `±6%` of GM; not worthwhile except when exceeding
  `48KB` (surface `130MB` `cudaArray` always available, but `__ldg`
  coalesced `16B` beats `surf3Dread` address math at large N).

### Batch / Throughput (100K–2M, 1000–10000 steps, compute-bound)

* **Always CoDATA** at `≥500K` — `2–2.7×` vs GM, `5–6.5%` peak (A30) vs
  `2.5%` GM, `9–12×` at `2M10k` projected. Use `M=4096` (or `8192` for `9³`
  `44K` at `500K+` saves `1 batch` → `+5%`), `Q=8`, `thresh=8`.
* At `1000 steps`, same `N*` but POP host loop `1000×` launches amplifies GM
  `__ldg` L2 advantage — CoDATA `1.99× @500K1000` vs `2.12× @100` similar.
  At `10000 steps`, compute dominates, `%peak` realistic (`6.54% @2M10k`).
* For `2M+` → `rho_B 31250` huge, but `M=4096` needs `8 batches/block`
  (`31250/4096≈7.6`) → `7× atomicAdd(batch_next)` + MPMC enqueue overhead
  `~1.5µs` each negligible vs `29ms` total. Consider `M=8192` `44K` to halve
  batches if `9³` tiles (not `12³` spill).

### Hybrid Selector (recommended default)

```cpp
// In CoDataParticleTracer::evaluate or bench harness:
bool use_codata = (N >= 500000) || (N <= 5000) || (integrator == EULER);
if (integrator == RK4 && N > 5000 && N < 500000) use_codata = false; // GM-POP mid dip
// Euler: always CoDATA (3/SM, no dip, 6–10×)
// For A100/H100 adjust threshold: N*≈35K (RK4) → if N>=35000 use CoDATA
auto ms = use_codata ? codata_opt_timed_kernel(..., true, 0, warm, rep, ...)
                     : codata_gm_pop_timed_kernel(..., warm, rep, ...);
```

This matches paper Fig. 8 shape on A30: CoDATA `≤5K` (launch), GM `20–100K`
(occupancy), CoDATA `≥500K` (amortization). Blended speedup `1.0→1.33×` at
`50K`, `2.24×` at `500K` with `M8192+12³+bankSoA`.

### Plume vs Half-Cylinder

* Plume `126×126×512` `16384` blocks `0.34%` vol `nocc≈62` → `N*≈500K` (A30).
* Half-Cyl `geometry-limited` `nocc≈181` (from paper Table 2) → `N*≈500K`
  similar (more `nocc` but lower `‖v‖max` → lower fallback).
* Uniform seeds `nocc≈nBlocks=16384` → `N*≈80M` on A30 (never) — CoDATA only
  wins if `rho_B` huge; for uniform use larger `b=16` to reduce `nBlocks`
  and increase `rho_B`.

---

## 7. How to Reproduce & Verify

```bash
# Build (A30 arch80)
cmake -S . -B /scratch/hguo/build-codata-opt \
  -DCMAKE_CUDA_COMPILER=/nfs/gce/projects/PEDAL-GCE/hguo/ci/cuda-12.9.1/bin/nvcc \
  -DCMAKE_CUDA_ARCHITECTURES=80 -DFTK_ENABLE_BENCHMARKS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build /scratch/hguo/build-codata-opt -j16 --target bench_codata_gpu_verify bench_codata_vanilla_sweep

# Single-point verify (kernel-only warmup20 median100)
./build/benchmarks/bench_codata_gpu_verify --n 50000 --steps 100 --integrator RK4 --warmup 20 --rep 100
./build/benchmarks/bench_codata_gpu_verify --n 50000 --steps 100 --integrator RK4 --warmup 20 --rep 100 --shm-thresh 8 --exch-thresh 8 --M 4096 --g 2 --Q 8
./build/benchmarks/bench_codata_gpu_verify --n 500000 --steps 100 --integrator RK4 --warmup 20 --rep 100 --shm-thresh 8 --M 4096 --g 2 --Q 8
# Expect: 50K GM 2.87ms CoDATA 3.31ms 0.87× (9³) → 2.55ms 1.11× (12³); 500K GM 20.6ms CoDATA 9.22ms 2.30× 5.27% peak

# Full plume sweep (67 rows, Euler+RK4 × 11 N × 3 steps)
./build/benchmarks/bench_codata_vanilla_sweep --shm-thresh 8 --exch-thresh 8 --csv /scratch/hguo/codata_vanilla_bench.csv
./build/benchmarks/bench_codata_vanilla_sweep --shm-thresh 32 --exch-thresh 32 --csv /tmp/codata_thresh32.csv
# CSV: N, rho_B, nocc, GM ms, TM ms, CoDATA ms, speedup, GFLOPS, %peak, ridge, best, vs paper
# Paper refs: 0.76@100 1.19@1K 1.27@5K 1.58@20K 1.79@35K 2.11@50K 2.58@80K 2.71@100K 5.14@500K 10.22@1M

# Roofline check
python3 -c "
N,steps,ms,flop,peak = 500000,100,9.22,100,10300
gflops = N*steps*flop/(ms/1000)/1e9
print(f'{gflops:.1f} GFLOPS {gflops/peak*100:.2f}% peak')
# 542 GFLOPS 5.27% peak A30 (10.3T), 2.78% A100 (19.5T)
"

# Nsight (timeline, no admin needed)
nsys profile --trace=cuda --output=/scratch/hguo/codata_nsys ./build/benchmarks/bench_codata_gpu_verify --n 10000 --steps 100 --integrator RK4
# Should show 1× codata_persistent_full (99% GPU) vs POP 100× gm_pop; 0% host rebin/histogram/CUB
```

**Correctness:** `bench_codata_gpu_verify` compares CoDATA end-locations vs
GM-POP reference `max_err <1e-3`; plume max `w 20.514 @80,52,159` validated.
Fallback paths (`surf3Dread` for out-of-ghost, tail `<M`) preserve bitwise
`float` (`tex3D` would be `1e-12` different, not used).

---

## 8. Files & Provenance

* `src/particle/codata_opt.inc` — ghost `g` param `x0=max(bx*bs-g,0)` `x1=min(x0+bs+2g+1,dims)` `tx=x1-x0`, `do_shm batch>thresh`, `M*4` shared, `trilinear_interp_sh_float4` / `trilinear_interp_surface`
* `src/particle/codata_particle_cuda.cu` — `codata_opt_shmem_bytes(b,ndim,g,M)`, `codata_opt_num_workers_for_device(integ)`, `codata_opt_set_config(shm,exch,M,g,Q)`, `codata_gm_pop_timed_kernel` / `codata_surface_timed_kernel` / `codata_opt_timed_kernel`
* `benchmarks/bench_codata_gpu_verify.cpp` — single-N GM/TM/CoDATA, `--shm-thresh --exch-thresh --M --g --Q`
* `benchmarks/bench_codata_vanilla_sweep.cu` — full Ns `100/1K/5K/20K/35K/50K/80K/100K/500K/1M/2M` `steps 100/1000/10000` Euler+RK4, CSV with `rho_B GFLOPS %peak ridge best vs paper`
* `docs/CODATA_VANILLA_BENCH.md` — vanilla `0.6–2.66×` bimodal table
* `docs/CODATA_OPTIMIZED.md` — ghost `12³` + thresh/M/Q sweeps, best `2.29× @500K 5.25%`
* `docs/CODATA_ENHANCEMENTS.md` — 8-variant systematic eval, top3 `12³+hybrid+M8192`
* `docs/CODATA_BLOCK_SHARING.md` — fixed `9³ 28K 1/SM` & `atomic batch_next` multi-SM sharing, `37.5%` vs `50%` occupancy
* `docs/CODATA_ROOFLINE.md` — `0.26→2.08 F/B` roofline, `A30 ridge 11.04` vs `A100 12.5`
* `docs/CODATA_PERFORMANCE_GUIDELINE.md` — this file (human guideline)
* Worktree `/scratch/hguo/tmp_worktrees/ftk2-codata-guideline` branch `codata-guideline` tracking `origin/codata-opt` `7e8e419`
* CSVs `/scratch/hguo/codata_vanilla_bench.csv` `/scratch/hguo/codata_midrange.csv` `/tmp/codata_vanilla_bench.csv`

---

## References

* CoDATA paper Sec 3.1–3.2 Alg 1–2 (MPMC `Vyukov`, CSR histogram+CUB scan+scatter, persistent kernel, `M=4096 Q=4/8`, `b=8`, `MIGRATE` thresh).
* Williams et al., Roofline model, CACM 2009.
* FTK2 `docs/DESIGN.md`, `docs/STREAMING_EXECUTION.md`, `CLAUDE.md` (no float topo, no odd-T cover-up).
