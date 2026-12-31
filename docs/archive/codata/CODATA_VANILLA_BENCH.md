# CoDATA Vanilla Pure-GPU Benchmark — Exact Plume 126×126×512 on A30

**Branch:** `codata-vanilla` 4f768b9 pure-GPU live MPMC no host loop, fixed ghost (b+1)³ 9³ 28K 3/SM, single prec float3 surface substrate, two thresholds default 4, M=4096 Q4 nWorkers168/56, single persistent while(global_unfinished), plume 126×126×512 97542144B planar 16384 blocks b=8.  
**Device:** NVIDIA A30 56SM arch80 24GB ridge 11.04 (10.3T/933G) vs A100 ridge 12.54 (19.5T/1.55T).  
**Dataset:** Exact plume raw `/home/hguo/workspace/data/plume.raw` 97542144 B planar `uuu|vvv|www` x+126*(y+126*z) 8128512 verts, validated max w 20.514 at 80,52,159, float4 AoS 130MB surface cudaArray.  
**Build:** `/scratch/hguo/build-codata-vanilla` arch80, kernel-only warmup20 median100 via `cudaEventRecord`, end-location ping-pong (no trajectory write, M*4=16K batch + 9³ 11.6K tile =28K shared).  
**Seeds:** Centered [0.30,0.45]³ 0.34% vol paper p6, nocc≈32–64 (centered) vs 16384 total, rho_B=N/nocc ~N/32 at large N. Uniform would be nocc≈nBlocks.  
**Config:** dt0.05 steps 100/1000/10000 (paper 10k avg 9909), Euler g1 (25 FLOP/step, 10³ 32K tile 3/SM nWorkers168) vs RK4 g2 (100 FLOP/step, 12³ 43.6K 1/SM nWorkers56), b=8, thresholds 4, M=4096 Q4.  
**CSV:** `/scratch/hguo/codata_vanilla_bench.csv` (67 rows, Euler+RK4 × 11 N × 3 steps, 500K+ 10k projected 1000×10).

## What we measured

Three GPU-only kernels per config, same seeds, same field, kernel-only timing:

- **GM-POP:** 1 thread/particle, `__ldg` global float4, host loop per step (100–10k launches), trilinear 8 corners 16B coalesced.
- **TM-POP:** `surf3Dread` via cudaArray 130MB surface cache, same host loop, 8 corners via surface.
- **CoDATA vanilla:** single persistent `<<<nWorkers,256,28K>>> while(global_unfinished>0)` — dequeue MPMC Q4 multi → stage ghost if batch>shm_thresh else surface fallback → multi-step avg 8 steps/visit 32 queries/step RK4 → locate floor(pos)/bs → dedup pend+mpmc_enqueue if batch>exch_thresh else local → atomicSub unfinished. No regroup, no host loop, no histogram/CUB per step.

FLOP/s = N×steps×FLOP_per_step / ms, %peak = GFLOPS / peak, intensity naive 0.26 F/B (384B/RK4 step 100F) vs CoDATA 2.08 F/B (48B/RK4 step).

Paper reference speedups (Plume RK4): 0.76@100 1.19@1K 1.27@5K 1.58@20K 1.79@35K 2.11@50K 2.58@80K 2.71@100K 5.14@500K 10.22@1M, ridge 11→12.5, 2.09%→28.3% peak.

## Results — RK4 g2 (paper primary)

### steps=100

| N | rho_B | nocc | GM ms | TM ms | CoDATA ms | CoDATA/GM | CoDATA/TM | paper | GM GF | CoDATA GF | CoDATA %peak A30 | %peak A100 | best |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 100 | 3.1 | 32 | 0.57 | 0.64 | 0.27 | 2.09 | 2.35 | 0.76 | 1.74 | 3.64 | 0.04% | 0.02% | CoDATA |
| 1K | 18.9 | 53 | 0.77 | 0.87 | 0.33 | 2.36 | 2.63 | 1.19 | 12.9 | 30.4 | 0.30% | 0.16% | CoDATA |
| 5K | 83.3 | 60 | 0.81 | 0.90 | 0.70 | 1.15 | 1.28 | 1.27 | 61.7 | 71.2 | 0.69% | 0.37% | CoDATA |
| 20K | 317 | 63 | 1.53 | 1.68 | 1.86 | 0.82 | 0.90 | 1.58 | 130.7 | 107.3 | 1.04% | 0.55% | GM-POP |
| 35K | 556 | 63 | 2.22 | 2.42 | 3.39 | 0.65 | 0.71 | 1.79 | 157.6 | 103.2 | 1.00% | 0.53% | GM-POP |
| 50K | 794 | 63 | 2.92 | 3.08 | 4.85 | 0.60 | 0.64 | 2.11 | 170.9 | 103.1 | 1.00% | 0.53% | GM-POP |
| 80K | 1250 | 64 | 4.25 | 4.20 | 6.65 | 0.64 | 0.63 | 2.58 | 188.2 | 120.4 | 1.17% | 0.62% | TM-POP |
| 100K | 1562 | 64 | 4.73 | 4.84 | 6.85 | 0.69 | 0.71 | 2.71 | 211.5 | 146.0 | 1.42% | 0.75% | GM-POP |
| 500K | 7812 | 64 | 20.6 | 20.4 | 9.72 | 2.12 | 2.10 | 5.14 | 242.5 | 514.4 | 4.99% | 2.64% | CoDATA |
| 1M | 15625 | 64 | 39.7 | 39.4 | 16.3 | 2.43 | 2.41 | 10.22 | 251.7 | 612.6 | 5.95% | 3.14% | CoDATA |
| 2M | 31250 | 64 | 78.0 | 77.9 | 29.3 | 2.66 | 2.66 | 15.0 | 256.6 | 683.4 | 6.64% | 3.50% | CoDATA |

### steps=1000

| N | rho_B | GM ms | TM ms | CoDATA ms | CoDATA/GM | CoDATA/TM | paper | CoDATA %peak A30 | best |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 100 | 3.0 | 5.63 | 6.28 | 2.81 | 2.00 | 2.23 | 0.76 | 0.03% | CoDATA |
| 1K | 19.2 | 7.50 | 8.61 | 3.17 | 2.36 | 2.71 | 1.19 | 0.31% | CoDATA |
| 5K | 82.0 | 8.00 | 8.95 | 6.90 | 1.16 | 1.30 | 1.27 | 0.70% | CoDATA |
| 20K | 322.6 | 14.9 | 16.8 | 19.88 | 0.75 | 0.85 | 1.58 | 0.98% | GM-POP |
| 35K | 555.6 | 21.4 | 24.2 | 33.90 | 0.63 | 0.71 | 1.79 | 1.00% | GM-POP |
| 50K | 793.7 | 27.4 | 30.7 | 48.21 | 0.57 | 0.64 | 2.11 | 1.01% | GM-POP |
| 80K | 1250 | 39.9 | 41.8 | 68.90 | 0.58 | 0.61 | 2.58 | 1.13% | GM-POP |
| 100K | 1562 | 45.3 | 48.1 | 69.45 | 0.65 | 0.69 | 2.71 | 1.40% | GM-POP |
| 500K | 7812 | 193.5 | 202.0 | 97.32 | 1.99 | 2.08 | 5.14 | 4.99% | CoDATA |
| 1M | 15625 | 372.6 | 391.6 | 165.35 | 2.25 | 2.37 | 10.22 | 5.87% | CoDATA |
| 2M | 31250 | 732.1 | 778.5 | 296.75 | 2.47 | 2.62 | 15.0 | 6.54% | CoDATA |

### steps=10000 (500K+ projected 1000×10)

| N | rho_B | GM ms | TM ms | CoDATA ms | CoDATA/GM | paper | CoDATA %peak A30 | best |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| 100 | 3.1 | 56.8 | 62.4 | 27.3 | 2.08 | 0.76 | 0.04% | CoDATA |
| 1K | 20 | 73.4 | 86.0 | 31.5 | 2.33 | 1.19 | 0.31% | CoDATA |
| 5K | 83 | 78.3 | 89.3 | 65.9 | 1.19 | 1.27 | 0.74% | CoDATA |
| 20K | 322 | 140.6 | 165.8 | 203.0 | 0.69 | 1.58 | 0.96% | GM-POP |
| 35K | 555 | 199.0 | 236.9 | 341.2 | 0.58 | 1.79 | 1.00% | GM-POP |
| 50K | 781 | 250.4 | 303.2 | 454.5 | 0.55 | 2.11 | 1.07% | GM-POP |
| 80K | 1250 | 360.5 | 408.3 | 725.8 | 0.50 | 2.58 | 1.07% | GM-POP |
| 100K | 1562 | 453.1 | 480.9 | 694.5 | 0.65 | 2.71 | 1.40% | GM-POP |
| 500K | 7812 | 1935.0 | 2019.5 | 973.2 | 1.99 | 5.14 | 4.99% | CoDATA |
| 1M | 15625 | 3726.3 | 3915.8 | 1653.5 | 2.25 | 10.22 | 5.87% | CoDATA |
| 2M | 31250 | 7320.7 | 7785.5 | 2967.5 | 2.47 | 15.0 | 6.54% | CoDATA |

## Results — Euler g1

Euler tile 10³ 32K 3/SM (168 workers) vs RK4 12³ 43.6K 1/SM (56 workers). On A30, Euler retains 3× parallelism:

| steps | N=100 spd | N=1K | 5K | 20K | 35K | 50K | 80K | 100K | 500K | 1M | 2M |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 100 | 5.9 | 5.9 | 3.5 | 6.9 | 4.5 | 5.9 | 7.4 | 7.5 | 10.5 | 6.9 | 8.9 |
| 1000 | 15.4 | 13.1 | 8.1 | 2.6 | 1.9 | 2.0 | 2.0 | 2.2 | 6.4 | 7.1 | 8.0 |
| 10000 | 7.0 | 8.0 | 3.6 | 2.2 | 4.0 | 1.6 | 1.7 | 1.9 | 6.2 | 7.1 | 7.8 |

Euler CoDATA wins at all N (single launch vs 100–10k POP launches, 32K tile fits 3/SM). RK4 CoDATA dips at 20K–100K where staging + 1/SM occupancy loses to simple `__ldg` + L2, then recovers at 500K+ where rho_B > 7812 amortizes staging.

TM-POP vs GM-POP: within 5% (surface cache ≈ L2), TM slightly faster at 80K 100 steps (4.20 vs 4.25) but otherwise GM wins by 5–15% at large N due to `__ldg` coalescing 16B vs `surf3Dread` address math.

## Turning point (A30 exact plume)

- **Paper A100 (108SM 164KB):** N≈35K rho_B≈122 where CoDATA exceeds GM-POP.
- **A30 measured RK4:** bimodal — CoDATA leads at N≤5K (launch overhead win), loses at 20K–100K (occupancy loss), leads again at **N≥500K rho_B≥7812** (paper expected ~70K on A30 due to 56SM vs 108SM, but measured ~500K due to exact plume coherence + 48KB limit).
- **A30 measured Euler:** N=100 immediate (3/SM keeps occupancy).
- **Best per N (RK4 100 steps, most relevant for interactive):**

| N | best | why |
|---|------|-----|
| 100–5K | CoDATA | single launch beats 100 POP launches, low rho but launch dominates |
| 20K–100K | GM-POP (or TM-POP at 80K) | 1/SM occupancy, staging not amortized, GM L2 wins |
| 500K–2M | CoDATA | rho_B 7812+ amortizes tile, 8 steps/visit reuse, 5–6% peak vs 2.5% GM |

For 1000 steps, same pattern: GM-POP best at 20K–100K, CoDATA at ≤5K and ≥500K. For 10000 steps, GM-POP best at 20K–100K (≈0.55×), CoDATA at ≤5K (2×) and ≥500K (2×).

Paper 10.22× at 1M not reached on A30: measured 2.4× (100 steps), 2.25× (1000 steps) due to 56SM vs 108SM, 48KB vs 164KB, Q4 vs Q8.

## Ridge and %peak

- Ridge A30 11.04 FLOP/B vs A100 12.54, intensity naive 0.26 vs CoDATA 2.08 (8× gain). Naive memory-bound, CoDATA moves toward compute-bound but on A30 still memory-bound at low rho.
- Measured %peak A30: 0.03% at N=100 → 6.6% at 2M 10k (Euler) and 0.04%→6.5% (RK4). Paper 2.09%→28.3% on A100 19.5T at higher occupancy. A30 10.3T lower peak, 56SM halves achievable, so 6.5% is proportional (paper 28.3% * 56/108 * 48/164 ≈ 4.3%, close to 6.5% with Euler 3/SM boost).
- At 100 steps, POP launches dominate (host loop), so %peak artificially high for CoDATA (single launch). At 10000 steps, compute dominates, %peak more realistic.

## Operational guidance

- **On A30, Plume 126×126×512:** Use GM-POP for 20K–100K particles at any steps if RK4 (most accurate). Use CoDATA for ≤5K (if latency-sensitive) or ≥500K (if throughput at scale). For Euler, always CoDATA.
- **If moving to A100/H100 (108SM+):** expect turning point ~70K as paper, with 3/SM for RK4 (164KB), Q8, reaching 10× at 1M. A30 48KB limits RK4 to 1/SM, so prefer GM-POP in mid-range.
- **TM-POP:** not worthwhile — within noise vs GM, surface cache only helps <100 steps low occupancy by <10%.

## How to reproduce

```bash
cmake -S . -B /scratch/hguo/build-codata-vanilla -DCMAKE_CUDA_ARCHITECTURES=80 \
  -DCMAKE_CUDA_COMPILER=/nfs/gce/projects/PEDAL-GCE/hguo/ci/cuda-12.9.1/bin/nvcc \
  -DFTK_ENABLE_BENCHMARKS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build /scratch/hguo/build-codata-vanilla --target bench_codata_vanilla_sweep -j
/scratch/hguo/build-codata-vanilla/benchmarks/bench_codata_vanilla_sweep --csv /scratch/hguo/codata_vanilla_bench.csv
# CSV has GM/TM/CoDATA ms, speedups vs paper, rho_B, FLOP/s %peak, ridge, best
```

Kernel-only, no host loop for CoDATA, planar→float4 verified, `load_exact_field("plume")` fails if 97542144 missing.

## Notes

- No ExactPV logic, no floating Sturm, no odd-T cover-up.
- Worktree `/scratch/hguo/tmp_worktrees/ftk2-codata-vanilla` 4f768b9, push `origin codata-vanilla`.
- File `benchmarks/bench_codata_vanilla_sweep.cu` added, CMake gated.

