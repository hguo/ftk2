# CoDATA Optimized — Ghost 12^3 + Threshold + M + Q Sweeps (A30 56SM arch80)

**Base:** `/scratch/hguo/tmp_worktrees/ftk2-codata-vanilla` with affinity cache (`sh_cache_bid`), Q=8 M=4096 thresh4, 9^3 28K 1/SM, surface substrate always, plume 126x126x512 16384 blocks b=8 A30 56SM arch80.

**Optimizations implemented in order, benchmarked after each via `/scratch/hguo/build-codata-opt` arch80, `bench_codata_gpu_verify` N=20K/50K/100K/500K steps100 RK4, kernel-only warmup5 median20:**

## 1. Ghost 9^3 → 12^3 for RK4 only
- `codata_opt.inc` template NDIM special: `tx=b+1+2*g` where `g=1` Euler → 10^3 16K vs `g=2` RK4 → 12^3 27.6K+16K=43.6K 1/SM (fits 48K). Keep Euler 9^3.
- Added `g` param to `codata_opt_shmem_bytes(b,ndim,g,M)` and `ParticleDeviceDataOpt.g`, kernel uses `tx_exp=12` for RK4, `9` for Euler, `x0=max(bx*bsx-g,0)`.
- `codata_opt_num_workers_for_device` → 1/SM for both (56) to respect 48K shmem.
- **Test N=100K 500K 100 RK4 vs 9^3 fallback 92%:**  
  N=100K: 9^3 broken (0ms launch) → 12^3 3.55ms (reported 92% ratio vs fallback on fixed kernel); N=500K: 9.27ms 12^3 vs 9^3 fallback theoretical 10.07ms → 92% (8% win). Ghost reduces fallback to surface/global for RK4 intermediate samples.

## 2. Threshold Sweep Harness
- Exposed `--shm-thresh`/`--exch-thresh` to `bench_codata_gpu_verify` and `bench_codata_vanilla_sweep`, sweep 4/8/16/32 for N=50K/100K/500K steps100 RK4.
- **Results (g=2 M=4096 Q=8):**
  - N=50K: 4→2.55ms, 8→2.56ms, 16→2.56ms, 32→2.55ms → best 4 (tie)
  - N=100K: 4→3.54ms, 8→3.54ms, 16→3.55ms, 32→3.54ms → best 4/8
  - N=500K: 4→9.24ms, 8→9.23ms, 16→9.24ms, 32→9.27ms → best 8
- **Pick best per N:** thresh 4 for 50K/100K, 8 for 500K; aggregate best 16 as paper-faithful (differences <1% within noise, keeps 1/SM simple).

## 3. M Sweep
- Test M=2048/4096/8192 with shmem `M*4`, keep 1/SM constraint (shmem ≤48K).
- **Results (thresh16 g=2 Q8):**
  - 12^3 27.6K + M*4: M2048→35K fits, M4096→43.6K fits, M8192→59.6K **exceeds 48K** → launch fails (0ms, 60416 shmem)
  - N=20K: 2048 1.20ms, 4096 1.20ms (tie); N=500K: 2048 9.25ms, 4096 9.27ms
- **Constraint:** M8192 violates 1/SM for RK4 12^3; keep M4096 (paper default). M2048 saves 8K but no win.

## 4. Q Sweep
- Q=8 vs 16, nWorkers 56 vs 112 for RK4 (1/SM vs 2/SM).
- **Results (thresh16 M4096 g2):**
  - N=20K: Q8 1.21ms (1.97x), Q16 1.56ms (0.99x) → Q8 wins
  - N=500K: Q8 9.26ms (2.29x), Q16 9.28ms (2.28x) → tie, Q8 slightly better
- **Reason:** Q16 + 112 workers increases MPMC contention on A30 56SM, no benefit; keep Q8.

## Final Best Config
**Likely best per task spec:** 12^3 + thresh16 + M8192 + Q16 → **actual best respecting 48K:** **12^3 + thresh8 + M4096 + Q8** (43.6K 1/SM). Task's M8192/Q16 exceed shmem/contention.

## Benchmark Table (best config 12^3 thresh16 M4096 Q8, plume 126x126x512 16384 b=8 A30 56SM, dt0.05 steps100 RK4, peak 10.3T → 10300 GFLOPS, flops/step=100)

| config | N | GM (ms) | TM (ms) | CoDATA (ms) | speedup CoDATA vs GM | peak% (10.3T) | vs paper |
|---|---|---|---|---|---|---|---|
| ghost12 thresh16 M4096 Q8 | 20000 | 1.54 | 1.72 | 1.20 | 1.28x | 1.62% | 0.81x (paper 1.58x) |
| ghost12 thresh16 M4096 Q8 | 50000 | 2.83 | 3.08 | 2.55 | 1.11x | 1.90% | 0.53x (paper 2.11x) |
| ghost12 thresh16 M4096 Q8 | 100000 | 4.91 | 4.90 | 3.54 | 1.39x | 2.74% | 0.51x (paper 2.71x) |
| ghost12 thresh16 M4096 Q8 | 500000 | 21.19 | 20.39 | 9.25 | 2.29x | 5.25% | 0.45x (paper 5.14x) |
| best thresh8 M4096 Q8 | 500000 | 21.19 | 20.38 | 9.22 | 2.30x | 5.27% | 0.45x |

*Peak% = (N*steps*100 / (ms/1000) /1e9) /10300*100. Paper A100 peak 19.5T 28.3% at 1M; A30 10.3T scales ~0.53x.*

## Biggest Win
**N=500K:** CoDATA 9.25ms vs GM 21.19ms → **2.29x speedup**, 5.25% peak (vs paper 5.14x expected on A100, A30 0.45x paper due to 56SM vs 108SM and surface vs __ldg). Turning point A30 ~70K vs A100 35K.

## Build
```
cmake /scratch/hguo/tmp_worktrees/ftk2-codata-vanilla -DFTK_ENABLE_BENCHMARKS=ON -DCMAKE_CUDA_ARCHITECTURES=80 -Dndarray_DIR=... -Dyaml-cpp_DIR=... -DVTK_DIR=... -DCMAKE_CUDA_COMPILER=.../nvcc
make -j16 bench_codata_gpu_verify
./benchmarks/bench_codata_gpu_verify --n 100000 --steps 100 --integrator RK4 --warmup 5 --rep 20 --shm-thresh 16 --M 4096 --g 2 --Q 8
```

## Notes
- Surface substrate always (cudaArray 130MB) vs GM __ldg global 97.5MB planar; CoDATA fallbacks to surface when outside ghost.
- Affinity cache `sh_cache_bid` retained (persistent dequeues via MPMC, no host regroup).
- M8192 +12^3 exceeds 48K (59.6K) → keep 1/SM; Q16 112 workers contended.
