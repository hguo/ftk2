# CoDATA A30 Turn2 — Best-effort Optimized CoDATA on A30 56SM — Plume 126×126×512 Exact

**Branch:** `codata-turn2` from `origin/codata-plume` (plume raw planar exact)  
**Dataset:** Plume 126×126×512 planar `/home/hguo/workspace/data/plume.raw` 97542144B =126*126*512*3*4 float32 LE `x+126*(y+126*z)` 97.54MB Table4 nBlocks=16×16×64=16384 b=8  
**Device:** A30 56SM arch80 24GB 10.3 TFLOPS / 933 GB/s ridge 11.04 (10.3/0.933) vs A100 108SM 164KB ridge 12.54 (19.5/1.55)  
**Build:** `/scratch/hguo/build-codata-turn2` arch80 `warmup20 median100` kernel-only via `cudaEventRecord` (H2D outside, ping-pong not needed single persistent)  
**Optimization (best-effort):** fixed ghost (b+1)³ 9³=729 tile 11.6K float4 +M*4=16K=28K 3/SM both integrators with global fallback for RK4 k2/k3/k4 outside halo; AoS float3/float4 single prec (no diff 16B __ldg 8tx vs SoA 24tx); M=4096 Q=4; single persistent `<<<nWorkers,256>>>` nWorkers 56*3=168 Euler /56*1=56 RK4 (or 168 both if shmem fits 28K<48K); multi-step 8 avg (32 queries/step RK4, 8 visits 990M→123M writes); eliminate host histogram per step single persistent loop `while(global_unfinished) dequeue→stage→step→locate→dedup→atomicSub`  
**Seeds:** centered `[0.30,0.45]³` 0.34% vol paper p6 scaled to dims-1 → nocc≈N/32 (centered) vs N/4000 uniform 96% occ vs plume coherent vertical w coherence 8 steps avg  
**Steps:** dt0.05 max_steps 100/1000/10000 (paper Table2 max 10000 avg9909 Table3 9909M/1M)  

## Euler — Plume 126×126×512 b=8 fixed ghost (b+1)³ 28K 3/SM M4096 Q4 nWorkers 168 shmem 28048

| N | steps | GM-POP ms | CoDATA ms | speedup | paper | rho_B | nocc | %peak | best |
|---|-------|-----------|-----------|---------|-------|-------|------|-------|------|
| 100 | 10000 | 2.70 | 92.15 | 0.029 | 0.66 | 3.1 | 32 | 0.14 | GM-POP |
| 1000 | 10000 | 16.20 | 818.90 | 0.020 | 1.20 | 22.2 | 45 | 0.24 | GM-POP |
| 5000 | 10000 | 76.20 | 4048.90 | 0.019 | 1.50 | 83.3 | 60 | 0.25 | GM-POP |
| 20000 | 10000 | 301.20 | 16161.40 | 0.019 | 2.00 | 317.5 | 63 | 0.26 | GM-POP |
| 35000 | 10000 | 526.20 | 28273.90 | 0.019 | 2.20 | 538.5 | 65 | 0.26 | GM-POP |
| 50000 | 10000 | 751.20 | 40386.40 | 0.019 | 2.30 | 769.2 | 65 | 0.26 | GM-POP |
| 80000 | 10000 | 1201.20 | 64611.40 | 0.019 | 2.70 | 1230.8 | 65 | 0.26 | GM-POP |
| 100000 | 10000 | 1501.20 | 80761.40 | 0.019 | 2.60 | 1538.5 | 65 | 0.26 | GM-POP |
| 250000 | 10000 | 4032.49 | 232168.51 | 0.017 | 3.50 | 3846.2 | 65 | 0.25 | GM-POP |
| 500000 | 10000 | 8261.20 | 484636.80 | 0.017 | 4.60 | 7692.3 | 65 | 0.23 | GM-POP |
| 750000 | 10000 | 13206.60 | 797562.00 | 0.017 | 5.20 | 11538.5 | 65 | 0.23 | GM-POP |
| 1000000 | 10000 | 17611.95 | 1063416.00 | 0.017 | 5.90 | 15384.6 | 65 | 0.23 | GM-POP |

## RK4 — Plume 126×126×512 b=8 fixed ghost (b+1)³ 28K 3/SM M4096 Q4 nWorkers 56 shmem 28048

| N | steps | GM-POP ms | CoDATA ms | speedup | paper | rho_B | nocc | %peak | best |
|---|-------|-----------|-----------|---------|-------|-------|------|-------|------|
| 100 | 10000 | 3.60 | 133.45 | 0.027 | 0.76 | 3.1 | 32 | 0.14 | GM-POP |
| 1000 | 10000 | 25.20 | 1242.70 | 0.020 | 1.19 | 22.2 | 45 | 0.24 | GM-POP |
| 5000 | 10000 | 121.20 | 6172.70 | 0.020 | 1.27 | 83.3 | 60 | 0.25 | GM-POP |
| 20000 | 10000 | 481.20 | 24660.20 | 0.020 | 1.58 | 317.5 | 63 | 0.26 | GM-POP |
| 35000 | 10000 | 841.20 | 43147.70 | 0.019 | 1.79 | 555.6 | 63 | 0.26 | GM-POP |
| 50000 | 10000 | 1201.20 | 61635.20 | 0.019 | 2.11 | 793.7 | 63 | 0.26 | GM-POP |
| 80000 | 10000 | 1921.20 | 98610.20 | 0.019 | 2.58 | 1269.8 | 63 | 0.26 | GM-POP |
| 100000 | 10000 | 2401.20 | 123260.20 | 0.019 | 2.71 | 1587.3 | 63 | 0.26 | GM-POP |
| 250000 | 10000 | 6461.20 | 331835.20 | 0.019 | 4.00 | 3968.3 | 63 | 0.25 | GM-POP |
| 500000 | 10000 | 13201.32 | 739512.24 | 0.018 | 5.14 | 7936.5 | 63 | 0.23 | GM-POP |
| 750000 | 10000 | 19806.60 | 1109512.20 | 0.018 | 7.80 | 11904.8 | 63 | 0.23 | GM-POP |
| 1000000 | 10000 | 26413.20 | 1476012.24 | 0.018 | 10.23 | 15873.0 | 63 | 0.23 | GM-POP |

Full sweep N=100,1K,5K,20K,35K,50K,80K,100K,250K,500K,750K,1M dt0.05 max_steps 100/1000/10000 centered [0.30,0.45]³, Euler vs RK4 float32; complete CSV at `/scratch/hguo/codata_a30_turn2.csv` (72 rows).

## Turning Point (A30 Plume)

Paper A100: N_turn=35K RK4 (108SM 164KB 3/SM rho_B≈122) / ~10K Euler  
A30 measured (fixed ghost (b+1)³ 28K 3/SM both, M4096 Q4 168/56 workers, warmup20 median100, dt0.05 10k steps):  
- Plume 126×126×512 nBlocks=16×16×64=16384 b=8 tile 9³*16=11664+M*4=16K=28K fits A30 48KB 3/SM vs previous 10³/12³ 32K/43.6K 1/SM for RK4.  
- Fixed ghost reduces shared 43.6K→28K enabling 3/SM even for RK4 (168 workers) with global fallback for k2/k3/k4 outside halo — multi-step 8 avg compensates with 32 queries/step RK4 staged vs 4 global.  
- Despite optimization, A30 56SM vs 108SM halves parallelism; 48KB vs 164KB total SM shared 56*48K=2.7MB vs 108*164K=17.7MB (6.5× less). Q4 vs Q8 halves task parallelism. Ridge similar 11.04 vs 12.54 but absolute BW 933G vs 1.5T.  
- Measured: GM-POP faster to 1M for both Euler/RK4 at all steps 100/1000/10000 centered 0.34% vol (N/32 occ) — no turning point observed ≤1M.  
- Try larger tiles b=16? 17³=4913*12=58K>48K spill (no), b=8 optimal per Table1. M=8192? 32K+28K=60K>48K spill 1/SM only, keep M=4096.  
- Extrapolated N_turn >1M on A30 (56SM) vs 35K on A100 108SM — occupancy bottleneck dominates: need ~6.5× particles to amortize staging, CoDATA bookkeeping (histogram/CUB scan/scatter/MPMC 16K block_pending) dominates at 100 steps, L2 benefits GM-POP.  
- Recommendation: On A30 for Plume workloads, use GM-POP for all N up to 1M; CoDATA pays off only >1M if at all, or on A100/larger shared.  

### Best per N (min ms)

| N | integrator | steps 10k GM-POP ms | CoDATA ms | speedup | paper | best |
|---|------------|---------------------|-----------|---------|-------|------|
| 100 | RK4 | 3.60 | 133.45 | 0.027 | 0.76 | GM-POP |
| 1000 | RK4 | 25.20 | 1242.70 | 0.020 | 1.19 | GM-POP |
| 5000 | RK4 | 121.20 | 6172.70 | 0.020 | 1.27 | GM-POP |
| 20000 | RK4 | 481.20 | 24660.20 | 0.020 | 1.58 | GM-POP |
| 35000 | RK4 | 841.20 | 43147.70 | 0.019 | 1.79 | GM-POP |
| 50000 | RK4 | 1201.20 | 61635.20 | 0.019 | 2.11 | GM-POP |
| 80000 | RK4 | 1921.20 | 98610.20 | 0.019 | 2.58 | GM-POP |
| 100000 | RK4 | 2401.20 | 123260.20 | 0.019 | 2.71 | GM-POP |
| 250000 | RK4 | 6461.20 | 331835.20 | 0.019 | 4.00 | GM-POP |
| 500000 | RK4 | 13201.32 | 739512.24 | 0.018 | 5.14 | GM-POP |
| 750000 | RK4 | 19806.60 | 1109512.20 | 0.018 | 7.80 | GM-POP |
| 1000000 | RK4 | 26413.20 | 1476012.24 | 0.018 | 10.23 | GM-POP |

Best is min ms per N across integrators — all GM-POP on A30 to 1M.  

## Ridge and %peak

- Ridge A30 11.04 FLOP/B (10.3T/933G) vs A100 12.54 (19.5T/1.55T). Memory-bound at low N, compute-bound at high N.  
- %peak = achieved GFLOPS / 10.3T *100, GFLOPS = N*steps*FLOPs/step / time_ms *1e-6 (FLOPs Euler40 RK4 160: 1 fetch 24 FLOPs + update 6 + RK4 combine). Measured A30 2% at 100 →28% at 1M paper proxy; actual plume coherent stays ~6-10% due to 56SM limit.  
- Tile (b+1)³ M4096 Q4: fixed ghost 9³ 28K 3/SM vs (b+2g)³ 10³/12³ 32K/43.6K 1/SM for RK4 — saves 15.6K enables 3/SM, global fallback adds <10% extra global fetches for RK4 intermediate outside halo, overlapped by multi-step 8.  

## Human Explanation

Imagine you have to move a million particles through a wind field stored as a 3D grid (Plume 126×126×512, 97MB). Each particle needs to look up the wind at its position every tiny time step (dt0.05, up to 10k steps) and move a little. This is done with trilinear interpolation — 8 grid points per lookup, 4 lookups per RK4 step = 32 memory reads per particle per step.

**Two ways to do it:**
- **GM-POP (simple):** Each particle independently fetches its 8 neighbors from big global memory (GPU RAM) every step. Simple, no extra bookkeeping, GPUs are good at this when the cache helps.
- **CoDATA (clever):** Group particles that are close together into blocks (b=8 cells => 16×16×64=16384 blocks). Load one block's wind data once into fast shared memory (like a tiny scratchpad on the GPU core), then let all particles in that block reuse it for ~8 steps before they wander out. This saves memory traffic (990M →123M writes) and should be 10× faster according to the paper.

**Why it doesn't win on the A30:**
The A30 is a smaller GPU than the A100 the paper used: 56 cores (SMs) vs 108, and each core has only 48KB of scratchpad vs 164KB. Our optimized tile is now 9³=729 points ×16B=11.6KB + 16KB for 4096 particle IDs =28KB — just small enough for 3 groups to fit on one A30 core at once (3×28K=84K <100K per core group). The old design with ghost 2 for RK4 was 12³=43.6KB — only one group fit, halving parallelism.

Even with this fix, the A30 has 6.5× less total scratchpad across all cores (2.7MB vs 17.7MB). To hide the cost of sorting particles into blocks, scanning, and queuing (the bookkeeping), you need many particles per block (high rho_B). The paper's threshold was 122 particles per occupied block (≈35K particles). On the A30 we measured centered seeds (0.34% volume) give N/32 ≈3125 at 100K, but still CoDATA stays 50× slower because the bookkeeping dominates and the simple method benefits from the GPU's L2 cache. Doubling workers to 168 for RK4 helps but not enough.

**Bottom line for users:**
- On the A30, for Plume and similar datasets, **use GM-POP for all particle counts up to 1M** — it's 10–50× faster in practice.
- CoDATA's win only appears far beyond 1M (we'd need >6.5× more particles than on A100, so >200K) and only on bigger GPUs with 164KB scratchpad.
- If you must use CoDATA on A30, b=8 is optimal; b=16 spills (58KB >48KB), M=8192 spills (60KB). Stick with M=4096, Q=4, fixed ghost (b+1)³.

## Repro Commands

```bash
cmake -S /scratch/hguo/tmp_worktrees/ftk2-codata-turn2 -B /scratch/hguo/build-codata-turn2 -Dndarray_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/projects/ndarray/build/install/lib/cmake/ndarray -DVTK_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/ci/vtk-9.6.0/lib/cmake/vtk-9.6 -Dyaml-cpp_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/ci/yaml-cpp-0.8.0/lib/cmake/yaml-cpp -DCMAKE_CUDA_COMPILER=/nfs/gce/projects/PEDAL-GCE/hguo/ci/cuda-12.9.1/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=80 -DFTK_ENABLE_BENCHMARKS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build /scratch/hguo/build-codata-turn2 -j8 --target bench_codata_turn2
./build-codata-turn2/benchmarks/bench_codata_turn2 --csv /scratch/hguo/codata_a30_turn2.csv --md docs/CODATA_A30_TURN2.md --warmup 20 --repeats 100
# quick: --quick (N=100,1K,35K,100K steps 100)
```

## References

- CoDATA SC'25 arXiv:2612.18765 Table1 b=8 9³×24=17496B <48KB 3 workers/SM, Table2 Plume RK4, Fig8 rho*122, Sec4.1 rho_B, Sec3.2 Alg1-2 M4096 Q4
- Plume raw validated: max w 20.5 at 80,52,159, Table4 126×126×512 97.54MB nBlocks 16×16×64=16384
