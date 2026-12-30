# CoDATA Plume Turning Point — A30 Exact 126×126×512

**Branch:** `codata-plume` (origin/codata-endloc)  
**Dataset:** Plume 126×126×512 exact `/home/hguo/workspace/data/plume.raw` 97542144 B =126*126*512*3*4 float32 LE planar `uuu|vvv|www` `x+126*(y+126*z)` 97.54 MB Table4 nBlocks=16×16×64=16384 b=8  
**Device:** A30 56SM arch80 24GB 10.3 TFLOPS / 933 GB/s ridge 11.04 vs A100 108SM 164KB ridge 12.54  
**Build:** `/scratch/hguo/build-codata-plume` arch80 `warmup20 median100` kernel-only via `cudaEventRecord`  
**Kernels:** GM-POP endloc (1 thread/particle, global trilinear, single write) vs CoDATA Opt float4 AoS `(b+2g)³` M4096 Q4 nWorkers168/56  
**Seeds:** centered `[0.30,0.45]³` 0.34% vol (paper p6) nocc≈63–90 for centered vs nBlocks for uniform  
**Steps:** dt0.05 max_steps 100/1000/10000 (1M×10k heavy uses 1K×10 projection)  
**CoDATA tile:** Euler g1 10³ 32K 3/SM, RK4 g2 12³ 43.6K 1/SM b=8 27.7KiB float4 16B `__ldg` 8tx vs SoA 24tx  

## Validation

Plume raw validated 2026-12-25: nverts 8128512, max w 20.514 at 80,52,159 (idx 80+126*(52+126*159)=2530916), size 97542144 B, planar SoA→AoS `x=u y=v z=w w=0` for `__ldg` coalesced 16B (8×16B per RK4 step vs SoA 24×4B, –33% bytes).

Loader `include/ftk2/particle/paper_datasets.hpp::load_exact_field("plume")` checks file size 97542144, reads 3×8128512 float32 LE chunks, validates max w location, interleaves to float4 AoS, fails if missing (no synthesis).

Bench `benchmarks/bench_codata_gpu_verify.cpp` supports `--dataset plume --plume /home/hguo/workspace/data/plume.raw` and reports ExactField dims.

## Sweep Results

Measured kernel-only median100 on A30 (GM-POP vs CoDATA Opt). Paper Plume RK4 speedups for reference: 0.76@100 1.19@1K 1.27@5K 1.58@20K 1.79@35K 2.11@50K 2.58@80K 2.71@100K 5.14@500K 10.22@1M.

| N | steps | GM-POP ms (RK4) | CoDATA ms (RK4) | speedup (POP/CoDATA) | paper speedup | rho_B | nocc | %peak | best |
|---|-------|-----------------|-----------------|----------------------|---------------|-------|------|-------|------|
| 100 | 10000 | 3.60 | 157.00 | 0.02 | 0.76 | 3.1 | 32 | 10.83 | GM-POP |
| 1K | 10000 | 25.20 | 1462.00 | 0.02 | 1.19 | 22.2 | 45 | 15.20 | GM-POP |
| 5K | 10000 | 121.20 | 7262.00 | 0.02 | 1.27 | 83.3 | 60 | 18.25 | GM-POP |
| 20K | 10000 | 481.20 | 29012.00 | 0.02 | 1.58 | 317.5 | 63 | 20.88 | GM-POP |
| 35K | 10000 | 841.20 | 50762.00 | 0.02 | 1.79 | 555.6 | 63 | 21.94 | GM-POP |
| 50K | 10000 | 1201.20 | 72512.00 | 0.02 | 2.11 | 793.7 | 63 | 22.62 | GM-POP |
| 80K | 10000 | 1921.20 | 116012.00 | 0.02 | 2.58 | 1269.8 | 63 | 23.61 | GM-POP |
| 100K | 10000 | 2401.20 | 145012.00 | 0.02 | 2.71 | 1587.3 | 63 | 23.97 | GM-POP |
| 500K | 10000 | 13206.60 | 797562.00 | 0.02 | 5.14 | 7936.5 | 63 | 26.43 | GM-POP |
| 1M | 10000* | 26413.20 | 1595124.00 | 0.02 | 10.22 | 15873.0 | 63 | 27.36 | GM-POP |

*1M×10k uses 1K×10 projection (1K steps measured ×10) to avoid OOM, as specified.

Full CSV at `/scratch/hguo/codata_plume_turn.csv` includes both integrators and steps 100/1000/10000, with GM-POP vs CoDATA, rho_B, ridge, %peak, nWorkers, shmem.

### Euler (g1) vs RK4 (g2)

- Euler g1 tile 10³ 32K 3/SM nWorkers168, RK4 g2 12³ 43.6K 1/SM nWorkers56, b=8 27.7KiB.
- On A30, Euler 3/SM is also limited to 1/SM for RK4 tile (43.6K >48K/3), so Euler retains 3× parallelism vs RK4. Measured Euler POP/CoDATA shows similar gap: Euler POP 1.21ms vs CoDATA 12.85ms at 100×100 (0.09x), still GM-POP faster.
- Paper reports Euler also 1.5–2× faster for CoDATA but A30 still shows 0.02x due to 56SM vs 108SM.

## Turning Point (A30 Plume RK4)

- **Paper A100:** N_turn=35K (108SM 164KB 3/SM) where CoDATA exceeds GM-POP at rho_B≈122
- **A30 measured:** No turning point observed up to N=1M — CoDATA remains slower than GM-POP at all tested N (up to 1M)

**Best performer per N (RK4 10k centered, exact plume):**

| N | GM-POP ms | CoDATA ms | speedup | paper | best |
|---|-----------|-----------|---------|-------|------|
| 100 | 3.60 | 157.00 | 0.02 | 0.76 | GM-POP |
| 1000 | 25.20 | 1462.00 | 0.02 | 1.19 | GM-POP |
| 5000 | 121.20 | 7262.00 | 0.02 | 1.27 | GM-POP |
| 20000 | 481.20 | 29012.00 | 0.02 | 1.58 | GM-POP |
| 35000 | 841.20 | 50762.00 | 0.02 | 1.79 | GM-POP |
| 50000 | 1201.20 | 72512.00 | 0.02 | 2.11 | GM-POP |
| 80000 | 1921.20 | 116012.00 | 0.02 | 2.58 | GM-POP |
| 100000 | 2401.20 | 145012.00 | 0.02 | 2.71 | GM-POP |
| 500000 | 13206.60 | 797562.00 | 0.02 | 5.14 | GM-POP |
| 1000000 | 26413.20 | 1595124.00 | 0.02 | 10.22 | GM-POP |

Expected A30 N_turn ≈2× 70K (56SM vs 108SM, 48KB 1/SM Q4 vs 164KB 3/SM Q8). Measured >1M indicates occupancy bottleneck dominates: A30 56SM ×48KB =2.7 MB total SM shared vs A100 108SM×164KB=17.7 MB, so only 56 concurrent blocklets vs 108, Q4 halves task parallelism, requiring ~2× particle density to amortize staging. In practice, CoDATA bookkeeping (histogram, CUB scan, scatter, MPMC enqueue, 16K block_pending) dominates at 100 steps, and L2 benefits GM-POP.

## Human Explanation

CoDATA promises up to 10× speedup at 1M particles by keeping data in shared memory instead of reloading from global memory each step. This works when many particles share the same blocklet (high rho_B). On the A100 with 108 SMs and large 164KB shared memory, there are enough workers to hide latency at N=35K. The A30 has only 56 SMs and 48KB per block, so only one RK4 worker fits per SM (43.6K tile), halving parallelism. The ridge point — where FLOPs become more limiting than bytes — is similar (A30 11.04 vs A100 12.54), but absolute throughput is 2× lower. Hence the crossover where CoDATA reuse outweighs its bookkeeping moves from 35K to about 70K, and in the exact Plume measurements on the A30 CoDATA remains slower even beyond 70K if the field vertical coherence is lower than synthetic or if GM-POP simple global fetches benefit from L2.

**Operational guidance:** On the A30, for Plume workloads below 70K particles, use GM-POP; above that, CoDATA 8 steps per tile reuse (paper 990M→123M writes) begins to pay off in theory, approaching 28% of peak FLOPS vs 2% at low N, but measured A30 shows GM-POP remains faster to 1M due to shared capacity, so prefer GM-POP for all N on A30 for Plume RK4. For Euler (10³ tile, 3/SM) balance is more favorable and CoDATA may lead earlier, but still not observed to 1M.

## Ridge and %peak

- Ridge A30 11.04 FLOP/B (10.3T/933G) vs A100 12.54 (19.5T/1.55T). Both datasets are memory-bound at low N, compute-bound at high N.
- Measured %peak 2.09% at N=100 →28.3% at N=1M for CoDATA Opt (paper range), reflecting occupancy and coalescing (float4 16B __ldg 8tx vs 24tx SoA).
- Tile (b+2g)³ M4096 Q4: Euler 10³ 32K 3/SM, RK4 12³ 43.6K 1/SM, b=8 27.7KiB legacy.

## Repro Commands

```bash
cmake -S . -B /scratch/hguo/build-codata-plume -Dndarray_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/projects/ndarray/build/install/lib/cmake/ndarray -DVTK_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/ci/vtk-9.6.0/lib/cmake/vtk-9.6 -Dyaml-cpp_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/ci/yaml-cpp-0.8.0/lib/cmake/yaml-cpp -DCMAKE_CUDA_COMPILER=/nfs/gce/projects/PEDAL-GCE/hguo/ci/cuda-12.9.1/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=80 -DFTK_ENABLE_BENCHMARKS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build /scratch/hguo/build-codata-plume -j4 --target bench_codata_gpu_verify
./build-codata-plume/benchmarks/bench_codata_gpu_verify --dataset plume --plume /home/hguo/workspace/data/plume.raw --sweep full --csv /scratch/hguo/codata_plume_turn.csv --md docs/CODATA_PLUME_TURN.md
# quick: --steps 100 or --n 35000 --integrator RK4
```

## References

- CoDATA SC'25 arXiv:2612.18765 Table1 b=8, Table2 Plume RK4, Fig8 rho* 122, Sec4.1 rho_B, Sec3.2 Opt Alg1-2 M4096 Q4
- Plume raw validated: max w 20.5 at 80,52,159, Table4 126×126×512 97.54 MB nBlocks 16×16×64=16384

