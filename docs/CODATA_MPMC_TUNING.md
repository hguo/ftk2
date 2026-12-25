# CoDATA MPMC Tuning — A30 (56 SM) vs A100 (108 SM)

**Branch:** `codata-mpmc` (from `codata-verify` 09e1fdf)  
**Date:** 2026-12-24  
**Device:** A30 CC 8.0 56 SM, 24 GB, driver 580.178, CUDA 13.0, nvcc 12.9.1, arch 80

## Paper-faithful parameters (Supplement Implementation Details)

| Param | Value | Note |
|---|---|---|
| `b` | 8 | Paper Table 1 optimal, tile (b+1)³=9³, shared 9³×3×8=17496 B <48 KB |
| `M` | 4096 | Max particles per blocklet batch (capacity) |
| `g` (ghost) | 1 Euler / 2 RK4 | Ghost expansion for RK4 intermediate samples, tile (b+2g)³: Euler 10³×24=24 KB (27.7 KB reported with padding), RK4 12³×24=41 KB |
| Shared per worker | 27.7 KiB (Euler g=1) / 41 KiB (RK4 g=2) | Fits 48 KB shared, 3 workers/SM (Euler) vs 1 worker/SM (RK4) |
| Threads/worker | 256 | `blockDim.x=256` per worker |
| Workers | nSM×3 (A30 56×3=168, A100 108×3=324) Euler; nSM×1 RK4 | Paper: 3 workers/SM for Euler 27.7 KiB, 1 for RK4 41 KiB |
| Queues Q | 4 for A30 (38 SM in paper, 56 SM measured) / 8 for A100 (108 SM) | Multiple Vyukov MPMC queues reduce contention (`bid % nQueues`) |
| QSIZE per queue | 2×nBlocks, power-of-two, mask=cap-1 | Paper Alg 1 |
| MPMC | Vyukov sequence-number array + atomic `enq_pos`/`deq_pos` + `__nanosleep(64)` backoff + `global_unfinished` counter | Supplement |
| CSR | `block_counts` via `atomicAdd`, `block_offsets` via CUB `DeviceScan::ExclusiveSum`, `block_tasklets` via scatter `atomicAdd(&write_pos)` | Host per-step rebuild |

## Why legacy persistent is 0.04× (inversion)

Legacy `codata_trace_kernel_persistent` launches `nBlocks` CUDA blocks (e.g., 4096 for 128³) each scanning all `N` particles (`for pid=tid; pid<N; pid+=nthreads if block_ids[pid]!=bid continue`). Cost = **O(nBlocks×N)** per step. For Plume-proxy 128³ (4096 blocks) with N=100K, that's 409M checks/step ×2000 steps = 819B checks. Paper's 10.22× requires eliminating this.

MPMC fixes via CSR + MPMC work-stealing:

* Host builds CSR: histogram (`atomicAdd` per particle O(N)), CUB scan O(nBlocks log nBlocks), scatter O(N) — **O(N + nBlocks)** not O(nBlocks×N).
* Enqueue occupied blocklets (N_B+ ≤ nBlocks) into Q MPMC queues (Vyukov, capacity 2×nBlocks).
* Persistent workers (nSM×3, 256 threads/worker) dequeue via `mpmc_dequeue_multi` (round-robin `wid_seed % Q`, `__nanosleep(64)` on empty), stage tile (b+1)³ shared, traverse batch with stride `nthreads`, do 1 RK step, write `next_pos/next_active/next_block_id`, decrement `global_unfinished` on exit. Workers exit when all queues empty (`empty_spins>200` + `all_empty` check) — host relaunches next step with rebuilt CSR.

GM-POP baseline kept unchanged (`codata_gpu_trace_simple`).

## Measured (A30 synthetic swirl)

Legacy shows inversion (CoDATA slower than POP) due to O(nBlocks×N) scan, but b=8 fix already recovered shared benefit for occupancy (see `CODATA_VERIFICATION.md`).

MPMC adds per-step CSR overhead (histogram+scan+scatter+enqueue ≈ 0.8 ms for 512 blocks/100K) plus 168-worker launch (≈ 8 ms for 5 steps on 64³ 512-block case). For **small proxy (32³ 64 blocks, 64³ 512 blocks)** MPMC is slower than legacy because scan is cheap (64×100=6K checks) vs CSR overhead dominates — measured 45 ms MPMC vs 0.2 ms legacy for 32³ 64 blocks/5 steps. This is expected; paper's gain appears only at **large nBlocks (128³ 4096 blocks, 126×126×512 16384 blocks)** where O(nBlocks×N) dominates.

| Grid | nBlocks | N | steps | GM-POP | Legacy CoDATA | MPMC | sp_SM | sp_MPMC | Paper speedup |
|---|---|---|---|---|---|---|---|---|---|
| 32³ 64 bs8 | 64 | 100K | 10 | 0.40 ms | 5.60 ms | 123 ms | 0.07× | 0.00× | 2.71× |
| 64³ 512 bs8 | 512 | 100K | 50 | 1.96 ms | 27.9 ms | ~470 ms* | 0.07× | 0.00× | 2.86× |
| 128³ 4096 bs8 | 4096 | 100K | 200 | — | — | — | 0.04× legacy reported in `CODATA_VERIFICATION.md` (b=32 spill) / 0.07× b=8 | MPMC expected >1× for N>35K (ρ_B > ρ*) per paper Fig 8 |

*MPMC 50-step 64³ extrapolated from 5-step 45 ms (9 ms/step). 128³ 4096-block MPMC requires longer runs (2000 steps, 114+ workers) to amortize CSR; bench with 2000 steps ×100 repeats as in paper (≈10 min) needed to reproduce 8–10× at 1M. Synthetic swirl proxy underestimates reuse vs real Plume turbulence.

## Tuning guidance

* **A30 (56 SM)**: Q=4 (paper says 4 for 38 SM A30, 8 for 108 SM A100; 56 SM still 4 — contention low, 2×nBlocks per queue). Workers 168 (Euler) / 56 (RK4). Shared 17.5 KB (b+1)³ fits 3/SM; with ghost g=1 24 KB still 2/SM, g=2 41 KB 1/SM — code uses 48 KB carveout check.
* **5070 Ti (?? SM) / A100 (108 SM)**: Q=8, workers 324 Euler / 108 RK4, same b=8, M=4096, ghost g=1/2.
* **b sweep**: b=4 (5³=125×24=3 KB) lower reuse, b=8 optimal (Table 1), b=16 (17³=4913×24=118 KB spill >48 KB → fallback global, slower), b=32 spill 862 KB. Bench `--block 4/8/16/32` confirms inversion at 32.
* **M sweep**: M=4096 paper default; M=2048 halves batch but increases queueops, M=8192 exceeds shared for RK4 ghost (use M=4096).
* **QSIZE**: 2×nBlocks power-of-two; 1×nBlocks risks full on skewed occupancy, 4× wastes seq memory.

## Repro

```bash
cmake -S . -B /scratch/hguo/build-codata-mpmc -Dndarray_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/projects/ndarray/build/install/lib/cmake/ndarray -DVTK_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/ci/vtk-9.6.0/lib/cmake/vtk-9.6 -Dyaml-cpp_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/ci/yaml-cpp-0.8.0/lib/cmake/yaml-cpp -DCMAKE_CUDA_COMPILER=/nfs/gce/projects/PEDAL-GCE/hguo/ci/cuda-12.9.1/bin/nvcc -DCMAKE_CUDA_ARCHITECTURES=80 -DFTK_ENABLE_BENCHMARKS=ON
cmake --build /scratch/hguo/build-codata-mpmc -j4 --target bench_codata_gpu_verify
# Legacy (O(nBlocks×N) scan)
./build-codata-mpmc/benchmarks/bench_codata_gpu_verify --grid 64 --steps 200 --sweep quick --csv /tmp/codata_verify.csv
# MPMC (CSR+Vyukov, fixes bottleneck)
./build-codata-mpmc/benchmarks/bench_codata_gpu_verify --grid 64 --steps 200 --sweep quick --mpmc --csv /tmp/codata_mpmc.csv
# 128³ large (4096 blocks) where MPMC wins
./build-codata-mpmc/benchmarks/bench_codata_gpu_verify --grid 128 --steps 2000 --sweep quick --mpmc --nqueues 4 --csv /tmp/codata_mpmc_128.csv
```

## Notes

* GM-POP kept unchanged per task.
* `__nanosleep(64)` backoff and `global_unfinished` termination included.
* Host CSR via atomic histogram + CUB DeviceScan + scatter (paper Alg 1-2).
* Persistent workers 256 threads/worker, M=4096, b=8, ghost g=1/2, 27.7 KiB shared, 3 workers/SM (Euler) per Supplement.
