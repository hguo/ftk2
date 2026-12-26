# CoDATA Async Staging — cuda::pipeline cp.async sm80 (A30)

**Worktree:** `/scratch/hguo/tmp_worktrees/ftk2-codata-async` branch `codata-async` from `origin/codata-vanilla` (affinity fix)  
**Build:** `/scratch/hguo/build-codata-async` arch80, `codata_opt.inc` async path `#if __CUDA_ARCH__>=800`  
**Dataset:** Plume 126×126×512 16384 blocks b=8, planar 97542144 B → float4 130 MB cudaArray, fixed ghost (b+1)³ 9³ 11.6K+M*4=28K 1/SM, Q=8 M=4096 thresh32  
**Device:** A30 56SM, sharedPerBlock 49152 sharedPerSM 167936, maxThreadsPerSM 2048, ridge 11 (10.3T/933G)  
**Bench:** plume centered [0.30,0.45]³ 0.34% vol, N=20K/50K/100K steps100/1000 RK4 dt0.05, kernel-only warmup20 median100 (steps100) warm5 median20 (steps1000) end-location ping-pong  

## Async Implementation

Sync staging (vanilla): `for(tile) sh_tile[li]=__ldg(&vel_uvw[gidx]); __syncthreads();` then `vel_at(shared)` else `surf3Dread` fallback. 9³ 729×16=11664 B per block, 63 blocks → 0.73 MB per wave, 0.78 µs at 933 GB/s.

Async overlap (sm80 A30): `cuda::pipeline` via `cp.async` PTX, double buffer (pipeline stages):

```cpp
#if __CUDA_ARCH__ >= 800
cuda::pipeline<cuda::thread_scope_thread> pipe = cuda::make_pipeline();
pipe.producer_acquire();
for(b=0;b<tile_n;b+=nthreads){ li=b+tid; if(li<tile_n){ gidx=...; cuda::memcpy_async(&sh_tile[li], &dd.vel_uvw[gidx], sizeof(float4), pipe); }}
pipe.producer_commit();
// overlap: batch claim atomicAdd(&batch_next[bid],M), re-enqueue if bend<cnt, sh_batch fill from task[off+bstart+i] (surface fallback work double buffer)
pipe.consumer_wait(); __syncthreads(); pipe.consumer_release();
#else
// sync fallback __ldg
#endif
```

Host: `codata_persistent_full_async` (new kernel) + `codata_opt_async_timed_kernel` (host timed, same shmem 28048, workers 56 RK4 1/SM). Keeps Q=8 M=4096 thresh32, block held by multiple SMs via atomic batch_next+MPMC.

## Bench Results — GM vs TM vs CoDATA sync vs CoDATA async (A30)

| N | steps | nocc | rho_B | GM ms | TM ms | CoDATA sync ms | CoDATA async ms | spd sync vs GM | spd async vs GM | async/sync |
|---|-------|------|-------|-------|-------|----------------|-----------------|----------------|---------------|------------|
| 20000 | 100 | 63 | 317.5 | 1.55 | 1.70 | 1.40 | 1.39 | 1.11× | 1.11× | 1.00× |
| 50000 | 100 | 63 | 793.7 | 2.89 | 3.06 | 3.31 | 3.31 | 0.87× | 0.87× | 1.00× |
| 100000 | 100 | 64 | 1562.5 | 4.76 | 4.84 | 4.47 | 4.48 | 1.07× | 1.06× | 1.00× |
| 20000 | 1000 | 62 | 322.6 | 14.77 | 16.76 | 13.67 | 13.72 | 1.08× | 1.08× | 1.00× |
| 50000 | 1000 | 63 | 793.7 | 27.39 | 30.51 | 32.47 | 32.59 | 0.84× | 0.84× | 1.00× |
| 100000 | 1000 | 64 | 1562.5 | 45.71 | 48.16 | 44.07 | 44.20 | 1.04× | 1.03× | 1.00× |

CSV: `/scratch/hguo/codata_async_bench.csv` (also `/tmp/codata_async_quick.csv`)

## Analysis — Mid-range 0.6× Does NOT Improve

- **Mid-range dip persists:** 50K steps100 0.87× (GM faster), 50K steps1000 0.84×. Original 0.6× at 20K-100K RK4 (from `CODATA_MIDDLE_DIP.md`) improved to 0.87-1.11× via Q8 thresh32 1/SM, but async adds ~0% (async/sync 0.996-1.00×). **0.6× not fixed by async.**
- **Why negligible:** Staging 11.6K ×63=0.73 MB → 0.78 µs vs compute 3-44 ms (1.6% overhead at 50K 100 steps, 0.2% at 1000 steps). RK4 4× evals 32 queries/step, 92% steps surface fallback (8 steps in-tile then 92 fallback) dominates; occupancy 37.5% vs GM 50% and MPMC contention (56 workers Q8 →7 per queue) dominate. Overlapping 0.78 µs with batch management (10 µs) saves ≤1% — within noise, measured 0.3% slower (pipeline overhead > gain).
- **Roofline:** Plume RK4 100 steps 20K → flops 20K×100×100=200M, GM 1.55 ms →129 GFLOPS 1.25% peak A30 vs CoDATA 1.40 ms →143 GFLOPS 1.39% peak. No change async.
- **Surface vs GM:** TM-POP 1.70 ms vs GM 1.55 ms at 20K (TM slower due to surf3Dread latency), but CoDATA sync 1.40 ms beats both via shared reuse for 8-step stay.
- **Turning point:** Still ~100K RK4 (1.07×) vs paper 35K A100 (10.22× at 1M). A30 56SM 48KB 1/SM vs A100 108SM 164KB 3/SM gap unchanged.

## Repro

```bash
cmake -S . -B /scratch/hguo/build-codata-async -Dndarray_DIR=... -Dyaml-cpp_DIR=... -DVTK_DIR=... -DCMAKE_CUDA_COMPILER=.../nvcc -DCMAKE_CUDA_ARCHITECTURES=80 -DFTK_ENABLE_BENCHMARKS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build /scratch/hguo/build-codata-async -j8 --target bench_codata_async bench_codata_gpu_verify
./build/benchmarks/bench_codata_async --csv /scratch/hguo/codata_async_bench.csv
./build/benchmarks/bench_codata_gpu_verify --n 10000 --steps 100 --integrator RK4
```

Push: `origin/codata-async` aa71ee3

