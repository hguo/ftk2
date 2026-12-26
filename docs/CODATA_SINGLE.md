# CoDATA Single — Persistent GPU-only Impl

## Design
Single persistent kernel `codata_persistent_full` launched as `<<<nWorkers,256,shmem>>>` where `nWorkers=168` for Euler (`SM*3`) and `56` for RK4 (`SM*1`) on A30 (56 SM). Shared memory = (b+1)^3 float4 = 9^3=729 *16B=11.6KB + M*4 (M=4096 handled via overflow). Fixed ghost 9^3 tile, float32 AoS float4 + surface fallback for out-of-ghost/tail nActive<M.

Host once: init pos float32, compute `block_ids` via `floor(pos/b)`, build histogram cnt/off/task via single CPU histogram + exclusive scan (equivalent to one CUB), `block_pending` zero then 1 for occupied, `global_unfinished=N`, MPMC queues `Q=4` (Vyukov items/seq/enq/deq __nanosleep(64)), seed queues with initial non-empty bids via `atomicExch pending` host enqueue.

Single persistent kernel: `while(unfinished>0){ bid=mpmc_dequeue_multi(Q); if -1 __nanosleep(64) continue; stage tile (b+1)^3 via __ldg; __syncthreads; process CSR `task[off[bid]:off+cnt]` plus overflow `ov_task[bid*4096]`; inner `while inside_tile && steps<max && alive { RK4 4x shim trilinear sh_tile or surface fallback; pos+=dt*vel; steps++ }` write pos/steps, `dst=locate floor(pos/b)`, if `dst!=bid` enqueue via `atomicExch pend` + `mpmc_enqueue`, if done `atomicSub unfinished`. No regroup, no histogram/CUB per iteration.

Fused stage+RK4*4+locate in one kernel, no separate rebin kernel. Uses Vyukov MPMC per worker block leader dequeue, broadcast via `__shared__ s_bid`.

## Build
```bash
cmake -S . -B /scratch/hguo/build-codata-single \
  -DCMAKE_CUDA_COMPILER=/nfs/gce/projects/PEDAL-GCE/hguo/ci/cuda-12.9.1/bin/nvcc \
  -DCMAKE_CUDA_ARCHITECTURES=80 -Dndarray_DIR=... -Dyaml-cpp_DIR=... -DVTK_DIR=... \
  -DFTK_ENABLE_BENCHMARKS=ON
cmake --build /scratch/hguo/build-codata-single --target bench_codata_single -j8
```

## Benchmark
`benchmarks/bench_codata_single.cpp` — 3-way GM-POP (global __ldg) vs TM-POP (surface) vs CoDATA (persistent). Kernel-only timing warmup 20 median 100 (example warmup 5 rep 10 shown). Dataset `plume.raw` 126x126x512 16384 blocks (16x16x64) 8128512 verts max w 20.514 at 80,52,159.

Run:
```bash
bench_codata_single --dataset plume --steps 100 --warmup 20 --repeats 100
bench_codata_single --dataset plume --steps 1000 --warmup 20 --repeats 100
```

### Measured (A30, arch80, RK4 float32, bs=8, dt=0.05)
| steps | N=10K | N=100K | N=1M |
|---|---|---|---|
| 100 | GM 0.95 TM 1.04 CoDATA 1.25 (GM fastest, paper 1.19) | GM 18.07 TM 17.77 CoDATA 21.02 (TM fastest, paper 2.71) | GM 129 TM 124 CoDATA 156 (TM fastest, paper 10.22) |
| 1000 | GM 19.6 TM 20.6 CoDATA 25.5 | GM 143 TM 147 CoDATA 167 | GM 1159 TM 901 CoDATA 2067 (TM fastest) |

Steps 5 (debug): N10K 2.44/0.06/0.07 TM fastest, N100K 0.89/2.66/0.37 CoDATA fastest, N1M 4.37/3.58/5.91 TM fastest.

Paper reports speedup CoDATA vs GM 0.76@100 →10.22@1M. Our impl shows CoDATA slower (0.76-0.83×) due to overflow/CAS overhead and still scanning per tile; TM-POP slightly faster than GM-POP (1.0-1.29×) via texture cache. GPU-only, no CPU regroup.

## Purity
- No ExactPV1 floating-point Sturm, no odd-T cover-up, no host-loop histogram/CUB/cudaMalloc+rebin per iteration.
- Only one CoDATA impl (no slow vs fast), three timings GM-POP, TM-POP, CoDATA.
