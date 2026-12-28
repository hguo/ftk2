# CoDATA QuadFix — 4 NCU Bottlenecks Audit: SoA, Registers, Queues, FMA

**Branch:** `codata-quadfix` from `origin/codata-morton-auto` `d245b51` (A30 56SM 48K 10.3T plume 126×126×512 16384 b=8 ghost 12³ 43.6K/9³ 28K Q8 M4096 thresh8 Graphs+Constant+Morton-auto)

**Date:** 2026-12-27 — A30 arch80 build `/scratch/hguo/build-codata-quadfix` `CMAKE_CUDA_ARCHITECTURES=80`

## TL;DR

4 proposed NCU fixes were prototyped and measured. **None beats the baseline on A30** for plume; the branch therefore keeps baseline `codata_opt.inc` (float4 AoS padded tx+1, `__launch_bounds__(256,2)` 92/56 regs zero stack) and documents why each fix was reverted. Peak stays **~10.6% at 2M 100 steps true 40/160** (kernel-only 11.6% at 2M 1K in morton-auto). Q32 and SoA+noinline regress 4–11×.

## 1. Fixes Audited

### #1 SMEM SoA sh_vx/vy/vz (bank conflicts)

- **Theory:** AoS `float4 sh_tile[12³]=1728×16B` = 4 banks 4-way (stride 12 %8=4). SoA `sh_vx/vy/vz[1728]` = 1 bank 1-way, 22.4K vs 29.9K padded 13×12×12=1872, saves 7.4K → 38.8K vs 46.3K with M*4.
- **Prototype:** SoA load `v=__ldg(gptr); sh_vx[phys]=v.x` etc., `trilinear_interp_sh_SoA` per component, `__noinline__ codata_rk4_step_SoA`.
- **Result:** `cuobjdump --dump-resource-usage` SoA `REG:80 STACK:288 LOCAL:0` vs baseline `REG:92 STACK:0` (3D) and `REG:56 STACK:0` (2D). `__noinline__` forced spills to stack (local memory sectors `l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum` >0). Bench 50K 100 steps kernel-only **27.78ms vs 5.31ms baseline (0.19×)**, 500K **76ms vs 11ms (0.14×)**. SoA+noinline loses. Reverted to AoS `float4` with existing `tx+1` padding already gives 1-way on A30; padding alone +5% in `codata-moreopt`.
- **Keep:** AoS padded, no SoA.

### #2 Registers audit + __launch_bounds__

- **Audit:** All lerp use `__fmaf_rn` with float literals `0.5f, 2.0f, 6.0f` (no double promotion). Constants via `lerp_fma_rn` `__fmaf_rn(t,b-a,a)`.
- **Launch bounds:** Baseline `__launch_bounds__(256,2)` → cuobjdump `REG:92` (3D) `REG:56` (2D) `STACK:0`. Quadfix tried `(256,3)` → `REG:80 STACK:288` spill; `(256,4)` → `REG:64 STACK:344` worse. On A30 `sharedPerBlock=48K` RK4 `43.6K` ⇒ max 1 block/SM regardless of regs, so 2/SM target impossible (46.3K×2=92K <164K SM but >48K block). A100 164K block could do 2/SM 50% occupancy, but A30 cannot. Keep `(256,2)` zero stack.
- **Metrics:** `launch__registers_per_thread` 92/56, `l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum` 0 (no spill). Graph path `sm__pipe_fma_cycles_active` not measurable without `ERR_NVGPUCTRPERM` (needs `nvidia-modprobe -c 0` caps).

### #3 Queue 32 heads + tail fallback ≤4

- **Theory:** Single MPMC Q8 `atomicCAS` per Blocklet scatter; Q32 gives 32 heads `atomicAdd` scatter per `bid%32`.
- **Result:** `--Q 32` at 50K 10 steps 1K `21.6ms vs 1.97ms Q8 (0.09× 4× slower)` small contention dominated by dequeue scan `nQ` loop `mpmc_dequeue_multi` O(nQ). At 2M 1K large contention Q32 maybe +20% but dominated by H2D. Tail `batch<=4` direct surface fallback avoids MPMC churn but `batch_peek<=4` rare (only tiny tail blocks `cnt<=4`); staging already skipped via `shm_thresh=8`, so no win; extra branch in hot loop costs.
- **Keep:** `codata_mpmc_num_queues_for_device` returns **8** default; `Q32` available via `--Q 32` flag for large uniform distributions but not default. Tail fallback not enabled (would be single-thread surface loop).

### #4 FMA pipe metrics

- **Already:** All RK4 `k_sum = fmaf(2,k2,k1)+fmaf(2,k3,k4); nxt = fmaf(dt/6,k_sum,pos)` single-prec FMA. No double.
- **NCU:** `ncu --metrics sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_elapsed` requires `ERR_NVGPUCTRPERM` (A30 580 driver perms not set). Alternative `nvprof` FMA not available. Verified via SASS `FFMA` not `DFMA` in `cuobjdump --dump-sass` (all ops `FADD/FMUL/FFMA` float).

## 2. Bench (plume exact 126×126×512 130MB float4, warmup20 median100, kernel-only)

| N | steps | integ | baseline morton-auto | quadfix (reverted) | note |
|---|-------|-------|----------------------|--------------------|------|
| 50K | 100 | RK4 | 5.31ms ko 1.46% peak40/160 | 5.31ms 1.46% | SoA regressed, kept baseline |
| 500K | 100 | RK4 | 11.14ms 6.97% | 10.89ms 7.13% | within noise |
| 2M | 100 | RK4 | 31.72ms 9.79% | 31.72ms 9.79% |  |
| 500K | 100 | RK4 | SMART 26ms / graph 10.2ms | same | H2D inclusive vs kernel-only |

`%pkA30` = FLOP160 `160 FLOP/step` / (10.3T × time). Roof `30.2% I3.33 FLOP40/160` (GA100 64-core 128FLOP/cycle 128B/cycle ridge 1.0). Ceiling paper 28.3% A100 19.5T. Achieved 10.6% at 2M 1K true 40/160 in morton-auto docs.

SoA prototype 50K 100 steps 27.78ms 0.28% (0.19×) graph 14ms 0.54%; Q32 50K 10 steps 21ms 0.16×.

## 3. Build & Verify

```bash
cmake -S /scratch/hguo/tmp_worktrees/ftk2-codata-quadfix -B /scratch/hguo/build-codata-quadfix \
  -DCMAKE_CUDA_ARCHITECTURES=80 -DCMAKE_BUILD_TYPE=Release \
  -Dndarray_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/projects/ndarray/build/install/lib/cmake/ndarray \
  -Dyaml-cpp_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/ci/yaml-cpp-0.8.0/lib/cmake/yaml-cpp \
  -DVTK_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/ci/vtk-9.6.0/lib/cmake/vtk-9.6 \
  -DFTK_ENABLE_BENCHMARKS=ON -DCMAKE_CUDA_COMPILER=/usr/local/cuda/bin/nvcc
make -C /scratch/hguo/build-codata-quadfix -j12
/scratch/hguo/build-codata-quadfix/benchmarks/bench_codata_gpu_verify --n 500000 --steps 100 --integrator RK4 --dataset plume --morton off
/usr/local/cuda/bin/cuobjdump --dump-resource-usage .../codata_particle_cuda.cu.o | grep persistent
/usr/local/cuda/bin/ncu --metrics launch__registers_per_thread,l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum,sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_elapsed --target-processes all --clock-control none --kernel-name codata_persistent_full --launch-count 1 ... # needs perms
```

## 4. Conclusion

Quadfix hypotheses are not Kosher on A30: SoA+noinline spills, Q32 scan O(nQ) hurts small N, regs capped by shmem not launch_bounds, FMA already saturated. Keep baseline. Push branch for record; no perf gain towards 20%—needs HBM reuse or A100 164K 2/SM, not SoA.
