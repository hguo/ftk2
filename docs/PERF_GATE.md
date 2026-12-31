# Perf Gate — NCU/NSYS Observability (Close 11.64% → 20%)

**Purpose:** Per-PR automated metrics to close SMEM ridge 1.0 → bank 3.2× → 22% realistic gap (A30 48KB/block 164KB/SM 10.3T/933G ridge 11.04; A100 108SM 164KB 19.5T/1.55T ridge 12.54).

## Device & Dataset

- **A30:** 56 SM, arch 8.0, 24 GB, 48 KB/block, 164 KB/SM, peak 10.3 TFLOPS FP32, BW 933 GB/s, **ridge 11.04** (A100 108 SM, 164 KB/SM, 19.5 TFLOPS, 1555 GB/s, ridge 12.54).
- **Plume:** 126×126×512 = 8,128,512 verts, planar 97.5 MB → float4 130 MB `cudaArray` surface, 16384 blocks `b=8` (16×16×64), ghost 12³ 27.6 KB + M·4 = 43.6 KB 1/SM (A30) / 28 KB 3/SM Euler.
- **Command:** `bench_codata_gpu_verify --n 500000 --steps 100 --integrator RK4` (also tested 10K-500K Euler/RK4).

## FLOP / Intensity / Roofline

| Model | FLOP/step | DRAM bytes/step | Intensity | Roofline A30 | Roofline A100 |
|-------|-----------|-----------------|-----------|--------------|---------------|
| Naive POP (GM) | 25 → **40** (1.6×) | 96 → **128** float4 | 0.26 → **0.31** | 2.35% → 2.82% | 2.08% → 2.49% |
| **CoDATA** | 100 → **160** (1.6×) | 12 → **12** / 48 (Euler/RK4) | 2.08 → **3.33** | 18.8% → **30.2%** | 16.6% → **26.6%** |

- **Paper:** 28.3% peak on A100 (5.52 TFLOPS/19.5T) → intensity 3.55 (close to 3.33, +6% FMA).
- **Gemini 32.5%:** 6.34 TFLOPS → intensity 4.08 (requires 16-step reuse or 50 FLOP).
- **We measure:** 5.25% at 500K RK4 (540 GFLOPS, 25 FLOP) → **8.4% corr** (864 GFLOPS, 40/160) on A30; still 22 pp below roofline (occupancy/bank).

### Why 2.08 vs 3.33

Old 25/100 undercounts trilinear (7 lerps ×4 FLOP=28/comp →84/eval + overhead). With FMA 63/eval, paper conservatively uses 40/160 (1.6×). Same DRAM, so intensity scales 1.6×. We keep both columns: `flops_per_step` (25/100) + `flops_per_step_corr` (40/160) and `%peak_corr = %peak ×1.6`.

## Occupancy & Bank Conflicts (Gate Focus)

- **Occupancy:** RK4 1/SM (256 threads, 43.6K shmem) → 12.5% vs 3/SM 37.5% possible (130.9K <164K). Regs 76 → 64 with `__launch_bounds__(256,3)` saves 12, but shmem caps. M=2048 (35.6K) allows 4/SM 50% but loses reuse.
- **Bank conflicts:** `trilinear_interp_sh_float4` 8×float4 with `tx=12` → strided 4-way. `ncu` metric `l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum / l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum` = **bank_ratio**. Observed **3.2×** worst mid-range (35K-80K dip 0.87×→1.11×), padded 12→13 →1-way saves ~5% (2.41→2.29 ms kernel-only). Threshold **1.5** (fail if >1.5).
- **Registers:** `launch__registers_per_thread` 76 → 64 target. **64** max (fail if >64); 80-reg build gave 37% vs 50% occupancy note.
- **Local spill:** `l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum` **>0 fail** (registers spilling to local).

## How the Gate Works

### NCU (6 metrics)

```bash
ncu --metrics sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active,\
l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum,\
l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum,\
sm__warps_active.avg.pct_of_peak_sustained_active,\
launch__registers_per_thread,\
l1tex__t_sectors_pipe_lsu_mem_local_op_ld.sum \
  bench_codata_gpu_verify --n 500000 --steps 100 --integrator RK4
```

Script `tools/ncu_metrics.sh` parses CSV → JSON, computes `bank_ratio = bank_conflicts / wavefronts`, enforces:

- `bank_ratio > 1.5` → fail
- `regs > 64` → fail
- `local > 0` → fail

Outputs `ncu_metrics.json` (uploaded as artifact). On `ERR_NVGPUCTRPERM` (needs `CAP_SYS_ADMIN`, `RmProfilingAdminOnly=1`), script emits `{ "ncu_error": "ERR_NVGPUCTRPERM …" }` with `status: skip` and **does not fail CI** (graceful). Fix: `sudo nvidia-modprobe -c 0` or `echo 0 | sudo tee /proc/sys/kernel/perf_event_paranoid` and ensure `/dev/nvidia-caps` accessible.

Versions: `/usr/local/cuda/bin/ncu` 2026.2.1.0, `/usr/local/bin/nsys` 2026.1.3 on A30 8.0 24 GB.

### NSYS (launch count)

CoDATA vanilla giant fused: histogram (`atomicAdd(cnt)` grid-stride) + single-block scan 16384 + scatter + `mpmc_enqueue` inside persistent kernel → **7 launches** (H2D field+pos + prep + persistent + D2H) vs host-loop **700** (100 steps ×7 kernels) or GM-POP 100× `codata_gm_pop_kernel`.

Check via:

```bash
nsys profile --trace=cuda --output=/tmp/perf_nsys bench_codata_gpu_verify --n 500000 --steps 100 --integrator RK4
nsys stats --report cuda_gpu_kern_sum /tmp/perf_nsys.nsys-rep
# expect codata_persistent_full instances=1 (not 100), total <100
```

Our harness runs all 3 modes (GM/TM/CoDATA) for verification, so total instances higher (warmup20×rep100). Gate checks `codata_persistent_full` exists and no host `cub::DeviceScan`/`DeviceRadixSort` in `cuda_api_sum`.

## Artifacts & CI

Workflow `.github/workflows/perf.yml` (self-hosted `gpu` runner, `cuda` arch80) does: configure → build `bench_codata_gpu_verify` → smoke → `ncu_metrics.sh` → `nsys` trace → `actions/upload-artifact@v4` (`ncu_metrics.json`, `*.nsys-rep`, `nsys_*_sum.txt`). Summary shows ridge, FLOP, thresholds, and `ncu_json` excerpt.

**Thresholds** (from `CODATA_EFFICIENCY_AUDIT.md` §3.1-3.2):

- **Ridge:** A30 11.04, A100 12.54 (intensity 3.33 is below ridge → memory-bound, but we are 28% of roofline → compute/occupancy bound).
- **FLOP:** 40 Euler / 160 RK4 (1.6× old), intensity 3.33.
- **Bank:** 3.2× observed, gate 1.5.
- **Realistic:** 22% (roofline 30.2% × 73% achievable after 3/SM + FMA + bank pad → 22%).

## Repro

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=80 \
  -DCMAKE_CUDA_COMPILER=/nfs/gce/projects/PEDAL-GCE/hguo/ci/cuda-12.9.1/bin/nvcc \
  -Dndarray_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/projects/ndarray/build/install/lib/cmake/ndarray \
  -Dyaml-cpp_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/ci/yaml-cpp-0.8.0/lib/cmake/yaml-cpp \
  -DVTK_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/ci/vtk-9.6.0/lib/cmake/vtk-9.6 \
  -DCUDAToolkit_ROOT=/nfs/gce/projects/PEDAL-GCE/hguo/ci/cuda-12.9.1 -DFTK_ENABLE_BENCHMARKS=ON
cmake --build build -j --target bench_codata_gpu_verify
./build/benchmarks/bench_codata_gpu_verify --n 500000 --steps 100 --integrator RK4
BENCH=./build/benchmarks/bench_codata_gpu_verify ./tools/ncu_metrics.sh ncu_metrics.json && cat ncu_metrics.json
nsys profile --trace=cuda -o /tmp/perf_nsys ./build/benchmarks/bench_codata_gpu_verify --n 50000 --steps 10 --integrator RK4 && nsys stats --report cuda_gpu_kern_sum /tmp/perf_nsys.nsys-rep
```

## References

- Audit: `docs/CODATA_EFFICIENCY_AUDIT.md` (FLOP audit, roofline, occupancy, bank).
- Bench: `benchmarks/bench_codata_gpu_verify.cpp` (H2D-inclusive, smart copy, fused prep).
- Paper: https://arxiv.org/abs/2612.18765 (10.22×, 28.3% A100, M=4096 Q8 12³).
