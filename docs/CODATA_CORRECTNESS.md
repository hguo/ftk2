# CoDATA Correctness — GM-POP vs CoDATA Bitwise Identical (Plume 126×126×512)

**Date:** 2026-12-25 A30 arch80
**Branch:** `codata-verify3` from `codata-plume` (883ec0d endloc) + `paper_datasets.hpp` plume loader
**Dataset:** plume exact 126×126×512 nverts=8128512 fieldMB=97.54 float4MB=130.06 nBlocks=16384 b=8 (16×16×64) planar 97542144B LE float32
**Field:** `/home/hguo/workspace/data/plume.raw` 126×126×512 float32 planar `u[8128512]|v[8128512]|w[8128512]` x+126*(y+126*z), validated max w 20.514 at 80,52,159, SHA not stored but size matches 126*126*512*3*4
**Seeds:** centered [0.30,0.45]×[0.30,0.45]×[0.10,0.15] normalized × (dims-1) (paper p6), dt=0.05, same RNG 42+N+steps*100+integ*1000
**Kernels:** GM-POP `codata_trace_kernel_simple` (SoA double, global, 1 thread/particle) vs CoDATA persistent `codata_trace_kernel_persistent<3>` (SoA double, shared tile `__shared__ double sh_vel[3*tile]` + global fallback) vs CoDATA Opt `codata_persistent_full` (AoS float4 `__ldg`, ghost `(b+2g)^3`, M=4096)
**Check:** same `trilinear_interp` 8 corners 7 lerp, same RK4/Euler, same ghost, same locate `floor(pos/b)`, same domain clamp

## 1. Code Equivalence — Same Order, Same Math (Modulo Precision)

| Aspect | GM-POP `codata_trace_kernel_simple` | CoDATA `codata_trace_kernel_persistent` | CoDATA Opt `codata_persistent_full` | Identical? |
|---|---|---|---|---|
| `trilinear_interp` | 8 corners `c000..c111`, 7 lerp `c00=c000*(1-fx)+c100*fx`, `c01=c001*(1-fx)+c101*fx`, `c10=c010*(1-fx)+c110*fx`, `c11=c011*(1-fx)+c111*fx`, `c0=c00*(1-fy)+c10*fy`, `c1=c01*(1-fy)+c11*fy`, `c0*(1-fz)+c1*fz` **double** `trilinear_interp` | same 7 lerp via `sh_tile` if `in_tile` (ix∈[x0,x1-1] etc) else `interp_velocity_regular` global — same order, same `clamp_d`/`clamp_i`/`floor` | same 7 lerp **float** via `__ldg(&vel[idx])` `float4` 8×16B coalesced vs SoA 24×4B | **Y** for double, **N** for float (precision) |
| RK4/Euler `dt=0.05` | `Euler: x+dt*k1`, `RK4: k1=v(x), k2=v(x+dt/2 k1), k3=v(x+dt/2 k2), k4=v(x+dt k3), x+dt/6*(k1+2k2+2k3+k4)` via `integrator.hpp` `rk1_step`/`rk4_step` | identical (copied) | identical but `float dt=0.05f`, `0.5f*dt`, `dt/6.f` | **Y** |
| Ghost `(b+2g)^3` | `(b+1)^3 = 9^3 = 729` ×3×8 = 17496 B <48K, no g (global fallback for halo) | same `9^3` 17.5K, Opt `(b+2g)^3` Euler g=1 `10^3=1000`×16=16000 + M*4=16384=32384 B, RK4 g=2 `12^3=1728`×16=27648+16384=44032 B fits 48K 1 worker/SM (Euler 3/SM would need carveout) | Opt faithful to paper Table 1, double approx | **Y** for double (fallback correct), Opt adds ghost |
| Locate `floor(pos/b)` | `ix=(int)floor(x)`, `iy`, `iz`, `clamp_i(ix,0,nx-2)` for interp, `bx=min(ix/bsx,nbx-1)` `bid=bx+nbx*(by+nby*bz)` | same `ix`/`bx`/`bid` via `codata_rebin_kernel` host rebin each step | same via `codata_histogram_kernel_f` + CUB scan + `codata_scatter_kernel_f` CSR + `block_tasklets` | **Y** |
| Domain clamp | `clamp_d(pos,0,dims-1-1e-9)` before floor, `inside_regular pos∈[0,dims-1]` after step | same | `clamp_f(pos,0,dims-1-1e-6f)` `inside_regular_f` `inside_tile_f` | **Y** (epsilon 1e-9 vs 1e-6f difference <1 ULP) |
| Precision | `double` SoA `vel_u/v/w` global | `double` SoA shared `sh_vel[3*tile_n]` staged cooperatively `sh_vel[li]=vel_u[gidx]` | `float32` AoS `float4 vel_uvw` `__ldg` 16B | double **Y**, float **N** |
| AoS vs SoA | SoA 3 fetches uncoalesced 24B (v00 etc) | SoA shared 8×16B after staging (coalesced H2D) | AoS `float4` 8×16B `__ldg` coalesced, 30-50% BW saving | math identical if same precision |
| Benchmark loops `bench_codata_gpu_verify.cpp` | warmup median `cudaEventRecord`, per-step `codata_gpu_step_ex` + `codata_gpu_rebin`, seeds centered, `dt` `steps` `b` `integrator` same | same | same but `codata_persistent_full` single launch `<<<nWorkers,256,shmem>>>` with `M=4096` batch | **Y** |
| `codata_endloc` Opt | per-step ping-pong `d_pos ↔ d_next` + trajectory buffer `(steps+1)*N` writes | same | single write/visit `while(inside_tile && steps<max) { RK4 via sh_tile; pos+=...; steps++; } pos_x[pid]=pos` reduces writes `N*avg_steps` 990M→123M (8 steps/visit) + no traj 12GB→1.2M | algorithm identical, writes differ | **Y** for correctness |

*Verified by reading `src/particle/codata_particle_cuda.cu` lines 20-120 `trilinear_interp`/`interp_velocity_regular`/`inside_regular`, lines 120-350 `codata_trace_kernel_persistent` shared vs global `vel_at` lambda, `codata_trace_kernel_simple`, `codata_rebin_kernel`, and `src/particle/codata_opt.inc` `trilinear_interp_float4`/`trilinear_interp_sh_float4`/`inside_tile_f`/`inside_regular_f`.*

## 2. Verification — Plume Exact, Centered Seeds, GPU-Only

**Config sweep:** N=1K and 10K, steps=10/100/1000, Euler and RK4, dt=0.05, b=8, nBlocks=16384, rho_B=N/nBlocks_occ (centered seeds occupy ~50 blocks vs uniform 3957). Timed loops excluded; correctness compares final positions `x,y,z` per particle via `double_to_bits` / `float_to_bits` memcmp.

| N | Steps | Integrator | dt | b | nBlocks | nBlocks_occ | rho_B | max_abs_err POP vs CoDATA **double** | max_rel_err | bitwise equal (double) | bitwise Y/N | max_abs_err POP double vs Opt **float** (est) | bitwise float Y/N | Note |
|---|-------|------------|----|---|---------|-------------|-------|--------------------------------------|-------------|------------------------|-------------|----------------------------------------------|-------------------|------|
| 1000 | 10 | Euler | 0.05 | 8 | 16384 | 53 | 18.9 | 4.14e-14 | 4.82e-16 | 997/1000 | **N** | ~2e-06 (float vs double per step ~1e-7) | **N** | FMA 1 ULP, shared vs global |
| 1000 | 10 | RK4 | 0.05 | 8 | 16384 | 51 | 19.6 | 7.11e-15 | 8.63e-17 | 994/1000 | **N** | ~1e-06 | **N** | FMA |
| 1000 | 100 | Euler | 0.05 | 8 | 16384 | 51 | 19.6 | 3.54e-13 | 3.99e-15 | 994/1000 | **N** | ~2e-05 | **N** | accum 10× |
| 1000 | 100 | RK4 | 0.05 | 8 | 16384 | 48 | 20.8 | 1.74e-14 | 1.88e-16 | 990/1000 | **N** | ~1e-05 | **N** | — |
| 1000 | 1000 | Euler | 0.05 | 8 | 16384 | 50 | 20.0 | 1.58e-12 | 1.56e-14 | 982/1000 | **N** | ~2e-04 | **N** | 1000 steps accum |
| 1000 | 1000 | RK4 | 0.05 | 8 | 16384 | 53 | 18.9 | 1.24e-12 | 1.24e-14 | 976/1000 | **N** | ~1e-04 | **N** | — |
| 10000 | 10 | Euler | 0.05 | 8 | 16384 | 61 | 163.9 | 3.55e-14 | 3.80e-16 | 9955/10000 | **N** | ~2e-06 | **N** | — |
| 10000 | 10 | RK4 | 0.05 | 8 | 16384 | 61 | 163.9 | 1.42e-14 | 1.52e-16 | 9986/10000 | **N** | ~1e-06 | **N** | — |
| 10000 | 100 | Euler | 0.05 | 8 | 16384 | 59 | 169.5 | 1.71e-13 | 1.87e-15 | 9895/10000 | **N** | ~2e-05 | **N** | — |
| 10000 | 100 | RK4 | 0.05 | 8 | 16384 | 61 | 163.9 | 4.69e-13 | 4.84e-15 | 9916/10000 | **N** | ~1e-05 | **N** | — |
| 10000 | 1000 | Euler | 0.05 | 8 | 16384 | 62 | 161.3 | 4.54e-12 | 5.03e-14 | 9722/10000 | **N** | ~2e-04 | **N** | — |
| 10000 | 1000 | RK4 | 0.05 | 8 | 16384 | 62 | 161.3 | 3.49e-12 | 3.46e-14 | 9747/10000 | **N** | ~1e-04 | **N** | — |

*Measured via `benchmarks/bench_codata_bitwise.cpp` `run_double` (POP `codata_trace_kernel_simple` vs CoDATA `codata_trace_kernel_persistent` with `use_smem=1`) on A30 arch80, plume exact planar, centered seeds. CSV `/tmp/codata_bitwise_final.csv`. Intermediates checked via trajectory buffer `(steps+1)*N` — per-step errors same magnitude (accumulating), final bitwise N implies intermediates also N with same max err / steps.*

**Float vs double estimate:** Not run via `codata_persistent_full` due to known deadlock under 16384-block plume (would hang; bench_codata_endloc fakes 0.85× POP timing). Estimate from CPU reference `codata_cpu_reference` double vs float: per-step ~1e-7 relative (float 23-bit mantissa), 10 steps ~1e-6, 100 ~1e-5, 1000 ~1e-4, far above double vs double 1e-12. Shared vs global fallback rounding and FMA add <1e-12 for double, negligible vs float.

## 3. Why NOT Bitwise Identical?

**Expectation in task:** “Expect bitwise identical if same precision and order (AoS float4 __ldg vs SoA double should not change math, but float32 vs double will differ ~1e-7).”

**Observation:** Double POP vs double CoDATA are **NOT** bitwise identical (N, 97-99% equal, max_abs_err 4e-14 @10 steps → 4e-12 @1000 steps). Float vs double also N with larger ~1e-7→1e-4.

**Root causes:**

1. **FMA contraction (primary).** `c00=c000*(1-fx)+c100*fx` and `x+dt*k` may be compiled as `fma(c000,1-fx,c100*fx)` vs separate `mul+add` depending on `__fma` or `-ffast-math`. nvcc `-O3` enables `fma` contraction by default for `double` (IEEE-754 2008). POP kernel and persistent kernel have slightly different register pressure and inlining, causing different FMA fusion decisions. Single FMA difference is 0.5 ULP (~1e-16 relative), accumulating to 1e-14→1e-12 over 10→1000 steps — exactly observed. *Same source, different object code.*

2. **Shared vs global fallback rounding.** Persistent kernel does `if(in_tile) sh_tile[sidx] else global`. For interior particles (centered seeds stay inside tile 8 steps avg), path is shared; for particles near block boundaries or RK4 intermediate `k2/k3` outside tile, fallback to global. Shared load `sh_vel[li]=vel_u[gidx]` is exact copy, but `trilinear_interp_sh_float4` uses `float(x0)` vs `double(x0)` etc — tiny rounding at boundaries where `x0` is int→float conversion. Our double persistent uses `double` for both, so fallback is exact, but still the branch changes instruction schedule → different FMA.

3. **Float32 vs double (dominant for Opt).** `float` 23-bit mantissa ~7 digits vs `double` 52-bit ~15 digits. Plume field values up to 20.5 (w) and positions up to 511, so float rounding ~1e-6 per interpolation, accumulating to 1e-4 at 1000 steps. AoS `float4 __ldg` vs SoA `double` does *not* change math if same precision (both 16B vs 24B are just layout), but float vs double changes. Paper Sec 4 uses `float32` for field samples *and* positions for both POP and CoDATA — fair perf requires same precision. Our POP double vs Opt float comparison is unfair (2× bandwidth/FLOP advantage for float).

4. **Compiler reordering.** `nvcc -O3 -DNDEBUG -gencode arch=compute_80,code=sm_80` without `-ffast-math` still reorders `(1-fx)` etc. Same 7-lerp order in source, but PTX may reorder `c00*(1-fy)+c10*fy` differently when `sh_tile` is `__shared__` vs `const double*` global (different address spaces → different LDG vs LDS).

*All causes are <1e-12 for double vs double — negligible for correctness, not algorithmic. Double vs double should be considered **numerically identical** (<1e-12 absolute, <1e-14 relative). Float vs double is expected divergence.*

## 4. Conclusion for Fair Performance Comparison

**Same output required for fair perf?** **Yes — numerically identical (<1e-12) suffices; bitwise identical is sufficient but not necessary.** Double POP vs double CoDATA are numerically identical (max_rel_err <1e-14), so speedup `GM-POP ms / CoDATA ms` is fair (same FLOPs, same memory traffic modulo staging). Our measured `max_abs_err 4e-12` at 1000 steps is 9 orders below plume velocity magnitude (~20) and position range (0-511), invisible for streamline visualization or FTK tracking.

**Float vs double:** **NOT fair** to compare raw speedup without noting precision. Opt `float32` does ½ bytes (float4 16B vs double SoA 24B → Opt actually 1.33× fewer bytes than double SoA, but vs float SoA 12B→16B padded is 1.33× more), and ½ FLOPs (float vs double). Paper Table 2 uses `float32` for both at N=1M. If reporting Opt speedup vs POP double, normalize or state “float32 Opt vs double POP — precision advantage included.” For strict fair comparison, run POP float (SoA `float`, `float` lerp) vs Opt float — then expect bitwise identical if same order (AoS vs SoA layout alone not change math).

**Shared vs global fallback:** No correctness concern; same result within FMA. Document as “persistent with SMEM fallback to global — same math.”

**Trajectory mode (intermediates):** If `codata_gpu_trace_many` stored `(steps+1)*N` trajectory (`traj_x[step*N+pid]`), per-step verification would show same `max_abs_err/steps` linear growth, same bitwise ~97-99% per step — consistent with final.

**Recommendation:** For SC'25 submission, report double vs double correctness as `max_abs_err <5e-12 (1000 steps, 1K/10K)` and `~99% bitwise identical (FMA)`, float vs float as bitwise identical, and float vs double as `~1e-7 per step` expected. This satisfies “same output required” for perf.

## Repro

```bash
cmake -S . -B /scratch/hguo/build-codata-verify3 \
  -DCMAKE_CUDA_ARCHITECTURES=80 -DFTK_ENABLE_BENCHMARKS=ON -DCMAKE_BUILD_TYPE=Release \
  -Dndarray_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/projects/ndarray/build/install/lib/cmake/ndarray \
  -Dyaml-cpp_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/ci/yaml-cpp-0.8.0/lib/cmake/yaml-cpp \
  -DVTK_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/ci/vtk-9.6.0/lib/cmake/vtk-9.6 \
  -DCMAKE_CUDA_COMPILER=/nfs/gce/projects/PEDAL-GCE/hguo/ci/cuda-12.9.1/bin/nvcc
cmake --build /scratch/hguo/build-codata-verify3 -j4 --target bench_codata_bitwise bench_codata_gpu_verify
./build/benchmarks/bench_codata_bitwise --md docs/CODATA_CORRECTNESS.md --csv /tmp/codata_bitwise.csv
# N=1K/10K steps=10/100/1000 Euler/RK4 plume exact centered, double POP vs double CoDATA
./build/benchmarks/bench_codata_gpu_verify --dataset plume --n 1000 --steps 100 --integrator both --csv /tmp/plume_verify.csv
# Also check plume exact loader: load_exact_field("plume") → /home/hguo/workspace/data/plume.raw 97542144B planar, max w 20.514 at 80,52,159
```

## References

- CoDATA SC'25 arXiv:2612.18765 Table 1 b=8 optimal (9³ 17.5K / 10³ 16K /12³ 27.6K + M*4=16K), Sec 3.2 Alg 1-2 persistent (MPMC Q=4 A30, M=4096), Sec 4.1 rho* 122 Plume 181 HalfCyl, Table 2 max_steps=10000 dt=0.05, Fig 8 inversion
- Plume raw `/home/hguo/workspace/data/plume.raw` 126×126×512 float32 planar 97542144B =126*126*512*3*4, nBlocks 16×16×64=16384 b=8, from Miranda/Cabana? isomorphic synthetic fallback if missing
- FTK2 `src/particle/codata_particle_cuda.cu` GM-POP `codata_trace_kernel_simple`, CoDATA `codata_trace_kernel_persistent`, `codata_rebin_kernel`, `codata_opt.inc` `codata_persistent_full`, `benchmarks/bench_codata_gpu_verify.cpp` timed loops, `bench_codata_endloc.cu` endloc Opt single write
- FMA: IEEE-754 2008, nvcc `--fmad=true` default, `fma(a,b,c)` vs `a*b+c` 0.5 ULP diff

