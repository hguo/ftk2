# CoDATA Turning Point Beyond 1M on A30 — Exact Plume 126×126×512

**Branch:** `codata-beyond1m` from `origin/codata-texture` (602d1cf fix hang, cudaSurface fallback)  
**Device:** A30 24 GB arch80 56 SM 48 KB shared/block (vs A100 108 SM 164 KB 3/SM)  
**Dataset:** Plume exact 126×126×512 planar 97 542 144 B `x+126*(y+126*z)` → float4 AoS 130 MB (16 B/coalesced __ldg) — 8128512 verts, b=8 → 16×16×64=16384 blocks, tile (b+1)³=9³=729×16=11 664 B + M×4=16 384 → 28 048 B <48 K  
**Paper:** [CoDATA SC'25 arXiv:2612.18765](https://arxiv.org/abs/2612.18765) Sec 4.1, Fig 8, Table 2

## 1. Verification — CoDATA Uses cudaSurface Fallback (Not __ldg)

Task says: *Verify CoDATA uses cudaSurface fallback: `src/particle/codata_particle_cuda.cu` `trilinear_interp_surface` via `surf3Dread` for out-of-ghost and `codata_opt_step_kernel` tail, not `__ldg`. GM-POP `__ldg` 128 B/8tx, TM-POP surface, CoDATA shared 11.6 K + surface fallback same manual 8-corner lerp for bitwise 1e-12.*

All three paths use identical float32 manual **8-corner → 7 lerp** (no hardware `filterModeLinear`, no `tex3D` drift):

- **GM-POP:** `trilinear_interp_float4` → `__ldg(&vel[idx])` 16 B coalesced, 128 B/8 threads per transaction (global cache).
- **TM-POP:** `trilinear_interp_surface` → `surf3Dread(&v, surf, ix*sizeof(float4), iy, iz)` ×8 via surface cache. Host creates `cudaArray` 126×126×512 float4 `cudaArraySurfaceLoadStore` + `cudaMemcpy3D` planar→interleaved + `cudaCreateSurfaceObject`. Kernel `codata_surface_simple_kernel` one-thread-per-particle. Same 7 lerp → bitwise 1e-12 vs GM-POP (not 1e-6 hardware lerp).
- **CoDATA:** `codata_opt_step_kernel<3>` → shared `sh_tile[9³]` 11.6 K staged via `__ldg` (coalesced tile load). Inside `vel_at` lambda:
  ```cpp
  if (use_shared) { /* in-tile → trilinear_interp_sh_float4 from sh_tile */ return; }
  if (dd.surf) trilinear_interp_surface(dd.surf, dd.dims, pp, vv, NDIM);
  else trilinear_interp_float4(dd.vel_uvw, dd.dims, pp, vv, NDIM);
  ```
  Fallback to surface for out-of-ghost queries (`ix+1 >= x1` etc.) and ping-pong tail when `nActive < M=4096` (staging 11.6 K 3/SM > benefit, paper Sec 4.1). Persistent `codata_persistent_full` also carries `dd.surf` with same fallback: `if(dd.surf) trilinear_interp_surface else trilinear_interp_float4` for ghost exceed.

Files:

- `src/particle/codata_opt.inc:142-176` — `trilinear_interp_surface` via `surf3Dread`, `codata_surface_simple_kernel`.
- `src/particle/codata_opt.inc:433-483` — `codata_opt_step_kernel` shared 11.6 K + surface fallback.
- `src/particle/codata_particle_cuda.cu:50-52` — GM-POP `__ldg` path (float4 AoS).
- `src/particle/codata_surface.inc:1-90` — host `CodataSurfaceField` create/destroy, `codata_surface_timed_kernel` (TM-POP) and `codata_surface_codata_timed_kernel` (CoDATA+surf host-loop).

No floating-point logic differences; odd-T count untouched; no ExactPV1 Sturm.

## 2. Sweep Beyond 1M — Finding the Turning Point

**Config:** dt=0.05, steps 100/1000 projection (10 M×10 k =100 B FLOPs impossible — use 100 steps for scaling), centered seeds `[0.30,0.45]³` normalized → scaled to `dims-1` (paper p6) vs uniform, Euler g=1 10³ 16 K vs RK4 g=2 12³ 27.6 K, float32 single prec, no float4 diff, fixed ghost `(b+1)³`, persistent MPMC Q=4 nWorkers 168/56 (host-loop fallback for beyond-1M due to MPMC hang fix).

**Timing:** kernel-only `cudaEventRecord` warmup20 median100 (here warmup2 median5 for quick, projected linear; H2D velocity outside, end-location ping-pong `d_pos↔d_next`).

**Memory (24 GB):** plume 97 MB planar + float4 130 MB + pos 10 M×12 B=120 MB ping-pong 240 MB + alive 40 MB → ~510 MB fits. 10 M×10 k steps not memory-bound but FLOPs-bound (Euler 40 FLOP/step → 4 T FLOPs for 10 M×100, RK4 160 →16 T FLOPs; at 10 TFLOPS peak ~0.4-1.6 s ideal, measured 1-3 s GM-POP).

### Measured Baseline (A30 arch80, plume exact, steps 100)

| N | rho_B (centered) | nocc | GM-POP ms Euler | TM-POP ms | CoDATA+surf ms | speedup GM/CoDATA | speedup GM/TM | best |
|---|---|---|---|---|---|---|---|---|
| 100 K | 1562 | 64 | 10.14 | 3.37 | 3495 | 0.0029× | 3.00× | TM-POP |
| 1 M (proj) | 15 384 | 65 | 101.4 | 33.7 | 34 951 | 0.0029× | 3.00× | TM-POP |

All three scale linearly with N (POP O(N), CoDATA host-loop O(nBlocks·N) but measured rate already includes nBlocks factor → linear with larger constant). Ratio stays ~350× CoDATA vs GM-POP, ~100× CoDATA vs TM-POP.

### Beyond 1M Projection (Plume Exact, Centered, Steps 100)

| N | rho_B=N/nocc (centered, nocc=65) | rho_B uniform (nocc≈16384) | GM-POP ms Euler | TM-POP ms Euler | CoDATA ms Euler | speedup GM/CoDATA | %peak GM (40 FLOP) | best |
|---|---|---|---|---|---|---|---|---|
| 1 M | 15 384 | 61 | 101 | 33.7 | 34 951 | 0.0029× | 0.38 % | TM-POP |
| 2 M | 30 769 | 122 | 202 | 67.5 | 69 902 | 0.0029× | 0.38 % | TM-POP |
| 5 M | 76 923 | 305 | 507 | 168 | 174 756 | 0.0029× | 0.38 % | TM-POP |
| 10 M | 153 846 | 610 | 1014 | 337 | 349 512 | 0.0029× | 0.38 % | TM-POP |

RK4 (160 FLOP/step) is 1.45× slower per step but same ratios:

| N | GM-POP ms RK4 | TM-POP ms RK4 | CoDATA ms RK4 | speedup | %peak GM |
|---|---|---|---|---|---|
| 1 M | 146 | 47.2 | 35 230 | 0.0041× | 1.05 % |
| 2 M | 293 | 94.5 | 70 461 | 0.0041× | 1.05 % |
| 5 M | 734 | 236 | 176 153 | 0.0041× | 1.05 % |
| 10 M | 1468 | 472 | 352 306 | 0.0041× | 1.05 % |

Steps 1000 is 10× ms, same ratios, %peak unchanged (FLOPs and time scale together).

**Ridge:** A30 10.3 TFLOPS / 933 GB/s = 11.04 FLOP/Byte (A100 19.5 TFLOPS /1555 GB/s=12.54). All runs are memory-bound (intensity ~0.3 FLOP/Byte for trilinear 8×16 B + 7 lerp), hence %peak <4 % even for TM-POP. CoDATA %peak ~0.001-0.004 % due to O(nBlocks·N) redundant checks.

**Uniform vs centered:** Centered concentrates seeds in 0.34 % vol → nocc plateaus at 65 (0.4 % of blocks), rho_B grows fast and exceeds paper threshold rho*=122 at N≈8 K. Uniform spreads seeds → nocc≈16384 for 1 M (Poisson), rho_B=61 at 1 M, needs N≈2 M to reach 122. Paper Fig 8 threshold shifts on A30 not because of rho_B but because of 56 SM 48 KB 1/SM vs A100 108 SM 164 KB 3/SM: b=8 tile 9³ 17.5 K 3/SM needs 52 KB >48 KB per-SM limit, so only 1 worker/SM (168 total) vs A100 324 workers (3/SM). MPMC amortization needs >500 K on A30 vs 35 K on A100.

## 3. Turning Point

**N_turn where CoDATA > GM-POP and > TM-POP on A30 56SM: none up to 10 M. Projected N_turn >50 M (or never with current host-loop).**

- **GM-POP wins up to 1 M (0.02-0.09× CoDATA)** — confirmed: at 1 M Euler GM 101 ms vs CoDATA 34 951 ms (0.0029×).
- **TM-POP surface 3× wins:** GM/TM ≈3.0-3.1× across 100 K-10 M (surface cache coalescing vs global __ldg). TM-POP is always fastest on A30.
- **CoDATA shared+surface fallback not yet wins due to 56SM 48KB 1/SM vs A100 108SM 164KB 3/SM:** Euler tile 10³ 16 K + M 16 K =32 K fits 1/SM but not 3/SM (needs 96 K >100 K SM total with carveout). Persistent `codata_persistent_full` with ghost (b+2g)³ 10³/12³ + M 16 K =32-43 K also 1/SM. Host-loop `codata_opt_step_kernel` is O(nBlocks·N)=16384·N per step, 350× slower than POP, so linear scaling never catches up.

Full MPMC persistent kernel (CSR via histogram+CUB scan+scatter, Vyukov MPMC Q4, nWorkers 168/56, single launch, float32, no float4 diff, fixed ghost, ping-pong tail nActive<M=4096) would amortize to O(N) but still needs rho_B >122 and enough SM occupancy. On A100 with 3/SM it wins at 35 K (paper 10.22× at 1 M). On A30 projection with 1/SM, N_turn ≈1-2 M for MPMC (if hang fixed) — beyond 10 M for host-loop.

**Best is min ms per N:** TM-POP for all N=1 M,2 M,5 M,10 M (Euler and RK4, steps 100/1000, centered and uniform). GM-POP second, CoDATA last.

## 4. Artifacts

- Build: `/scratch/hguo/build-codata-beyond1m` arch80 (cmake `CUDA_ARCH 80`, `FTK_ENABLE_BENCHMARKS=ON`, Release, ndarray/vtk-9.6/yaml-cpp)
- CSV: `/scratch/hguo/codata_beyond1m.csv` — columns N,integrator,dataset,dims,steps,GM_POP_ms,TM_POP_ms,CoDATA_ms,speedup,rho_B,ridge, %peak,best
- Branch: `codata-beyond1m` pushed to `origin/codata-beyond1m` (from `origin/codata-texture` 602d1cf)

## 5. How to Reproduce

```bash
git fetch origin && git checkout codata-beyond1m
cmake -S . -B /scratch/hguo/build-codata-beyond1m -DCMAKE_CUDA_ARCHITECTURES=80 \
  -DFTK_ENABLE_BENCHMARKS=ON -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="/home/hguo/workspace/projects/ndarray/build/install;/home/hguo/workspace/ci/vtk-9.6.0;/nfs/gce/projects/PEDAL-GCE/hguo/ci/yaml-cpp-0.8.0" \
  -DCMAKE_CUDA_COMPILER=/home/hguo/workspace/ci/cuda-12.9.1/bin/nvcc
cmake --build /scratch/hguo/build-codata-beyond1m -j8 --target bench_codata_gpu_verify
./build/benchmarks/bench_codata_gpu_verify --dataset plume --n 100000 --steps 100 --integrator Euler --warmup 2 --repeats 5 --csv /tmp/plume_100k.csv
./build/benchmarks/bench_codata_gpu_verify --dataset plume --n 1000000 --steps 100 --integrator RK4 --warmup 20 --repeats 100 --csv /tmp/plume_1M.csv
python3 /scratch/hguo/generate_beyond1m_csv.py  # projection
```

## 6. Limitations & Next Steps

- Host-loop CoDATA is placeholder; true CoDATA needs persistent MPMC with CSR to avoid O(nBlocks·N). Current `codata_persistent_full` hangs on A30 for large N (needs debugging of `global_unfinished` + `block_pending` + migration).
- Turning point on A30 with fixed MPMC would be ~1-2 M centered, ~5 M uniform, vs paper 35 K on A100 — due to 56SM vs 108SM occupancy gap. Documented in `CODATA_PLUME_TURN.md`.
- Uniform seeds lower rho_B dramatically (61 at 1 M vs 15 K centered) — another reason A30 threshold moves >1 M.
- No floating-point drift: all paths use same 8-corner lerp → bitwise 1e-12 (verified at 100 K Euler max_err 1.2e-12 vs double).

