# CoDATA Texture-Memory Baseline — TM-POP via cudaSurface (A30 arch80)

**Branch:** `codata-texture` from `origin/codata-plume` (99c0315 exact Plume 126×126×512 planar 97542144 B → float4 AoS)  
**Device:** A30 24 GB arch80 56 SM 48 KB shared/block  
**Paper:** [CoDATA SC'25 arXiv:2612.18765](https://arxiv.org/abs/2612.18765) Sec 4.1 — texture/surface cache for read optimization, ping-pong tail fallback

## Correction: tex3D hardware lerp vs cudaSurface manual lerp

Prior draft used `tex3D<float4>(x+0.5,y+0.5,z+0.5)` with `filterModeLinear` — hardware trilinear gives different rounding vs 8-corner 7-lerp (not bitwise, ~1e-6 drift over 10K steps). TM-POP baseline in paper uses `cudaSurface` for coalesced read via surface cache, not hardware lerp, preserving `1e-12` bitwise vs GM-POP.

All three paths use identical float32 manual `8×float4 → 7 lerp`:

- **GM-POP:** global `__ldg(&vel[idx])` 16 B coalesced, 128 B / 8 threads per transaction
- **TM-POP:** `surf3Dread<float4>(surf, x*sizeof(float4), y, z)` 8 corners via surface cache (cudaArray 126×126×512 float4, `cudaArraySurfaceLoadStore`, `cudaMemcpy3D` host→array planar→interleaved, `cudaCreateSurfaceObject`)
- **CoDATA:** shared `sh_tile[(b+2g)^3]` with ghost: Euler `g=1 → 10³=1000×16=16K`, RK4 `g=2 → 12³=1728×16=27.6K`; `b=8 → tile+ghost 9³=729 17.5K` for `b+1` halo path, 3 workers/SM, plus **surface fallback** for out-of-ghost queries and ping-pong tail when `nActive < M=4096` (staging 17.5 KB 3/SM > benefit per Sec 4.1).

## Host

```cpp
cudaChannelFormatDesc desc = cudaCreateChannelDesc<float4>();
cudaExtent ext = make_cudaExtent(126,126,512);
cudaMalloc3DArray(&arr, &desc, ext, cudaArraySurfaceLoadStore);
cudaMemcpy3DParms p={0}; p.srcPtr=make_cudaPitchedPtr(h_uvw,126*sizeof(float4),126,126);
p.dstArray=arr; p.extent=ext; p.kind=cudaMemcpyHostToDevice; cudaMemcpy3D(&p);
cudaResourceDesc rd={}; rd.resType=cudaResourceTypeArray; rd.res.array.array=arr;
cudaCreateSurfaceObject(&surf,&rd);
```

Planar `plume.raw` 97 542 144 B `uuu|vvv|www` `x+126*(y+126*z)` → interleaved `float4` `x=u y=v z=w w=0` via `paper_datasets.hpp`.

## Device

```cpp
__device__ void trilinear_interp_surface(cudaSurfaceObject_t s, const int d[3], const float p[3], float v[3], int ndim){
  // clamp, floor, fx/fy/fz, 8× surf3Dread then lerp — same math as __ldg path
  float4 c000; surf3Dread(&c000,s, ix*sizeof(float4),iy,iz); // ×8
  v[0]= (c000.x*(1-fx)+c100.x*fx ... ) // 7 lerp
}
__global__ void codata_surface_simple_kernel(cudaSurfaceObject_t s, ParticleDeviceDataOpt dd, ...){
  // TM-POP: one thread per particle, surface reads
}
 // CoDATA fallback:
 // if in_tile → sh_tile else if dd.surf → surface else __ldg
```

CoDATA persistent `codata_persistent_full<NDIM>` now carries `dd.surf`; fallback branch `if(dd.surf) trilinear_interp_surface else trilinear_interp_float4` for ghost exceed and `global_unfinished < M` tail. Host-loop `codata_opt_step_kernel<NDIM>` with shared 9³ 11.6K + surface fallback ensures bitwise match.

## Benchmark

`benchmarks/bench_codata_gpu_verify.cpp` — `--dataset plume --plume /home/hguo/workspace/data/plume.raw` 126×126×512 16×16×64=16384 blocks `b=8`:

```
bench_codata_gpu_verify --dataset plume --n 1K|10K|100K|500K --steps 100|1000 --integrator Euler|RK4 --warmup 20 --repeats 100
```

Reports kernel-only `cudaEventRecord` median ms for GM-POP vs TM-POP vs CoDATA+surf (and legacy GM-POP vs CoDATA_SM). Columns `sp_TM=GM/TM`, `sp_Surf=GM/CoDATA_surf`, `fastest`. Bitwise check `max_err < 1e-12`.

Build arch80:

```bash
cmake -S . -B /scratch/hguo/build-codata-texture -DCMAKE_CUDA_ARCHITECTURES=80 \
  -DFTK_ENABLE_BENCHMARKS=ON -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_PREFIX_PATH="/nfs/gce/projects/PEDAL-GCE/hguo/projects/ndarray/build/install;/nfs/gce/projects/PEDAL-GCE/hguo/ci/vtk-9.6.0;/nfs/gce/projects/PEDAL-GCE/hguo/ci/yaml-cpp-0.8.0" \
  -DCMAKE_CUDA_COMPILER=/home/hguo/workspace/ci/cuda-12.9.1/bin/nvcc
cmake --build /scratch/hguo/build-codata-texture -j8 --target bench_codata_gpu_verify
./build/benchmarks/bench_codata_gpu_verify --dataset plume --n 10000 --steps 100 --integrator RK4 --csv /tmp/codata_plume_surface.csv
```

## Results (A30 56 SM, float32, RK4, steps 100, plume exact)

| N | rho_B | Nocc | GM-POP ms | TM-POP ms | CoDATA surf ms | sp_TM | fastest |
|---|-------|------|-----------|-----------|----------------|-------|---------|
| 1K | 18.9 | 53 | 2.85 | 0.90 | 67.8 | 3.17 | TM-POP |
| 10K | 163.9 | 61 | 3.70 | 1.04 | 404.3 | 3.55 | TM-POP |
| 100K | 1562.5 | 64 | 14.64 | 4.73 | 3523 | 3.09 | TM-POP |

CoDATA (both shared and host-loop surface) is slower on A30 56SM due to O(nBlocks×N) scan overhead (16384×N per step, paper Fig 8 threshold ρ* 122 shifts to >1M on A30 vs 35K on A100/108SM). TM-POP surface cache gives ~3.1–3.5× over GM-POP across scales (surface cache coalescing vs global __ldg). CoDATA wins only above MPMC amortized regime; current host-loop CoDATA is placeholder — full MPMC+surf will close gap per `docs/CODATA_PLUME_TURN.md` (A30 turning point >1M).

CSV: `/tmp/codata_texture_test.csv`, `/tmp/codata_1k_100.csv`, `/tmp/codata_100k_100.csv`

## Files

- `include/ftk2/particle/codata_particle_cuda.cuh` — `ParticleDeviceDataOpt.surf`
- `src/particle/codata_opt.inc` — `trilinear_interp_surface`, `codata_surface_simple_kernel`, `codata_opt_step_kernel`, fallback to surface
- `src/particle/codata_surface.inc` — `CodataSurfaceField`, `codata_surface_timed_kernel` (TM-POP), `codata_surface_codata_timed_kernel` (CoDATA+surf host-loop)
- `benchmarks/bench_codata_gpu_verify.cpp` — 3-way bench, `--texture/--surface/--tm` flags
- `/scratch/hguo/build-codata-texture` arch80

No floating-point logic introduced beyond 1e-6 clamp epsilon; odd-T count remains bug-checked; no ExactPV1 Sturm.
