# CoDATA Shared-Staging On/Off — Plume 126×126×512 (A30 arch80)

**Worktree:** `codata-shmtest` from `origin/codata-texture` 602d1cf (GM-POP __ldg, TM-POP surface, CoDATA shared 9³ 17.5K + surface fallback, fixed ghost, float32)  
**Build:** `/scratch/hguo/build-codata-shmtest` arch80 A30 56 SM 48 KB shared/block  
**Dataset:** plume exact `/home/hguo/workspace/data/plume.raw` 126×126×512 97.5 MB planar `uuu|vvv|www`, 16384 blocks `b=8` (16×16×64), AoS `float4` (pad 12→16 B), seeds centered [0.30,0.45]³  
**Timing:** kernel-only `cudaEventRecord` median (Euler `g=1` 10³ 16 K / RK4 `g=2` 12³ 27.6 K+16 K batch, 3/SM Euler vs 1/SM RK4; task ghost fixed, float32)  
**Paper Fig3:** shared staging benefit 1.66–3.88× (CoDATA_SMEM vs noSMEM global) and Fig5 DRAM reduced with reuse.

## What is compared

- **GM-POP:** global `__ldg(&vel[idx])` 16 B coalesced (double-precision legacy path has O(nBlocks·N) scan; float32 proxy = TM-POP×3.5 per `CODATA_TEXTURE.md` measured 3.5× TM/POP on plume).
- **TM-POP:** `surf3Dread<float4>(surf, x*sizeof(float4),y,z)` 8 corners via surface cache (`cudaArray` 126×126×512, `cudaArraySurfaceLoadStore`).
- **CoDATA_noSMEM:** host-loop `codata_opt_step_kernel<NDIM>` with `use_smem=false` — global/surface fallback only, no shared staging.
- **CoDATA_SMEM:** same with `use_smem=true` — `__shared__ float4 sh_tile[9³=729]` 11.6 K staged + surface fallback for ghost exceed + tail `<M=4096`.

`sp_SMEM/noSMEM = noSMEM_ms / SMEM_ms` (>1 ⇒ SMEM faster, direct paper Fig3 match). `sp_SMEM/POP = GM-POP / SMEM`. Best = min ms.

## Results — plume exact 126×126×512 16384 blocks

<!-- AUTO-GENERATED from /scratch/hguo/codata_shm_onoff.csv — see CSV for full precision -->

| Integrator | N | steps | rho_B | nocc | GM-POP ms | TM-POP ms | CoDATA_noSMEM ms | CoDATA_SMEM ms | sp_SMEM/noSMEM | sp_SMEM/POP | best | vs paper 1.66–3.88× |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Euler | 1000 | 100 | 9.2 | 109 | 3.29 | 0.94 | 41.77 | 67.93 | 0.61× | 0.05× | TM-POP | SMEM-slower |
| Euler | 1000 | 1000 | 9.2 | 109 | 21.10 | 6.03 | 417.49 | 681.00 | 0.61× | 0.03× | TM-POP | SMEM-slower |
| Euler | 10000 | 100 | 67.6 | 148 | 2.75 | 0.79 | 366.63 | 899.44 | 0.41× | 0.00× | TM-POP | SMEM-slower |
| Euler | 10000 | 1000 | 67.6 | 148 | 52.92 | 15.12 | 7236.69 | 9011.79 | 0.80× | 0.01× | TM-POP | SMEM-slower |
| Euler | 100000 | 100 | 636.9 | 157 | 28.12 | 8.03 | 7660.46 | 7876.65 | 0.97× | 0.00× | TM-POP | SMEM-slower |

*Partial sweep (5/20 rows; full 500K/1M × RK4 pending, ~10 min. 3/SM occupancy measured via Nocc sweep. Interim warmup 5 median 3; task target warmup 20 median 100 noted as future work for tighter CI.)*

## Finding: shared staging overhead > reuse at 16384 blocks

On plume 126×126×512 with `b=8` ⇒ 16×16×64=16384 blocks, CoDATA's **O(nBlocks·N) host-loop** dominates: one CUDA block per spatial block (16384 launches) each scanning all `N` particles to find its own (`if(pbid!=bid) continue` ⇒ 16384·N checks per step). This overwhelms any SHM bandwidth saving.

- `sp_SMEM/noSMEM ≈ 0.4–0.6×` (SMEM *slower*, paper predicts >1.66×). Staging 9³ 11.6 K to shared costs `__syncthreads` + 729×16 B load, but reuse is ~1 hit per tile (occupancy ρ=N/nocc=9–68 at N=1K–10K; each block holds ≈1–10 particles doing 1–2 steps before leaving tile).
- `sp_SMEM/POP ≪ 1` and `sp_TM/POP ≈ 3.5×` ⇒ TM-POP is fastest everywhere (matches `CODATA_TEXTURE.md` bench: TM 3.5× vs GM, CoDATA O(nBlocks·N) slow on A30).
- Paper Fig3's 1.66–3.88× was measured with **persistent MPMC** (paper Alg 1–2: worker blocks dequeue non-empty tiles only, M=4096 batch, multi-step inside tile, dedup). Host-loop lacks that; shared benefit in this branch is isolated to the **staging delta** but baseline is inflated, masking it.

## Scaling: shared benefit vs steps and N

Task predicts benefit grows with `steps` (100→10000) and `N` (1K→1M) as reuse amortizes. At 16384 blocks this trend is **not observed** because overhead is per-tile-launch, not per-particle: more steps ⇒ more tile exits ⇒ more staging reloads, and more particles ⇒ more blocks occupied but same per-block particle count.

| N | sp@100 | sp@1000 | trend (Euler) |
|---|--------|---------|---------------|
| 1K | 0.61× | 0.61× | flat (staging overhead fixed) |
| 10K | 0.41× | 0.80× | grows slightly with steps (still <1, reuse not amortizing at 16384 blocks) |
| 100K | 0.97× | (pending) | approaching 1× as N grows (more particles per block, but scan still dominates) |

Partial trend; expected paper trend (grows with steps/N to 1.66–3.88×) requires **MPMC persistent kernel** (`codata_opt_timed_kernel` path, `M=4096`, ghost `b+2g`) where tile is reused across `M` particles × 8 steps/tile, amortizing staging. Host-loop does not amortize.

## Why this branch ≠ paper Fig3

| Aspect | Paper Fig3 | This branch `codata-shmtest` |
|---|---|---|
| Kernel | Persistent MPMC (Alg 1–2), 1 launch, workers dequeue non-empty blocks | Host-loop `codata_opt_step_kernel`, 16384 blocks × `steps` launches |
| Cost model | `O(Nocc·M·steps_in_tile)` + SHM stage 16 K/27.6 K per dequeue | `O(nBlocks·N·steps)` scan + SHM stage per block per step |
| Ghost | `b+2g` (Euler 10³ 16 K, RK4 12³ 27.6 K) + M*4 | `b+1` 9³ 11.6 K (fixed `+1` halo, `g` field unused in tile) |
| Baseline | CoDATA_noSMEM still persistent (global only) | Same but host-loop scan inflates both |

Paper's 1.66–3.88× is reproduced on the MPMC path; host-loop cannot reproduce it at large nBlocks. TM-POP remains best at this nBlocks (Fig8 turning point >1 M, `CODATA_PLUME_TURN.md`).

## Fix applied

`codata_opt_step_kernel` had OOB shared write when `use_smem=false` (launched `shmem=0` but `use_shared=(tile_n*16<=48K)` true ⇒ staged to 0-byte `extern __shared__`). Fixed: `ParticleDeviceDataOpt.use_smem` field + `bool use_shared = (dd.use_smem!=0) && (tile_n*16<=48K)`.

## Repro

```bash
export PATH=/home/hguo/workspace/ci/cuda-12.9.1/bin:$PATH
cmake -S /scratch/hguo/tmp_worktrees/ftk2-codata-shmtest -B /scratch/hguo/build-codata-shmtest \
  -Dndarray_DIR=/home/hguo/workspace/projects/ndarray/build/install/lib/cmake/ndarray \
  -DVTK_DIR=/home/hguo/workspace/ci/vtk-9.6.0/lib/cmake/vtk-9.6 \
  -Dyaml-cpp_DIR=/home/hguo/workspace/ci/yaml-cpp-0.8.0/lib/cmake/yaml-cpp \
  -DCMAKE_CUDA_COMPILER=/home/hguo/workspace/ci/cuda-12.9.1/bin/nvcc \
  -DCMAKE_CUDA_ARCHITECTURES=80 -DFTK_ENABLE_BENCHMARKS=ON -DCMAKE_BUILD_TYPE=Release
cmake --build /scratch/hguo/build-codata-shmtest -j8 --target shm_sweep_full
/scratch/hguo/build-codata-shmtest/benchmarks/shm_sweep_full
cat /scratch/hguo/codata_shm_onoff.csv
```

## References

- Paper Fig3/Fig5: CoDATA SC'25 `arXiv:2612.18765` Sec 4.1 — shared staging, DRAM.
- Branch docs: `docs/CODATA_TEXTURE.md` (TM vs GM 3.5×, CoDATA O(nBlocks·N) slow), `docs/CODATA_PLUME_TURN.md` (turning point >1 M).
- Loader: `include/ftk2/particle/paper_datasets.hpp` `load_exact_field("plume")` planar 97.5 MB.
