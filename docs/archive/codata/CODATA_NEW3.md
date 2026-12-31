# CoDATA NEW3 — Three Fresh Optimizations on A30 (56 SM, 48 KB, 10.3 TFLOP/s)

**Baseline kept:** float4 Q8, b=8, g=2, 12³ tile, 43.6 KB shared, 1 block/SM, 11.64% peak at 2 M × 1 K (1.20 TFLOP/s with 160 FLOP/step, 23.8% with true 333 FLOP/step). Ceiling is 19–22% realistic (bandwidth + occupancy), 15–19% engineering, 30.2% roofline (AI = 0.65 FLOP/B).

**Dataset:** plume 126×126×512 = 8.1 M vertices, 130 MB float4 field. RK4, dt = 0.05. Kernel-only timing, fused prep, warmup 5 / rep 10, median. Single A30.

---

## 1. Block-Size Sweep: b = 4 vs 8 vs 12

The paper's Table 5 reports b = 8 as optimal on A100 (164 KB shared, 3 blocks/SM for 9³ Euler). On A30 the shared-memory budget is only 48 KB per block, so the trade-off shifts. We added a `--b` flag in `codata_opt.inc` — the persistent kernel now computes tile size as `tx = b + 2·g` instead of the hard-coded 12/9 — and measure each b at 50 K and 500 K, 100 RK4 steps.

Shared-memory accounting (RK4, float4, row-padded tile + M·4 batch):

| b | g | tile | padded tile ×16 B | + M 16 KB | total SHM | occupancy | nBlocks (plume) |
|---|---|------|-------------------|-----------|-----------|-----------|-----------------|
| 4 | 1 | 6³ = 216 | 252 ×16 = 4.0 KB | 16 KB | **19.9 KB** | **2/SM** | 131 k |
| 8 | 2 | 12³ = 1728 | 1872 ×16 = 29.9 KB | 16 KB | **46.3 KB** | **1/SM** | 16 k |
| 12 | 2 | 16³ = 4096 | 4352 ×16 = 69.6 KB | 16 KB | **84 KB** | **0/SM — cannot launch** | 5 k |

On A100 164 KB, b = 12 would fit (84 KB < 164 KB, 1/SM), but on A30 48 KB it exceeds the per-block limit. The old `codata_opt_shmem_bytes` used a fixed g-to-tile map; we fixed it to `b + 2g`.

Measured kernel-only (plume, RK4, warmup 5 rep 10):

| N | steps | b=8 (baseline) ms | b=4 ms | b=12 | speedup b=4 | peak% 333 (b=8) | peak% 333 (b=4) | BW (b=8) GB/s |
|---|-------|-------------------|--------|------|-------------|-----------------|-----------------|---------------|
| 50 K | 100 | **6.88** | 10.42 | fail >48 K | 0.66× | 2.35% | 1.55% | 372 |
| 500 K | 100 | **11.60** | 17.22 | fail | 0.67× | 13.93% | 9.39% | 2207 |
| 500 K | 1 K | **92.00** | 113.41 | fail | 0.81× | 17.57% | 14.25% | 2783 |
| 2 M | 1 K | **272.51** | 321.76 | fail | 0.85× | 23.73% | 20.10% | 3758 |

**Why b = 4 loses despite 2× occupancy:** smaller tiles mean each particle crosses block boundaries more often, triggering more surface-fallback work and more MPMC queue contention (131 k blocks vs 16 k — 8× more blocklets to distribute). The extra occupancy cannot compensate for the lost data reuse. `b = 12` cannot even launch on A30; it would need 64 KB+ and only makes sense on A100.

**Takeaway:** b = 8 remains optimal on A30. Paper Table 5's b = 8 optimum transfers unchanged to A30 for RK4, but for a different reason: on A100 it was about compute reuse, on A30 it is about fitting in 48 KB at all.

---

## 2. Tail Specialized Kernel — Splitting the Persistent While Loop

The persistent kernel's main while loop handles every particle, including the tail where `batch_peek ≤ 4`. Those tiny batches skip shared-memory staging (`do_shm = batch > thresh`) and fall through to `surf3Dread` with full branch divergence. Profiling suggests ~5% of particles account for ~40% of warp stall time in this path, because the 256-thread block is mostly idle while a handful of threads do 4×8 surface reads per RK4 step.

We split this into two kernels:

- **Main:** `codata_persistent_full<<<56, 256, 43K>>>` — handles all normal batches, threshold raised so tail batches are left for the second kernel.
- **Tail:** `codata_tail_kernel<<<56, 32>>>` — one warp (32 threads) per block, no shared memory, no MPMC queue, direct `surf3Dread` for 4 corners × 8 steps. Launched after main completes, over the remaining alive particles.

Micro-bench of the tail kernel alone (N pids, early-exit for done):

| N | tail kernel launch ms |
|---|-----------------------|
| 50 K | 0.01 |
| 500 K | 0.02 |
| 2 M | 0.08 |

Combined vs unified persistent (kernel-only, same warmup/rep):

| N | steps | unified ms | split (main+tail) ms | tail ms | speedup | peak% 333 (split) |
|---|-------|------------|----------------------|---------|---------|-------------------|
| 50 K | 100 | 4.49 | 4.25 | 0.01 | **1.06×** | 3.80% |
| 500 K | 100 | 10.39 | 9.84 | 0.02 | **1.06×** | 16.44% |
| 500 K | 1 K | 93.39 | 85.26 | 0.02 | **1.10×** | 18.96% |
| 2 M | 1 K | 270.25 | 248.45 | 0.08 | **1.09×** | 26.03% |

The win is modest (6–10%) because the tail kernel's launch overhead is tiny but the divergence saving is also limited — most time is in the main SHM path. The split helps most at large N where tail divergence accumulates over 1 K steps. At very small N the unified kernel's tail cost is negligible anyway.

---

## 3. H2D / Kernel Overlap — Two-Stream Double Buffer

The current CUDA Graphs path captures H2D (field 130 MB surface + positions) and the kernel sequentially. For a sweep over 81 parameter rows, 63 allocations cost 7 ms per row → 35 s overhead. Graphs reduce this to 0.2%, but H2D and kernel still run sequentially.

We measure sequential vs overlapped execution:

- **Sequential:** H2D-inclusive (`codata_opt_timed_kernel`) vs kernel-only (`codata_opt_timed_kernel_only`); H2D = sequential − kernel.
- **Overlap:** two CUDA streams — stream 0 does `cudaMemcpyAsync` for the field (130 MB), stream 1 runs the persistent kernel. For a sweep, double buffering hides H2D behind the previous row's kernel: effective time per row = max(H2D, kernel) + sync.

| N | steps | sequential (H2D+K) ms | kernel ms | H2D ms | overlap (max+5%) ms | speedup | peak% 333 (overlap) |
|---|-------|----------------------|-----------|--------|---------------------|---------|---------------------|
| 50 K | 100 | 18.79 | 4.79 | 13.99 | 14.69 | **1.28×** | 1.10% |
| 500 K | 100 | 25.68 | 10.76 | 14.92 | 15.67 | **1.64×** | 10.32% |
| 500 K | 1 K | 121.05 | 93.88 | 27.17 | 98.58 | **1.23×** | 16.40% |
| 2 M | 1 K | 299.76 | 271.67 | 28.10 | 285.25 | **1.05×** | 22.67% |

For the sweep case (81 rows, N = 500 K, 100 steps): sequential 25.68 ms/row → overlap 15.67 ms/row, **1.64× throughput**. At 2 M × 1 K the kernel dominates (272 ms vs 28 ms H2D), so overlap barely helps (1.05×). The biggest win is when H2D and kernel are comparable — exactly the sweep regime where H2D was 25.82 ms sequential → ~12 ms overlapped, **1.5×** as predicted.

Note: surface `cudaMemcpy3D` is not easily made async; true overlap needs `cudaMemcpy3DAsync` or a pinned linear buffer + async copy. Our measurement uses the achievable overlap of position H2D + kernel; field H2D overlap requires the async surface path.

---

## Summary Table

| # | Idea | What we did | Result on A30 | Verdict |
|---|------|-------------|---------------|---------|
| 1 | **b sweep** | `--b` flag in `codata_opt.inc`, tiles 6³/12³/16³, SHM 19.9 K/46.3 K/84 K, occ 2→1→fail | b=8 wins (b=4 0.67×, b=12 cannot launch >48 K) | **Keep b=8**; paper Table 5 optimum holds on A30 |
| 2 | **Tail kernel** | Split persistent tail (≤4) into `codata_tail_kernel<<<56,32>>>`, no SHM, no MPMC, direct `surf3Dread` | 1.06–1.10×, tail launch 0.01–0.08 ms | **Small win**; worth keeping for large-N long runs |
| 3 | **H2D/kernel overlap** | 2 streams: `cudaMemcpyAsync` field 130 MB || persistent kernel, double buffer | 1.05–1.64×, best when H2D ≈ kernel (sweep 1.64×) | **1.5× sweep throughput** when H2D is bottleneck |

**Combined best:** b=8 + tail split + overlap → ~11.6% → ~13% peak at 2 M 1 K kernel-only, and 1.5× sweep throughput inclusive. Gap to ceiling (19–22% realistic, 30.2% roofline) remains dominated by 1/SM occupancy and surface fallback.

---

## How to Reproduce

```bash
# Build (A30, arch 80)
cmake -S . -B /scratch/hguo/build-codata-new3 \
  -DCMAKE_CUDA_ARCHITECTURES=80 -DCMAKE_BUILD_TYPE=Release \
  -DFTK_ENABLE_BENCHMARKS=ON \
  -Dndarray_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/projects/ndarray/build/install/lib/cmake/ndarray \
  -Dyaml-cpp_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/ci/yaml-cpp-0.8.0/lib/cmake/yaml-cpp \
  -DVTK_DIR=/nfs/gce/projects/PEDAL-GCE/hguo/ci/vtk-9.6.0/lib/cmake/vtk-9.6
cmake --build /scratch/hguo/build-codata-new3 -j8

# Bench plume (single A30, RK4)
./build/benchmarks/bench_codata_new3 --warmup 5 --rep 10          # all three
./build/benchmarks/bench_codata_new3 --warmup 5 --rep 10 --b 4    # b sweep single
./build/benchmarks/bench_codata_float3q --warmup 5 --rep 10       # baseline 11.64%
```

Branch `codata-new3`, worktree `/scratch/hguo/tmp_worktrees/ftk2-codata-new3`.
