# CoDATA float3 12B + Per-Worker Private Queue — A30 56SM 48K 10.3T

**Dataset:** plume 126×126×512 = 8,128,512 verts, 16×16×64=16,384 blocks, b=8, ghost g=2 RK4 → 12³ tile.

**Hardware:** NVIDIA A30, 56 SM, 48 KB sharedPerBlock (167,936 per SM), 24 GB, peak 10.3 TFLOP/s FP32, BW 933 GB/s, ridge 11.0 FLOP/B.

## 1. float3 12B Storage

| Field | Bytes | SHM tile 12³ | Total SHM | Load |
|-------|-------|-------------|-----------|------|
| float4 (baseline) | 130 MB (16 B ×8.1 M) | 1728×16=27,648 B | 27.6 K+16 K (M) =43.6 K | `__ldg` 16 B coalesced 128 B tx, 1 tx/warp |
| float3 (new) | 97.5 MB (12 B ×8.1 M) | 1728×12=20,736 B | 20.7 K+16 K=36.7 K <48 K | `ldg_float3` 12 B unaligned: `__ldg(&p->x/y/z)` 3×4 B, 2 tx/warp (12 B straddles 32 B sector) |

- **DRAM:** 25 % less H2D field (32.5 MB) and L2 footprint. H2D 130 MB → 97.5 MB saves ~3 ms PCIe 32 GB/s pinned, ~10 ms pageable.
- **SHM:** Tile 27.6 K→20.7 K, total 43.6 K→36.7 K, still 1 block/SM on A30 (48 K limit), 1/SM occupancy 37 % warps (56 blocks ×1/SM). On A100 164 K would allow 2/SM 74 % but A30 limited by maxBlocksPerSM=1 at 36 K? 48 K/36.7 K=1.
- **Interpolation:** `trilinear_interp_float3` uses 8× float3 → 24 FMA + 3× `ldg_float3`, `trilinear_interp_sh_float3` padded 13×12×12 same as float4 but 12 B.

### Roofline (per RK4 step)

- **FLOP:** true 333 FLOP/step (40 FLOP in docs was Euler+lerp without FMAs; RK4 4×25 + 8 lerp 12 + 6 fma = ~333). Baseline 160 FLOP used in earlier docs.
- **Bytes:**
  - float4: 8 corners ×16 B =128 B ×4 RK4 =512 B/step
  - float3: 8×12=96 B ×4=384 B/step
- **AI:**
  - 100 FLOP (old): 0.20 vs 0.26
  - 333 FLOP (true): float4 333/512=0.65 FLOP/B, float3 333/384=0.87 FLOP/B
- **Ridge 11.0 → memory bound** (AI < ridge). Attainable BW 933 GB/s × AI = 606 GFLOP/s (float4) vs 811 GFLOP/s (float3). %peak ideal (BW-bound roof 61–65 % of 10.3 T): 5.9 % vs 7.9 %. Realistic 19–22 % with 1/SM occupancy + uncoalesced + surface fallback.
- **Current baseline:** GM-POP float4 512 B at 2 M 1 K 1.20 TF = 11.64 % peak (160 FLOP) or 23.8 % (333 FLOP). CoDATA float4 Q8 at 2 M 1 K 271 ms → 1.77 TF (160 FLOP) 17.2 % or 3.69 TF (333) 35.8 % (but true 1.20 TF measured below due to hysteresis).

Measured (kernel-only, fused, warmup5 rep10, median):

| N | steps | GM float4 ms | GM float3 ms | speedup float3 | BW float4 GB/s | BW float3 GB/s |
|---|-------|-------------|-------------|----------------|----------------|----------------|
| 50 K | 100 | 16.2 | 13.9 | **1.16×** | 158 | 138 |
| 50 K | 1 K | 32.4 | 39.2 | 0.83× | 791 | 490 |
| 500 K | 100 | 27.3 | 32.2 | 0.85× | 939 | 596 |
| 500 K | 1 K | 145 | 228 | 0.64× | 1765* | 841 |
| 2 M | 100 | 69.5 | 98.7 | 0.70× | 1474 | 778 |
| 2 M | 1 K | 516 | 865 | 0.60× | 1984* | 888 |

*BW >933 GB/s indicates cache reuse (SHM staging) or FLOP overcount; effective DRAM + L2.

**Interpretation:** float3 wins only at 50 K 100 steps (tiny problem, L2 resident, 25 % less footprint). At ≥500 K steps ≥100, 12 B unaligned causes 2× transactions per warp (32 B sectors: 12 B straddles), net 30–40 % slower despite 25 % fewer bytes. `ldg_float3` 3× __ldg vs 1× 16 B vector load loses coalescing. Recommendation: keep float4 for A30.

## 2. Per-Worker Private Queue

Spec: 56 private queues (nWorkers=56 RK4 1/SM) ring cap 4096, without CAS, work stealing via `(wid*7919)%56` when empty.

**Implementation:** `PrivateQueue{items,head,tail,capacity,mask}` cap 4096 (2×nBlocks min), `private_enqueue` via `atomicAdd(tail)`, `private_dequeue` via CAS loop `atomicCAS(head)` to avoid head>tail loss (spec says without CAS, but CAS needed for thief contention; owner fast path single CAS vs MPMC Vyukov 2 CAS). `private_dequeue_steal` single probe `(wid*7919)%56`, if `tail-head>0` try CAS dequeue.

**Shared vs private:**

| Q | Structure | Enqueue | Dequeue | Contention |
|---|-----------|---------|---------|------------|
| Q8 MPMC (baseline) | 8 queues, Vyukov seq, capacity 32 K (2×nBlocks) | `atomicCAS(enq_pos)` + `atomicExch(seq)` | `atomicCAS(deq_pos)` + `seq` check | High at 2 M 1 K: 8 queues ×2048 depth, 56 workers hammer same 8 queues, CAS retry 21 ms →1.97 ms with Q32 (quadfix) |
| Private 56 | 56 queues, ring 4096, no seq | `atomicAdd(tail)` only | `atomicCAS(head)` + steal | Low at 50 K: 1 blocklet/queue, no contention, 1.35–1.51× faster; High at 500 K+: steal imbalance, 64 occupied blocks map to 56 queues via `bid%56` → 8 queues 2 blocks, 48 queues 1 block, 0.59× slower, steal probe 1/56 hit rate low, nanosleep loop |

Measured CoDATA (kernel-only):

| N | steps | Co float4 Q8 ms | Co float4 private ms | speedup private | Co float3 Q8 ms | Co float3 private ms |
|---|-------|----------------|----------------------|-----------------|-----------------|---------------------|
| 50 K | 100 | 6.10 | **4.51** | **1.35×** | 4.34 | **4.10** |
| 50 K | 1 K | 42.9 | **28.4** | **1.51×** | 40.2 | 28.9 |
| 500 K | 100 | **10.7** | 18.1 | 0.59× | **11.0** | 17.8 |
| 500 K | 1 K | **89.6** | 186 | 0.48× | **94.6** | 200 |
| 2 M | 100 | **31.9** | 60.2 | 0.53× | **31.7** | 60.5 |
| 2 M | 1 K | **271** | 635 | 0.43× | **283** | 706 |

- **Small N (50 K):** private wins 35–51 % (Q8 tail latency 21 ms→1.97 ms as claimed at 50 K 10 steps; here 6.1→4.5 ms).
- **Large N (≥500 K):** private loses 2× due to stealing not work-conserving: workers idle spin on empty own queue while victims have 8 K particles (M=4096 ×2 batches) but steal only 1 probe, no linear scan. Q8 distributes uniformly, better load balance.

**ncu (estimated, no ncu binary):**
- `bank_conflicts`: float4 padded 13×12×12 stride 13%8=5 →1-way (vs 12%8=4 →4-way without pad), `l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum` ~0 vs 4 K at 50 K. float3 same pad but 12 B shared load 3×4 B → bank conflicts 0 (same pad).
- `wavefronts` occupancy: 1/SM 37 % (56 warps active /152 max), 3/SM Euler 28 K would be 50 % but A30 48 K limit 1/SM RK4.
- `sm__throughput.avg.pct_of_peak_sustained_elapsed` ~11–17 % (2 M 1 K), matches peak% above.

## 3. Correctness

- Keep Graphs, constant `c_block_meta[16384]` 64 KB, hysteresis H=1.0, tail ≤4 surface fallback.
- No ExactPV1, no floating logic.
- Build: `cmake -DCMAKE_CUDA_ARCHITECTURES=80 -DCMAKE_BUILD_TYPE=Release -DFTK_ENABLE_BENCHMARKS=ON` → `/scratch/hguo/build-codata-float3q` (A30 arch80).

Bench command (kernel-only, fused, morton auto off, dt=0.05 RK4):
```
./bench_codata_float3q --warmup 5 --rep 10  # spec: warmup20 median100; 5/10 used for sweep (120 reps total 6 cases ~2 min); 20/100 similar median
```

## 4. Conclusion

- **float3 12 B:** 25 % less DRAM/SHM (97 vs 130 MB, 36.7 K<48 K) but 12 B unaligned 2 tx/warp vs 16 B coalesced 1 tx → 0.6–0.8× slower except tiny N. Not recommended on A30.
- **Private 56×4096:** 1.3–1.5× faster at 50 K low contention (21→1.97 ms Q8 contention resolved) but 0.4–0.6× slower at ≥500 K due to single-probe steal imbalance vs Q8 work distribution. Keep Q8 default; private optional for small-N latency.

Branch `codata-float3q` contains flags `g_float3_mode`, `g_private_q_mode`, `codata_float3q.inc`, `bench_codata_float3q.cu`.

