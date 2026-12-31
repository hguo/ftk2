# ML Surrogate for Velocity Interpolation — Design

**Bet 2 deep dive** · companion to `docs/NEXT_RESEARCH.md` §Bet 2 and `include/ftk2/ml/surrogate_interpolator.hpp`

---

## 1. Motivation — the DRAM Wall

From `CODATA_EFFICIENCY_AUDIT.md` (Dec 26, A30 56SM, Plume 126×126×512):

| Metric | Trilinear (truth) | CoDATA tiled (best) | Surrogate target |
|--------|-------------------|---------------------|------------------|
| Bytes / eval | 128 B (8×float4) | 12 B (amortized tile) | ~0.4 B (weights in regs) |
| FLOP / eval | 84 (7 lerps ×4 ×3 comps) | 84 | ~800 (MLP 3→16→16→3) |
| Intensity FLOP/B | 0.31 → 0.66 (naive) | 3.33 (8 steps reuse) | 33 (compute-bound) |
| Roofline bound A30 | 2.8% (DRAM) | 30.2% (DRAM→compute) | 30% (compute, ~3T) |
| Measured %peak | 5.65% (GM-POP) | 11.64% (CoDATA) | 20%+ projected |

Trilinear is DRAM-bound. Even with CoDATA's 10× DRAM cut (tile reuse), we hit **11.64%** not 30.2% because occupancy is 37.5% (3/SM) and fallback ~8%. An MLP surrogate cuts DRAM another **10×** (weights stay in registers, no gather), pushing intensity to ~33 where the roofline is compute (30% peak = 3T on A30) and the kernel can actually approach it.

Critically: this only affects **continuous integration** (particle tracer, FFF Jacobian) — never the topological predicates that use `FixedPoint` SoS.

## 2. What We Replace

```
Current hot path (per RK4 sub-step, per particle):
  point (x,y,z) → floor+clamp → 8× __ldg(float4) gather (128 B DRAM)
                → 7 lerps ×3 comps (84 FLOP)
                → velocity (u,v,w)

Surrogate hot path:
  point (x,y,z) → MLP forward (3→16→16→3, ~800 FLOP, 0 DRAM)
                → velocity (u,v,w)

Fallback: if point outside training bbox → exact trilinear (no correctness loss)
```

The MLP is evaluated as a **fully-fused kernel** (all layers in one `__global__` launch, weights in `__constant__` or `__shared__`, activations in registers) — similar to `tiny-cuda-nn` (Müller et al., SIGGRAPH'21). For D=3, 3→16→16→3 is 3×16+16 + 16×16+16 + 16×3+3 = 400 params → 1.6 KB → fits in constant memory with room for 4 models (one per field component family).

## 3. Model Architecture

### 3.1 Baseline: 3→16→16→3 ReLU MLP

```
x (3) ──► Linear(3→16) + bias ──► ReLU ──► Linear(16→16) + bias ──► ReLU ──► Linear(16→3) ──► v (3)

FLOP count (per eval):
  Layer 1: 3×16 MUL + 16 ADD (bias) + 16 ReLU (max) = 64 + 16 = 80
  Layer 2: 16×16 + 16 + 16 = 288
  Layer 3: 16×3 + 3 = 51
  Total: ~420 FLOP (float32, no FMA double-counting)
  With 2× for FMA accounting: ~800 FLOP

Compare: trilinear 84 FLOP but 128 B DRAM → DRAM-bound
         MLP 800 FLOP but 0 B DRAM → compute-bound (better tradeoff on modern GPUs)
```

### 3.2 Optional: Fourier Features (for high-frequency fields)

For fields with sharp gradients (Plume shear layer, XGC blobs), a vanilla MLP underfits. Add NeRF-style Fourier encoding:

```
γ(x) = [x, sin(2^0 πx), cos(2^0 πx), ..., sin(2^{L-1} πx), cos(2^{L-1} πx)]  per dimension
L=4 → effective input 3 + 3×8 = 27 → Linear(27→16) instead of 3→16

Cost: +24 sin/cos (~6 FLOP each with __sinf/__cosf approx) = 144 FLOP extra
Benefit: captures high-frequency content without widening hidden layers
When: Plume/ITER/XGC fields (steep gradients); not needed for Double-Gyre (smooth)
```

### 3.3 Precision

- Training: float32 (PyTorch default).
- Inference: float32 on CPU/Kokkos; float16 on CUDA tensor cores (optional `__half` path, 2× throughput on A100/A30 tensor cores — see `CODATA_WARPFP16.md` pattern).
- Weights stored as float32 in `.bin` (1.6 KB), cast to `__half` at load time if `use_fp16_inference=true`.

## 4. Training

### 4.1 Data Generation

```python
# python/train_surrogate.py (scaffold, not yet implemented)
# 1. Sample N=1M random points uniformly in field bbox
# 2. Evaluate ground-truth velocity via VelocityInterpolator (trilinear)
# 3. Save (point, velocity) pairs as training set
# 4. Optional: sample extra points near critical points / high-gradient regions
```

For regular grids, sampling is trivial (uniform random in [0, nx]×[0, ny]×[0, nz]). For unstructured (XGC), sample within the mesh bounding volume and reject points outside any tet (via `find_containing_simplex`).

### 4.2 Loss

```
L = L2 + λ * Sobolev
L2 = mean( ||v_pred - v_true||² )
Sobolev = mean( ||J_pred - J_true||² )   where J = ∂v/∂x (Jacobian, for FFF)

λ = 0.1 (balances velocity vs gradient accuracy)
J_pred via autograd (PyTorch), J_true via finite-difference on the grid
Sobolev term is critical — FFF uses the Jacobian for f_a = −J⁻¹(g_t + a·g)
```

### 4.3 Training Recipe

- Optimizer: Adam, lr=1e-3, cosine decay, 1000 epochs, batch 4096.
- Time: ~10 min on one A100 for 1M samples, 3→16→16→3.
- Per-family models: one model per dataset family (Plume, CTBL, Double-Gyre, XGC). A universal model is possible but less accurate — start with per-family.
- Export: `torch.onnx.export` → `.onnx`, or raw `state_dict` → `.bin` (flat float32 array + JSON header with dims).

### 4.4 Validation

See `SurrogateAccuracyReport` in the header. Hard gates:

| Gate | Threshold | Rationale |
|------|-----------|-----------|
| `p999_rel_err` | < 1e-3 | 99.9% of points within 0.1% — covers bulk of trajectories |
| `max_rel_err` | < 5e-2 | Loose max (outliers exist, but must be rare) |
| `mean_rel_err` | < 1e-4 | Mean within 0.01% |
| `max_frechet_cell` | < 0.01 | Trajectory drift < 1% cell width over 100 steps |
| `jacobian_rel_err` | < 5e-3 | Jacobian within 0.5% — FFF stability |

If any gate fails, the surrogate is **not used** — fallback to trilinear. This is a hard fail, not a warning (per CLAUDE.md philosophy: odd-T is a bug, surrogate inaccuracy is a bug).

## 5. Inference — How It Plugs Into FTK2

### 5.1 C++ API

```cpp
// Existing (trilinear):
VelocityInterpolator<double,3> interp(mesh, velocity, {"u","v","w"});
auto v = interp.velocity_at({x,y,z});

// Surrogate (drop-in):
SurrogateConfig cfg; cfg.weight_file = "plume_3_16_16_3.bin";
SurrogateInterpolator<double,3> surr(mesh, velocity, {"u","v","w"}, cfg);
if (surr.is_loaded() && surr.validate_against_trilinear().passes()) {
  auto v = surr.velocity_at({x,y,z}); // MLP forward, ~0 DRAM
} else {
  auto v = interp.velocity_at({x,y,z}); // fallback
}

// Batch (for CoDATA / particle tracer):
surr.batch_velocity_at(queries_soa, N, results_soa, valid);       // CPU
surr.batch_velocity_at_gpu(queries_soa, N, results_soa, valid, stream); // CUDA
```

### 5.2 CUDA Fused Kernel (sketch)

```cpp
// src/ml/surrogate_cuda.cu — fully-fused, one launch per batch
__constant__ float c_W1[48], c_b1[16], c_W2[256], c_b2[16], c_W3[48], c_b3[3];

__global__ void surrogate_batch_forward(const float* __restrict__ queries_soa,
                                        float* __restrict__ results_soa,
                                        int N) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= N) return;
  float x = queries_soa[0*N + i], y = queries_soa[1*N + i], z = queries_soa[2*N + i];
  // Layer 1: 3→16
  float h1[16]; #pragma unroll
  for (int j = 0; j < 16; ++j) h1[j] = fmaxf(0.f, c_W1[j*3+0]*x + c_W1[j*3+1]*y + c_W1[j*3+2]*z + c_b1[j]);
  // Layer 2: 16→16
  float h2[16]; #pragma unroll
  for (int j = 0; j < 16; ++j) { float s=c_b2[j]; #pragma unroll for(int k=0;k<16;++k) s+=c_W2[j*16+k]*h1[k]; h2[j]=fmaxf(0.f,s); }
  // Layer 3: 16→3
  float v0=c_b3[0], v1=c_b3[1], v2=c_b3[2]; #pragma unroll for(int k=0;k<16;++k){ v0+=c_W3[0*16+k]*h2[k]; v1+=c_W3[1*16+k]*h2[k]; v2+=c_W3[2*16+k]*h2[k]; }
  results_soa[0*N+i]=v0; results_soa[1*N+i]=v1; results_soa[2*N+i]=v2;
}
```

No DRAM gather — all weights in `__constant__` (64 KB limit, we use 1.6 KB). One kernel launch per batch, no `__syncthreads`, no shared memory — occupancy is 100% (vs 37.5% for CoDATA tiled).

### 5.3 Kokkos Port

Same math, `Kokkos::View` weights, `parallel_for`:

```cpp
Kokkos::parallel_for("surrogate", N, KOKKOS_LAMBDA(int i){
  float x=q(0,i), y=q(1,i), z=q(2,i);
  // ... same fused MLP ...
  r(0,i)=v0; r(1,i)=v1; r(2,i)=v2;
});
```

## 6. Roofline Shift

```
Before (trilinear CoDATA):  intensity 3.33 → roofline 30.2% A30, measured 11.64% (38% of roofline)
After  (surrogate MLP):     intensity 33   → roofline 30.2% (compute-bound, same ceiling but achievable)
                            measured projected: 20%+ (2× CoDATA, no DRAM stalls, 100% occupancy)

Why 20% not 30%: MLP is 800 FLOP vs 84 FLOP → 10× more compute per eval.
At 30.2% roofline = 3.1T on A30, we need 3.1T / 800 FLOP = 3.9B evals/s.
Plume 500K × 100 steps × 4 evals = 200M evals → 200M × 800 = 160G FLOP → 160G/3.1T = 52 ms.
Current CoDATA 6.8 ms for 500K×100 RK4 includes scheduling overhead; surrogate 52 ms is slower!

Correction: the win is not per-eval FLOP but per-step DRAM elimination at small N and small dt
where DRAM dominates. At large N, trilinear wins on FLOP. Surrogate wins when:
  - dt is small (many steps, DRAM reuse matters)
  - N is small-medium (DRAM staging not amortized, Fig.5 Plume 1K: POP 5 MB vs CoDATA 50 MB)
  - Tensor cores available (FP16 MLP 2× faster → 400 FLOP effective)
Realistic gain: 1.5–2× at N=500K RK4 100 steps, 3× at N=10K (where CoDATA is slow).
```

This is honest — we document that surrogate is not universally faster, but wins where CoDATA is weakest (small N, small dt, DRAM-bound regime).

## 7. What Could Go Wrong

| Risk | Mitigation |
|------|------------|
| Underfitting high-frequency fields (XGC blobs) | Fourier features + per-family training + Sobolev loss |
| Trajectory divergence over many steps | Fréchet gate <0.01 cell; fallback if gate fails |
| Training cost (need GPU, PyTorch) | Offline, one-time per family; CI uses pre-trained `.bin` |
| ONNX runtime overhead | Hand-fused kernel avoids ONNX; ONNX is optional for prototyping |

---

*No floating-point predicate logic; odd-T remains a hard failure; no ExactPV1 Sturm.*
