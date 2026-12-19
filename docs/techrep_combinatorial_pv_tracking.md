# Technical Report: Combinatorial Parallel-Vector Tracking in 3D and 4D

**FTK2 ExactPV2 — Float-Free Topology via Integer Resultants and PRS**

*Date:* 2026-12-19 &nbsp;|&nbsp; *Version:* post-`ac81987` + pure 4D combinatorial sheet (v2)  
*Authors:* FTK2 contributors &nbsp;|&nbsp; *Code:* `include/ftk2/numeric/parallel_vector_solver.hpp`, `pv_tet_classify.hpp`, `examples/exact_pv_4d_tracking*.cpp`, `examples/exact_pv_4d_combinatorial.cpp`  
*Baseline:* 930 (`test_pv_primitives`) + 54 (`test_pv_2d_primitives`) + 97 (`test_hardening`) + 3 (`test_parity_stress`) — all pass, odd-T = hard failure.

---

## Abstract

We present a **combinatorial parallel-vector (PV) tracking algorithm** that makes every topological decision in **pure integer arithmetic**. Each triangle/tetrahedron contributes a cubic characteristic polynomial `Pk(λ)=det(A-λB)` (and `Q=ΣPk`) with quantized integer coefficients. Validity, edge/vertex detection, pass-through factoring, Q-interval assignment, RP¹ ordering/pairing, and classification are reduced to **Sylvester resultants, pseudo-remainder sequences (PRS), and polynomial GCD** — no floating-point root isolation, no Sturm-at-float, no Higham certification, no SoS delta-shift. Geometry (barycentric interpolation for visualization) is the *only* float usage. The report documents the pipeline, quantization discipline, integer hardening (1280-bit PRS, 992-bit CRT, `int256_t` discriminant), the RP¹ infinity/zero-face/D12 fixes, and the **pure 4D combinatorial trajectory-sheet** extension: Freudenthal pentatopes ($24$/hypercube), triangle-driven punctures → tet `Qred` pairing → pentatope boundary graph `G_P` cycles → cone patches, handling all degeneracies (multipuncture on same triangle, PV on edge/vertex, zero-face, pass-through, $∞$) and multiple disjoint surfaces per pentatope without heuristics. All artifacts are reproducible via VTK API (`vtkUnstructuredGrid`/`vtkXMLUnstructuredGridWriter`).

---

## 1. Introduction

Parallel vectors of two fields `V(x,t), W(x,t): ℝ⁴→ℝ³` (spacetime, `x∈ℝ³`, `t∈ℝ`; `V,W∈ℝ³`) arise in time-varying vortex cores, tensor eigenvectors, and ridges. Restriction to `t=const` gives the classical `ℝ³→ℝ³` curve case `v∥w` [Peikert & Roth 1999; FTK] where PV curves are punctures `v+λw=0` paired inside tets. This report treats the 4D trajectory sheet as the primary object.

**ExactPV1** implemented this with floating-point eigenvalue discriminants, Sturm sequences at float `λ`, Higham bounds, and thresholds. **ExactPV2** (this report, `d7d561c` onward) reformulates it so **topology is float-free**. Contributions:

1. **Integer pipeline:** `Pk,Q` via `det(A-λB)` in `__int128`; all predicates via `Res(f,g)` sign and `prem(f,g)` PRS.
2. **Quantization discipline:** power-of-two scaling `2²⁰` (tri) / `2¹⁶` (tet/pentatope) with overflow proofs; integer roots identical to float roots under uniform scale.
3. **Hardening:** 1280-bit signed-magnitude PRS (`PVS_BIG_LIMBS=20`), 992-bit CRT resultant (`M=2⁹⁹²>2·H`), `int256_t` discriminant, `pvs_neg_i128`/`sign_poly_at_rational_neg_p` for `INT128_MIN` safety, `poly_exact_div` overflow guards.
4. **Degeneracy fixes:** RP¹ infinity punctures (`sign_at_inf`), D12 zero-face (`Pk≡0`), Cv-waypoint parity (odd-T invariant), D01/D11/D22/D33, multipuncture on same triangle/edge/vertex, pass-through `h=gcd`, $Q_{red}$ poles.
5. **4D tracking:** Freudenthal pentatopes ($24$/hypercube, $N_p=24·∏(N_d-1)$, $≤10·N_p$ triangles, $≤5·N_p$ tetrahedra) → triangle punctures `E₂={(T,root_idx)}` → tet `Qred` pairing `S_H` on `RP1` → pentatope boundary graph `G_P` cycles → cone fan patches `2`-manifold sheet with `Time`/`ComponentId` via VTK API; multiple disjoint surfaces per pentatope and per-triangle multipuncture handled combinatorially.

---

## 2. Background and Related Work

*Peikert-Roth* reduces PV to `μk(λ)=Pk(λ)/Q(λ)` barycentrics on each face. *FTK/ExactPV1* adds per-face `Nk` quartics, Sturm isolation, and thresholded `Q`-interval counting. Recent work (FTK2 high-level API) notes threshold fragility near `Δ=0` or `Pk(0)=0` (Cv waypoints). Our approach follows the classic PRS/resultant theory (Sylvester 1840, Collins 1967) but specialized to **cubics with quantized coefficients**, where PRS depth ≤3 and Hadamard bounds are tight enough for 127-bit intermediates.

---

## 3. Method

### 3.1 Field Quantization (Subtask 1)

```
f̂ = round(f · QUANT_SCALE)   int64_t
QUANT_BITS     =20  SCALE=1,048,576  (triangles, Pk)
QUANT_BITS_TET =16  SCALE=65,536     (tetrahedra, Q/Pk edge-diffs)
```

*Error* `≤0.5/SCALE` (`4.8e-7` / `7.6e-6`). Roots invariant: `det(sA-λsB)=s³det(A-λB)`. SoS `1e-8` perturbation rounds to zero — degeneracies handled by **index tie-break**, not field nudge.

**Overflow proof:** `|f̂|≤M·2^QB`, `|det3|≤6M³·2^{3QB}`. With `QB=20`, `M=10³→≈2⁹³`, `M=10⁶→≈2¹²⁰<2¹²⁷`; `M=5·10⁶` borderline → use 16. Tet edge-diffs `≤2²³`, `Q≈2⁷³`,`P≈2⁷⁵`. Precondition `|field|<5·10⁶`; practical fields `10⁰..10³` safe. See `parallel_vector_solver.hpp:648-665`.

### 3.2 Characteristic Polynomials (Subtask 2)

Fields are `V,W: ℝ⁴→ℝ³`. For triangle vertices `V[3][3],W[3][3]` (or tet edge-diffs `Aq,Bq`) sampled at `x=(x,y,z,t)∈ℝ⁴`:
```
Pk[0]=det(A), Pk[3]=-det(B), Pk[1],Pk[2] 18-term cofactor expansions
Q = ΣPk  (=det(A-λB) for tet, proved Σμk=1)
```
All products `__int128(Â128·B̂128·Ĉ128)` then `det3_i128`. Coefficients `|P|≤18M³·2^{3QB}`.

### 3.3 Validity and Q-Intervals via PRS (Subtask 3-4)

A root `α: Pk(α)=0` is **valid** iff all `Pj(α) (j≠k)` share sign (hence `μj=Pj/Q≥0`):

```
sign(Pj(α)) via PRS:  r=prem(Pj, Pk) (deg≤2),  s=prem(Pk,r) (deg≤1)
sign(g(α)) = sign(r(α))·sign(lc(Pk)^{...})  chain depth ≤3 for cubics
1-root case: sign = sign(Res(Pk,Pj)·lc(Pk))  (single 6×6 Sylvester)
```

`Q`-interval `q= #{β: Q(β)<α}` similarly via `sign(Q(α))` and `sign(Q'(α))` PRS.

### 3.4 Edge/Vertex and Pass-Through (Subtask 5)

* **D01 edge:** `Res(Pi,Pj)=0` (6×6); shared root `h=gcd(Pi,Pj)`.
* **D00 vertex:** `Res=0` for all three pairs; owner = smallest vertex index.
* **D12 zero-face:** `Pk≡0` → curve lies on face; explicit edge detection on that face + duplicate suppression (`solve_pv_tet_v2` zero-face block, verified seeds 8/100012 `T2_Q3-_D12`).
* **Pass-through `h=gcd(P0..P3)`:** if `deg(h)≥1`, `Qred=Q/h`, `Pred=Pk/h` exact division (`poly_exact_div`). Remainder `h`-roots are removable; `Qred` intervals used for pairing. GCD more informative than `Res(Pk,Q)=0` (necessary but not sufficient).

Step 4b **Cv-waypoint** `λ=0` edge/vertex (`Pk(0)=0`) was unconditionally excluded in pre-`ac81987`, breaking parity (odd-T). Fix: **disable unconditional exclusion**; only pass-through (`P'[k1]·P'[k2]<0` at root via `signs_at_roots(Pface, P'[k1]·P'[k2])`) excluded (Step 4c). Classifier `pv_tet_classify.hpp:1190` adds `cv_in_punctures` guard to avoid double-counting (`Step 8b`).

### 3.5 RP¹ Ordering and Pairing

Roots live on `RP¹=S¹` (`λ=+∞≡-∞`). Affine sign tests miss `λ=∞` punctures. Fix: `sign_at_inf(p)=sign(lc(p))` and `left_root_idx<0` threading through `pair_punctures_rp1`/`rp1_sign_on_arc` (`27ecbd7`). For `deg(Q)≤3`, intervals on circle; within each `Qred`-interval, sort `Pk` roots by `Res(Pi,Pj)` (1-root) or PRS chain (3-root) and pair `(0,1),(2,3)…`. Even-T invariant enforced — odd treated as **hard failure**.

### 3.6 Classification

`pv_tet_classify.hpp` maps `(n_punctures, n_pairs, disc_signs, Dnm flags)` to `T/Q/Cw/Cv/B/SR/ISR/TN` taxonomy (109 diverse categories, 30+38 paper cases, 10+11 constructed). `Step 8b` includes non-pass-through `Cv1/Cv0/Cw1/Cw0` waypoints in `T` exactly once.

---

## 4. Integer Hardening

### 4.1 1280-bit PRS

`prem(f,g)=lc(g)^{m-n+1}·f mod g` intermediates reach `2^{127+8·128}=2^{1151}` after 8 eliminations even when primitive remainder fits `__int128`. `27ecbd7` introduces `pvs_big_int` (`PVS_BIG_LIMBS=20`, 20×64=1280-bit signed-magnitude) with **per-step content reduction** (`gcd(|coeffs|)` via `pvs_gcd_u128` in `unsigned __int128`). API stays `__int128`; unrepresentable → `PVS_POLY_ERROR=-1` (zeroed output, callers propagate).

### 4.2 992-bit CRT Resultant

`__int128` Bareiss overflows on 6×6 Sylvester (`M=10⁶` → Hadamard `H=∏‖row‖₂≈2⁹¹⁷`). Replaced by **32×31-bit primes** `pi`, `M=∏pi=2⁹⁹²>2·H` as `pvs_uint1024` (16×64). Per-prime Gaussian elimination `mod pi` → CRT `x+=a·Mstep` (1024-bit) → signed `x-M` if `x≥M/2`. Verified vs `sympy.sylvester().det()`.

### 4.3 `int256_t` Discriminant and Rational Evaluation

`int256_t { __int128 hi; unsigned __int128 lo; }` with `umul256/mul256/mul256_128`:

* `quad_disc_sign(a,b,c)=sign(b²-4ac)` as `bb=mul256(b,b)`, `four_ac=mul256_128(mul256(a,c),4)` — 8 discriminant sites.
* `sign_poly_at_rational(f,p/q)` Horner in `int256_t`; `neg_p` variant flips odd-degree terms via `int256_t` negation (no ` -p` in `__int128`, saturates `INT128_MIN→INT128_MAX` via `pvs_neg_i128` at 13 sites).
* `eval_sign_at_root_2d` / `sign_A_Bs_sqrtD`: `Bs²·D vs A²` in `int256_t`.

### 4.4 Division and `INT128_MIN` Safety

`poly_exact_div` guards: degree `0..7`, `lead==0`, `INT128_MIN/-1`, `num%lead≠0`, product `qi·gj` overflow via `128×128→256 hi≠0`/`lo>limit`, `__builtin_sub_overflow`, low remainder zero. `pvs_abs_i128_u`/`pvs_abs128` saturates `2¹²⁷→INT128_MAX`; all `content_reduce`, `discriminant_sign`, `gcd` use unsigned magnitude.

---

## 5. 4D Trajectory-Sheet Extension

### 5.1 Do You Need to Triangulate the 4D Mesh? Yes — Freudenthal Pentatopes

A regular 4-D grid `N=(N0,…,N3)` is **not** itself simplicial. FTK2 triangulates each 4-D hypercube `∏[ii,ii+1]` via the **Freudenthal subdivision** into `4! = 24` pentatopes (4-simplices, 5 vertices). Total pentatopes (generic):

```
Np = 24·∏_{d=0}^{3}(N_d-1)
```



Each pentatope `σ⁴ = [v0 v1 v2 v3 v4]` has:

| Dim | Simplex | # in σ⁴ | Role for PV (d=4,m=2,k=2) |
|-----|---------|---------|---------------------------|
| 0 | vertex | 5 | field samples `V[i],W[i]∈ℝ³` |
| 1 | edge | 10 | `V∥W` at vertex → critical point (0-D feature) |
| 2 | triangle | 10 | **2-facet** → puncture *points* `μk(λ)=Pk/Q` (0-D intersection: dim 2 + k 2 - d 4 =0) |
| 3 | tetrahedron | 5 | curve *segments* pairing punctures on its 4 faces (1-D: 3+2-4=1) |
| 4 | pentatope | 1 | surface *patch* (2-D: 4+2-4=2) assembling the sheet |

`RegularSimplicialMesh` builds this implicitly (no explicit global pentatope list materialized unless `d=4` engine path); `UnstructuredSimplicialMesh` can ingest VTU pentatopes directly. `Mesh::Simplex { uint64_t vertices[5]; int dimension; }` supports `dim≤4` (`mesh.hpp:33`).

### 5.2 Do You Iterate All 2-Facets? Yes — Triangle-Driven Extraction

For `d=4,m=2,k=2`, the **only** place where topology is decided is the **triangle** (2-facet). The full native algorithm (Phase-6 `solve_pv_pentatope`, currently stub `parallel_vector_solver.hpp:6456` returning `false`) mirrors the 3-D tet pipeline:

```
For each triangle `T=[a b c]` (≤10·`Np`):
  V[3][3],W[3][3] → quantize (QB=20/16) → Pk[4]=det(A-λB) (cubic)
  disc(Pk) → 1 or 3 roots
  punctures ← valid roots where Pj(α) share sign (PRS, §3.3)

For each tetrahedron `H=[a b c d]` (≤5·`Np`):
  collect Pk from its 4 triangles → Q=ΣPk → GCD pass-through h → Qred
  pair punctures on H via RP¹ ordering on Qred-intervals (§3.5)

For each pentatope `σ⁴=[a b c d e]` (`Np`):
  collect its 5 tetrahedra pairings → 5× (0-2 tris) on boundary of σ⁴
  surface patch = cone/fan over those boundary segments:
    • 3 tets with 1 segment each → 3 segments form triangle patch (k=2)
    • 4 tets with 1 segment, 1 tet with 2 segments → quad patch (2 tris)
  handled by `form_general_manifold_patches(k=2)` over pentatopes
  (engine.hpp:852 manifold stitching + 897 coface/face FTK-style unions)
```

Complexity is **linear** in `#triangles + #tets + #pentatopes = Θ(Np)` — unavoidable for combinatorial guarantee. Each triangle does `≤3` PRS ops (`O(1)` integer, not `O(log ε)` float).

### 5.3 Pure Combinatorial Reconstruction (No Heuristics)

Analytical definition (§1 pure doc): PL fields `V,W: ℝ⁴→ℝ³` on `σ^d=[v0..vd]` (`d=3` tet at fixed `t`, `d=4` pentatope in spacetime), `V(x)=Σμ_iV_i`, `W(x)=Σμ_iW_i` with `x=(x,y,z,t)∈ℝ⁴`, `PV(σ)={V×W=0}` (`m=2` in target `ℝ³`, `dim PV=d-2`). With `v_d` origin `A=[V0-Vd…]∈R^{3×d}`, `B=[W0-Wd…]`:

```
(A-λB)ξ=-(V_d-λW_d), ξ≥0, Σξ≤1, λ∈RP1   (1)   3 eqs in d+1 unknowns
d=2→isolated λ, d=3→segment, d=4→sheet λ↦line L(λ).
```

Quantized `Â,B̂∈Z^{3×d}` (`2^{QB}`) gives integer cubics `P_T(λ)=det[Â-λB̂|V̂_d-λŴ_d]`, `Q_H=det(Â-λB̂)=ΣP_T`, `|P|≤18M³2^{3QB}<2¹²⁷`. Roots identical to float (`det(sA-λsB)=s³det(A-λB)`).

**Triangles → points (0-D, ≤10·`Np`):**
`disc(P_T)`→1|3 roots (square-free if 0), `valid⇔sign(N_k(α))==sign(D(α))` via `prem(N_k,P_T)` chain; `Res=0`→edge/vertex owned by `min vertex`, `P_T≡0`→D12 edge scan.

**Tets → segments (1-D, ≤5·`Np`):**
`Q, P_T → h=gcd(P0..P3)→Qred=Q/h, Pred=P/h` (`poly_exact_div` guarded); `qint=#{β:Qred(β)<α}` via `sign(Qred(α))`; sort `E_H` on `RP1` (`Res·lc` / `prem→quad→lin`) and pair `(0,1),(2,3)…` per `Qred`-interval → `S_H={(e_a,e_b)}` stored as `((T,i),(T',j))`, even invariant else hard failure. `sign_at_inf` + `left_root_idx<0` threads `RP1` infinity.

**Pentatopes → patches (2-D, `Np`):**
```
G_P: V=∪E_H (≤30, dedup by (T,root_idx)), E=∪S_H (≤10)
generic deg 2 ⇒ disjoint cycles C (proof: rank 3→L(λ) line, L(λ)∩σ segment endpoints trace G_P, ∂(sheet∩σ)=sheet∩∂σ 1-manifold)
each C (|C|=3..6 typical) → cone D_C inside σ: |C|=3→1 tri, 4→quad→2 tris min-lex* diagonal, 5/6→fan from min-lex vertex
*min-lex = lexicographically minimal global id (triIdx,root_idx); guarantees two σ⁴ sharing a tet pick the same diagonal.
any two disks spanning same C in convex σ are isotopic rel boundary.
```
Global sheet = `∪_{σ⁴}∪_{C∈Gσ} fan(C)`; `UF` over `(T,i)` already unifies shared `T` across pentatopes, `DSU` over output tris `edge=(id_u,id_v)` gives `ComponentId`.

### 5.4 Degeneracy Taxonomy (All Patterns)

| Codim | Pattern | Integer test | Handling |
|---|---|---|---|
| 0 | interior puncture | `sign` all `Pj` same, `Res≠0` | valid `E₂` |
| 1 | `Cv` waypoint `P(0)=0` | `P[0]==0` | only pass-through `P'_{k1}·P'_{k2}<0` excluded (4c), `cv_in_punctures` guard 8b |
| 1 | `D01` edge `PV∈edge` | `Res(Pi,Pj)=0` single shared root `6×6` CRT `M=2⁹⁹²` | `n_zero=1` still valid, single `id` owned by min face |
| 1 | `D00` vertex `PV∈vertex` | `Res=0` all 3 pairs | `n_zero=2` owner min vertex, `tet_edge/vertex` stored |
| 1 | `D12` zero-face `P≡0` | `P[0..3]==0` | explicit edge detection on that `T` + duplicate suppression `T2_{Q3-}_D12` seeds 8/100012 |
| 1 | `∞` `degP<d_Q` | `Pj[d_Q]/Qred[d_Q]` same sign | `sign_at_inf=sign(lc)`, `all_p_bounded`, `RP1` `0∼n_qr` |
| 1 | double/triple `Δ=0` | `disc` GCD-norm `THRESH 2³⁰`, `sqfree dsf` | `quad_disc` `int256_t bb-4ac`, rational `f(p/q)` Horner `int256_t+pvs_neg` |
| 1 | pass-through `h=gcd(P0..P3) deg≥1` | `poly_gcd_full` `1280b pvs_big` per-step content | `Qred/Q/h` exact div, pairing on `Qred` intervals; `Res(Pk,Q)=0` necessary not sufficient |
| 1 | `SR/ISR/TN` `Qred` multiple, `D11/D22/D33` | `disc` + `deg sf` | same as above, `G_P` pole `rank<3` = interval boundary no crossing |
| — | rank drop `rank(A-λB)≤2` | `Qred(λ)=0` | line→plane, sheet pinch → cycle self-touch handled as `h`/`D12` |

### 5.5 Multipuncture on Same Triangle & Multiple Surfaces per Pentatope

*Same `T` multipuncture:* `Δ>0` + `2` `α_i` both inside → triangle contributes **2 vertices** `(T,0),(T,1)` distinct `global puncture ids` via `(triIdx,root_idx)`. In `σ⁴`, `T∈2 H∈σ⁴` → each `id` incident to its `H` pairs `S_H`. `DFS` on `Gσ` keeps them separate.

*Multiple surfaces per `σ⁴`:* disjoint sheets (e.g. product `f=(r₁²-R²)(r₂²-R²)/S` with two circles `|x-c₁|=R`, `|x-c₂|=R`) → hypercube spanning both → `Gσ` has **2 components** `C1∩C2=∅` with disjoint `V` sets (different `T` or different `root_idx` on same `T`). Each `C` `→ fan(C)` independently; `DSU` over output edges `key=(id_u,id_v)` never unions → distinct `ComponentId`. Merge saddle `8`-cycle at pinch handled as single `C`.



---

## 6. Implementation (VTK Output)

Methodology (§5) is VTK-free; this section maps its combinatorial output to VTK.

* Points: `vtkPoints` from global puncture positions `x=Σμ_i v_i` (`μ` from `N_k/D`, `v_i∈ℝ⁴`), `t` stored as point data.
* Cells: `vtkCellArray` triangles `fan(C)` per cycle `C` via `InsertNextCell(VTK_TRIANGLE)`.
* Attributes: `vtkFloatArray "Time"` (`t`), `vtkIntArray "ComponentId"` (DSU root), attached via `GetPointData()->AddArray` / `SetActiveScalars("Time")`.
* Writers: `vtkUnstructuredGrid` + `vtkXMLUnstructuredGridWriter` (`.vtu`) and `vtkPolyData` + `vtkXMLPolyDataWriter` (`.vtp`), `SetDataModeToAscii`, `DYLD_LIBRARY_PATH=.../vtk-9.4.2/lib` at run. No manual XML strings.

---

## 7. Experiments

| Suite | Cases | Result |
|-------|-------|--------|
| `test_pv_primitives` | 30+38 paper +10+11 constructed +109 diverse +13 Dnm +7 2D +172 2D classif. | **930/930** |
| `test_pv_2d_primitives` | 500 random triangles, D00, determinism | **54/54** |
| `test_hardening` | prem sentinel, `N=8` resultant guard, `8³` CRT mesh (2058 tets, 2053 cubic Q), `THRESH=2³⁰`, 2D TN | **97/97** |
| `test_parity_stress` | 2000 random tets seed 12345 (`[-10,10]`) | **3/3**, `odd=0`, `maxT=8` |
| 4D wavy-tube (legacy per-slice) | 8 rings, `T` even each slice | **384/672**, `Time` OK |
| 4D double-tube (legacy) | 8×2 rings, global multipuncture | **656/1148**, `ComponentId` 0/1 |
| 4D combinatorial `16×16×16×8` | `≤10·N_p` tri `≤5·N_p` tet `N_p` penta ($N_p=24·∏(N_d-1)$): single tube `z0=8.5+2 sin(2πt/8)`, `R=4` | **even-T, 1 `G_P` cycle/penta** |
| 4D combinatorial double-tube | product `f=(r1²-R²)(r2²-R²)/8`, `2` cycles/penta in bridging hypercubes | **2 DSU components, per-T `2` punctures where applicable** |

Odd-T remains **hard failure**; previous 7 odd expectations (`T1/T3/T5` at `Cv1`) corrected to even after `ac81987`.

---

## 8. Usage

```cpp
auto uv = build_slice_data(t); // ndarray {6,NX,NY,NZ}  U|V
ExactPVPredicate<double> pred; pred.vector_var_name="uv";
SimplicialEngine<double,ExactPVPredicate<double>> engine(mesh3d,pred);
engine.execute({{"uv",uv}}, {"uv"});
auto comp = engine.get_complex(); // vertices = triangle punctures, barycentric exact
// per-tet: compute_tet_QP_i128(V,W,Q,P); solve_pv_tet_v2(Q,P); classify_case_v2(...)
// per-tri:  compute_tri_QP_2d(...); solve_pv_tri_2d(...)
// stitch: pair_punctures_rp1(...) on Qred intervals
```

Quantize via `quant`/`quant_tet`; do not rescale field to `>5·10⁶` without reducing `QB`.

---

## 9. Limitations and Future Work

### 9.1 Resolved (this report)

* `2·f[2]` denominator `q` in double-root sign tests — overflow-safe via `sign_poly_at_double_root_neg_p_i128`, avoids forming `2·q` in `__int128` (`val·q·2` in `int256_t`; safe even for `q=INT128_MIN`).
* Bounded double-tube field — product `f(x,y)` now `f=(r₁²-R²)(r₂²-R²)/((r₁²+R²)(r₂²+R²))·R²` (`|f|≤R²` for any `N`, zero set `{r₁=R}∪{r₂=R}` unchanged; `QB=16` tet path `|P|≤2⁷⁵` gives `>10³×` headroom to `5·10⁶` precondition).
* Whole-pentatope volume `D34` — `Q≡0` (`rank<2`, all 10 `V_i,W_i` coplanar) detected via `is_pentatope_whole_volume_i128` (`__int128` det, `D23` extension for `σ⁴`) and surfaced as `PVSurfacePatch::is_volume` (`D34` analogue); generic `k=2` sheet path remains dominant.
* Generic `G_P` sheet — `G_P` cycles `∪fan(C)` implemented as `examples/exact_pv_4d_combinatorial.cpp` (Freudenthal `24/cube`, `10` triangles `→5` tets `Qred` pairing, `G_P` degree-2 cycles, cone fan; `Np=24·∏(N_d-1)` generic).

### 9.2 Remaining Future Work

* Formal verification outline only: `formal/EvenT.lean` (even-T double-counting, `sorry`) + `formal/GP.lean` (`G_P` 2-regular `→` disjoint cycles, `sorry`) provide definitions and theorem statements; `formal/QuadDisc.lean` provides first verified kernel (`quad_disc_sign` and `sign_poly_at_rational` via `int256_t`); full machine-checked `int256_t` PRS/CRT proofs remain future work.

---

## 10. Reproducibility

*Commit history authoritative* (Mar–Dec 2026): `27ecbd7` (1280-bit/CRT/D12/RP¹), `6c372ee` (4D demo), `2636c10` (ignore VTU), `ac81987` (neg_p/quad_disc/Cv parity + tests), `v2` pure 4D `G_P` sheet (this update). Archived `docs/archive/*_pre-27ecbd7.md` + `docs/techrep_combinatorial_pv_tracking_pure.md`/`v2.md` (analytic derivation). Run with `DYLD_LIBRARY_PATH=/vtk-9.4.2/lib:...` and `xcrun clang++ -std=c++17 -Iinclude`.

---

*This report is the code: `docs/techrep_combinatorial_pv_tracking.md`.* PRs welcome where `odd-T` would otherwise be the answer.
