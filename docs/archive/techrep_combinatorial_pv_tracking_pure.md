# Pure Combinatorial PV Tracking — Analytical Definition and Exact Reconstruction

**No heuristics. No `atan2`. No nearest-center. Topology from `V×W=0` in PL barycentrics, integer `Res`/`prem` only. Geometry float only for VTK vertex positions.**

---

## 1. Analytical Definition (3D → 4D)

Let `V(x,t),W(x,t): ℝ⁴→ℝ³` be **PL fields** (`x=(x,y,z,t)∈ℝ⁴`, `V,W∈ℝ³`): on a simplex `σ = [v₀…v_d]` (`d=3` tet, `d=4` pentatope) with barycentrics `μ_i ≥0, Σ μ_i=1`,

```
V(x) = Σ μ_i V_i ,   W(x) = Σ μ_i W_i ,   V_i = V(v_i), W_i = W(v_i) ∈ ℝ³,  v_i∈ℝ⁴ .
```

**PV locus:**

```
PV(σ) = { x∈σ | V(x) ∥ W(x) } = { x | V(x)×W(x)=0 }.
```

`V×W=0` is **2 independent scalar equations** (`rank[V W] <2`, codim `m=2`). Hence

```
dim PV(σ) = dim σ - m = d - 2.
```

| σ | d | dim PV(σ) | Object |
|---|---|-----------|--------|
| triangle |2|0| **puncture points** |
| tet |3|1| **curve segments** (pairing punctures) |
| pentatope |4|2| **surface patches** (sheet) |

All three live in the same 4-D mesh; 3-D tracking is the restriction `t=const`.

Put `v_d` as origin: `ξ_j = μ_j` (`j=0..d-1`), `μ_d =1-Σ ξ_j`, `ξ∈ℝ^d` inside simplex. Then

```
V(x) = V_d + A ξ ,  W(x) = W_d + B ξ,
A = [V₀-V_d … V_{d-1}-V_d] ∈ ℝ^{3×d},  B = [W₀-W_d … W_{d-1}-W_d] ∈ ℝ^{3×d}.
```

`V∥W ⇔ ∃ λ∈ℝℙ¹ : V(x)=λ W(x)`  (λ=∞ means `W=0`). So

```
(A - λ B) ξ = -(V_d - λ W_d)        (1)
ξ ≥0, 1-Σ ξ_j ≥0,   λ∈ℝℙ¹.
```

(1) is **3 equations** in `d+1` unknowns `(ξ,λ)`. For `d=2` (triangle): 3 eqs, 3 unknowns → isolated λ-roots. For `d=3` (tet): 3 eqs, 4 unknowns → 1-D curve family `λ ↦ segment`. For `d=4` (pentatope): 3 eqs, 5 unknowns → 2-D sheet `λ ↦ line` sweeping.

No `atan2` appears. `λ` is the **projective eigenvalue** of the pencil `A-λB`.

---

## 2. Exact Integer Reduction

Quantize `V_i,W_i` → `V̂_i,Ŵ_i ∈ ℤ³` via `round(·2^{Q_B})` (`Q_B=20` tri, `16` tet/pentatope, §4). Then `Â,B̂ ∈ ℤ^{3×d}`, `V̂_d,Ŵ_d ∈ ℤ³`. Multiply (1) by `SCALE`:

```
(Â - λ B̂) ξ = -(V̂_d - λ Ŵ_d).          (1̂)  integer coefficients in λ.
```

For a **fixed λ**, (1̂) is linear in `ξ`. For `d=2`, `Â-λB̂` is `3×2` → (1̂) has solution iff 3×3 augmented determinant vanishes:

```
P_T(λ) = det[ Â-λB̂ | V̂_d-λŴ_d ] = 0   (cubic in λ, ℤ[λ])
```

This is `Pk(λ)` for triangle `T`. Explicitly `P_T[0]=det Â_aug`, `P_T[3]=-det B̂_aug`, `P_T[1],P_T[2]` 18-term expansions — all `__int128` (proof `|P| ≤18M³2^{3Q_B}<2^{127}` for `M<5·10⁶`). Same construction for tet: `Q_H(λ)=det(Â-λB̂)` where `Â,B̂` are `3×3` edge matrices of tet `H` (4 vertices → 3 edges), cubic; `Pk(λ)` for its 4 faces are the same triangle `P_T`.

Thus **every simplex contributes integer cubics** `P_T,Q_H` with **identical λ-roots** as the float pencil. Topology = combinatorics of their real roots.

*No float Sturm.* Discriminant sign `Δ(P)` via GCD-normalized `__int128` (THRESH `2^{30}` fallback 0), root count `1` or `3` (double handled by square-free). `sign(P_j(α))` for validity and `qint = #{β: Q(β)<α}` via **PRS** `prem(f,g)=lc(g)^{m-n+1}f mod g` in `1280-bit pvs_big_int` per-step content-reduced, and **CRT resultant** `Res(f,g)=det Sylvester` via `32×31-bit primes, M=2^{992}>2·H`. `int256_t` for `b²-4ac` and `sign(f(p/q))` (saturating `pvs_neg_i128` for `INT128_MIN`). All `0..7` degree guards → `PVS_POLY_ERROR`.

---

## 3. Combinatorial Reconstruction

### 3.1 Triangles → Points (0-D)

For each triangle `T` (10·Np ≈5.6M for 16⁴):

```
P_T(λ) cubics → nroots =1 or 3 via disc
for each root α_i (ordered by PRS, §3.3 techrep):
  valid ⇔ ∀j≠k: sign(P_{T_j}(α_i)) equal ∧ sign(Q_{parent}(α_i)) same
         via prem(P_{T_j}, P_T) chain (int256 if lin, pvs_big if quad)
  if valid: emit element e = (T, root_idx=i, qint, λ-interval)
```

`qint` needs `sign(Q(α_i)), sign(Q'(α_i))`. `is_edge/is_vertex` ⇔ `Res(P_Ti,P_Tj)=0` (6×6 CRT). Ownership = min vertex index (deterministic, no float tie). Zero-face `P_T≡0` (D12) → curve lies on `T`: explicit edge detection on `T`, duplicate suppression.

*Result: exact set `E₂ = {punctures}` as abstract tuples `(T,i)`, not xyz. `xyz` for VTK later is barycentric interpolation (float) — topology already fixed.*

### 3.2 Tets → Segments (1-D)

For each tet `H=[a b c d]` (5·Np ≈2.8M):

```
collect its 4 triangles' P_T → Q_H=ΣP_T (or det(Â-λB̂) 3×3, equal)
h=gcd(P_T0..P_T3) → Qred=Q/h, Pred=P_T/h  (exact division, overflow-guarded)
for each valid puncture e∈H: qint = rank_{Qred}(λ(e)) via PRS
sort E_H = {e∈H valid} by λ on ℝℙ¹:
  1-root vs 1-root: sign(lc(f)lc(g)Res(f,g))
  3-root vs *    : prem(f,g)→r (quad), prem(f,r)→s (lin), recurse + count_below
within each qint interval I: pair consecutive (0,1),(2,3)…
  → segments S_H = { (e_a,e_b) }  (stored as pair of (T,i) ids)
even invariant: |E_H| even else hard failure (odd-T bug, ac81987 Cv fix)
```

Geometrically `S_H` is the 1-D curve inside `H` connecting its two punctures; combinatorially it is just the pairing. Its interior (`λ∈I`, `ξ(λ)` line segment) never computed for topology.

### 3.3 Pentatopes → Patches (2-D) — Purely from Tet Boundary

For each pentatope `P=[v₀…v₄]` (Np=567k):

```
collect its 5 tets H₀…H₄ → their segments S_{H_k} (0,1,or2 per tet, ≤10 segments total)
boundary graph G_P on ∂P:
  vertices V_P = { punctures e∈⋃ E_{H_k} }  (≤30, ≤12 typical, dedup by (T,i) id;
               edge puncture owned by one T ensures single id)
  edges    E_P = ⋃ S_{H_k}  (each connects two V_P via its tet)
G_P is a 1-manifold (disjoint cycles) — theorem: PV sheet is 2-manifold transverse
to ∂P, so ∂(sheet∩P)=sheet∩∂P is 1-manifold. Proof via (1̂): for λ not a Qred pole,
L(λ)={ξ|(Â-λB̂)ξ=-(V̂_d-λŴ_d)} is a line in ℝ⁴ (3 eqs,4 unknowns, rank 3 generic);
L(λ)∩P is ∅ or segment with endpoints on two tets' segments; endpoints trace G_P.

Find cycles by UF over V_P via E_P (exact integer ids, no distance epsilon).
Each cycle C (|C|=3..6 typically) bounds one disk patch D_C inside P.
Triangulate D_C combinatorially (deterministic, shared tets agree):
  |C|=3 → tri (3 verts)
  |C|=4 → quad →2 tris (diagonal = min-lex edge)
  |C|=5,6 → fan from min-lex vertex (k-2 tris)
  centroid for fan = bary(P)=1/5 Σ v_i (float for VTK only; topology is cone on C)

No λ-sampling, no (Â-λB̂) rank solve for interior. The patch is *defined* as the cone
on its boundary cycle — PL-isotopic to true V∥W sheet inside convex P (standard PL
approximation of codim-2 zero-set; any two spanning disks of same cycle in convex P
are isotopic rel boundary).
```

**Analytical justification:** For fixed `λ`, line `L(λ)` varies continuously with `λ` in `ℝℙ¹\ poles(Qred)`. Its endpoints sweep exactly the tet segments `S_H` as `λ` traverses each `Qred`-interval. Hence `⋃_λ (L(λ)∩P) = ⋃_C D_C` and `∂D_C = C = G_P` component. So the combinatorial cone has correct boundary and correct interval adjacency (two pentatopes sharing a tet share its `S_H`, thus their patches glue without T-junction).

Degeneracies: `Res=0` edge/vertex already single-id; `P_T≡0` whole triangle is PV line → `G_P` contains that edge as 1-skeleton (handled as D12); `Qred` pole (`rank<3`) corresponds to `λ` where `L(λ)` jumps — exactly `Qred` root, which is interval boundary, so no segment crosses it.

### 3.4 Global Sheet (2-Manifold in 4-D)

```
Global UF over all triangle punctures (T,i) (same ids as §3.1, dedup across
shared triangles). No new unions needed: tet segments already unified in 3.2,
pentatope cycles already unified in 3.3, and shared triangle ids already unify
adjacent pentatopes. Each UF component = one connected sheet (e.g., 2 for
double-tube, 1 with handle for merging lens). Extract tris per component →
vtkUnstructuredGrid with Time=t-coord + ComponentId=UF root (both float/int
attributes for ParaView, topology already integer).
```

Complexity linear in `#triangles + #tets + #pentatopes` (5.6M+2.8M+567k for 16⁴), all parallel, 2-slab streaming.

---

## 4. What Changed vs Heuristic

| Heuristic (§5 old) | Pure combinatorial (§3) |
|---|---|
| `atan2(y-cy,x-cx)` sort | `Res`/`prem` order on ℝℙ¹ |
| `nearest-center → ComponentId` | `UF` over `(T,i)` incidence — merge/split automatic |
| `resample to N → quad strip` | `G_P` cycles → fan triangulation — watertight across pentatopes |
| Per-slice `NT` loops, misses in-`Δt` saddle | Full 4-D pentatope iteration, captures saddle inside hypercube |
| Fails on star-shape violation / T4 per tet | Handles `T4/T6` tets (two segments per tet → two edges in `G_P`) and `P≡0` |

Delete `exact_pv_4d_tracking*.cpp` angular-sort path; keep as `legacy_4d_heuristic.cpp` for regression only. Implement `solve_pv_pentatope_combinatorial(V[5][3],W[5][3])→{cycles, tris}` returning boundary ids + fan (no `resolution/epsilon`).

---

*PV sheet = zero-set of `V×W` in PL barycentrics. Its combinatorics are the resultants of `P_T,Q_H`. The triangulation is the Freudenthal pentatopes; the surface is the union of cones on `G_P`. No heuristics.*
