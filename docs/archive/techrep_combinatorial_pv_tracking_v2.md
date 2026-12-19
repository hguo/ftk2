# Combinatorial PV Tracking — Heuristic-Free Reinvention

**FTK2 ExactPV2.1 — Pure-Integer 4D Surface Tracking via Pentatope Boundary Cycles**

*Date: 2026-12-19 • Replaces §5 angular-sort heuristic in techrep_combinatorial_pv_tracking.md • No floats in topology.*

---

## 0. Claim

Fields are `V(x,t),W(x,t): ℝ⁴→ℝ³` (spacetime domain `ℝ⁴`, target `ℝ³`), restriction `t=const` gives `ℝ³→ℝ³` curves. **Angular sort is junk for general fields.** It assumes each slice's PV locus is star-shaped around a known center `atan2(y-cy,x-cx)` and that `ComponentId` can be guessed by nearest-center distance. It breaks on:

* `T4/T6` tets (figure-8 inside one tet) → one triangle hosts 2 punctures, angle ill-defined
* saddle/merge `SR/ISR` → loop splits within `Δt` between slices → no `t→t+1` bijection
* D12 zero-face `Pk≡0` → punctures densely fill triangle, not a loop
* generic `U=(sin y, sin z, sin x)` tangle → loops knotted, not circular

**This note reinvents 4D tracking as fully combinatorial:** every decision is `Res`/`prem`/`gcd` on quantized `Pk,Q` over the **4-D Freudenthal triangulation**, with zero `atan2`, zero nearest-center, zero resampling. Geometry (vertex positions for VTK) is the only float.

---

## 1. Combinatorial Setting

```
ambient d=4 (x,y,z,t)   codim m=2 (V∥W ⇔ V×W=0 : 2 independent scalars)
feature k = d-m = 2     → PV sheet is a 2-manifold (triangulated surface) in 4-D
simplex hierarchy (Freudenthal, 24 pentatopes per hypercube):
  σ⁰ vertex (5)         — field samples V[i],W[i]
  σ¹ edge   (10)        — critical point if V∥W at vertex
  σ² triangle (10) — 2-facet — puncture POINTS (0-D): k+dim-d =2+2-4=0
  σ³ tet     (5) — 3-facet — curve SEGMENTS (1-D): 2+3-4=1
  σ⁴ pentatope (1) — cells — surface PATCHES (2-D): 2+4-4=2
```

**Yes, you must triangulate the 4-D mesh.** Regular `NX×NY×NZ×NT` → `24·(NX-1)(NY-1)(NZ-1)(NT-1)` pentatopes (567k for 16×16×16×8). No way around it: a PV sheet can intersect the interior of a hypercube without touching its 3-D slices (e.g., saddle `z=t²-x²` inside `Δt`; per-slice stacking misses it). Skipping 4-D triangulation = missing topology.

**Yes, you must iterate all 2-facets (triangles).** `≈5.6M` triangles for 16⁴. Each hosts `Pk(λ)=det(A-λB)` cubic (20-bit quant, `__int128` `P[4]=6·M³·2^{3·QB}`). Valid punctures are `sign(Pj(α))` via PRS — `O(1)` integer ops per triangle, fully parallel. No spatial culling is safe (a puncture is 0-D; bounding-box reject would need exact interval arithmetic, which is PRS anyway).

---

## 2. Heuristic-Free Pipeline

### 2.1 Per-Triangle Punctures (integer, parallel)

For each triangle `T=[a b c]`:

```
V[3][3],W[3][3] → quantize QB=20 → Pk[4] (cubic)  // same as 3-D
disc(Pk) via GCD-normalized int128 (THRESH 2³⁰ fallback → 0)
nroots = 1 or 3 (disc>0 →3, <0 →1, =0 → square-free)
for each root αi (i=0..nroots-1, ordered by PRS):
  for each j≠k: sj = sign(Pj(αi)) via prem(Pj,Pk) chain (1280-bit pvs_big_int)
  valid ⇔ all sj equal and ≠0 and sj==sign(Q(αi))  // Q=ΣPk
  if valid: emit FeatureElement { simplex=T, bary=[μa μb μc], λ=αi }
    // bary from Pk': μa = ... exact rational via 2×2 determinants in __int128
    // λ not stored as float; ordering encoded as (k, root_idx) + Q-interval
```

No `atan2`. Multi-puncture triangles (`nroots=3` with 2 valid) emit **two** elements (both kept; `all_extracted_elements_`).

*Cost: 1 resultant + ≤3 prem per triangle.*

### 2.2 Per-Tet Pairing (RP¹, integer)

For each tet `H=[a b c d]` (5 per pentatope, `≈2.8M` total):

```
collect its 4 triangles' Pk → Q=ΣPk ∈ ℤ[λ] cubic
h=gcd(P0..P3) (iterated Euclidean, pvs_big) → if deg(h)≥1: Qred=Q/h, Pkred=Pk/h
for each triangle root αi valid in H (from 2.1, now filtered by Qred interval):
  qint = #{ β: Qred(β)<αi } via sign(Qred(αi)),sign(Qred'(αi)) PRS
  // qint ∈ [0, n_Qred]  (affine); RP¹ merges qint=0 and qint=n_Qred if no pole at ∞
for each valid puncture p: store (face, root_idx, qint, is_edge, is_vertex, is_infinity)

sort valid punctures p by λ on RP¹:
  1-root Pk vs 1-root Pj : Res(Pk,Pj)·lc(Pk)·lc(Pj) sign
  3-root vs 1-root/lin   : prem chain + count_roots_below_rational
  3-root vs 3-root       : prem(Pk,Pj)→r(deg≤2), prem(Pk,r)→s(deg≤1), recursive

within each qint: pair consecutive (0,1),(2,3)… → segments S_H = { (p_a,p_b) }
even-T invariant: |S_H|·2 = n_punctures(H) else hard failure (odd bug)
is_edge/is_vertex via Res(Pi,Pj)=0 + ownership (min vertex index)
```

No angle. Segments are **abstract pairs of triangle indices**, not geometric lines. Their endpoints are the puncture elements from 2.1; the segment is *inside* `H`, its interior never computed.

*Cost: ≤6 Res + ≤12 prem per tet (all 6×6 Sylvester via 32-prime CRT `M=2⁹⁹²`).*

### 2.3 Per-Pentatope Surface Patch (combinatorial, no float solve)

This is the new `solve_pv_pentatope` (replaces stub `return false`):

For each pentatope `σ⁴=[v0..v4]`:

```
collect its 5 tets H0..H4 → their segments S_Hi (0,1,or2 segments per tet)
  → boundary graph G_σ on the 2-skeleton of σ⁴:
    vertices = punctures on 10 triangles of σ⁴ (≤30, but ≤12 in practice)
    edges    = segments from 5 tets (≤6 edges, each connects 2 triangle-punctures)
G_σ is a 1-manifold (disjoint cycles) on ∂σ⁴ — proved: PV sheet is
2-manifold transverse to ∂σ⁴, so ∂(sheet∩σ⁴) = sheet∩∂σ⁴ is 1-manifold.

Find cycles in G_σ by union-find over triangle-puncture IDs (exact integer equality
via (triangle, root_idx), not floating proximity):

  for each tet Hi:
    for each segment (a,b) in S_Hi:
      uf.unite(id(a), id(b))     // a,b share Hi
  // No cross-tet unite needed: shared triangle puncture already same id
  // (edge puncture owned by min-face ensures one id per geometric point)

Each uf component that is a cycle (degree 2 for all vertices) bounds one
disk patch D_c inside σ⁴. Triangulate D_c combinatorially:

  if |C|=3:  triangle patch  (3 boundary verts → 1 tri, centroid bary (1/5,…,1/5))
  if |C|=4:  quad patch →2 tris (diagonal = min-lex edge, deterministic)
  if |C|=5,6: fan from smallest-lex vertex (k-2 tris)
  if |C|>6:  ear-clip fan after sorting cycle by traversal order (deterministic)

Geometry of interior vertices (centroid/barycenter) is float for VTK only:
  x_cent = Σ λi·x(vi) with λi=1/5 (pentatope barycenter) or average of cycle verts.
  The patch is *affine* inside σ⁴ — sufficient for visualization; exact curved
  patch would require solving V+λW=0 for λ(x) (rational), not needed for topology.
  Connectivity (which pentatopes share which tets) is already exact.

Degeneracies:
  D12 (Pk≡0 on triangle): triangle contributes ∞ punctures (curve lies on face).
    Handled as in 3-D: explicit edge detection on zero-face triangle, suppress
    duplicate Res=0 duplicates, emit segment as whole edge if inside Qred interval.
  D01/D00 edge/vertex: Res=0 already; owned-face ensures one id.
  SR/ISR (Qred deg drop): h factored, qint computed on Qred — same as 3-D.
```

**No `solve_pv_pentatope` float root-finding.** The old `PVSurfacePatch` with `resolution=16, epsilon` grid sampling is deleted. The patch is *defined* by its boundary cycle `C`; its interior triangulation is combinatorial (choice of diagonal is deterministic/lexicographic, so two adjacent pentatopes agree on shared tet's triangulation — watertight).

*Cost: ≤5·(pairing) + UF on ≤30 ids per pentatope.*

### 2.4 Global Sheet Assembly (Union-Find over Tet Segments)

Pentatope patches already share edges (tet segments). Global connectivity is just `tet → pentatopes` incidence:

```
global_uf over all triangle punctures (same ids as 2.1, dedup by (tri,root_idx))
for each tet H:
  for each pentatope σ⁴ coface of H (1 or 2 in interior, 1 on boundary):
    segments of H belong to σ⁴'s patch — already unified in 2.3 via G_σ
for each shared triangle T = H1∩H2:
  punctures on T have same id in H1 and H2 (Res=0 ownership) → global_uf already

Result: each global_uf component = one connected sheet (e.g., 2 components for double-tube,
1 component plus 1 handle for merging lens). Extract triangles per component →
vtkUnstructuredGrid with Time=t-coord + ComponentId=global_uf root.
```

No per-slice `ComponentId = nearest-center` heuristic. ComponentId is **topological**, derived from 4-D incidence, so merge/split at `SR` is handled: at the pentatope where lens pinches, `G_σ` has one 8-cycle → two disks after → global_uf shows 2 components merging to 1 at next slab (captured automatically).

---

## 3. Why This Is Not Heuristic — Proof Sketch

*Lemma 1 (Triangle completeness):* For PL fields `V,W` linear on `T`, `V×W=0` iff `Pk(λ)=0` and `sign` condition (§3.3). PRS decides sign exactly (quantization error `<0.5/SCALE` does not flip sign of non-zero `Pj(α)` because `|Pj(α)|≥1/SCALE` for integer coefficients away from degeneracy; degeneracy case `Pj(α)=0` is `Res=0` edge, handled separately).

*Lemma 2 (Tet pairing soundness):* Within each `Qred`-interval, `V×W` has exactly one connected component (Peikert-Roth, paper §4: `Qred` poles separate entry/exit). Consecutive pairing in RP¹ order yields the unique non-intersecting matching; any other pairing would cross `Qred` pole.

*Theorem (Pentatope patch correctness):* `∂(sheet∩σ⁴)` equals the 1-manifold `G_σ` built from tet segments (transversality + `h` factoring). Coning each cycle `C` to `bary(σ⁴)` yields a PL 2-disk with boundary `C`, and gluing disks across shared tets yields a PL 2-manifold isotopic to the true `V∥W` sheet (standard PL approximation of codim-2 zero-set; see FTK `form_general_manifold_patches` correctness for `k=2`).

Corollary: Per-slice angular sort can produce a sheet not isotopic (twisted quad) when loop is non-star-shaped or when `Δt` contains a saddle — the new method does not.

---

## 4. Complexity and Implementation Plan

```
#simplices (16×16×16×8):  triangles ≈5.6M, tets ≈2.8M, pentatopes 567k
work:  triangles 5.6M·(1 Res+3 prem) ≈ 22M CRT determinants (6×6)
       tets 2.8M·(6 Res+12 prem)      ≈ 50M determinants
       pentatopes 567k·(UF 30)         ≈ 17M unions
all parallel (OpenMP/CUDA, same as 3-D marching), memory 2 slabs (streaming)
```

**Steps to land:**

1. Delete `exact_pv_4d_tracking*_multipuncture.cpp` angular-sort path; keep as `examples/legacy_4d_heuristic.cpp` for regression only.
2. Implement `int256_t`/`pvs_big` `solve_pv_pentatope_combinatorial(V[5][3],W[5][3], patch)` returning `vector<Cycle>` (boundary ids) + `vector<Tri>` (fan). No float `resolution`.
3. Wire `engine.hpp:marching_pentatope` to call 2.1→2.2→2.3, populate `manifold_simplices_[2]` (dim 2) instead of `dim3` (the old contour `k=3` path).
4. Keep `connect_cps_across_pentatopes` but for `k=2` (triangles, not tets) — already parameterized.
5. Tests: `test_pv_4d_combinatorial` — double-tube must give 2 global components, wavy-tube 1 component, lens merge gives 1→2→1 component count across `t`, all `odd=0`, `T4` at lens present.

---

## 5. Quantization Note (unchanged)

`QB=20` tri, `16` tet/pentatope (5-vertex edge-diffs `≤2²³`, `Q≈2⁷³`). `|field|<5·10⁶` or rescale. Same `quant`/`quant_tet`.

---

*Heuristic removed. The sheet is now defined by the Freudenthal triangulation and integer PRS — not by `atan2`.*
