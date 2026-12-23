# FFF Tracking Comparison — Why Stable FFF Matters

**Source:** `examples/fff_tracking_comparison.cpp` (16³×8, peak (8+0.3t, 8, 8))

## Setup

Time-varying field with known critical-point trajectory: a peak moving at 0.3 units/timestep from (8,8,8) to (10.1,8,8). Vector field `g = (x−cx(t), y−8, z−8)` has zero exactly on the trajectory (ground truth = straight line).

| # | Method |
|---|--------|
| 1 | `SimplicialEngine + CriticalPointPredicate` on clean field — ground truth |
| 2 | Same engine on 5% noisy field `N(0,0.4)` — jitter / deviation |
| 3 | `StableFFFTracer` with `a=1…2` on noisy data — `f_a = −J⁻¹(g_t + a·g)` snaps back |

Also shows `FlowPredicate` (SoS predicate for `g=0`) as alternative predicate path, and classical FFF `a=0` as ablation.

## Results (from `stats.txt`)

```
| Method                              | #verts | frag | mean dist | max  | ep err |
|-------------------------------------|--------|------|-----------|------|--------|
| GT (clean CP)                       | 33     | 1    | 0.0000    | 0.00 | 0.0000 |
| Noisy (5% noise, CP)                | 64     | 1    | 0.3282    | 0.55 | 0.4678 |
| Stable a=1 (off-track 1.5)          | 501    | 1    | 0.1188    | 1.50 | 1.1075 |
| Classical a=0 (off-track 1.5)       | 501    | 1    | 2.0899    | 2.48 | 2.3752 |
| Stable a=2 (off-track 1.5)          | 501    | 1    | 0.1458    | 1.50 | 1.2969 |
```

* GT is exact (∼2.5e-7). Noisy doubles vertices, 0.33 mean jitter.
* **Stable a=1 seeded 1.5 off-track snaps to 0.12 mean — 17× better than classical (2.09).**

Off-track seed `(8, 9.5, 8)`:
```
stable a=1 → end (8.99, 8.05, 7.91)  dist to GT end 1.11
classical  → end (12.34, 7.65, 8.69) dist to GT end 2.38  (overshoots in x)
```

## Visualization

`comparison.vtp` — 3 polylines (Method 0=GT, 1=noisy, 2=stable): `paraview comparison.vtp` colored by `Method`. `comparison_classical.vtp` for classical side-by-side. Source outputs in `build/`.

## FlowPredicate vs FFF

* **Predicate path:** `FlowPredicate` + `SimplicialEngine` extracts `C={g=0}` topologically (SoS, integer arithmetic).
* **Tracer path:** `StableFFFTracer` integrates `dx/dt = f_a` continuously (floating-point ODE; allowed per CLAUDE.md).

Both are complementary — predicate gives topology, tracer gives robust trajectories.

## When to use which

| Situation | Use |
|-----------|-----|
| Clean data, need combinatorial guarantees | `SimplicialEngine + CriticalPointPredicate` |
| Noisy data / uncertain seeds | `StableFFFTracer` with `a=1…2` (`StableFFFConfig{a=1}`) |
| Very noisy, many spurious components | Increase `a` to 2, pre-smooth, or predicate+stable refinement |
| Vector CPs | `compute_stable_fff_vector(..., {"u","v","w"})` |
| Scalar CPs (∇s=0) | `compute_stable_fff_scalar(scalar, cfg)` |

Rule of thumb: **use stable FFF when input is noisy**. `a=0` = classical, `a=1` good default, `a∈[1,2]` covers most cases.

## Reproducing

```bash
cmake -S . -B build -DFTK_ENABLE_EXAMPLES=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build -t ftk2_fff_tracking_comparison -j
./build/examples/ftk2_fff_tracking_comparison   # writes build/comparison.vtp + stats.txt
```

Ref: Theisel et al., "Stable Feature Flow Fields", IEEE TVCG 17(6):770–780, 2011.
