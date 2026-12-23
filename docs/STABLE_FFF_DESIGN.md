# Stable Feature Flow Fields (Stable FFF) — Design & Theory

**Date:** Dec 22, 2026
**Branch:** m4-stable-fff
**Reference:** Theisel et al. VIS 2010 / TVCG 2011 DOI 10.1109/TVCG.2010.131

## 1 Theory
g:R^d x R -> R^d, C={g=0}. d=2 => curve in 3D spacetime, d=3 => surface in 4D. J=dg/dx, g_t=dg/dt.
Classical: d/dt g=J f + g_t=0 => f=-J^{-1} g_t. SoS predicate integer, integrator FP allowed. Off C, classical spirals (Theisel Fig6 moving saddle).
Stable: d/dt g=-a g => f_a=-J^{-1}(g_t+a g), a>=0. On C g=0 => f_a==classical any a. Off C restoring -a J^{-1} g decays e^{-at} (Thm1). Singular |det J|<eps => f=0 no NaN.
Discrete: scalar g=grad s J=Hessian, vector g=v J=Jacobian via central diff, g_t via time diff, boundaries one-sided, nt==1 g_t=0.

## 2 Config
StableFFFConfig{a=1.0, singularity_thresh=1e-12}. YAML feature:stable_fff input type scalar/vector variables [s] or [u,v,w] data source stream mesh regular spacing execution backend/precision output filename options stable_a singularity_thresh integrator dt num_steps seeding grid nx ny nz. Default a=1.

## 3 When a>0
on-manifold 0 exact; off/noisy 0.5-5 stiff->rk4; near bifurcation 0.2-1 raise thresh; degenerate ridge 1-2; streaming large dt 1-2+rk4. Rule a~1/L. Overshoot reduce a/dt; spiral->converge shows Fig6.

## 4 Relation to Particle Tracer / SimplicialEngine
ParticleTracer any field RK1/RK4 barycentric VelocityInterpolator integer simplex search FP allowed. StableFFFTracer alias wraps ParticleTracer with FFF field compute_stable_fff_scalar/vector. YAML particles direct trace, stable_fff derives FFF first same stack.
SimplicialEngine SoS predicates CriticalPointPredicate FlowPredicate origin_inside+ZeroCrossingSolver integer. FlowPredicate M generic g=0. Complementary: engine topology UnionFind merges, FFF geometric streamlines. Pipeline NDArray->SoS->FeatureComplex and Gradient/Hessian->FFF->Tracer->trajectories via FeatureWriter.

## 5 Cylindrical/XGC
XGC deforming toroidal blob filaments poloidal+toroidal. Metric J_cyl=R^{-1} d(Rg)/dx TODO hx hy hz R weighting. DeformingMesh non-linear extrusion SoS valid topology!=geometry FFF needs DeformingSimplicialMesh VelocityInterpolator extension TODO ROADMAP. Short-term resample to regular R,Z,phi SoS unstructured native FFF Cartesian resample.

## 6 Files
include/ftk2/core/stable_fff.hpp invert2/3 velocity compute_* FlowPredicate StableFFFTracer; particle/particle_tracer.hpp; numeric/gradient.hpp velocity_interpolation.hpp integrator.hpp; tests/test_stable_fff.cpp test_fff_validation.cpp; high_level tracking_config.hpp FeatureType::StableFFF feature_tracker.hpp cpp dispatch; examples/fff_via_yaml.yaml

## 7 References
Theisel 2011, RESEARCH_NOTES, FEATURE_GAP_ANALYSIS, STRATEGIC_ROADMAP, ROADMAP M4.
