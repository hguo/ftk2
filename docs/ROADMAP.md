# FTK2 Development Roadmap

This document outlines the planned milestones and future features for the FTK2 project.

**Last updated: December 20, 2026**

## Milestone 1: Core Simplicial Engine ✅ COMPLETE
*   [x] Implementation of `Mesh` abstractions (Regular, Extruded, Unstructured via VTK).
*   [x] Unified `SimplicialEngine` for extraction and tracking.
*   [x] **Universal Zero-Crossing Engine**: Handle **Critical Points**, **Levelsets**, and **Fibers** ($m=1, 2, ...$).
*   [x] **Explicit Unstructured Core**: CPU support for reading connectivity from VTK/MPAS/XGC (tests/data/1x1.vtu etc.)

## Milestone 2: GPU Acceleration (CUDA)
*   [x] **CUDA Integration**: Build system support.
*   [x] **Device Meshes**: CUDA-compatible POD structs.
*   [x] **Parallel Extraction**: Discovery of feature nodes on GPU.
*   [x] **GPU Manifold Construction**: Port Marching Simplices logic.
*   [x] **Streamed GPU Execution**: 2-timestep persistent buffers via `execute_cuda_streaming()` (500× memory reduction)
*   [ ] **Streamed CPU Incremental Stitching**: Sliding-window stitching across slabs (foundation done)
*   [ ] **Unstructured GPU Acceleration**: "Explicit+Implicit" extrusion kernels for unstructured meshes on NVIDIA GPUs.

## Milestone 3: Distributed-Parallel Tracking (High Priority)
Integrate the distributed-parallel CCL algorithm from arXiv:2003.02351.
*   [ ] Implement the asynchronous label propagation and merging logic.
*   [ ] Integrate with MPI for cross-node tracking.

## Milestone 4: Advanced Mesh & Feature Types
*   [x] **Explicit Unstructured Core**: CPU support for reading connectivity from VTK/MPAS/XGC.
*   [x] **ExactPV Predicate**: Float-free integer pipeline — quantization, 1280-bit PRS, 992-bit CRT, int256 discriminant (6.5k LOC, Dec 2026, 1084 tests).
*   [x] **ExactPV High-Level API**: YAML `exact_parallel_vectors` via PairedVectors → 6-comp concat (Dec 20, 2026).
*   [x] **Magnetic Flux Vortices (TDGL)**: Phase-angle based extraction on 2-simplices + high-level API (IEEE TVCG 2017).
*   [x] **ApproxPV/Sujudi-Haimes/LDS**: Fiber-based approximation via W=U×V (cross_product.hpp).
*   [x] **Scalar → Gradient**: Finite-difference (central/one-sided, spacing-aware) + hessian/ridge field (Dec 20, 2026, 39d1198).
*   [x] **Output Writers**: VTP/VTU/JSON/Text/Binary/HDF5 + sliced + auto-format (Dec 20, 2026, 39d1198).
*   [x] **Critical Lines MVP (Scaffold)**: `CriticalLinePredicate` (g×Hg fiber, codim 2, SoS) — scaffold Dec 20, 2026 (39d1198).
*   [x] **Critical Lines — Eigensolve Hardening**: Jacobi 3×3 symmetric eigensolver (`numeric/eigen3x3.hpp`), Eberly ridge/valley classification (≥2 eig signs), Hessian-aware `classify_critical_line_points()` + `CriticalLinePredicate::classify_from_hessian()`, synthetic Gaussian ridge test (`tests/test_critical_line.cpp` with 32³ ridge verification), 15/15 ctests (Dec 20, 2026). Scaffold note retained; hardening completed.
*   [ ] **Consistent Manifold Orientation**: Rigorous orientation scheme for simplices (partial via SoS).
*   [x] **Robust Fixed-Point Arithmetic (Scaffold)**: Unified `FixedPoint<T,Scale>` template (`numeric/fixed_point.hpp`), `CriticalPointPredicate` proof-of-migration, migration plan (`docs/FIXED_POINT_DESIGN.md`) — full SoS/ExactPV migration follows (Dec 20, 2026).
*   [ ] **Stable Feature Flow Fields (Stable FFF)**: High-precision tracking via stable streamline integration (IEEE TVCG 2010).
*   [ ] **Lagrangian Particle Tracer**: Pathline integration across mesh types.
*   [ ] **Deforming Spacetime Mesh**: Non-linear extrusion (arXiv:2309.02677).

## Milestone 5: ParaView & Ecosystem
*   [ ] **ParaView Plugins (High Priority)**: Integration with ParaView/VTK for interactive analysis.
*   [ ] **Python Bindings (PyFTK2)**: High-level Python interface for data science workflows.

## Current Test Status (Dec 20, 2026)
*   **15/15 ctests pass** (zero_crossing, mesh, engine, sos, examples, unstructured, 3d_cp, exactpv, pv_primitives, pv_2d_primitives, hardening, parity_stress, output_writer, streaming_parity, critical_line, plus cuda parity when available — incl. eigen3x3 + Gaussian ridge)
*   **ExactPV**: 930 + 54 + 97 + 3 = 1084 dedicated tests green
